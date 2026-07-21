"""
S-MemRL BigCodeBench runner.

This runner keeps the original MemRL BigCodeBench training/evaluation loop intact
and only replaces the single-agent code generation step with a lightweight
Planner -> Coder -> Reviewer rollout. Memory retrieval, official BigCodeBench
evaluation, Q updates, memory writing, train/val split, and checkpointing stay in
the upstream BCBRunner path for the first integration milestone.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.run.bcb_runner import BCBRunner, DEFAULT_SYSTEM_PROMPT


logger = logging.getLogger(__name__)

SOCIAL_TRACE_SCHEMA = "s_memrl.social_bcb_trace.v1"
SOCIAL_TRACE_JSON_MARKER = "[S-MEMRL TRACE JSON]"
SOCIAL_TRACE_TEXT_MARKER = "[S-MEMRL TRACE TEXT]"

ROLE_RETRIEVAL_SPECS = {
    "planner": {
        "role": "Planner",
        "focus": "planning constraints, edge cases, task decomposition, and implementation risks",
    },
    "coder": {
        "role": "Coder",
        "focus": "implementation patterns, imports, APIs, data structures, and code pitfalls",
    },
    "reviewer": {
        "role": "Reviewer",
        "focus": "verification, hidden tests, exception behavior, and correction patterns",
    },
}


SOCIAL_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT
    + """

S-MemRL multi-agent protocol:
- Planner extracts constraints, edge cases, and implementation risks.
- Coder implements the complete solution using the Planner's plan.
- Reviewer checks the Coder's solution and gives actionable repair feedback.
- Coder Repair applies the Reviewer feedback and returns the final code.
- The final answer must preserve the required function signature exactly.
"""
)


PLANNER_PROMPT = """You are the Planner in a multi-agent coding team.

Read the BigCodeBench task and produce a compact implementation plan. Do not write
the final code. Focus on:
- required signature/imports/constants
- return type and exact exception behavior
- edge cases hidden tests are likely to check
- implementation steps the Coder should follow

Also list the specific tests you expect hidden tests to cover (e.g., "empty input",
"duplicate keys", "negative values", "deterministic output with seed=0").

Return concise bullet points only.
"""


CODER_PROMPT = """You are the Coder in a multi-agent coding team.

Use the Planner's notes to write the complete Python solution for the current
BigCodeBench task. Preserve the required code prefix, imports, constants,
function name, parameters, return type, and exception behavior.

Return exactly one fenced ```python code block and no prose.
"""


# ============================================
# P0 FIX: Reviewer CRITICAL RULES + JSON output
# ============================================
REVIEWER_PROMPT = """You are the Reviewer in a multi-agent coding team.

Your job: catch functional bugs that cause test failures. NOT to improve code style.

CRITICAL RULES — violating any rule means you fail your role:
1. NEVER propose style-only changes (renaming variables, reformatting, reordering imports,
   adding type hints where not required, changing docstring style). These are FORBIDDEN.
2. NEVER change deterministic or mock-sensitive behavior unless the specification EXPLICITLY
   requires it. Forbidden examples:
   - Changing random.seed(0) to random.Random(0) or np.random.default_rng()
   - Changing fixed string outputs to formatted strings
   - Changing exception message text unless the spec demands an exact message
   - Adding input validation that the spec does not request
3. ONLY flag issues that would cause a test to FAIL. If all tests would pass, say so clearly.
4. When you DO find a functional bug, propose the MINIMAL concrete fix. One-line changes preferred.
5. If uncertain whether an issue is real or stylistic, DO NOT mention it.

Output format — strict JSON:
{
  "verdict": "PASS" | "FAIL" | "UNCERTAIN",
  "issue_category": "interface_contract" | "exception_contract" | "determinism" | "mocking_behavior" | "logic_error" | "none",
  "required_fixes": ["string describing ONE minimal fix per item. Empty if PASS."],
  "rationale": "one sentence explaining the verdict"
}

If verdict is PASS: required_fixes must be empty, final_answer is "No repair needed".
If verdict is FAIL: required_fixes must have at least one item, final_answer is the first fix.
If verdict is UNCERTAIN: required_fixes empty, final_answer is "No repair needed".
"""


CODER_REPAIR_PROMPT = """You are the Coder Repair agent in a multi-agent coding team.

Revise the Coder's solution using the Planner notes and Reviewer feedback. Preserve
the required code prefix, imports, constants, function name, parameters, return
type, and exception behavior.

Return exactly one fenced ```python code block and no prose.
"""


# ============================================
# P0 FIX: Reviewer output parser
# ============================================
@dataclass(frozen=True)
class ReviewerVerdict:
    verdict: str  # "PASS" | "FAIL" | "UNCERTAIN"
    issue_category: str
    required_fixes: List[str]
    rationale: str
    final_answer: str
    raw_output: str


def parse_reviewer_output(raw: str) -> ReviewerVerdict:
    """Parse Reviewer JSON output with fallback."""
    raw = raw.strip()
    if not raw:
        return ReviewerVerdict(
            verdict="UNCERTAIN",
            issue_category="none",
            required_fixes=[],
            rationale="Reviewer produced empty output",
            final_answer="No repair needed",
            raw_output=raw,
        )

    # Try to extract JSON from markdown code blocks or raw text
    json_text = raw
    # Look for ```json ... ``` block
    json_match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if json_match:
        json_text = json_match.group(1).strip()
    else:
        # Look for first { ... } block
        brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if brace_match:
            json_text = brace_match.group(0).strip()

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        # Fallback: treat as old-style free text
        lowered = raw.lower()
        if "no repair needed" in lowered or "appears correct" in lowered:
            return ReviewerVerdict(
                verdict="PASS",
                issue_category="none",
                required_fixes=[],
                rationale="Legacy format: reviewer found no issues",
                final_answer="No repair needed",
                raw_output=raw,
            )
        return ReviewerVerdict(
            verdict="UNCERTAIN",
            issue_category="none",
            required_fixes=[],
            rationale=f"Failed to parse reviewer JSON: {json_text[:100]}",
            final_answer="No repair needed",
            raw_output=raw,
        )

    verdict = str(data.get("verdict", "UNCERTAIN")).upper()
    if verdict not in {"PASS", "FAIL", "UNCERTAIN"}:
        verdict = "UNCERTAIN"

    issue_category = str(data.get("issue_category", "none"))
    required_fixes = data.get("required_fixes", [])
    if not isinstance(required_fixes, list):
        required_fixes = []
    required_fixes = [str(f) for f in required_fixes if f]

    rationale = str(data.get("rationale", ""))

    if verdict == "FAIL" and required_fixes:
        final_answer = required_fixes[0]
    elif verdict == "FAIL" and rationale:
        # FAIL without specific fixes: pass rationale as repair feedback
        final_answer = f"FAIL: {rationale}"
    elif verdict == "FAIL":
        final_answer = "FAIL: Reviewer flagged an issue but provided no details"
    else:
        final_answer = "No repair needed"

    return ReviewerVerdict(
        verdict=verdict,
        issue_category=issue_category,
        required_fixes=required_fixes,
        rationale=rationale,
        final_answer=final_answer,
        raw_output=raw,
    )


def should_skip_repair(verdict: ReviewerVerdict) -> bool:
    """Return True if repair should be skipped (PASS, UNCERTAIN, or style-only)."""
    if verdict.verdict in {"PASS", "UNCERTAIN"}:
        return True
    # Treat certain categories as style-only even if reviewer claims FAIL
    style_only_categories = {"format", "style_only", "documentation"}
    if verdict.issue_category in style_only_categories:
        return True
    # FAIL with or without fixes: do not skip — the raw output / rationale
    # is passed to the repair agent which can still learn from the review text
    return False


class SocialBCBRunner(BCBRunner):
    """BCBRunner variant with a Planner/Coder/Reviewer generation rollout."""

    def __init__(
        self,
        *,
        enable_social_critic: bool = True,
        social_critic: Any = None,
        critic_model: str | None = None,
        critic_temperature: float = 0.0,
        critic_max_tokens: int = 4096,
        critic_max_retries: int = 1,
        enable_role_retrieval: bool = True,
        enable_repair_loop: bool = True,
        q_utility_path: str | None = None,
        q_private_threshold: float | None = None,
        q_social_threshold: float | None = None,
        **kwargs,
    ):
        self.enable_social_critic = bool(enable_social_critic)
        self.social_critic = social_critic
        self.critic_model = critic_model
        self.critic_temperature = float(critic_temperature)
        self.critic_max_tokens = int(critic_max_tokens)
        self.critic_max_retries = int(critic_max_retries)
        self.enable_role_retrieval = bool(enable_role_retrieval)
        self.enable_repair_loop = bool(enable_repair_loop)
        self.q_utility_path = str(q_utility_path) if q_utility_path else None
        self.q_private_threshold = q_private_threshold
        self.q_social_threshold = q_social_threshold
        self._q_utility = self._load_q_utility(self.q_utility_path)
        self._active_role_memory_contexts: Dict[str, str] = {}
        self._active_role_retrievals: Dict[str, Dict[str, Any]] = {}
        kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
        super().__init__(**kwargs)
        if self.enable_social_critic and self.social_critic is None:
            self.social_critic = self._build_default_social_critic()


    @staticmethod
    def _load_q_utility(path: str | None) -> Dict[str, Any]:
        if not path:
            return {"q_private": {}, "q_social": {}}

        utility_path = Path(path).expanduser()
        if not utility_path.is_file():
            raise FileNotFoundError(f"q utility file not found: {utility_path}")

        try:
            with utility_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid q utility JSON: {utility_path}") from exc

        expected_schema = "s_memrl.counterfactual_q_update.v1"
        if not isinstance(data, dict) or data.get("schema") != expected_schema:
            raise ValueError(
                f"Unsupported q utility schema in {utility_path}; expected {expected_schema!r}"
            )
        q_private = data.get("q_private")
        q_social = data.get("q_social")
        if not isinstance(q_private, dict) or not isinstance(q_social, dict):
            raise ValueError(
                f"q utility file must contain object-valued q_private and q_social: {utility_path}"
            )

        logger.info(
            "Loaded counterfactual q utility: private=%d social=%d path=%s",
            len(q_private),
            len(q_social),
            utility_path,
        )
        return {"q_private": q_private, "q_social": q_social}
    def _q_scores_for_memory(self, role: str, memory_id: str) -> Dict[str, Any]:
        q_private = self._q_utility.get("q_private", {}) if isinstance(self._q_utility, dict) else {}
        q_social = self._q_utility.get("q_social", {}) if isinstance(self._q_utility, dict) else {}
        private = q_private.get(f"{role}:{memory_id}", {}) if isinstance(q_private, dict) else {}
        social = q_social.get(memory_id, {}) if isinstance(q_social, dict) else {}

        def _utility(obj: Any) -> float:
            if isinstance(obj, dict):
                try:
                    return float(obj.get("utility", 0.0) or 0.0)
                except (TypeError, ValueError):
                    return 0.0
            return 0.0

        return {
            "q_private": _utility(private),
            "q_social": _utility(social),
            "q_private_observed": isinstance(private, dict) and bool(private),
            "q_social_observed": isinstance(social, dict) and bool(social),
            "q_private_record": private if isinstance(private, dict) else {},
            "q_social_record": social if isinstance(social, dict) else {},
        }

    def _q_allows_memory(self, role: str, memory_id: str) -> Tuple[bool, Dict[str, Any]]:
        scores = self._q_scores_for_memory(role, memory_id)
        rejected_by: List[str] = []
        if (
            self.q_private_threshold is not None
            and scores["q_private_observed"]
            and scores["q_private"] < float(self.q_private_threshold)
        ):
            rejected_by.append("q_private")
        if (
            self.q_social_threshold is not None
            and scores["q_social_observed"]
            and scores["q_social"] < float(self.q_social_threshold)
        ):
            rejected_by.append("q_social")
        scores["q_rejected_by"] = rejected_by
        return not rejected_by, scores
    def _retrieve_memory_for_generation(self, prompt: str, task_id: Optional[str] = None) -> Dict[str, Any]:
        self._active_role_memory_contexts = {}
        self._active_role_retrievals = {}
        if not self.enable_role_retrieval:
            return super()._retrieve_memory_for_generation(prompt, task_id=task_id)
        if self.mem is None or self.retrieve_k <= 0:
            return {
                "selected_ids": [],
                "retrieved_topk_queries": None,
                "memory_context": "",
                "retrieval_trace": {"mode": "role_retrieve_query", "roles": []},
            }

        selected_union: List[str] = []
        selected_seen: set[str] = set()
        selected_memory_map: Dict[str, Dict[str, Any]] = {}
        combined_topk: Dict[str, float] = {}
        role_traces: List[Dict[str, Any]] = []
        combined_context_parts: List[str] = []
        simmax = 0.0
        threshold = self._get_retrieve_threshold()

        for agent_id, spec in ROLE_RETRIEVAL_SPECS.items():
            role = spec["role"]
            role_query = self._role_retrieval_query(prompt, role=role, focus=spec["focus"])
            selected_mems: List[Dict[str, Any]] = []
            role_topk = None
            role_simmax = 0.0
            try:
                try:
                    ret = self.mem.retrieve_query(
                        role_query,
                        k=self.retrieve_k,
                        threshold=threshold,
                        role=agent_id,
                        exclude_task_id=task_id,
                        memory_type="procedural",
                    )
                except TypeError:
                    ret = self.mem.retrieve_query(role_query, k=self.retrieve_k, threshold=threshold)
                if isinstance(ret, tuple):
                    ret_result, role_topk = ret
                else:
                    ret_result, role_topk = ret, None
                selected_mems = (ret_result or {}).get("selected", []) if ret_result else []
                if not isinstance(selected_mems, list):
                    selected_mems = []
                role_simmax = float((ret_result or {}).get("simmax", 0.0) or 0.0)
            except Exception:
                logger.debug("S-MemRL role retrieval failed for %s", role, exc_info=True)

            q_rejected_memory_map: List[Dict[str, Any]] = []
            q_filtered_mems: List[Dict[str, Any]] = []
            for memory in selected_mems:
                if not isinstance(memory, dict):
                    continue
                memory_id = str(memory.get("memory_id") or memory.get("id") or "")
                if not memory_id:
                    continue
                allowed, q_scores = self._q_allows_memory(agent_id, memory_id)
                memory["q_utility"] = q_scores
                if allowed:
                    q_filtered_mems.append(memory)
                else:
                    q_rejected_memory_map.append({
                        "selected_id": memory_id,
                        "q_private": q_scores.get("q_private", 0.0),
                        "q_social": q_scores.get("q_social", 0.0),
                        "q_private_observed": q_scores.get("q_private_observed", False),
                        "q_social_observed": q_scores.get("q_social_observed", False),
                        "q_rejected_by": q_scores.get("q_rejected_by", []),
                    })
            selected_mems = q_filtered_mems
            role_ids = [
                str(m.get("memory_id") or m.get("id"))
                for m in selected_mems
                if isinstance(m, dict) and (m.get("memory_id") or m.get("id"))
            ]
            role_memory_map: List[Dict[str, Any]] = []
            for memory in selected_mems:
                if not isinstance(memory, dict):
                    continue
                memory_id = memory.get("memory_id") or memory.get("id")
                if not memory_id:
                    continue
                meta_obj = memory.get("metadata")
                if hasattr(meta_obj, "model_dump"):
                    try:
                        meta = meta_obj.model_dump()
                    except Exception:
                        meta = {}
                elif isinstance(meta_obj, dict):
                    meta = meta_obj
                else:
                    meta = {}
                mapping = {
                    "selected_id": str(memory_id),
                    "memory_type": meta.get("memory_type", "unknown"),
                    "source_task_id": (
                        meta.get("source_task_id")
                        or meta.get("s_memrl_parent_task_id")
                        or meta.get("task_id")
                    ),
                    "source_status": meta.get("source_status") or (
                        "PASS" if meta.get("success") is True else
                        "FAIL" if meta.get("success") is False else "unknown"
                    ),
                    "q_utility": memory.get("q_utility", {}),
                }
                role_memory_map.append(mapping)
                selected_memory_map[str(memory_id)] = mapping
            for mem_id in role_ids:
                if mem_id not in selected_seen:
                    selected_seen.add(mem_id)
                    selected_union.append(mem_id)

            if role_topk:
                for query, score in role_topk:
                    try:
                        score_value = float(score)
                    except Exception:
                        score_value = 0.0
                    combined_topk[str(query)] = max(combined_topk.get(str(query), -1.0), score_value)

            role_context = self._format_memory_context(selected_mems, current_role=agent_id)
            if role_context:
                role_context = f"# Role-specific memory for {role}\n\n{role_context}"
                self._active_role_memory_contexts[agent_id] = role_context
                combined_context_parts.append(role_context)

            role_record = {
                "agent_id": agent_id,
                "role": role,
                "query_focus": spec["focus"],
                "selected_ids": role_ids,
                "selected_memory_map": role_memory_map,
                "q_rejected_memory_map": q_rejected_memory_map,
                "retrieved_count": len(role_ids),
                "raw_retrieved_count": len(role_ids) + len(q_rejected_memory_map),
                "simmax": role_simmax,
                "visibility_scope": "private_plus_shared",
            }
            self._active_role_retrievals[agent_id] = role_record
            role_traces.append(role_record)
            simmax = max(simmax, role_simmax)

        return {
            "selected_ids": selected_union,
            "selected_memory_map": list(selected_memory_map.values()),
            "retrieved_topk_queries": sorted(
                combined_topk.items(), key=lambda item: item[1], reverse=True
            )
            if combined_topk
            else None,
            "memory_context": "\n\n".join(combined_context_parts),
            "retrieval_trace": {
                "mode": "role_retrieve_query",
                "retrieved_count": len(selected_union),
                "simmax": simmax,
                "roles": role_traces,
            },
        }

    # ============================================
    # P0 FIX: _generate_raw with conditional repair
    # ============================================
    def _generate_raw(self, prompt: str, *, memory_context: str = "") -> str:
        planner_output = self._call_role(
            role_system_prompt=PLANNER_PROMPT,
            user_content=prompt,
            memory_context=self._role_memory_context("planner", fallback=memory_context),
        )
        coder_output = self._call_role(
            role_system_prompt=CODER_PROMPT,
            user_content=self._compose_coder_input(prompt, planner_output),
            memory_context=self._role_memory_context("coder", fallback=memory_context),
        )
        
        # P1.5 FIX: Coder Self-Check + Public-test feedback
        coder_code = extract_code_from_response(coder_output)
        test_results: Dict[str, Any] = {}
        if coder_code:
            test_results = self._run_quick_checks(coder_code)
            logger.info(
                "S-MemRL quick checks: %d failures, %d checks",
                len(test_results.get("failures", [])),
                len(test_results.get("checks", [])),
            )

        reviewer_raw = ""
        reviewer_verdict: ReviewerVerdict
        # P1.5 FIX: If quick checks found hard failures (import/syntax), skip Reviewer entirely
        hard_failures = [
            f for f in test_results.get("failures", [])
            if "ModuleNotFoundError" in f or "No module named" in f
        ]
        if hard_failures:
            logger.warning(
                "S-MemRL quick checks found hard failures (%d), skipping Reviewer. "
                "Failures: %s", len(hard_failures), hard_failures
            )
            reviewer_verdict = ReviewerVerdict(
                verdict="FAIL",
                issue_category="logic_error",
                required_fixes=hard_failures,
                rationale=f"Quick checks failed: {'; '.join(hard_failures)}",
                final_answer=hard_failures[0],
                raw_output="",
            )
        else:
            # Reviewer with structured output + test feedback
            reviewer_raw = self._call_role(
                role_system_prompt=REVIEWER_PROMPT,
                user_content=self._compose_reviewer_input(
                    prompt, planner_output, coder_output, test_results
                ),
                memory_context=self._role_memory_context("reviewer", fallback=memory_context),
            )
            reviewer_verdict = parse_reviewer_output(reviewer_raw)

            # P1.5 FIX: If quick checks found failures but Reviewer said PASS, force FAIL
            if test_results.get("failures") and reviewer_verdict.verdict == "PASS":
                logger.warning(
                    "S-MemRL quick checks found failures but Reviewer said PASS; forcing FAIL. "
                    "Failures: %s", test_results["failures"]
                )
                reviewer_verdict = ReviewerVerdict(
                    verdict="FAIL",
                    issue_category="logic_error",
                    required_fixes=test_results["failures"],
                    rationale=f"Quick checks failed: {'; '.join(test_results['failures'])}",
                    final_answer=test_results["failures"][0],
                    raw_output=reviewer_raw,
                )

        # Log reviewer action for metrics
        logger.info(
            "S-MemRL reviewer verdict for task: verdict=%s category=%s fixes=%d skip_repair=%s",
            reviewer_verdict.verdict,
            reviewer_verdict.issue_category,
            len(reviewer_verdict.required_fixes),
            should_skip_repair(reviewer_verdict),
        )

        # Conditional repair: only repair on real FAIL with fixes
        repair_output = ""
        if self.enable_repair_loop and not should_skip_repair(reviewer_verdict):
            repair_output = self._call_role(
                role_system_prompt=CODER_REPAIR_PROMPT,
                user_content=self._compose_repair_input(
                    prompt,
                    planner_output,
                    coder_output,
                    reviewer_verdict.final_answer,
                ),
                memory_context=self._role_memory_context("coder", fallback=memory_context),
            )

        # Use repair output if available, else coder output
        final_source = repair_output or coder_output
        final_code = extract_code_from_response(final_source)
        if not final_code:
            logger.warning("S-MemRL rollout produced no extractable final code.")

        # Build trace with reviewer verdict metadata
        return self._compose_trace_response(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_raw,
            repair_output=repair_output,
            role_retrievals=self._active_role_retrievals,
            reviewer_verdict=reviewer_verdict,
            test_results=test_results,
        )

    def _role_memory_context(self, agent_id: str, *, fallback: str) -> str:
        return self._active_role_memory_contexts.get(agent_id) or fallback

    @staticmethod
    def _role_retrieval_query(prompt: str, *, role: str, focus: str) -> str:
        return "\n\n".join(
            [
                prompt,
                "[S-MemRL ROLE RETRIEVAL]",
                f"Role: {role}",
                f"Retrieve memories useful for: {focus}.",
            ]
        )

    def _call_role(
        self,
        *,
        role_system_prompt: str,
        user_content: str,
        memory_context: str,
    ) -> str:
        system_parts: List[str] = []
        if self.system_prompt:
            system_parts.append(self.system_prompt)
        if role_system_prompt:
            system_parts.append(role_system_prompt)
        if memory_context:
            system_parts.append(memory_context)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(system_parts)},
            {"role": "user", "content": user_content},
        ]
        try:
            return (
                self.llm.generate(
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                or ""
            )
        except Exception:
            logger.warning("S-MemRL role generation failed", exc_info=True)
            return ""

    @staticmethod
    def _compose_coder_input(prompt: str, planner_output: str) -> str:
        return "\n\n".join(
            [
                "[TASK]",
                prompt,
                "[PLANNER NOTES]",
                planner_output or "(empty)",
            ]
        )

    @staticmethod
    def _compose_reviewer_input(
        prompt: str,
        planner_output: str,
        coder_output: str,
        test_results: Dict[str, Any] = None,  # 新增
    ) -> str:
        test_section = ""
        if test_results and test_results.get("failures"):
            test_section = "\n\n[QUICK CHECK FAILURES]\n" + "\n".join(
                f"- {f}" for f in test_results["failures"]
            )
        elif test_results and test_results.get("checks"):
            test_section = "\n\n[QUICK CHECKS]\n" + "\n".join(
                f"- {c}" for c in test_results["checks"]
            )
    
        return "\n\n".join([
            "[TASK]", prompt,
            "[PLANNER NOTES]", planner_output or "(empty)",
            "[CODER SOLUTION]", coder_output or "(empty)",
            test_section,  # 新增
        ])
    @staticmethod
    def _compose_repair_input(
        prompt: str,
        planner_output: str,
        coder_output: str,
        reviewer_feedback: str,
    ) -> str:
        return "\n\n".join(
            [
                "[TASK]",
                prompt,
                "[PLANNER NOTES]",
                planner_output or "(empty)",
                "[ORIGINAL CODER SOLUTION]",
                coder_output or "(empty)",
                "[REVIEWER FEEDBACK]",
                reviewer_feedback or "(empty)",
            ]
        )

    # ============================================
    # P0 FIX: _compose_trace_response with verdict metadata
    # ============================================
    @staticmethod
    def _compose_trace_response(
        *,
        final_code: str,
        planner_output: str,
        coder_output: str,
        reviewer_output: str,
        repair_output: str = "",
        role_retrievals: Dict[str, Dict[str, Any]] | None = None,
        reviewer_verdict: ReviewerVerdict | None = None,
        test_results: Dict[str, Any] | None = None,  # 新增
    ) -> str:
        role_retrievals = role_retrievals or {}
        
        # P1.5 FIX: 把 quick check 结果加入 trace text
        quick_check_section = ""
        if test_results:
            if test_results.get("failures"):
                quick_check_section = "\n[QUICK CHECK FAILURES]\n" + "\n".join(
                    f"- {f}" for f in test_results["failures"]
                )
            elif test_results.get("checks"):
                quick_check_section = "\n[QUICK CHECKS]\n" + "\n".join(
                    f"- {c}" for c in test_results["checks"]
                )
        
        trace = build_social_trace_payload(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_output,
            repair_output=repair_output,
            role_retrievals=role_retrievals,
            reviewer_verdict=reviewer_verdict,
        )
        
        return "\n\n".join(
            [
                "```python\n" + final_code.strip() + "\n```",
                SOCIAL_TRACE_JSON_MARKER,
                json.dumps(trace, ensure_ascii=True, separators=(",", ":")),
                SOCIAL_TRACE_TEXT_MARKER,
                "[PLANNER]",
                planner_output or "(empty)",
                "[CODER]",
                coder_output or "(empty)",
                quick_check_section,  # 新增：放在 REVIEWER 前
                "[REVIEWER]",
                reviewer_output or "(empty)",
                "[CODER REPAIR]",
                repair_output or "(empty)",
            ]
        ).strip()

    def _after_task_evaluated(
        self,
        *,
        task: Dict[str, Any],
        prompt: str,
        raw_response: str,
        code: str,
        eval_res: Dict[str, Any],
        selected_ids: List[str],
        retrieved_topk_queries: Any,
        retrieval_trace: Dict[str, Any],
        epoch: int,
        phase: str,
    ) -> Dict[str, Any]:
        
        trace = extract_social_trace_payload(raw_response)
        if not trace:
            return {
                "sample": {"social_trace_schema": None},
                "metadata": {"social_trace_schema": None},
            }

        task_id = str(task.get("task_id", "unknown"))
        expected_agent_ids = [
            str(agent.get("agent_id"))
            for agent in trace.get("agents", [])
            if isinstance(agent, dict) and agent.get("agent_id")
        ]
        record: Dict[str, Any] = {
            "task_id": task_id,
            "epoch": epoch,
            "phase": phase,
            "eval_status": eval_res.get("status"),
            "eval_error": eval_res.get("error"),
            "global_success": eval_res.get("status") == "PASS",
            "trace_schema": trace.get("schema"),
            "final_code_present": trace.get("final_code_present"),
            "selected_memory_ids": list(selected_ids),
            "retrieval_trace": retrieval_trace,
            "agents": [],
            "warnings": [],
        }

        critic_result = None
        if self.enable_social_critic and self.social_critic is not None:
            try:
                critic_result = self.social_critic.evaluate(
                    self._build_critic_payload(
                        task=task,
                        prompt=prompt,
                        code=code,
                        eval_res=eval_res,
                        selected_ids=selected_ids,
                        retrieval_trace=retrieval_trace,
                        trace=trace,
                    ),
                    expected_agent_ids,
                )
                record["warnings"] = list(getattr(critic_result, "warnings", []) or [])
            except Exception:
                logger.warning("S-MemRL social critic failed for %s", task_id, exc_info=True)
                record["warnings"] = ["social critic call failed"]

        agents_by_id: Dict[str, Dict[str, Any]] = {
            str(agent.get("agent_id")): agent
            for agent in trace.get("agents", [])
            if isinstance(agent, dict) and agent.get("agent_id")
        }
        social_rewards: Dict[str, float] = {}
        for agent_id in expected_agent_ids:
            agent = agents_by_id.get(agent_id, {})
            credit = None
            if critic_result is not None:
                credit = getattr(critic_result, "agents", {}).get(agent_id)
            r_social = float(getattr(credit, "r_social", 0.0) if credit is not None else 0.0)
            social_rewards[agent_id] = r_social
            record["agents"].append(
                {
                    "agent_id": agent_id,
                    "role": agent.get("role"),
                    "phase": agent.get("phase"),
                    "r_social": r_social,
                    "subscores": getattr(credit, "subscores", {}) if credit is not None else {},
                    "rationale": getattr(credit, "rationale", "") if credit is not None else "",
                    "missing": bool(getattr(credit, "missing", False)) if credit is not None else True,
                }
            )

        avg_social = (
            sum(social_rewards.values()) / float(len(social_rewards))
            if social_rewards
            else 0.0
        )
        private_reward = 1.0 if eval_res.get("status") == "PASS" else -1.0
        dual_q_updates: Dict[str, Dict[str, float]] = {}
        role_memory_rewards = _role_memory_social_rewards(
            trace.get("role_retrieval", {}), social_rewards
        )
        if role_memory_rewards and hasattr(self.mem, "update_dual_q_values"):
            for mem_id, rewards in role_memory_rewards.items():
                if not rewards:
                    continue
                role_social = sum(rewards) / float(len(rewards))
                try:
                    dual_q_updates.update(
                        self.mem.update_dual_q_values(
                            retrieved_ids=[mem_id],
                            r_private=private_reward,
                            r_social=role_social,
                            source="s_memrl_social_bcb_role_task",
                        )
                    )
                except Exception:
                    logger.warning(
                        "S-MemRL role dual-Q update failed for %s", task_id, exc_info=True
                    )
                    record["warnings"].append("role dual-Q update failed")
        elif selected_ids and hasattr(self.mem, "update_dual_q_values"):
            try:
                # Build memory_id → agent_id mapping from active role retrievals
                # so each memory gets its retrieving agent's social reward, not avg_social
                mem_to_agent: Dict[str, str] = {}
                for agent_id, retrieval in self._active_role_retrievals.items():
                    if not isinstance(retrieval, dict):
                        continue
                    for mid in retrieval.get("selected_ids", []):
                        if mid:
                            mem_to_agent[str(mid)] = agent_id

                if mem_to_agent:
                    # Per-agent per-memory update
                    grouped: Dict[str, Dict[str, List[str]]] = {}
                    for mid in selected_ids:
                        mid_str = str(mid)
                        agent = mem_to_agent.get(mid_str, "unknown")
                        grouped.setdefault(agent, {"mem_ids": [], "r_social": 0.0})
                        grouped[agent]["mem_ids"].append(mid_str)
                    for agent, group in grouped.items():
                        agent_r_social = social_rewards.get(agent, avg_social)
                        group["r_social"] = agent_r_social
                    for agent, group in grouped.items():
                        dual_q_updates.update(
                            self.mem.update_dual_q_values(
                                retrieved_ids=group["mem_ids"],
                                r_private=private_reward,
                                r_social=group["r_social"],
                                source="s_memrl_social_bcb_task",
                            )
                        )
                else:
                    # No role retrieval mapping: fall back to flat avg_social
                    dual_q_updates = self.mem.update_dual_q_values(
                        retrieved_ids=list(selected_ids),
                        r_private=private_reward,
                        r_social=avg_social,
                        source="s_memrl_social_bcb_task",
                    )
            except Exception:
                logger.warning("S-MemRL dual-Q update failed for %s", task_id, exc_info=True)
                record["warnings"].append("dual-Q update failed")
        record["dual_q_updates"] = dual_q_updates

        # --- Generate procedural memory summaries (only for PASS tasks) ---
        procedural_by_role: Dict[str, str] = {}
        if eval_res.get("status") == "PASS":
            for agent_entry in trace.get("agents", []):
                if not isinstance(agent_entry, dict):
                    continue
                agent_id = str(agent_entry.get("agent_id", ""))
                if agent_id not in ROLE_RETRIEVAL_SPECS:
                    continue
                try:
                    summary = self._summarize_procedural_memory(
                        task=task,
                        trace=trace,
                        role=agent_entry.get("role", agent_id),
                    )
                    if isinstance(summary, dict) and summary.get("action", "").strip():
                        try:
                            verdict = self._verify_procedural_rule(
                                task=task,
                                rule=summary,
                                role=agent_entry.get("role", agent_id),
                            )
                        except Exception:
                            logger.debug(
                                "Verifier call failed for %s; keeping unverified rule after hard filters",
                                agent_id,
                                exc_info=True,
                            )
                            verdict = {"accepted": False, "reason": "verifier_failed"}

                        accepted = bool(verdict.get("accepted")) if isinstance(verdict, dict) else False

                        summary["verification"] = verdict
                        procedural_by_role[agent_id] = summary

                        if not accepted:
                            reason = verdict.get("reason", "no reason") if isinstance(verdict, dict) else "verifier failed"
                            logger.debug(
                                "Verifier would reject rule for %s but keeping after hard filters: %s",
                                agent_id,
                                reason,
                            )
                except Exception:
                    logger.debug("Procedural summary failed for %s", agent_id, exc_info=True)

        # Use coder's summary as primary procedural field (most actionable for future tasks)
        primary_procedural_raw = ""
        primary_structured: Dict[str, str] = {}
        if "coder" in procedural_by_role:
            primary_structured = procedural_by_role["coder"]
            primary_procedural_raw = _format_structured_rule(primary_structured)
        elif "planner" in procedural_by_role:
            primary_structured = procedural_by_role["planner"]
            primary_procedural_raw = _format_structured_rule(primary_structured)

        # Build structured_by_role for metadata
        structured_by_role: Dict[str, Dict[str, str]] = {}
        for agent_id, rule in procedural_by_role.items():
            if isinstance(rule, dict):
                structured_by_role[agent_id] = rule
        
        metadata_update = {
            "social_trace_schema": trace.get("schema"),
            "social_credit_avg": avg_social,
            "social_credit_by_agent": social_rewards,
            "social_critic_warnings": record["warnings"],
            "q_axes_version": "s_memrl.dual_q.v1",
            "q_private": private_reward,
            "q_social": avg_social,
            "q_social_by_agent": social_rewards,
            "q_private_source": "bigcodebench_pass_fail",
            "q_social_source": "llm_mca_trace_critic",
            "role_retrieval": trace.get("role_retrieval", {}),
            "s_memrl_memory_schema": "s_memrl.memory_visibility.v1",
            "s_memrl_memory_tier": "shared",
            "s_memrl_owner_role": "global",
            "procedural": primary_procedural_raw,
            "procedural_by_role": procedural_by_role,
            "procedural_structured": primary_structured,
            "procedural_structured_by_role": structured_by_role,
            "memory_type": "procedural" if primary_procedural_raw else "episodic",
        }

# 添加操作签名顶层字段
        if primary_structured:
            metadata_update.update({
                "operation_input_source": primary_structured.get("input_source", ""),
                "operation_output_target": primary_structured.get("output_target", ""),
                "operation_main": primary_structured.get("main_operation", ""),
                "operation_required_apis": primary_structured.get("required_apis", ""),
            })
        metadata = metadata_update  # 直接用
        metadata["s_memrl_role_memories"] = (
            _role_private_memories_from_trace(
                task_id=task_id,
                trace=trace,
                social_rewards=social_rewards,
                private_reward=private_reward,
                procedural_by_role=procedural_by_role,
            )
            if eval_res.get("status") == "PASS"
            else []
        )
        return {
            "sample": {
                "social_trace_schema": trace.get("schema"),
                "social_credit_avg": avg_social,
                "social_credit": social_rewards,
                "social_critic_warnings": "|".join(record["warnings"]),
                "dual_q_updates": dual_q_updates,
                "role_retrieval": trace.get("role_retrieval", {}),
            },
            "metadata": metadata,
            "logs": {"social_credit": record},
        }
    def _summarize_procedural_memory(self, task: Dict, trace: Dict, role: str) -> Dict[str, str]:
        """把任务轨迹总结成角色特定的结构化程序性经验。

        Returns:
            {"condition": "...", "action": "...", "do_not_apply_when": "...", "evidence": "...", "risk": "..."}
            如果 LLM 生成不符合格式，返回空 dict 表示拒写。
        """
        # Find the agent's output in trace["agents"]
        agent_output = ""
        for agent in trace.get("agents", []):
            if not isinstance(agent, dict):
                continue
            if str(agent.get("role", "")).strip().lower() == role.strip().lower():
                agent_output = str(agent.get("output", "") or "")
                break

        verdict = "unknown"
        rv = trace.get("reviewer_verdict", {})
        if isinstance(rv, dict):
            verdict = rv.get("verdict", "unknown")

        prompt = f"""You are a {role} agent. Summarize the key transferable lesson from this task as a structured procedural memory for future similar coding tasks.

The memory must include both:
1. a reusable implementation rule, and
2. an operation signature that describes when the rule is actually applicable.

Use exactly this format:

Condition: <when this rule applies — describe the reusable code situation, NOT the task name>
Input source: <where the input comes from — e.g. remote URL, local directory, existing CSV file, generated synthetic data, database, in-memory list>
Output target: <what the function must produce or modify — e.g. integer count, pandas DataFrame, CSV file, renamed files, database rows>
Main operation: <the core operation direction — e.g. download-then-search, read-local-files-then-extract, generate-then-write-csv, rename-files, query-database>
Required APIs: <specific libraries/APIs central to the rule, comma-separated; use "none" if not essential>
Action: <specific implementation technique — include exact API calls, data structures, or boundary handling>
Do not apply when: <specific situations where this rule does NOT apply — different input source, output target, operation direction, environment, or edge cases>
Evidence: <which requirement, test-sensitive behavior, or code decision supports this rule>
Risk: <what could go wrong if this rule is applied incorrectly — specific failure modes>

RULES:
- Input source, Output target, and Main operation MUST be explicit and concrete.
- Main operation must describe direction, not just topic. Prefer forms like "download-then-search", "read-local-files-then-extract", "generate-then-write-csv".
- Action MUST include a concrete technique: specific API, data structure, algorithm, or boundary handling.
- Do not apply when MUST name specific boundary conditions, especially mismatched input source or operation direction.
- Evidence MUST reference a specific task requirement or test-sensitive behavior.
- Risk MUST describe a concrete failure mode.
- NEVER write only generic advice like "validate inputs", "handle errors gracefully", or "consider edge cases".
- NEVER copy or paraphrase the task specification as the rule.
- NEVER include the required function signature, "def task_func", import template, output type, constants, or task-specific object names.
- Condition must describe a reusable code situation, not the source task goal.
- Action must describe HOW to implement the pattern, not WHAT the source task asks for.
- If the only lesson is task-specific, output an empty Action.

Good example:
Condition: A function needs to read existing files from a local directory and filter them by filename pattern
Input source: local directory containing existing files
Output target: processed records or table derived from file contents
Main operation: read-local-files-then-extract
Required APIs: glob.glob, os.path.join, open
Action: Use glob.glob(os.path.join(directory, pattern)) to collect matching paths, then iterate over those paths with open() and process each file's content
Do not apply when: The input is a remote URL or generated data rather than existing local files
Evidence: Hidden tests check that files with non-matching patterns are skipped
Risk: If applied to a URL-download task, the code may incorrectly search the local filesystem instead of downloading the file

Task: {task.get('prompt', '')[:700]}
Your output: {agent_output[:1200]}
Verdict: {verdict}

Your structured procedural memory for a {role}:"""

        messages = [{"role": "user", "content": prompt}]
        raw = self.llm.generate(messages=messages, max_tokens=300) or ""

        parsed = _parse_structured_rule(raw)
    
        # 检查空 action
        if not parsed.get("action", "").strip():
            logger.debug("Structured rule rejected for %s: empty action field. Raw: %s", role, raw[:100])
            return {}
    
        # 检查 vague action
        if _is_vague_action(parsed.get("action", "")):
            logger.debug("Structured rule rejected for %s: vague action. Action: %s", role, parsed["action"][:100])
            return {}
    
            # 检查是否是任务描述复述
        if _looks_like_task_spec_echo(parsed):
            logger.debug(
                "Structured rule rejected for %s: task-spec echo. Raw: %s",
                role,
                raw[:200],
            )
            return {}
    
        # 检查操作签名的有效性
        if not _is_valid_operation_signature(parsed):
            logger.debug(
                "Structured rule rejected for %s: invalid operation signature. Sig: input=%s, output=%s, op=%s",
                role,
                parsed.get("input_source", "")[:50],
                parsed.get("output_target", "")[:50],
                parsed.get("main_operation", "")[:50],
            )
            return {}
        
    
        return parsed

    def _verify_procedural_rule(self, task: Dict, rule: Dict[str, str], role: str) -> Dict[str, Any]:
        prompt = f"""You are a quality verifier for procedural rules extracted from coding tasks.

A {role} agent produced this rule from a successful task. Decide whether this rule is safe and
applicable enough to transfer to new tasks.

Rule:
Condition: {rule.get('condition', '')[:300]}
Input source: {rule.get('input_source', '')[:200]}
Output target: {rule.get('output_target', '')[:200]}
Main operation: {rule.get('main_operation', '')[:200]}
Required APIs: {rule.get('required_apis', '')[:200]}
Action: {rule.get('action', '')[:300]}
Do not apply when: {rule.get('do_not_apply_when', '')[:300]}
Evidence: {rule.get('evidence', '')[:300]}
Risk: {rule.get('risk', '')[:300]}

Original task specification:
{task.get('prompt', '')[:500]}

REJECT this rule if ANY of the following is true:
1. The Action is too vague to produce correct code (no concrete API, pattern, or structure)
2. The Do not apply when field is empty or generic ("when the task is different")
3. The Risk describes a failure that is too generic or unlikely to actually happen
4. The Evidence invents or imagines hidden test behavior that is NOT in the task spec
5. The rule would cause harm if applied to a task outside its Condition (overgeneralization)
6. The rule mainly restates the original task specification, expected output, function signature, import template, or constants.
7. The rule contains phrases like "The function should output", "You should write self-contained code", or "def task_func".
8. The Condition describes the source task goal instead of a reusable programming situation.
9. The Action tells what the source task should accomplish instead of how to implement a reusable technique.
10. The Main operation is too generic or doesn't describe a clear operation direction.
11. The Input source or Output target is task-specific rather than a reusable pattern description.

ACCEPT this rule if ALL of these are true:
1. Action is concrete and implementable
2. Do not apply when describes real boundary cases
3. Risk describes a specific, plausible failure mode
4. Evidence is truthful (references only what the task spec actually says)
5. The rule is specific enough that it won't cause harm when applied to similar tasks
6. The rule is an implementation lesson, not a task summary.
7. The rule can be useful without knowing the original task name, function signature, or output schema.
8. The operation signature (Input source + Output target + Main operation) is concrete and reusable.

Respond with exactly:
Accepted: Yes or No
Reason: one sentence explanation"""

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.generate(messages=messages, max_tokens=150) or ""
    
    # ... 其余代码保持不变

        accepted = response.lower().strip().startswith("accepted: yes")
        reason = ""
        for line in response.split("\n"):
            if line.lower().startswith("reason"):
                reason = line.split(":", 1)[1].strip() if ":" in line else ""
                break

        return {"accepted": accepted, "reason": reason, "raw": response[:200]}

    def _build_default_social_critic(self) -> Any:
        try:
            from s_memrl.credit import LLMMCACritic
        except Exception:
            logger.warning("S-MemRL critic package is unavailable", exc_info=True)
            return None

        return LLMMCACritic(
            _MemRLCriticChatClient(self.llm, max_tokens=self.critic_max_tokens),
            model=self.critic_model or self.model_name,
            temperature=self.critic_temperature,
            max_retries=self.critic_max_retries,
        )

    def _extra_run_config(self) -> Dict[str, Any]:
        return {
            "social_trace_schema": SOCIAL_TRACE_SCHEMA,
            "enable_social_critic": self.enable_social_critic,
            "critic_model": self.critic_model or self.model_name,
            "critic_temperature": self.critic_temperature,
            "critic_max_tokens": self.critic_max_tokens,
            "critic_max_retries": self.critic_max_retries,
            "enable_role_retrieval": self.enable_role_retrieval,
            "enable_repair_loop": self.enable_repair_loop,
            "q_utility_path": self.q_utility_path,
            "q_private_threshold": self.q_private_threshold,
            "q_social_threshold": self.q_social_threshold,
        }

    @staticmethod
    def _build_critic_payload(
        *,
        task: Dict[str, Any],
        prompt: str,
        code: str,
        eval_res: Dict[str, Any],
        selected_ids: List[str],
        retrieval_trace: Dict[str, Any],
        trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "task": {
                "task_id": task.get("task_id"),
                "entry_point": task.get("entry_point"),
                "prompt": _truncate_for_critic(prompt, limit=3000),
            },
            "verification": {
                "status": eval_res.get("status"),
                "error": eval_res.get("error"),
                "score": 1.0 if eval_res.get("status") == "PASS" else 0.0,
            },
            "retrieval": {
                "selected_memory_ids": list(selected_ids),
                "trace": retrieval_trace,
                "role_retrieval": trace.get("role_retrieval", {}),
            },
            "trajectory": {
                "schema": trace.get("schema"),
                "agents": _truncate_agents_for_critic(trace.get("agents", [])),
                "final_code_present": trace.get("final_code_present"),
                "final_code_preview": _truncate_for_critic(code, limit=1500),
            },
        }


# ============================================
# P0 FIX: build_social_trace_payload with verdict
# ============================================

    # P1.5 FIX: Coder Self-Check
    def _run_quick_checks(self, code: str) -> Dict[str, Any]:
        results: Dict[str, Any] = {
            "syntax_ok": True,
            "checks": [],
            "failures": [],
        }

        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            results["syntax_ok"] = False
            results["failures"].append(f"SyntaxError: {e}")
            return results

        try:
            local_env: Dict[str, Any] = {}
            exec(code, {}, local_env)

            func_name = None
            for name in ["task_func", "solve", "main"]:
                if name in local_env and callable(local_env[name]):
                    func_name = name
                    break

            if not func_name:
                for k, v in local_env.items():
                    if callable(v) and not k.startswith("_"):
                        func_name = k
                        break

            if not func_name:
                results["failures"].append("No callable function found in code")
                return results

            func = local_env[func_name]

            # Adaptive quick check: inspect function signature and generate
            # appropriate test arguments instead of blindly passing []
            import inspect
            try:
                sig = inspect.signature(func)
                params = list(sig.parameters.values())
            except (ValueError, TypeError):
                params = []

            if params:
                # Generate zero/empty value matching each parameter's annotation
                test_args = []
                for param in params:
                    if param.annotation is param.empty:
                        # No annotation: try common defaults
                        test_args.append(None)  # sentinel for "try candidates"
                    else:
                        hint = param.annotation
                        # Resolve string annotations and typing generics
                        origin = getattr(hint, "__origin__", None)
                        if origin is not None:
                            hint = origin
                        hint_str = str(hint)
                        if hint in (int,):
                            test_args.append(0)
                        elif hint in (float,):
                            test_args.append(0.0)
                        elif hint in (str,):
                            test_args.append("")
                        elif hint in (bool,):
                            test_args.append(False)
                        elif hint in (bytes,):
                            test_args.append(b"")
                        elif hint in (list, tuple, set, frozenset) or "list" in hint_str or "List" in hint_str:
                            test_args.append([])
                        elif hint in (dict,) or "dict" in hint_str or "Dict" in hint_str:
                            test_args.append({})
                        else:
                            test_args.append(None)

                # Call with inferred arguments
                # If any arg is None (no annotation), try candidates
                if any(a is None for a in test_args):
                    # Try progressively: empty list, zero, empty string, empty dict
                    candidates = [[], 0, "", {}, object()]
                    succeeded = False
                    for candidate in candidates:
                        candidate_args = [
                            candidate if a is None else a for a in test_args
                        ]
                        try:
                            func(*candidate_args)
                            succeeded = True
                            results["checks"].append(
                                f"Adaptive check: called with {type(candidate_args[0]).__name__}"
                            )
                            break
                        except (TypeError, AttributeError, ValueError):
                            continue
                        except Exception:
                            continue
                    if not succeeded:
                        results["checks"].append(
                            "Adaptive check: all candidate inputs raised errors"
                        )
                else:
                    try:
                        func(*test_args)
                        results["checks"].append(
                            f"Adaptive check: called with annotated types, no crash"
                        )
                    except Exception as e:
                        results["failures"].append(
                            f"Annotated-input crash: {type(e).__name__}: {e}"
                        )
            else:
                # No signature available: fall back to original check
                try:
                    func([])
                    results["checks"].append("Empty input: no crash")
                except Exception as e:
                    results["failures"].append(f"Empty input crash: {type(e).__name__}: {e}")

        except Exception as e:
            results["failures"].append(f"Execution error: {type(e).__name__}: {e}")

        return results

def build_social_trace_payload(
    *,
    final_code: str,
    planner_output: str,
    coder_output: str,
    reviewer_output: str,
    repair_output: str = "",
    role_retrievals: Dict[str, Dict[str, Any]] | None = None,
    reviewer_verdict: ReviewerVerdict | None = None,
) -> Dict[str, Any]:
    role_retrievals = role_retrievals or {}
    payload: Dict[str, Any] = {
        "schema": SOCIAL_TRACE_SCHEMA,
        "final_code_present": bool((final_code or "").strip()),
        "role_retrieval": role_retrievals,
        "agents": [
            {
                "agent_id": "planner",
                "role": "Planner",
                "phase": "planning",
                "output": planner_output or "",
                "retrieval": role_retrievals.get("planner", {}),
            },
            {
                "agent_id": "coder",
                "role": "Coder",
                "phase": "implementation",
                "output": coder_output or "",
                "retrieval": role_retrievals.get("coder", {}),
            },
            {
                "agent_id": "reviewer",
                "role": "Reviewer",
                "phase": "review",
                "output": reviewer_output or "",
                "retrieval": role_retrievals.get("reviewer", {}),
            },
            {
                "agent_id": "coder_repair",
                "role": "Coder",
                "phase": "repair",
                "output": repair_output or "",
                "retrieval": role_retrievals.get("coder", {}),
            },
        ],
    }
    if reviewer_verdict is not None:
        payload["reviewer_verdict"] = {
            "verdict": reviewer_verdict.verdict,
            "issue_category": reviewer_verdict.issue_category,
            "required_fixes_count": len(reviewer_verdict.required_fixes),
            "rationale": reviewer_verdict.rationale,
            "repair_skipped": should_skip_repair(reviewer_verdict),
        }
    return payload


def extract_social_trace_payload(raw_response: str) -> Dict[str, Any]:
    marker_index = raw_response.find(SOCIAL_TRACE_JSON_MARKER)
    if marker_index < 0:
        return {}

    after_marker = raw_response[marker_index + len(SOCIAL_TRACE_JSON_MARKER) :]
    for line in after_marker.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}
    return {}


def _truncate_for_critic(value: Any, *, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[...truncated for critic...]"


def _truncate_agents_for_critic(raw_agents: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_agents, list):
        return []
    agents: List[Dict[str, Any]] = []
    for raw in raw_agents:
        if not isinstance(raw, dict):
            continue
        output = str(raw.get("output", "") or "")
        agents.append(
            {
                "agent_id": raw.get("agent_id"),
                "role": raw.get("role"),
                "phase": raw.get("phase"),
                "output": _truncate_for_critic(output, limit=2500),
                "output_truncated": len(output) > 2500,
            }
        )
    return agents


def _role_memory_social_rewards(
    role_retrieval: Any,
    social_rewards: Dict[str, float],
) -> Dict[str, List[float]]:
    if not isinstance(role_retrieval, dict):
        return {}
    memory_rewards: Dict[str, List[float]] = {}
    for agent_id, retrieval in role_retrieval.items():
        if not isinstance(retrieval, dict):
            continue
        if agent_id not in social_rewards:
            continue
        selected_ids = retrieval.get("selected_ids", [])
        if not isinstance(selected_ids, list):
            continue
        for mem_id in selected_ids:
            if not mem_id:
                continue
            memory_rewards.setdefault(str(mem_id), []).append(float(social_rewards[agent_id]))
    return memory_rewards


def _role_private_memories_from_trace(
    *,
    task_id: str,
    trace: Dict[str, Any],
    social_rewards: Dict[str, float],
    private_reward: float,
    procedural_by_role: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    agents = trace.get("agents", [])
    if not isinstance(agents, list):
        return []
    
    role_memories: List[Dict[str, Any]] = []
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        
        agent_id = str(agent.get("agent_id") or "").strip().lower()
        role = str(agent.get("role") or agent_id or "").strip()
        rule = (procedural_by_role or {}).get(agent_id)
        rule_text = _format_structured_rule(rule) if isinstance(rule, dict) else ""
        
        if agent_id not in ROLE_RETRIEVAL_SPECS or not rule_text.strip():
            continue
        
        memory_entry = {
            "agent_id": agent_id,
            "owner_role": agent_id,
            "role": role,
            "task_id": task_id,
            "phase": agent.get("phase"),
            "trajectory": "\n\n".join([
                "[S-MemRL ROLE PRIVATE PROCEDURAL MEMORY]",
                f"Source task: {task_id}",
                f"Owner role: {role}",
                f"Agent phase: {agent.get('phase')}",
                f"Social reward: {float(social_rewards.get(agent_id, 0.0)):.4f}",
                "",
                "Procedural rule:",
                rule_text,
            ]),
            "q_private": float(private_reward),
            "q_social": float(social_rewards.get(agent_id, 0.0)),
        }
        
        # 添加操作签名字段到 role-private memory
        if isinstance(rule, dict):
            memory_entry.update({
                "operation_input_source": rule.get("input_source", ""),
                "operation_output_target": rule.get("output_target", ""),
                "operation_main": rule.get("main_operation", ""),
                "operation_required_apis": rule.get("required_apis", ""),
            })
        
        role_memories.append(memory_entry)
    
    return role_memories


@dataclass(frozen=True)
class _CriticChatResponse:
    content: str
    model: str
    usage: Dict[str, Any]


class _MemRLCriticChatClient:
    def __init__(self, llm: Any, *, max_tokens: int) -> None:
        self.llm = llm
        self.max_tokens = int(max_tokens)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> _CriticChatResponse:
        kwargs: Dict[str, Any] = {
            "temperature": 0.0 if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if model and getattr(self.llm, "model", model) != model:
            logger.debug(
                "MemRL critic adapter reuses runner model %s instead of requested %s",
                getattr(self.llm, "model", None),
                model,
            )
        content = self.llm.generate(messages=messages, **kwargs) or ""
        return _CriticChatResponse(
            content=content,
            model=str(model or getattr(self.llm, "model", "")),
            usage={},
        )


def _parse_structured_rule(raw: str) -> Dict[str, str]:
    """解析结构化规则，支持操作签名字段。"""
    result: Dict[str, str] = {
        "condition": "",
        "input_source": "",
        "output_target": "",
        "main_operation": "",
        "required_apis": "",
        "action": "",
        "do_not_apply_when": "",
        "evidence": "",
        "risk": "",
    }
    current_field = ""

    field_aliases = {
        "condition": "condition",
        "input source": "input_source",
        "output target": "output_target",
        "main operation": "main_operation",
        "required apis": "required_apis",
        "required api": "required_apis",
        "action": "action",
        "do not apply when": "do_not_apply_when",
        "avoid": "do_not_apply_when",
        "evidence": "evidence",
        "risk": "risk",
    }

    for line in raw.splitlines():
        line_stripped = line.strip()
        if not line_stripped:
            continue

        line_lower = line_stripped.lower()
        matched = False

        for prefix, field_name in sorted(field_aliases.items(), key=lambda x: -len(x[0])):
            if line_lower.startswith(f"{prefix}:"):
                current_field = field_name
                colon_idx = line_stripped.index(":")
                result[current_field] = line_stripped[colon_idx + 1:].strip()
                matched = True
                break

        if not matched and current_field:
            result[current_field] = (result.get(current_field, "") + " " + line_stripped).strip()

    # 拒绝 task spec echo
    bad_text = "\n".join(result.values()).lower()
    if any(x in bad_text for x in [
        "the function should output",
        "you should write self-contained code",
        "def task_func",
        "starting with:",
        "role output:",
        "agent id:",
        "owner role:",
        "```",
    ]):
        return {}

    # 最低接受条件：核心规则 + 操作签名
    required = ["condition", "input_source", "output_target", "main_operation", "action"]
    if not all(result.get(k, "").strip() for k in required):
        return {}

    # 防止 operation signature 太空泛
    sig_text = " ".join([
        result.get("input_source", ""),
        result.get("output_target", ""),
        result.get("main_operation", ""),
    ]).strip()
    if len(sig_text) < 20:
        return {}

    return result


_VAGUE_PATTERNS = [
    "validate input", "handle error", "consider edge case",
    "be careful", "ensure correct", "make sure", "check for",
    "handle exception", "process error", "verify exist",
]

def _looks_like_task_spec_echo(rule: Dict[str, str]) -> bool:
    """检查规则是否是任务描述的复述，包括新字段。"""
    # 检查所有字段的文本
    all_text = "\n".join(
        str(rule.get(k, ""))
        for k in (
            "condition",
            "input_source", 
            "output_target",
            "main_operation",
            "required_apis",
            "action",
            "do_not_apply_when",
            "evidence",
            "risk",
        )
    ).lower()

    banned = [
        "the function should output",
        "you should write self-contained code",
        "def task_func",
        "starting with:",
        "role output:",
        "owner role:",
        "agent id:",
        "role private memory key",
        "```",  # 代码块标记
    ]

    return any(x in all_text for x in banned)


def _is_valid_operation_signature(rule: Dict[str, str]) -> bool:
    """检查操作签名是否足够具体。"""
    sig_parts = [
        rule.get("input_source", ""),
        rule.get("output_target", ""),
        rule.get("main_operation", ""),
    ]
    sig_text = " ".join(part.strip() for part in sig_parts if part.strip())
    
    # 操作签名至少要有一定的长度和内容
    if len(sig_text) < 20:
        return False
    
    # 检查是否包含具体的关键词
    operation_keywords = [
        "download", "read", "write", "parse", "query", "filter",
        "transform", "generate", "compute", "extract", "search",
        "local", "remote", "file", "database", "api", "csv", "json",
        "directory", "url", "http", "path", "column", "row",
    ]
    
    has_concrete_op = any(kw in sig_text.lower() for kw in operation_keywords)
    return has_concrete_op

def _is_vague_action(action: str) -> bool:
    """检查 Action 是否太泛，拒绝无具体 API/结构/模式的规则。"""
    lower = action.lower()
    for pattern in _VAGUE_PATTERNS:
        if pattern in lower:
            return True
    # Must contain at least one concrete technical keyword
    concrete_keywords = [
        "use ", "call ", "import ", "with ", "try", "except",
        "for ", "while ", "if ", "return ", "def ",
        "list", "dict", "set", "tuple", "str", "int", "float",
        "open(", "read(", "write(", "glob(", "re.", "os.",
        "pd.", "np.", "json.", "csv.",
    ]
    for kw in concrete_keywords:
        if kw in lower:
            return False
    return True



def _format_structured_rule(rule: Dict[str, str]) -> str:
    """将结构化规则格式化为可读字符串，包含操作签名字段。"""
    fields = [
        ("condition", "Condition"),
        ("input_source", "Input source"),
        ("output_target", "Output target"),
        ("main_operation", "Main operation"),
        ("required_apis", "Required APIs"),
        ("action", "Action"),
        ("do_not_apply_when", "Do not apply when"),
        ("evidence", "Evidence"),
        ("risk", "Risk"),
    ]

    parts = []
    for field_name, display_name in fields:
        val = str(rule.get(field_name, "") or "").strip()
        if val:
            parts.append(f"{display_name}: {val}")

    return "\n".join(parts)
