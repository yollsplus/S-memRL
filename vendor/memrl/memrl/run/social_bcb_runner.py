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
from typing import Any, Dict, List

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



def _run_quick_checks(self, code: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """对 Coder 代码跑几个轻量检查，返回失败信息给 Reviewer"""
    results = {
        "syntax_ok": True,
        "checks": [],
        "failures": [],
    }
    
    # 1. 语法检查
    try:
        compile(code, "<string>", "exec")
    except SyntaxError as e:
        results["syntax_ok"] = False
        results["failures"].append(f"SyntaxError: {e}")
        return results
    
    # 2. 尝试执行并捕获基本异常
    # 注意：这里用受限环境，只跑简单调用
    try:
        # 创建一个隔离的局部环境
        local_env = {}
        exec(code, {}, local_env)
        
        # 找到函数入口
        func_name = task.get("entry_point", "task_func")
        if func_name not in local_env:
            results["failures"].append(f"Function '{func_name}' not found in code")
            return results
        
        func = local_env[func_name]
        
        # 3. 空输入检查
        try:
            result = func([])
            if result is None:
                results["checks"].append("Empty input: returned None (may be OK)")
        except Exception as e:
            results["failures"].append(f"Empty input crash: {type(e).__name__}: {e}")
        
        # 4. 类型错误检查（如果函数接受列表，传整数）
        try:
            result = func(123)  # 错误类型
            results["checks"].append("Type error: accepted int instead of list (loose typing)")
        except (TypeError, AttributeError):
            results["checks"].append("Type error: correctly rejected invalid input")
        except Exception as e:
            results["failures"].append(f"Unexpected crash on bad input: {type(e).__name__}: {e}")
            
    except Exception as e:
        results["failures"].append(f"Execution error: {type(e).__name__}: {e}")
    
    return results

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
    if verdict.verdict == "FAIL" and not verdict.required_fixes:
        return True
    # Treat certain categories as style-only even if reviewer claims FAIL
    style_only_categories = {"format", "style_only", "documentation"}
    if verdict.issue_category in style_only_categories:
        return True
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
        self._active_role_memory_contexts: Dict[str, str] = {}
        self._active_role_retrievals: Dict[str, Dict[str, Any]] = {}
        kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
        super().__init__(**kwargs)
        if self.enable_social_critic and self.social_critic is None:
            self.social_critic = self._build_default_social_critic()

    def _retrieve_memory_for_generation(self, prompt: str) -> Dict[str, Any]:
        self._active_role_memory_contexts = {}
        self._active_role_retrievals = {}
        if not self.enable_role_retrieval:
            return super()._retrieve_memory_for_generation(prompt)
        if self.mem is None or self.retrieve_k <= 0:
            return {
                "selected_ids": [],
                "retrieved_topk_queries": None,
                "memory_context": "",
                "retrieval_trace": {"mode": "role_retrieve_query", "roles": []},
            }

        selected_union: List[str] = []
        selected_seen: set[str] = set()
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

            role_ids = [
                str(m.get("memory_id") or m.get("id"))
                for m in selected_mems
                if isinstance(m, dict) and (m.get("memory_id") or m.get("id"))
            ]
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

            role_context = self._format_memory_context(selected_mems)
            if role_context:
                role_context = f"# Role-specific memory for {role}\n\n{role_context}"
                self._active_role_memory_contexts[agent_id] = role_context
                combined_context_parts.append(role_context)

            role_record = {
                "agent_id": agent_id,
                "role": role,
                "query_focus": spec["focus"],
                "selected_ids": role_ids,
                "retrieved_count": len(role_ids),
                "simmax": role_simmax,
                "visibility_scope": "private_plus_shared",
            }
            self._active_role_retrievals[agent_id] = role_record
            role_traces.append(role_record)
            simmax = max(simmax, role_simmax)

        return {
            "selected_ids": selected_union,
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

        return {
            "sample": {
                "social_trace_schema": trace.get("schema"),
                "social_credit_avg": avg_social,
                "social_credit": social_rewards,
                "social_critic_warnings": "|".join(record["warnings"]),
                "dual_q_updates": dual_q_updates,
                "role_retrieval": trace.get("role_retrieval", {}),
            },
            "metadata": {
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
                "s_memrl_role_memories": _role_private_memories_from_trace(
                    task_id=task_id,
                    trace=trace,
                    social_rewards=social_rewards,
                    private_reward=private_reward,
                ),
            },
            "logs": {"social_credit": record},
        }
    def _summarize_procedural_memory(self, task: Dict, trace: Dict, role: str) -> str:
        """把任务轨迹总结成角色特定的程序性经验"""
        prompt = f"""You are a {role} agent. Summarize the key lesson from this task 
        as a procedural rule for future similar tasks. 
    
        Task: {task.get('prompt', '')[:500]}
        Your output: {trace.get('output', '')[:1000]}
        Verdict: {trace.get('verdict', 'unknown')}
    
        Write 1-2 sentences of actionable advice. Focus on:
        - What behavior to preserve
        - What pitfalls to avoid
        - What invariants must hold 
    
        Example good output:
        "When given a list of candidate keys, always use dict.fromkeys to deduplicate 
        while preserving order. Do not interpret the input as a count."
    
        Example bad output:
        "I created a dictionary with random keys." (too specific, not reusable)
    
        Your procedural rule:"""
    
        # 调用 LLM 生成
        messages = [{"role": "user", "content": prompt}]
        response = self.llm.generate(messages=messages, max_tokens=200)
        return response or ""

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
            
            try:
                result = func([])
                results["checks"].append(f"Empty input: returned {type(result).__name__}")
            except Exception as e:
                results["failures"].append(f"Empty input crash: {type(e).__name__}: {e}")
            
            try:
                result = func(123)
                results["checks"].append("Type error: accepted int instead of list")
            except (TypeError, AttributeError, ValueError):
                results["checks"].append("Type error: correctly rejected invalid input")
            except Exception as e:
                results["failures"].append(f"Unexpected crash on bad input: {type(e).__name__}: {e}")
            
            try:
                result = func([[]])
                results["checks"].append("Nested empty: no crash")
            except Exception as e:
                results["failures"].append(f"Nested empty crash: {type(e).__name__}: {e}")
                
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
        output = str(agent.get("output") or "").strip()
        if agent_id not in ROLE_RETRIEVAL_SPECS or not output:
            continue
        role_memories.append(
            {
                "agent_id": agent_id,
                "owner_role": agent_id,
                "role": role,
                "task_id": task_id,
                "phase": agent.get("phase"),
                "trajectory": "\n\n".join(
                    [
                        f"[S-MemRL ROLE PRIVATE MEMORY]",
                        f"Task: {task_id}",
                        f"Owner role: {role}",
                        f"Agent phase: {agent.get('phase')}",
                        f"Social reward: {float(social_rewards.get(agent_id, 0.0)):.4f}",
                        "",
                        "Role output:",
                        output,
                    ]
                ),
                "q_private": float(private_reward),
                "q_social": float(social_rewards.get(agent_id, 0.0)),
            }
        )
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