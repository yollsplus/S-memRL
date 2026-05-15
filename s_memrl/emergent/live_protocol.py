from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
import json
import re

from s_memrl.llm.openai_client import OpenAIChatClient

try:
    from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
except Exception:  # pragma: no cover - vendored MemRL is optional for non-BCB use.
    extract_code_from_response = None

from .memory_graph import SocialMemoryGraph
from .memrl_backend import MemRLRoleFreeMemoryBackend
from .schema import AgentContribution, EpisodeTrace, TaskDescriptor, coalition_id
from .social_memory_system import SocialMemorySystem
from .team import TeamAssembler


ROLE_FREE_SYSTEM_PROMPT = """You are one member of a role-free multi-agent research team.

You are not assigned a fixed role such as Planner, Coder, or Reviewer. Your
identity emerges from your private history, remembered strengths, remembered
weaknesses, and remembered collaborations.

Use the social identity summary as behavioral memory, not as a script. Decide
whether you should propose, critique, repair, synthesize, abstain, or recommend
another teammate.

Return JSON only.
"""

SYNTHESIS_SYSTEM_PROMPT = ROLE_FREE_SYSTEM_PROMPT + """

For synthesis phases, the JSON field `final_answer` must contain exactly one
complete fenced Python code block. Do not put prose, markdown commentary, risk
notes, or partial snippets in `final_answer`; put any uncertainty in
`risk_notes`. If the task provides a required code prefix, preserve it exactly.
"""


PROPOSAL_SCHEMA = {
    "action": "propose|abstain|recommend",
    "confidence": 0.0,
    "specialty_claim": "short description of why this agent is useful here",
    "proposal": "concrete task contribution",
    "recommended_agents": ["agent-00"],
}


CRITIQUE_SCHEMA = {
    "action": "critique|abstain",
    "confidence": 0.0,
    "target_agent": "agent-00",
    "critique": "specific correction or risk",
    "repair_hint": "how to improve the final answer",
}


SYNTHESIS_SCHEMA = {
    "action": "synthesize",
    "confidence": 0.0,
    "final_answer": "```python\ncomplete executable Python code here\n```",
    "used_agents": ["agent-00"],
    "risk_notes": "remaining uncertainty",
}


class OutcomeVerifier(Protocol):
    def __call__(self, task: TaskDescriptor, final_answer: str) -> tuple[bool, str]:
        """Return pass/fail and a short verifier note."""


@dataclass(frozen=True)
class LiveAgentTurn:
    agent_id: str
    phase: str
    payload: dict
    raw: str

    def confidence(self) -> float:
        try:
            return float(self.payload.get("confidence", 0.0))
        except Exception:
            return 0.0


@dataclass(frozen=True)
class LiveRunResult:
    trace: EpisodeTrace
    proposal_turns: tuple[LiveAgentTurn, ...]
    critique_turns: tuple[LiveAgentTurn, ...]
    synthesis_turn: LiveAgentTurn
    format_retry_turn: LiveAgentTurn | None
    final_answer: str
    verifier_note: str


@dataclass(frozen=True)
class LiveProtocolConfig:
    proposal_max_tokens: int = 1800
    critique_max_tokens: int = 1200
    synthesis_max_tokens: int = 2600
    temperature: float = 0.2
    max_critiques_per_agent: int = 2
    unknown_outcome_utility: float = 0.0
    team_policy: str = "social_memory"
    empty_response_retries: int = 1
    empty_response_retry_phases: tuple[str, ...] = ("synthesis",)
    enable_format_retry: bool = True
    format_retry_max_tokens: int = 4096


class RoleFreeLiveOrchestrator:
    """Live LLM protocol for emergent social memory.

    The protocol intentionally avoids fixed role prompts. Every selected agent
    receives the same system prompt, a task, and its learned social identity.
    The social-memory graph decides who participates; the output trace then
    updates the same graph when a verifier is available.
    """

    def __init__(
        self,
        *,
        graph: SocialMemoryGraph,
        assembler: TeamAssembler,
        chat_client: OpenAIChatClient,
        config: LiveProtocolConfig | None = None,
        memory_system: SocialMemorySystem | None = None,
        memrl_backend: MemRLRoleFreeMemoryBackend | None = None,
    ):
        self.graph = graph
        self.assembler = assembler
        self.chat_client = chat_client
        self.config = config or LiveProtocolConfig()
        self.memory_system = memory_system
        self.memrl_backend = memrl_backend
        self._active_retrieved_memory_ids: dict[str, tuple[str, ...]] = {}
        self._active_memrl_private_ids: dict[str, tuple[str, ...]] = {}
        self._active_memrl_social_ids: dict[str, tuple[str, ...]] = {}

    def run_task(
        self,
        *,
        episode: int,
        task: TaskDescriptor,
        task_prompt: str,
        verifier: OutcomeVerifier | None = None,
        update_memory: bool = True,
    ) -> LiveRunResult:
        self.reset_active_memory_context()
        team = self.assembler.choose(task, policy=self.config.team_policy)
        proposal_turns = tuple(
            self._proposal_turn(agent_id=agent_id, task=task, task_prompt=task_prompt, team=team.agent_ids)
            for agent_id in team.agent_ids
        )
        active_proposals = tuple(turn for turn in proposal_turns if turn.payload.get("action") != "abstain")
        critique_turns = tuple(
            self._critique_turn(
                agent_id=agent_id,
                task=task,
                task_prompt=task_prompt,
                proposals=active_proposals,
            )
            for agent_id in team.agent_ids
        )
        synthesizer = self._choose_synthesizer(team.agent_ids, proposal_turns, critique_turns)
        synthesis_turn = self._synthesis_turn(
            agent_id=synthesizer,
            task=task,
            task_prompt=task_prompt,
            proposals=active_proposals,
            critiques=critique_turns,
        )
        final_answer = _coerce_final_answer(synthesis_turn)
        format_retry_turn = None
        if verifier is None:
            passed = False
            verifier_note = "No verifier supplied; graph update uses neutral unknown-outcome utility."
            utility = self.config.unknown_outcome_utility
        else:
            passed, verifier_note = verifier(task, final_answer)
            if self.config.enable_format_retry and _should_format_retry(verifier_note):
                format_retry_turn = self._format_retry_turn(
                    agent_id=synthesizer,
                    task=task,
                    task_prompt=task_prompt,
                    proposals=active_proposals,
                    critiques=critique_turns,
                    failed_answer=final_answer,
                    verifier_note=verifier_note,
                )
                retry_answer = _coerce_final_answer(format_retry_turn)
                retry_passed, retry_note = verifier(task, retry_answer)
                final_answer = retry_answer
                passed = retry_passed
                verifier_note = f"{retry_note} [format_retry_after={verifier_note}]"
            utility = 1.0 if passed else -0.35

        credit_turn = format_retry_turn or synthesis_turn
        contributions = self._contributions(
            team.agent_ids,
            proposal_turns,
            critique_turns,
            credit_turn,
            passed=passed,
            verifier_known=verifier is not None,
        )
        final_quality = _bounded_confidence(credit_turn.confidence())
        base_quality = max((_bounded_confidence(turn.confidence()) for turn in proposal_turns), default=0.0)
        trace = EpisodeTrace(
            episode=episode,
            variant=f"live_role_free_{self.config.team_policy}",
            task=task,
            selected_agents=team.agent_ids,
            final_agent=synthesizer,
            passed=passed,
            utility=utility,
            base_quality=base_quality,
            final_quality=final_quality,
            cost=float(len(team.agent_ids)),
            contributions=contributions,
            coalition_id=coalition_id(team.agent_ids),
            rationale=team.rationale,
            memory_snapshot={
                "live_protocol": "role_free_v1",
                "predicted_team_score": team.predicted_score,
                "format_retry_used": format_retry_turn is not None,
                "retrieved_lifecycle_memories": {
                    agent_id: list(memory_ids)
                    for agent_id, memory_ids in self._active_retrieved_memory_ids.items()
                },
                "retrieved_memrl_private_memories": self.active_memrl_private_ids(),
                "retrieved_memrl_social_memories": self.active_memrl_social_ids(),
            },
        )
        if verifier is not None and update_memory:
            if self.memrl_backend is not None:
                self.graph.remember_episode(trace)
                self.memrl_backend.update_from_episode(
                    trace=trace,
                    task_prompt=task_prompt,
                    verifier_note=verifier_note,
                    proposal_turns=proposal_turns,
                    critique_turns=critique_turns,
                    synthesis_turn=credit_turn,
                    private_retrieved_ids=self.active_memrl_private_ids(),
                    social_retrieved_ids=self.active_memrl_social_ids(),
                )
            elif self.memory_system is not None:
                retrieved_ids = tuple(
                    memory_id
                    for memory_ids in self._active_retrieved_memory_ids.values()
                    for memory_id in memory_ids
                )
                self.memory_system.remember_episode(
                    trace,
                    verifier_note=verifier_note,
                    retrieved_ids=retrieved_ids,
                )
            else:
                self.graph.remember_episode(trace)
        return LiveRunResult(
            trace=trace,
            proposal_turns=proposal_turns,
            critique_turns=critique_turns,
            synthesis_turn=synthesis_turn,
            format_retry_turn=format_retry_turn,
            final_answer=final_answer,
            verifier_note=verifier_note,
        )

    def _proposal_turn(
        self,
        *,
        agent_id: str,
        task: TaskDescriptor,
        task_prompt: str,
        team: tuple[str, ...],
    ) -> LiveAgentTurn:
        prompt = {
            "phase": "proposal",
            "agent_id": agent_id,
            "team": list(team),
            "task": task.to_dict(),
            "task_prompt": task_prompt,
            "social_identity": self._identity_summary(
                agent_id,
                task,
                task_prompt=task_prompt,
                social_context=f"phase=proposal team={'+'.join(team)}",
            ),
            "output_schema": PROPOSAL_SCHEMA,
        }
        return self._chat_json(agent_id, "proposal", prompt, self.config.proposal_max_tokens)

    def _critique_turn(
        self,
        *,
        agent_id: str,
        task: TaskDescriptor,
        task_prompt: str,
        proposals: tuple[LiveAgentTurn, ...],
    ) -> LiveAgentTurn:
        prompt = {
            "phase": "critique",
            "agent_id": agent_id,
            "task": task.to_dict(),
            "task_prompt": task_prompt,
            "social_identity": self._identity_summary(
                agent_id,
                task,
                task_prompt=task_prompt,
                social_context=(
                    "phase=critique proposal_agents="
                    + "+".join(turn.agent_id for turn in proposals)
                ),
            ),
            "proposals": [_compact_turn(turn) for turn in proposals],
            "max_targets": self.config.max_critiques_per_agent,
            "output_schema": CRITIQUE_SCHEMA,
        }
        return self._chat_json(agent_id, "critique", prompt, self.config.critique_max_tokens)

    def _synthesis_turn(
        self,
        *,
        agent_id: str,
        task: TaskDescriptor,
        task_prompt: str,
        proposals: tuple[LiveAgentTurn, ...],
        critiques: tuple[LiveAgentTurn, ...],
    ) -> LiveAgentTurn:
        prompt = {
            "phase": "synthesis",
            "agent_id": agent_id,
            "task": task.to_dict(),
            "task_prompt": task_prompt,
            "social_identity": self._identity_summary(
                agent_id,
                task,
                task_prompt=task_prompt,
                social_context=(
                    "phase=synthesis proposal_agents="
                    + "+".join(turn.agent_id for turn in proposals)
                    + " critique_agents="
                    + "+".join(turn.agent_id for turn in critiques)
                ),
            ),
            "proposals": [_compact_turn(turn) for turn in proposals],
            "critiques": [_compact_turn(turn) for turn in critiques],
            "output_schema": SYNTHESIS_SCHEMA,
            "hard_requirements": [
                "The final_answer field must be one fenced Python code block.",
                "The code must be complete and executable.",
                "Preserve the required function signature and code prefix.",
                "Do not return an empty final_answer.",
            ],
        }
        return self._chat_json(agent_id, "synthesis", prompt, self.config.synthesis_max_tokens)

    def _format_retry_turn(
        self,
        *,
        agent_id: str,
        task: TaskDescriptor,
        task_prompt: str,
        proposals: tuple[LiveAgentTurn, ...],
        critiques: tuple[LiveAgentTurn, ...],
        failed_answer: str,
        verifier_note: str,
    ) -> LiveAgentTurn:
        prompt = {
            "phase": "format_retry",
            "agent_id": agent_id,
            "task": task.to_dict(),
            "task_prompt": task_prompt,
            "social_identity": self._identity_summary(
                agent_id,
                task,
                task_prompt=task_prompt,
                social_context=f"phase=format_retry verifier_note={verifier_note[:300]}",
            ),
            "proposals": [_compact_turn(turn) for turn in proposals],
            "critiques": [_compact_turn(turn) for turn in critiques],
            "failed_answer": failed_answer,
            "verifier_note": verifier_note,
            "output_schema": SYNTHESIS_SCHEMA,
            "hard_requirements": [
                "Return JSON only.",
                "The final_answer field must contain one fenced Python code block.",
                "Do not explain the fix outside JSON.",
                "Repair only output formatting, missing code, or syntax; preserve the intended solution.",
            ],
        }
        return self._chat_json(agent_id, "synthesis", prompt, self.config.format_retry_max_tokens)

    def _chat_json(
        self,
        agent_id: str,
        phase: str,
        payload: dict,
        max_tokens: int,
    ) -> LiveAgentTurn:
        system_prompt = SYNTHESIS_SYSTEM_PROMPT if phase == "synthesis" else ROLE_FREE_SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, indent=2, sort_keys=True)},
        ]
        response = self.chat_client.chat(
            messages,
            temperature=self.config.temperature,
            max_tokens=max_tokens,
        )
        should_retry_empty = phase in set(self.config.empty_response_retry_phases)
        retry_count = self.config.empty_response_retries if should_retry_empty else 0
        for retry_index in range(retry_count):
            if response.content.strip():
                break
            retry_payload = dict(payload)
            retry_payload["empty_response_retry"] = {
                "attempt": retry_index + 1,
                "instruction": "Your previous response had empty visible content. Return the requested JSON with visible content.",
            }
            response = self.chat_client.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(retry_payload, indent=2, sort_keys=True)},
                ],
                temperature=self.config.temperature,
                max_tokens=max(max_tokens, self.config.format_retry_max_tokens),
            )
        parsed = _parse_json_object(response.content)
        return LiveAgentTurn(agent_id=agent_id, phase=phase, payload=parsed, raw=response.content)

    def _identity_summary(
        self,
        agent_id: str,
        task: TaskDescriptor,
        *,
        task_prompt: str = "",
        social_context: str = "",
    ) -> dict:
        profile = self.graph.agents[agent_id]
        strongest_peers = []
        for peer_id in self.graph.agents:
            if peer_id == agent_id:
                continue
            edge = self.graph.edge_fit(agent_id, peer_id, task)
            if edge > 0.05:
                strongest_peers.append({"target": peer_id, "task_edge_fit": edge})
        strongest_peers = sorted(strongest_peers, key=lambda item: item["task_edge_fit"], reverse=True)[:5]
        retrieved_memories = []
        memrl_private_memories = []
        memrl_social_memories = []
        if self.memrl_backend is not None:
            private_hits, social_hits = self.memrl_backend.retrieve_for_agent(
                agent_id=agent_id,
                task_prompt=task_prompt or json.dumps(task.to_dict(), sort_keys=True),
                task=task,
                social_context=social_context,
            )
            self._active_memrl_private_ids[agent_id] = tuple(
                dict.fromkeys(
                    [*self._active_memrl_private_ids.get(agent_id, ())]
                    + [hit.memory_id for hit in private_hits]
                )
            )
            self._active_memrl_social_ids[agent_id] = tuple(
                dict.fromkeys(
                    [*self._active_memrl_social_ids.get(agent_id, ())]
                    + [hit.memory_id for hit in social_hits]
                )
            )
            memrl_private_memories = [hit.to_prompt_dict() for hit in private_hits]
            memrl_social_memories = [hit.to_prompt_dict() for hit in social_hits]
        elif self.memory_system is not None:
            retrieved = self.memory_system.retrieve(task, requester=agent_id, limit=5)
            self._active_retrieved_memory_ids[agent_id] = tuple(
                dict.fromkeys(
                    [*self._active_retrieved_memory_ids.get(agent_id, ())]
                    + [item.memory_id for item in retrieved]
                )
            )
            retrieved_memories = [item.to_prompt_dict() for item in retrieved]
        return {
            "agent_id": agent_id,
            "emergent_label": profile.to_dict()["emergent_label"],
            "task_fit": self.graph.agent_fit(agent_id, task),
            "skill_beliefs": profile.skill_beliefs,
            "reliability": profile.reliability,
            "rescue_rate": profile.rescue_rate,
            "regression_rate": profile.regression_rate,
            "helpful_outgoing_edges_for_this_task": strongest_peers,
            "retrieved_social_memories": retrieved_memories,
            "memrl_private_memories": memrl_private_memories,
            "memrl_social_memories": memrl_social_memories,
            "memory_lifecycle_rule": (
                "When MemRL backend is enabled, private and social memories are built, "
                "retrieved, and value-updated by MemRL. S-MemRL uses them as social "
                "identity evidence while keeping team selection and relationship modeling "
                "in the role-free graph."
            ),
            "instruction": "Use this as memory of your social identity, not as a fixed role.",
        }

    def active_memrl_private_ids(self) -> dict[str, list[str]]:
        return {
            agent_id: list(memory_ids)
            for agent_id, memory_ids in self._active_memrl_private_ids.items()
        }

    def active_memrl_social_ids(self) -> dict[str, list[str]]:
        return {
            agent_id: list(memory_ids)
            for agent_id, memory_ids in self._active_memrl_social_ids.items()
        }

    def active_lifecycle_memory_ids(self) -> dict[str, list[str]]:
        return {
            agent_id: list(memory_ids)
            for agent_id, memory_ids in self._active_retrieved_memory_ids.items()
        }

    def reset_active_memory_context(self) -> None:
        self._active_retrieved_memory_ids = {}
        self._active_memrl_private_ids = {}
        self._active_memrl_social_ids = {}

    def _choose_synthesizer(
        self,
        team: tuple[str, ...],
        proposals: tuple[LiveAgentTurn, ...],
        critiques: tuple[LiveAgentTurn, ...],
    ) -> str:
        proposal_conf = {turn.agent_id: _bounded_confidence(turn.confidence()) for turn in proposals}
        critique_conf = {turn.agent_id: _bounded_confidence(turn.confidence()) for turn in critiques}
        return max(
            team,
            key=lambda agent_id: (
                proposal_conf.get(agent_id, 0.0)
                + 0.35 * critique_conf.get(agent_id, 0.0)
                + 0.25 * self.graph.agents[agent_id].reliability
                - 0.20 * self.graph.agents[agent_id].regression_rate
            ),
        )

    def _contributions(
        self,
        team: tuple[str, ...],
        proposals: tuple[LiveAgentTurn, ...],
        critiques: tuple[LiveAgentTurn, ...],
        synthesis: LiveAgentTurn,
        *,
        passed: bool,
        verifier_known: bool,
    ) -> tuple[AgentContribution, ...]:
        proposal_conf = {turn.agent_id: _bounded_confidence(turn.confidence()) for turn in proposals}
        critique_conf = {turn.agent_id: _bounded_confidence(turn.confidence()) for turn in critiques}
        used_agents = set(synthesis.payload.get("used_agents") or [])
        contributions = []
        for agent_id in team:
            proposal = proposal_conf.get(agent_id, 0.0)
            critique = critique_conf.get(agent_id, 0.0)
            influence = 0.45 * proposal + 0.35 * critique + (0.2 if agent_id in used_agents else 0.0)
            if agent_id == synthesis.agent_id:
                influence = max(influence, _bounded_confidence(synthesis.confidence()))
            contributions.append(
                AgentContribution(
                    agent_id=agent_id,
                    proposal_quality=proposal,
                    critique_quality=critique,
                    final_influence=_bounded_confidence(influence),
                    rescued=bool(verifier_known and passed and influence >= 0.66),
                    regressed=bool(verifier_known and not passed and influence <= 0.34),
                    cost=1.0,
                )
            )
        return tuple(contributions)


def _parse_json_object(content: str) -> dict:
    content = content.strip()
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {"raw": parsed}
        except json.JSONDecodeError:
            pass
    return {"action": "parse_failed", "confidence": 0.0, "raw": content}


def _compact_turn(turn: LiveAgentTurn) -> dict:
    return {
        "agent_id": turn.agent_id,
        "phase": turn.phase,
        "confidence": turn.confidence(),
        "payload": turn.payload,
    }


def _coerce_final_answer(turn: LiveAgentTurn) -> str:
    value = str(turn.payload.get("final_answer", "") or "").strip()
    if value:
        return value
    if extract_code_from_response is not None:
        code = extract_code_from_response(turn.raw)
        if code.strip():
            return f"```python\n{code.strip()}\n```"
    return str(turn.raw or "")


def _should_format_retry(verifier_note: str) -> bool:
    lowered = str(verifier_note or "").lower()
    return "empty_code" in lowered or "syntax_error" in lowered


def _bounded_confidence(value: float) -> float:
    return min(1.0, max(0.0, float(value)))

