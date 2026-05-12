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
from .schema import AgentContribution, EpisodeTrace, TaskDescriptor, coalition_id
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
    ):
        self.graph = graph
        self.assembler = assembler
        self.chat_client = chat_client
        self.config = config or LiveProtocolConfig()

    def run_task(
        self,
        *,
        episode: int,
        task: TaskDescriptor,
        task_prompt: str,
        verifier: OutcomeVerifier | None = None,
    ) -> LiveRunResult:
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
        if verifier is None:
            passed = False
            verifier_note = "No verifier supplied; graph update uses neutral unknown-outcome utility."
            utility = self.config.unknown_outcome_utility
        else:
            passed, verifier_note = verifier(task, final_answer)
            utility = 1.0 if passed else -0.35

        contributions = self._contributions(
            team.agent_ids,
            proposal_turns,
            critique_turns,
            synthesis_turn,
            passed=passed,
            verifier_known=verifier is not None,
        )
        final_quality = _bounded_confidence(synthesis_turn.confidence())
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
            memory_snapshot={"live_protocol": "role_free_v1", "predicted_team_score": team.predicted_score},
        )
        if verifier is not None:
            self.graph.remember_episode(trace)
        return LiveRunResult(
            trace=trace,
            proposal_turns=proposal_turns,
            critique_turns=critique_turns,
            synthesis_turn=synthesis_turn,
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
            "social_identity": self._identity_summary(agent_id, task),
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
            "social_identity": self._identity_summary(agent_id, task),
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
            "social_identity": self._identity_summary(agent_id, task),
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

    def _chat_json(
        self,
        agent_id: str,
        phase: str,
        payload: dict,
        max_tokens: int,
    ) -> LiveAgentTurn:
        system_prompt = SYNTHESIS_SYSTEM_PROMPT if phase == "synthesis" else ROLE_FREE_SYSTEM_PROMPT
        response = self.chat_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, indent=2, sort_keys=True)},
            ],
            temperature=self.config.temperature,
            max_tokens=max_tokens,
        )
        parsed = _parse_json_object(response.content)
        return LiveAgentTurn(agent_id=agent_id, phase=phase, payload=parsed, raw=response.content)

    def _identity_summary(self, agent_id: str, task: TaskDescriptor) -> dict:
        profile = self.graph.agents[agent_id]
        strongest_peers = []
        for peer_id in self.graph.agents:
            if peer_id == agent_id:
                continue
            edge = self.graph.edge_fit(agent_id, peer_id, task)
            if edge > 0.05:
                strongest_peers.append({"target": peer_id, "task_edge_fit": edge})
        strongest_peers = sorted(strongest_peers, key=lambda item: item["task_edge_fit"], reverse=True)[:5]
        return {
            "agent_id": agent_id,
            "emergent_label": profile.to_dict()["emergent_label"],
            "task_fit": self.graph.agent_fit(agent_id, task),
            "skill_beliefs": profile.skill_beliefs,
            "reliability": profile.reliability,
            "rescue_rate": profile.rescue_rate,
            "regression_rate": profile.regression_rate,
            "helpful_outgoing_edges_for_this_task": strongest_peers,
            "instruction": "Use this as memory of your social identity, not as a fixed role.",
        }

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


def _bounded_confidence(value: float) -> float:
    return min(1.0, max(0.0, float(value)))

