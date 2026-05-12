from __future__ import annotations

from dataclasses import dataclass
from random import Random
import math

from .schema import AgentContribution, EpisodeTrace, TaskDescriptor, coalition_id
from .team import TeamChoice


DEFAULT_SKILLS = (
    "spec",
    "api",
    "edge_cases",
    "implementation",
    "testing",
    "repair",
    "performance",
)


TASK_FAMILIES: dict[str, dict[str, float]] = {
    "dataframe_api": {"api": 0.9, "spec": 0.55, "edge_cases": 0.5, "implementation": 0.45},
    "string_parsing": {"edge_cases": 0.85, "implementation": 0.75, "testing": 0.45},
    "filesystem_contract": {"api": 0.72, "spec": 0.8, "edge_cases": 0.42},
    "numeric_corner": {"edge_cases": 0.92, "testing": 0.62, "performance": 0.38},
    "algorithmic_core": {"implementation": 0.9, "performance": 0.66, "testing": 0.5},
    "exception_contract": {"spec": 0.9, "api": 0.45, "edge_cases": 0.65},
    "repair_heavy": {"repair": 0.9, "testing": 0.62, "spec": 0.5},
}


@dataclass(frozen=True)
class HiddenAgent:
    """Ground-truth agent used by the arena; not visible to memory selection."""

    agent_id: str
    true_skills: dict[str, float]
    critique_style: float
    synthesis_style: float
    cost: float
    confidence_bias: float


class EmergentArena:
    """A controlled arena for studying social-memory topology.

    The arena is intentionally stronger than a tiny toy task: it separates
    hidden competence, task family, pairwise influence, cost, rescue/regression,
    and evolving memory. Real LLM/benchmark traces can later replace the hidden
    simulator while preserving the same EpisodeTrace contract.
    """

    def __init__(
        self,
        *,
        agent_count: int = 10,
        skills: tuple[str, ...] = DEFAULT_SKILLS,
        seed: int = 7,
    ):
        self.rng = Random(seed)
        self.skills = skills
        self.hidden_agents = self._make_hidden_agents(agent_count)
        self.true_edges = self._make_true_edges()

    def generate_task(self, episode: int) -> TaskDescriptor:
        family = self.rng.choice(tuple(TASK_FAMILIES))
        base = dict(TASK_FAMILIES[family])
        drift_skill = self.rng.choice(self.skills)
        base[drift_skill] = min(1.0, base.get(drift_skill, 0.0) + self.rng.uniform(0.05, 0.35))
        required = _normalize(base)
        difficulty = min(0.95, max(0.2, self.rng.betavariate(2.2, 2.0)))
        novelty = 0.2 + 0.65 * abs(math.sin((episode + 3) / 17.0))
        return TaskDescriptor(
            task_id=f"arena-{episode:04d}",
            family=family,
            required_skills=required,
            difficulty=difficulty,
            novelty=novelty,
            metadata={"generator": "emergent_social_memory_arena"},
        )

    def run_episode(
        self,
        *,
        episode: int,
        variant: str,
        task: TaskDescriptor,
        team: TeamChoice,
    ) -> EpisodeTrace:
        contributions: list[AgentContribution] = []
        base_qualities: dict[str, float] = {}

        for agent_id in team.agent_ids:
            hidden = self.hidden_agents[agent_id]
            fit = _weighted_fit(hidden.true_skills, task.required_skills)
            proposal_noise = self.rng.gauss(0.0, 0.09 + 0.05 * task.difficulty)
            proposal_quality = _clip01(fit - 0.18 * task.difficulty + proposal_noise)
            critique_quality = _clip01(
                0.55 * fit + 0.35 * hidden.critique_style + self.rng.gauss(0.0, 0.07)
            )
            influence = _clip01(
                0.45 * proposal_quality + 0.35 * hidden.synthesis_style + 0.20 * critique_quality
            )
            base_qualities[agent_id] = proposal_quality
            contributions.append(
                AgentContribution(
                    agent_id=agent_id,
                    proposal_quality=proposal_quality,
                    critique_quality=critique_quality,
                    final_influence=influence,
                    cost=hidden.cost,
                )
            )

        best_agent = max(team.agent_ids, key=lambda agent_id: base_qualities[agent_id])
        base_quality = base_qualities[best_agent]
        final_agent = self._choose_final_agent(team.agent_ids, contributions)
        final_quality = self._synthesize_quality(task, team.agent_ids, final_agent, contributions, base_quality)
        threshold = 0.50 + 0.18 * task.difficulty
        passed = final_quality >= threshold
        utility = (1.0 if passed else -0.35) + final_quality - threshold
        cost = sum(self.hidden_agents[agent_id].cost for agent_id in team.agent_ids)
        utility -= 0.035 * cost

        annotated = []
        for contribution in contributions:
            rescued = base_quality < threshold <= final_quality and contribution.final_influence >= 0.58
            regressed = base_quality >= threshold > final_quality and contribution.final_influence < 0.48
            annotated.append(
                AgentContribution(
                    agent_id=contribution.agent_id,
                    proposal_quality=contribution.proposal_quality,
                    critique_quality=contribution.critique_quality,
                    final_influence=contribution.final_influence,
                    rescued=rescued,
                    regressed=regressed,
                    cost=contribution.cost,
                )
            )

        return EpisodeTrace(
            episode=episode,
            variant=variant,
            task=task,
            selected_agents=team.agent_ids,
            final_agent=final_agent,
            passed=passed,
            utility=utility,
            base_quality=base_quality,
            final_quality=final_quality,
            cost=cost,
            contributions=tuple(annotated),
            coalition_id=coalition_id(team.agent_ids),
            rationale=team.rationale,
            memory_snapshot={"predicted_team_score": team.predicted_score},
        )

    def _choose_final_agent(
        self,
        agent_ids: tuple[str, ...],
        contributions: list[AgentContribution],
    ) -> str:
        by_agent = {item.agent_id: item for item in contributions}
        return max(
            agent_ids,
            key=lambda agent_id: (
                by_agent[agent_id].proposal_quality
                + 0.4 * by_agent[agent_id].final_influence
                + self.hidden_agents[agent_id].confidence_bias
            ),
        )

    def _synthesize_quality(
        self,
        task: TaskDescriptor,
        agent_ids: tuple[str, ...],
        final_agent: str,
        contributions: list[AgentContribution],
        base_quality: float,
    ) -> float:
        by_agent = {item.agent_id: item for item in contributions}
        final = by_agent[final_agent]
        critique_gain = 0.0
        pair_count = 0
        for source in agent_ids:
            if source == final_agent:
                continue
            edge = self.true_edges.get((source, final_agent), 0.0)
            critique_gain += edge * by_agent[source].critique_quality
            pair_count += 1
        critique_gain /= max(1, pair_count)
        crowding_penalty = max(0, len(agent_ids) - 4) * 0.025
        synthesis = 0.60 * base_quality + 0.26 * final.final_influence + 0.34 * critique_gain
        synthesis -= 0.08 * task.difficulty + crowding_penalty
        synthesis += self.rng.gauss(0.0, 0.04)
        return _clip01(synthesis)

    def _make_hidden_agents(self, agent_count: int) -> dict[str, HiddenAgent]:
        agents: dict[str, HiddenAgent] = {}
        for idx in range(agent_count):
            dominant = self.rng.choice(self.skills)
            secondary = self.rng.choice([skill for skill in self.skills if skill != dominant])
            skills = {}
            for skill in self.skills:
                base = self.rng.uniform(0.28, 0.62)
                if skill == dominant:
                    base = self.rng.uniform(0.74, 0.96)
                elif skill == secondary:
                    base = self.rng.uniform(0.62, 0.86)
                skills[skill] = base
            agent_id = f"agent-{idx:02d}"
            agents[agent_id] = HiddenAgent(
                agent_id=agent_id,
                true_skills=skills,
                critique_style=self.rng.uniform(0.25, 0.9),
                synthesis_style=self.rng.uniform(0.25, 0.9),
                cost=self.rng.uniform(0.75, 1.45),
                confidence_bias=self.rng.uniform(-0.08, 0.08),
            )
        return agents

    def _make_true_edges(self) -> dict[tuple[str, str], float]:
        edges: dict[tuple[str, str], float] = {}
        agent_ids = tuple(self.hidden_agents)
        for source in agent_ids:
            for target in agent_ids:
                if source == target:
                    continue
                source_agent = self.hidden_agents[source]
                target_agent = self.hidden_agents[target]
                complement = _complementarity(source_agent.true_skills, target_agent.true_skills)
                style = 0.55 * source_agent.critique_style + 0.45 * target_agent.synthesis_style
                friction = abs(source_agent.confidence_bias - target_agent.confidence_bias)
                edges[(source, target)] = _clip01(0.2 + 0.42 * complement + 0.38 * style - 0.25 * friction)
        return edges


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0:
        return weights
    return {key: max(0.0, value) / total for key, value in weights.items()}


def _weighted_fit(skills: dict[str, float], required: dict[str, float]) -> float:
    return sum(skills.get(skill, 0.4) * weight for skill, weight in required.items())


def _complementarity(left: dict[str, float], right: dict[str, float]) -> float:
    diff = sum(abs(left.get(skill, 0.0) - right.get(skill, 0.0)) for skill in left) / max(1, len(left))
    overlap = sum(min(left.get(skill, 0.0), right.get(skill, 0.0)) for skill in left) / max(1, len(left))
    return _clip01(0.65 * diff + 0.35 * overlap)


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))
