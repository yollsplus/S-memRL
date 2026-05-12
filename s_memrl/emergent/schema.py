from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SkillWeights = dict[str, float]


@dataclass(frozen=True)
class TaskDescriptor:
    """A task description seen by the role-free social-memory layer."""

    task_id: str
    family: str
    required_skills: SkillWeights
    difficulty: float = 0.5
    novelty: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def signature(self) -> str:
        top = sorted(self.required_skills.items(), key=lambda item: item[1], reverse=True)[:3]
        return "+".join(skill for skill, _ in top)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentProfile:
    """Learned social identity of an initially role-free agent."""

    agent_id: str
    skill_beliefs: SkillWeights
    skill_trials: dict[str, int] = field(default_factory=dict)
    successes: int = 0
    failures: int = 0
    rescues: int = 0
    regressions: int = 0
    abstentions: int = 0
    total_cost: float = 0.0
    confidence_bias: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def attempts(self) -> int:
        return self.successes + self.failures

    @property
    def reliability(self) -> float:
        return (self.successes + 1.0) / (self.attempts + 2.0)

    @property
    def rescue_rate(self) -> float:
        return self.rescues / max(1, self.attempts)

    @property
    def regression_rate(self) -> float:
        return self.regressions / max(1, self.attempts)

    @property
    def mean_cost(self) -> float:
        return self.total_cost / max(1, self.attempts)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "attempts": self.attempts,
                "reliability": self.reliability,
                "rescue_rate": self.rescue_rate,
                "regression_rate": self.regression_rate,
                "mean_cost": self.mean_cost,
                "emergent_label": infer_emergent_label(self.skill_beliefs, self.rescues, self.regressions),
            }
        )
        return data


@dataclass
class EdgeMemory:
    """Directed memory for how one agent influences another."""

    source: str
    target: str
    skill_synergy: SkillWeights = field(default_factory=dict)
    helpful: int = 0
    harmful: int = 0
    neutral: int = 0
    uses: int = 0
    last_task_id: str | None = None

    @property
    def q_edge(self) -> float:
        return (self.helpful - self.harmful) / max(1, self.uses)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["q_edge"] = self.q_edge
        return data


@dataclass
class CoalitionMemory:
    """Memory for a recurring team, independent of predefined roles."""

    coalition_id: str
    agent_ids: tuple[str, ...]
    signatures: dict[str, int] = field(default_factory=dict)
    successes: int = 0
    failures: int = 0
    total_utility: float = 0.0
    uses: int = 0
    recent_utilities: list[float] = field(default_factory=list)

    @property
    def q_coalition(self) -> float:
        return self.total_utility / max(1, self.uses)

    @property
    def q_recent(self) -> float:
        return sum(self.recent_utilities) / max(1, len(self.recent_utilities))

    @property
    def recent_failure_rate(self) -> float:
        if not self.recent_utilities:
            return 0.0
        failures = sum(1 for value in self.recent_utilities if value < 0.0)
        return failures / len(self.recent_utilities)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["agent_ids"] = list(self.agent_ids)
        data["q_coalition"] = self.q_coalition
        data["q_recent"] = self.q_recent
        data["recent_failure_rate"] = self.recent_failure_rate
        return data


@dataclass(frozen=True)
class AgentContribution:
    agent_id: str
    proposal_quality: float
    critique_quality: float
    final_influence: float
    rescued: bool = False
    regressed: bool = False
    cost: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EpisodeTrace:
    """The minimum record needed to update social memory."""

    episode: int
    variant: str
    task: TaskDescriptor
    selected_agents: tuple[str, ...]
    final_agent: str
    passed: bool
    utility: float
    base_quality: float
    final_quality: float
    cost: float
    contributions: tuple[AgentContribution, ...]
    coalition_id: str
    rationale: str
    memory_snapshot: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode,
            "variant": self.variant,
            "task": self.task.to_dict(),
            "selected_agents": list(self.selected_agents),
            "final_agent": self.final_agent,
            "passed": self.passed,
            "utility": self.utility,
            "base_quality": self.base_quality,
            "final_quality": self.final_quality,
            "cost": self.cost,
            "contributions": [item.to_dict() for item in self.contributions],
            "coalition_id": self.coalition_id,
            "rationale": self.rationale,
            "memory_snapshot": self.memory_snapshot,
        }


def coalition_id(agent_ids: tuple[str, ...] | list[str]) -> str:
    return "team:" + "+".join(sorted(agent_ids))


def infer_emergent_label(skill_beliefs: SkillWeights, rescues: int, regressions: int) -> str:
    if not skill_beliefs:
        return "unformed"
    top_skill, top_value = max(skill_beliefs.items(), key=lambda item: item[1])
    if rescues >= 3 and rescues >= regressions * 2:
        return f"{top_skill} rescue specialist"
    if regressions >= 3 and regressions > rescues:
        return f"risky {top_skill} intervener"
    if top_value >= 0.7:
        return f"{top_skill} specialist"
    return f"{top_skill} generalist"

