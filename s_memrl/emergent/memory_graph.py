from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import csv
import json
import math

from .schema import (
    AgentContribution,
    AgentProfile,
    CoalitionMemory,
    EdgeMemory,
    EpisodeTrace,
    TaskDescriptor,
    coalition_id,
)


@dataclass(frozen=True)
class GraphSnapshot:
    mean_reliability: float
    mean_rescue_rate: float
    mean_regression_rate: float
    positive_edges: int
    negative_edges: int
    coalition_count: int
    specialization_entropy: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean_reliability": self.mean_reliability,
            "mean_rescue_rate": self.mean_rescue_rate,
            "mean_regression_rate": self.mean_regression_rate,
            "positive_edges": self.positive_edges,
            "negative_edges": self.negative_edges,
            "coalition_count": self.coalition_count,
            "specialization_entropy": self.specialization_entropy,
        }


class SocialMemoryGraph:
    """Learned graph of agent competence, influence, and coalition utility."""

    def __init__(
        self,
        agent_ids: Iterable[str],
        skills: Iterable[str],
        *,
        initial_belief: float = 0.5,
        agent_lr: float = 0.18,
        edge_lr: float = 0.2,
    ):
        self.skills = tuple(skills)
        self.agent_lr = float(agent_lr)
        self.edge_lr = float(edge_lr)
        self.agents: dict[str, AgentProfile] = {
            agent_id: AgentProfile(
                agent_id=agent_id,
                skill_beliefs={skill: float(initial_belief) for skill in self.skills},
                skill_trials={skill: 0 for skill in self.skills},
            )
            for agent_id in agent_ids
        }
        self.edges: dict[tuple[str, str], EdgeMemory] = {}
        self.coalitions: dict[str, CoalitionMemory] = {}
        self.episodes_seen = 0

    def clone_blank(self) -> "SocialMemoryGraph":
        return SocialMemoryGraph(
            self.agents.keys(),
            self.skills,
            agent_lr=self.agent_lr,
            edge_lr=self.edge_lr,
        )

    def agent_fit(self, agent_id: str, task: TaskDescriptor) -> float:
        profile = self.agents[agent_id]
        weighted = 0.0
        total = 0.0
        for skill, weight in task.required_skills.items():
            weighted += profile.skill_beliefs.get(skill, 0.5) * weight
            total += weight
        fit = weighted / max(total, 1e-9)
        risk_penalty = 0.25 * profile.regression_rate
        rescue_bonus = 0.15 * profile.rescue_rate
        cost_penalty = 0.04 * max(0.0, profile.mean_cost - 1.0)
        return fit + rescue_bonus - risk_penalty - cost_penalty

    def edge_fit(self, source: str, target: str, task: TaskDescriptor) -> float:
        if source == target:
            return 0.0
        edge = self.edges.get((source, target))
        if edge is None:
            return 0.0
        weighted = 0.0
        total = 0.0
        for skill, weight in task.required_skills.items():
            weighted += edge.skill_synergy.get(skill, edge.q_edge) * weight
            total += weight
        return weighted / max(total, 1e-9)

    def coalition_fit(self, agent_ids: Iterable[str], task: TaskDescriptor) -> float:
        cid = coalition_id(tuple(agent_ids))
        coalition = self.coalitions.get(cid)
        if coalition is None:
            return 0.0
        signature_bonus = math.log1p(coalition.signatures.get(task.signature(), 0)) * 0.03
        return coalition.q_coalition + signature_bonus

    def coalition_recent_fit(self, agent_ids: Iterable[str]) -> float:
        cid = coalition_id(tuple(agent_ids))
        coalition = self.coalitions.get(cid)
        if coalition is None:
            return 0.0
        return coalition.q_recent

    def coalition_recent_failure_rate(self, agent_ids: Iterable[str]) -> float:
        cid = coalition_id(tuple(agent_ids))
        coalition = self.coalitions.get(cid)
        if coalition is None:
            return 0.0
        return coalition.recent_failure_rate

    def coalition_uses(self, agent_ids: Iterable[str]) -> int:
        cid = coalition_id(tuple(agent_ids))
        coalition = self.coalitions.get(cid)
        return 0 if coalition is None else coalition.uses

    def remember_episode(self, trace: EpisodeTrace) -> None:
        self.episodes_seen += 1
        selected = tuple(trace.selected_agents)
        contribution_by_agent = {item.agent_id: item for item in trace.contributions}
        for agent_id in selected:
            contribution = contribution_by_agent[agent_id]
            self._update_agent(trace.task, trace.passed, trace.utility, contribution)
        self._update_edges(trace)
        self._update_coalition(trace)

    def snapshot(self) -> GraphSnapshot:
        profiles = list(self.agents.values())
        positive_edges = sum(1 for edge in self.edges.values() if edge.q_edge > 0.05 and edge.uses >= 2)
        negative_edges = sum(1 for edge in self.edges.values() if edge.q_edge < -0.05 and edge.uses >= 2)
        return GraphSnapshot(
            mean_reliability=_mean(profile.reliability for profile in profiles),
            mean_rescue_rate=_mean(profile.rescue_rate for profile in profiles),
            mean_regression_rate=_mean(profile.regression_rate for profile in profiles),
            positive_edges=positive_edges,
            negative_edges=negative_edges,
            coalition_count=len(self.coalitions),
            specialization_entropy=self.specialization_entropy(),
        )

    def specialization_entropy(self) -> float:
        winners: dict[str, int] = {}
        for profile in self.agents.values():
            skill, _ = max(profile.skill_beliefs.items(), key=lambda item: item[1])
            winners[skill] = winners.get(skill, 0) + 1
        total = sum(winners.values())
        if total == 0:
            return 0.0
        entropy = 0.0
        for count in winners.values():
            p = count / total
            entropy -= p * math.log(p, 2)
        return entropy

    def strongest_edges(self, limit: int = 20) -> list[EdgeMemory]:
        return sorted(self.edges.values(), key=lambda edge: edge.q_edge, reverse=True)[:limit]

    def harmful_edges(self, limit: int = 20) -> list[EdgeMemory]:
        return sorted(self.edges.values(), key=lambda edge: edge.q_edge)[:limit]

    def top_coalitions(self, limit: int = 20) -> list[CoalitionMemory]:
        return sorted(self.coalitions.values(), key=lambda item: item.q_coalition, reverse=True)[:limit]

    def export(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "agent_profiles.json", [p.to_dict() for p in self.agents.values()])
        _write_json(output_dir / "edge_memory.json", [e.to_dict() for e in self.edges.values()])
        _write_json(output_dir / "coalition_memory.json", [c.to_dict() for c in self.coalitions.values()])
        _write_json(output_dir / "graph_snapshot.json", self.snapshot().to_dict())
        _write_csv(output_dir / "agent_profiles.csv", [p.to_dict() for p in self.agents.values()])
        _write_csv(output_dir / "edge_memory.csv", [e.to_dict() for e in self.edges.values()])
        _write_csv(output_dir / "coalition_memory.csv", [c.to_dict() for c in self.coalitions.values()])

    def _update_agent(
        self,
        task: TaskDescriptor,
        passed: bool,
        utility: float,
        contribution: AgentContribution,
    ) -> None:
        profile = self.agents[contribution.agent_id]
        if passed:
            profile.successes += 1
        else:
            profile.failures += 1
        if contribution.rescued:
            profile.rescues += 1
        if contribution.regressed:
            profile.regressions += 1
        profile.total_cost += contribution.cost

        signal = _clip01(0.5 + 0.32 * utility + 0.24 * contribution.final_influence)
        if contribution.rescued:
            signal = min(1.0, signal + 0.18)
        if contribution.regressed:
            signal = max(0.0, signal - 0.28)

        for skill, weight in task.required_skills.items():
            old = profile.skill_beliefs.get(skill, 0.5)
            local_signal = old * (1.0 - weight) + signal * weight
            profile.skill_beliefs[skill] = _ema(old, local_signal, self.agent_lr)
            profile.skill_trials[skill] = profile.skill_trials.get(skill, 0) + 1

    def _update_edges(self, trace: EpisodeTrace) -> None:
        selected = trace.selected_agents
        contribution_by_agent = {item.agent_id: item for item in trace.contributions}
        for source in selected:
            for target in selected:
                if source == target:
                    continue
                source_c = contribution_by_agent[source]
                target_c = contribution_by_agent[target]
                effect = 0.5 * source_c.critique_quality + 0.5 * source_c.final_influence
                effect += 0.15 if target_c.rescued else 0.0
                effect -= 0.25 if target_c.regressed else 0.0
                effect += 0.12 if trace.passed else -0.08
                edge = self.edges.setdefault((source, target), EdgeMemory(source=source, target=target))
                edge.uses += 1
                edge.last_task_id = trace.task.task_id
                if effect > 0.62:
                    edge.helpful += 1
                elif effect < 0.42:
                    edge.harmful += 1
                else:
                    edge.neutral += 1
                for skill, weight in trace.task.required_skills.items():
                    old = edge.skill_synergy.get(skill, 0.0)
                    signed_signal = (effect - 0.5) * 2.0 * weight
                    edge.skill_synergy[skill] = _ema(old, signed_signal, self.edge_lr)

    def _update_coalition(self, trace: EpisodeTrace) -> None:
        cid = trace.coalition_id
        coalition = self.coalitions.setdefault(
            cid,
            CoalitionMemory(coalition_id=cid, agent_ids=tuple(sorted(trace.selected_agents))),
        )
        coalition.uses += 1
        coalition.total_utility += trace.utility
        if trace.passed:
            coalition.successes += 1
        else:
            coalition.failures += 1
        coalition.recent_utilities.append(float(trace.utility))
        if len(coalition.recent_utilities) > 8:
            del coalition.recent_utilities[:-8]
        sig = trace.task.signature()
        coalition.signatures[sig] = coalition.signatures.get(sig, 0) + 1


def _ema(old: float, new: float, lr: float) -> float:
    return old * (1.0 - lr) + new * lr


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value
                    for key, value in row.items()
                }
            )

