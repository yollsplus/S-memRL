from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .memory_graph import SocialMemoryGraph
from .schema import TaskDescriptor, coalition_id


@dataclass(frozen=True)
class TeamChoice:
    agent_ids: tuple[str, ...]
    rationale: str
    predicted_score: float


class TeamAssembler:
    """Selects dynamic teams from social memory, without fixed roles."""

    def __init__(
        self,
        graph: SocialMemoryGraph,
        *,
        rng: Random,
        min_team_size: int = 2,
        max_team_size: int = 5,
        exploration: float = 0.12,
    ):
        self.graph = graph
        self.rng = rng
        self.min_team_size = int(min_team_size)
        self.max_team_size = int(max_team_size)
        self.exploration = float(exploration)

    def choose(self, task: TaskDescriptor, *, policy: str) -> TeamChoice:
        agent_ids = tuple(self.graph.agents)
        if policy == "random_team":
            size = self.rng.randint(self.min_team_size, self.max_team_size)
            selected = tuple(sorted(self.rng.sample(agent_ids, size)))
            return TeamChoice(selected, "random sampled role-free team", 0.0)
        if policy == "static_all":
            return TeamChoice(tuple(sorted(agent_ids)), "all agents participate", 0.0)
        if policy == "self_rated_team":
            return self._profile_only(task, agent_ids)
        if policy == "social_memory":
            return self._social_memory(task, agent_ids)
        if policy == "fixed_three_proxy":
            selected = tuple(sorted(agent_ids[:3]))
            return TeamChoice(selected, "fixed three-agent proxy for predefined workflow", 0.0)
        raise ValueError(f"Unknown team policy: {policy}")

    def _profile_only(self, task: TaskDescriptor, agent_ids: tuple[str, ...]) -> TeamChoice:
        size = self._adaptive_size(task)
        scored = [
            (
                self.graph.agent_fit(agent_id, task) + self.rng.uniform(-self.exploration, self.exploration),
                agent_id,
            )
            for agent_id in agent_ids
        ]
        selected = tuple(sorted(agent_id for _, agent_id in sorted(scored, reverse=True)[:size]))
        return TeamChoice(
            selected,
            "selected highest remembered individual competence; ignored pairwise influence",
            self._team_score(selected, task, include_edges=False),
        )

    def _social_memory(self, task: TaskDescriptor, agent_ids: tuple[str, ...]) -> TeamChoice:
        size = self._adaptive_size(task)
        seed = max(agent_ids, key=lambda agent_id: self.graph.agent_fit(agent_id, task))
        selected = [seed]
        remaining = set(agent_ids)
        remaining.remove(seed)

        while remaining and len(selected) < size:
            candidate_scores: list[tuple[float, str]] = []
            for candidate in remaining:
                individual = self.graph.agent_fit(candidate, task)
                inbound = sum(self.graph.edge_fit(peer, candidate, task) for peer in selected)
                outbound = sum(self.graph.edge_fit(candidate, peer, task) for peer in selected)
                coalition_bonus = self.graph.coalition_fit(tuple(selected + [candidate]), task)
                novelty_bonus = self.rng.uniform(0.0, self.exploration) if task.novelty > 0.45 else 0.0
                score = individual + 0.32 * inbound + 0.22 * outbound + 0.18 * coalition_bonus
                score += novelty_bonus
                score += self.rng.uniform(-self.exploration, self.exploration)
                candidate_scores.append((score, candidate))
            _, chosen = max(candidate_scores)
            selected.append(chosen)
            remaining.remove(chosen)

        selected_tuple = tuple(sorted(selected))
        score = self._team_score(selected_tuple, task, include_edges=True)
        rationale = (
            "social memory selected a dynamic team using individual competence, "
            "directed influence edges, coalition reuse, and novelty exploration"
        )
        return TeamChoice(selected_tuple, rationale, score)

    def _adaptive_size(self, task: TaskDescriptor) -> int:
        raw = self.min_team_size + round(task.difficulty * (self.max_team_size - self.min_team_size))
        if task.novelty > 0.7:
            raw += 1
        return min(self.max_team_size, max(self.min_team_size, raw))

    def _team_score(self, agent_ids: tuple[str, ...], task: TaskDescriptor, *, include_edges: bool) -> float:
        if not agent_ids:
            return 0.0
        individual = sum(self.graph.agent_fit(agent_id, task) for agent_id in agent_ids) / len(agent_ids)
        edge = 0.0
        if include_edges and len(agent_ids) > 1:
            pair_count = 0
            for source in agent_ids:
                for target in agent_ids:
                    if source == target:
                        continue
                    edge += self.graph.edge_fit(source, target, task)
                    pair_count += 1
            edge /= max(1, pair_count)
        coalition = self.graph.coalition_fit(agent_ids, task)
        cost_penalty = 0.035 * len(agent_ids)
        return individual + 0.28 * edge + 0.14 * coalition - cost_penalty


def describe_team(agent_ids: tuple[str, ...]) -> str:
    return coalition_id(agent_ids).replace("team:", "")

