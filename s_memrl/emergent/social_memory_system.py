from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
import csv
import json
import time
import uuid

from .institutional_memory import InstitutionalMemory, categorize_failure, infer_protocol_note
from .memory_graph import SocialMemoryGraph
from .schema import EpisodeTrace, TaskDescriptor, coalition_id


MemoryTier = str


@dataclass(frozen=True)
class CollaborationEvent:
    """A typed social event that can build or update role-free memories."""

    event_type: str
    task: TaskDescriptor
    participants: tuple[str, ...]
    lead_agent: str = ""
    outcome: float = 0.0
    social_signal: float = 0.0
    verifier_note: str = ""
    notes: str = ""
    memory_ids: tuple[str, ...] = ()
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["task"] = self.task.to_dict()
        data["participants"] = list(self.participants)
        data["memory_ids"] = list(self.memory_ids)
        return data


@dataclass
class SocialMemoryItem:
    """Role-free analogue of MemRL memories with explicit S-MemRL metadata."""

    memory_id: str
    content: str
    owner_agent: str
    tier: MemoryTier = "private"
    memory_type: str = "episodic"
    task_signature: str = ""
    q_private: float = 0.0
    q_social: float = 0.0
    q_private_visits: int = 0
    q_social_visits: int = 0
    created_from_event: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def utility(self, social_lambda: float) -> float:
        lam = _clip01(social_lambda)
        return (1.0 - lam) * self.q_private + lam * self.q_social

    def visible_to(self, requester: str | None) -> bool:
        if self.tier == "quarantined":
            return False
        if self.tier == "shared":
            return True
        return bool(requester) and requester == self.owner_agent

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["utility_lambda_0_5"] = self.utility(0.5)
        data["s_memrl_memory_tier"] = self.tier
        data["s_memrl_owner_agent"] = self.owner_agent
        data["q_axes_version"] = "s_memrl.role_free.dual_q.v1"
        return data


@dataclass(frozen=True)
class RetrievedSocialMemory:
    memory_id: str
    content: str
    owner_agent: str
    tier: MemoryTier
    memory_type: str
    task_signature: str
    q_private: float
    q_social: float
    utility: float

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "owner_agent": self.owner_agent,
            "tier": self.tier,
            "memory_type": self.memory_type,
            "task_signature": self.task_signature,
            "q_private": round(self.q_private, 4),
            "q_social": round(self.q_social, 4),
            "utility": round(self.utility, 4),
        }


@dataclass(frozen=True)
class LifecycleDecision:
    memory_id: str
    action: str
    before_tier: MemoryTier
    after_tier: MemoryTier
    reason: str
    q_private: float
    q_social: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryLifecyclePolicy:
    """MemRL-aligned lifecycle thresholds for role-free social memories."""

    alpha_private: float = 0.3
    alpha_social: float = 0.3
    social_lambda: float = 0.5
    social_promote_threshold: float = 0.75
    social_promote_min_visits: int = 3
    social_demote_threshold: float = -0.4
    social_quarantine_threshold: float = -0.65
    social_quarantine_min_visits: int = 2
    retrieval_signature_bonus: float = 0.08


class SocialMemorySystem:
    """Build/Retrieve/Update/Lifecycle layer for role-free S-MemRL.

    This is the role-free counterpart to the vendored MemRL service:

    - Build: turn collaboration traces and repair incidents into memory items.
    - Retrieve: enforce private/shared visibility and rank by dual-Q utility.
    - Update: EMA-update q_private/q_social from private and team rewards.
    - Lifecycle: promote, demote, or quarantine memories from q_social evidence.

    The graph still learns agent, edge, and coalition competence. This class
    owns the textual/procedural memories and their social lifecycle.
    """

    def __init__(
        self,
        *,
        graph: SocialMemoryGraph,
        institution: InstitutionalMemory | None = None,
        policy: MemoryLifecyclePolicy | None = None,
    ) -> None:
        self.graph = graph
        self.institution = institution or InstitutionalMemory()
        self.policy = policy or MemoryLifecyclePolicy()
        self.memories: dict[str, SocialMemoryItem] = {}
        self.events: list[CollaborationEvent] = []
        self.decisions: list[LifecycleDecision] = []

    def add_memory(
        self,
        *,
        content: str,
        owner_agent: str,
        tier: MemoryTier = "private",
        memory_type: str = "episodic",
        task_signature: str = "",
        q_private: float = 0.0,
        q_social: float = 0.0,
        created_from_event: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> SocialMemoryItem:
        memory = SocialMemoryItem(
            memory_id=f"smem-{len(self.memories):06d}",
            content=content.strip(),
            owner_agent=owner_agent,
            tier=tier,
            memory_type=memory_type,
            task_signature=task_signature,
            q_private=float(q_private),
            q_social=float(q_social),
            created_from_event=created_from_event,
            metadata=dict(metadata or {}),
        )
        self.memories[memory.memory_id] = memory
        return memory

    def retrieve(
        self,
        task: TaskDescriptor,
        *,
        requester: str | None,
        limit: int = 5,
        social_lambda: float | None = None,
        include_quarantined: bool = False,
    ) -> list[RetrievedSocialMemory]:
        lam = self.policy.social_lambda if social_lambda is None else social_lambda
        rows: list[tuple[float, SocialMemoryItem]] = []
        signature = task.signature()
        for memory in self.memories.values():
            if not include_quarantined and not memory.visible_to(requester):
                continue
            if include_quarantined and memory.tier == "private" and memory.owner_agent != requester:
                continue
            score = memory.utility(lam)
            if memory.task_signature and memory.task_signature == signature:
                score += self.policy.retrieval_signature_bonus
            rows.append((score, memory))
        rows.sort(key=lambda row: (row[0], row[1].updated_at), reverse=True)
        return [
            RetrievedSocialMemory(
                memory_id=memory.memory_id,
                content=memory.content,
                owner_agent=memory.owner_agent,
                tier=memory.tier,
                memory_type=memory.memory_type,
                task_signature=memory.task_signature,
                q_private=memory.q_private,
                q_social=memory.q_social,
                utility=score,
            )
            for score, memory in rows[:limit]
        ]

    def remember_episode(
        self,
        trace: EpisodeTrace,
        *,
        verifier_note: str = "",
        retrieved_ids: Iterable[str] = (),
    ) -> list[LifecycleDecision]:
        self.graph.remember_episode(trace)
        event = CollaborationEvent(
            event_type="episode_pass" if trace.passed else "episode_fail",
            task=trace.task,
            participants=trace.selected_agents,
            lead_agent=trace.final_agent,
            outcome=1.0 if trace.passed else -0.35,
            social_signal=1.0 if trace.passed else -0.35,
            verifier_note=verifier_note,
            memory_ids=tuple(retrieved_ids),
            metadata={"coalition_id": trace.coalition_id, "variant": trace.variant},
        )
        decisions = self.observe_event(event)
        if trace.passed:
            self._build_success_memory(trace, event.event_id)
        else:
            self._build_failure_memory(trace, verifier_note, event.event_id)
        return decisions

    def observe_event(self, event: CollaborationEvent) -> list[LifecycleDecision]:
        self.events.append(event)
        decisions: list[LifecycleDecision] = []

        if event.memory_ids:
            decisions.extend(
                self.update_memory_values(
                    event.memory_ids,
                    r_private=event.outcome,
                    r_social=event.social_signal,
                    source=event.event_type,
                )
            )

        if event.event_type in {"one_shot_failure", "episode_fail"}:
            self.institution.record_one_shot_failure(
                task=event.task,
                verifier_note=event.verifier_note,
                failed_team=event.participants,
                failed_final_agent=event.lead_agent,
                phase=event.event_type,
            )
        elif event.event_type in {"repair_attempt", "repair_success", "repair_failure"}:
            self.institution.record_repair_attempt(
                task=event.task,
                previous_verifier_note=str(event.metadata.get("previous_verifier_note", "")),
                repair_verifier_note=event.verifier_note,
                repair_team=event.participants,
                final_agent=event.lead_agent,
                passed=event.outcome > 0,
                repair_notes=event.notes,
            )

        return decisions

    def update_memory_values(
        self,
        memory_ids: Iterable[str],
        *,
        r_private: float | None,
        r_social: float | None,
        source: str = "social_credit",
    ) -> list[LifecycleDecision]:
        decisions: list[LifecycleDecision] = []
        for memory_id in dict.fromkeys(str(mid) for mid in memory_ids if mid):
            memory = self.memories.get(memory_id)
            if memory is None:
                continue
            if r_private is not None:
                memory.q_private = _ema(memory.q_private, float(r_private), self.policy.alpha_private)
                memory.q_private_visits += 1
            if r_social is not None:
                memory.q_social = _ema(memory.q_social, float(r_social), self.policy.alpha_social)
                memory.q_social_visits += 1
            memory.updated_at = time.time()
            memory.metadata["last_update_source"] = source
            decision = self._apply_lifecycle(memory)
            if decision.action != "none":
                decisions.append(decision)
                self.decisions.append(decision)
        return decisions

    def institutional_advice(
        self,
        *,
        task: TaskDescriptor,
        verifier_note: str,
        current_failed_team: Iterable[str] = (),
        current_failed_final_agent: str = "",
    ):
        return self.institution.advice(
            task=task,
            verifier_note=verifier_note,
            current_failed_team=current_failed_team,
            current_failed_final_agent=current_failed_final_agent,
        )

    def export(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "social_memories.json", [m.to_dict() for m in self.memories.values()])
        _write_json(output_dir / "collaboration_events.json", [e.to_dict() for e in self.events])
        _write_json(output_dir / "lifecycle_decisions.json", [d.to_dict() for d in self.decisions])
        _write_json(output_dir / "summary.json", self.summary())
        _write_csv(output_dir / "social_memories.csv", [m.to_dict() for m in self.memories.values()])
        self.graph.export(output_dir / "graph")
        self.institution.export(output_dir / "institutional_memory")

    def summary(self) -> dict[str, Any]:
        tiers: dict[str, int] = {}
        memory_types: dict[str, int] = {}
        for memory in self.memories.values():
            tiers[memory.tier] = tiers.get(memory.tier, 0) + 1
            memory_types[memory.memory_type] = memory_types.get(memory.memory_type, 0) + 1
        actions: dict[str, int] = {}
        for decision in self.decisions:
            actions[decision.action] = actions.get(decision.action, 0) + 1
        return {
            "memory_count": len(self.memories),
            "event_count": len(self.events),
            "tiers": tiers,
            "memory_types": memory_types,
            "lifecycle_actions": actions,
            "graph": self.graph.snapshot().to_dict(),
            "institutional": {
                "incident_count": len(self.institution.incidents),
                "protocol_count": len(self.institution.protocols),
                "transactive_agent_count": len(self.institution.transactive),
            },
        }

    def _apply_lifecycle(self, memory: SocialMemoryItem) -> LifecycleDecision:
        before = memory.tier
        action = "none"
        reason = ""
        if (
            memory.tier == "private"
            and memory.q_social_visits >= self.policy.social_promote_min_visits
            and memory.q_social >= self.policy.social_promote_threshold
        ):
            memory.tier = "shared"
            action = "promote"
            reason = "q_social_threshold"
        elif (
            memory.tier == "shared"
            and memory.owner_agent not in {"", "global"}
            and memory.q_social <= self.policy.social_demote_threshold
        ):
            memory.tier = "private"
            action = "demote"
            reason = "q_social_threshold"
        if (
            memory.q_social_visits >= self.policy.social_quarantine_min_visits
            and memory.q_social <= self.policy.social_quarantine_threshold
        ):
            memory.tier = "quarantined"
            action = "quarantine"
            reason = "harmful_social_reward"
        memory.updated_at = time.time()
        return LifecycleDecision(
            memory_id=memory.memory_id,
            action=action,
            before_tier=before,
            after_tier=memory.tier,
            reason=reason,
            q_private=memory.q_private,
            q_social=memory.q_social,
        )

    def _build_success_memory(self, trace: EpisodeTrace, event_id: str) -> None:
        note = (
            f"For task signature {trace.task.signature()}, coalition {coalition_id(trace.selected_agents)} "
            f"succeeded with {trace.final_agent} as final synthesizer. Reuse this as a social "
            "coordination pattern, not as task-specific code."
        )
        self.add_memory(
            content=note,
            owner_agent=trace.final_agent,
            tier="private",
            memory_type="transactive_success",
            task_signature=trace.task.signature(),
            q_private=0.65,
            q_social=0.35,
            created_from_event=event_id,
            metadata={"source": "successful_episode", "coalition_id": trace.coalition_id},
        )

    def _build_failure_memory(self, trace: EpisodeTrace, verifier_note: str, event_id: str) -> None:
        failure_type = categorize_failure(verifier_note)
        note = (
            f"For task signature {trace.task.signature()}, {trace.final_agent} led a failed answer "
            f"with failure type {failure_type}. Before taking final authority again, check: "
            f"{infer_protocol_note(verifier_note)}"
        )
        self.add_memory(
            content=note,
            owner_agent=trace.final_agent,
            tier="private",
            memory_type="failure_reflection",
            task_signature=trace.task.signature(),
            q_private=0.2,
            q_social=-0.1,
            created_from_event=event_id,
            metadata={
                "source": "failed_episode",
                "coalition_id": trace.coalition_id,
                "failure_type": failure_type,
            },
        )


def _ema(old: float, new: float, lr: float) -> float:
    return old * (1.0 - lr) + new * lr


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
