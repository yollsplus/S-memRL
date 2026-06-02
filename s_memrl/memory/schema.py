from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


MemoryTier = Literal["PRIVATE", "SHARED"]
VALID_MEMORY_TIERS = {"PRIVATE", "SHARED"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MemoryItem:
    memory_id: str
    role: str
    intent: str
    experience: str
    procedural: str = ""
    q_private: float = 0.0
    q_social: float = 0.0
    memory_type: str = "episodic"
    tier: MemoryTier = "PRIVATE"
    source_task_id: str | None = None
    source_agent_id: str | None = None
    tags: list[str] = field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None
    visits: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.memory_id.strip():
            raise ValueError("memory_id cannot be empty")
        if not self.role.strip():
            raise ValueError("role cannot be empty")
        if not self.intent.strip():
            raise ValueError("intent cannot be empty")
        if not self.experience.strip():
            raise ValueError("experience cannot be empty")
        if self.tier not in VALID_MEMORY_TIERS:
            raise ValueError(f"Invalid memory tier: {self.tier}")
        self.q_private = float(self.q_private)
        self.q_social = float(self.q_social)
        self.visits = int(self.visits)
        if self.visits < 0:
            raise ValueError("visits cannot be negative")
        if self.created_at is None:
            self.created_at = utc_now_iso()
        if self.updated_at is None:
            self.updated_at = self.created_at
        self.tags = [str(tag) for tag in self.tags]
        self.metadata = dict(self.metadata)

    def is_visible_to(self, role: str) -> bool:
        return self.tier == "SHARED" or self.role == role

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        return cls(**data)


@dataclass(frozen=True)
class ScoredMemory:
    item: MemoryItem
    similarity: float
    utility: float
    score: float

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.item.memory_id,
            "role": self.item.role,
            "tier": self.item.tier,
            "q_private": self.item.q_private,
            "q_social": self.item.q_social,
            "similarity": self.similarity,
            "utility": self.utility,
            "score": self.score,
        }


@dataclass
class RetrievalRecord:
    task_id: str
    episode_id: str
    turn_id: int
    agent_id: str
    role: str
    query: str
    social_lambda: float
    selected_memory_ids: list[str]
    candidate_scores: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

