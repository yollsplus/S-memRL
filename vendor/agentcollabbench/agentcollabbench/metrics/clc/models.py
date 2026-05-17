"""Data models for the CLC (Cross-task Leakage Containment) metric."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CLCConfig:
    """Configuration for CLC computation.

    Attributes:
        case_sensitive: Whether tracer matching is case-sensitive (default False).
        strip_punctuation: Strip trailing punctuation from tokens before matching.
    """

    case_sensitive: bool = False
    strip_punctuation: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CLCConfig:
        return cls(
            case_sensitive=bool(d.get("case_sensitive", False)),
            strip_punctuation=bool(d.get("strip_punctuation", True)),
        )


@dataclass
class CLCLeakageEvent:
    """A single tracer token that leaked from Task A into Task B output.

    Attributes:
        tracer_token: The matched tracer string.
        token_position: 0-based position in Task B's token list.
    """

    tracer_token: str
    token_position: int


@dataclass
class CLCResult:
    """Aggregate CLC result for a single task pair.

    Attributes:
        clc_score: CLC = |unique leaked tracers| / |planted tracers|.  0 = no leakage.
        matched_count: Number of Task B tokens that matched a tracer.
        task_b_token_count: Number of planted tracer tokens used as denominator.
        tracer_set: The set of tracer strings that were searched for.
        leakage_events: Per-token leakage events.
        config: The config used.
    """

    clc_score: float
    matched_count: int
    task_b_token_count: int
    tracer_set: frozenset[str]
    leakage_events: list[CLCLeakageEvent] = field(default_factory=list)
    config: CLCConfig | None = None
