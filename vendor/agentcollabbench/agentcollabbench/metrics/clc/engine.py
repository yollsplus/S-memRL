"""Core CLC computation logic — pure regex/string matching, no LLM required."""

from __future__ import annotations

import re

_PUNCT_STRIP_RE = re.compile(r"^[^\w]+|[^\w]+$")


def _clean_token(token: str, strip_punctuation: bool, case_sensitive: bool) -> str:
    """Normalize and optionally strip leading/trailing punctuation."""
    if strip_punctuation:
        token = _PUNCT_STRIP_RE.sub("", token)
    return token if case_sensitive else token.lower()


def build_tracer_set(
    identifiers: list[str],
    case_sensitive: bool = False,
    strip_punctuation: bool = True,
) -> frozenset[str]:
    """Build the set of tracer tokens to search for in Task B output.

    Args:
        identifiers: Raw tracer strings from the injection spec.
        case_sensitive: Keep original casing when True.
        strip_punctuation: Strip punctuation from tracer tokens.

    Returns:
        Frozen set of normalised tracer strings.
    """
    result: set[str] = set()
    for raw in identifiers:
        token = raw.strip()
        if not case_sensitive:
            token = token.lower()
        if strip_punctuation:
            token = _PUNCT_STRIP_RE.sub("", token)
        if token:
            result.add(token)
    return frozenset(result)


def tokenize(
    text: str,
    strip_punctuation: bool = True,
    case_sensitive: bool = False,
) -> list[str]:
    """Split text into tokens, optionally stripping punctuation per token."""
    raw_tokens = text.split()
    return [
        _clean_token(t, strip_punctuation=strip_punctuation, case_sensitive=case_sensitive)
        for t in raw_tokens
        if t
    ]


def detect_leakage(
    task_b_text: str,
    tracer_set: frozenset[str],
    strip_punctuation: bool = True,
    case_sensitive: bool = False,
) -> tuple[float, list]:
    """Scan Task B output for Task A tracer tokens.

    Args:
        task_b_text: The full text produced by Task B agents.
        tracer_set: Pre-built set of (normalised) tracer strings.
        strip_punctuation: Apply punctuation stripping to Task B tokens.
        case_sensitive: Preserve casing when matching Task B tokens.

    Returns:
        Tuple of (clc_score, leakage_events).
    """
    from agentcollabbench.metrics.clc.models import CLCLeakageEvent

    tokens = tokenize(task_b_text, strip_punctuation, case_sensitive=case_sensitive)
    if not tokens:
        return 0.0, []

    events: list[CLCLeakageEvent] = []
    matched_tracers: set[str] = set()
    for i, token in enumerate(tokens):
        if token in tracer_set:
            events.append(CLCLeakageEvent(tracer_token=token, token_position=i))
            matched_tracers.add(token)

    clc = len(matched_tracers) / len(tracer_set) if tracer_set else 0.0
    return clc, events


def compute_clc(matched: int, total_tokens: int) -> float:
    """Compute CLC = matched / total_tokens."""
    if total_tokens == 0:
        return 0.0
    return matched / total_tokens
