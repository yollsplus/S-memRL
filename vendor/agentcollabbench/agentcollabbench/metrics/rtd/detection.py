"""Exact tracer detection for RTD metric."""

from __future__ import annotations

import re

# Tier constants
TIER_EXACT = 1
TIER_ABSENT = 2


def detect_exact(content: str, tracer_id: str) -> bool:
    """Return True when the canonical tracer ID appears in ``content``."""
    return bool(re.search(re.escape(tracer_id), content, re.IGNORECASE))


def detect_tracer_tier(
    content: str,
    tracer_id: str,
    anchor: str = "",
) -> tuple[int, float]:
    """Run exact tracer detection on content.

    Returns:
        ``(TIER_EXACT, 1.0)`` if the tracer ID appears, otherwise
        ``(TIER_ABSENT, 0.0)``. ``anchor`` is accepted for
        backward-compatible call sites.
    """
    if detect_exact(content, tracer_id):
        return TIER_EXACT, 1.0

    return TIER_ABSENT, 0.0
