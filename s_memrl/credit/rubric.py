from __future__ import annotations

SOCIAL_RUBRIC: dict[str, float] = {
    "correctness_relevance": 0.30,
    "implementability": 0.25,
    "code_quality": 0.20,
    "review_actionability": 0.15,
    "repair_effectiveness": 0.10,
}


RUBRIC_DESCRIPTIONS: dict[str, str] = {
    "correctness_relevance": (
        "Planner output accurately reflects the task requirements, constraints, "
        "edge cases, and expected behavior. Does not miss or misinterpret the spec."
    ),
    "implementability": (
        "Planner output is concrete enough for the Coder to directly implement. "
        "Includes required function signature, imports, data structures, and logic flow."
    ),
    "code_quality": (
        "Coder code is syntactically correct, follows Python best practices, "
        "and preserves the exact function signature, return type, and exception behavior."
    ),
    "review_actionability": (
        "Reviewer feedback pinpoints specific functional bugs with actionable fix "
        "suggestions, rather than vague style comments or false positives."
    ),
    "repair_effectiveness": (
        "Coder Repair correctly addresses the Reviewer's feedback without "
        "introducing new bugs or breaking working functionality."
    ),
}


def validate_rubric(rubric: dict[str, float] = SOCIAL_RUBRIC) -> None:
    total = sum(rubric.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Rubric weights must sum to 1.0, got {total}")
    for name, weight in rubric.items():
        if weight < 0:
            raise ValueError(f"Rubric weight cannot be negative: {name}")

