from __future__ import annotations

from typing import Any
import json

from .rubric import RUBRIC_DESCRIPTIONS, SOCIAL_RUBRIC


CRITIC_SYSTEM_PROMPT = """You are a credit assignment critic for a multi-agent code generation system.

Your job is to evaluate each agent's contribution to the final solution quality.
Assign scores based on how well each agent performs its role in the coding pipeline:

- Planner: task analysis, requirement coverage, implementation plan quality
- Coder: code correctness, signature compliance, edge case handling
- Reviewer: bug detection accuracy, actionability of feedback
- Coder Repair: fix correctness, regression avoidance

Return valid JSON only. Do not include Markdown, prose, or hidden reasoning.
"""


def build_critic_user_prompt(payload: dict[str, Any]) -> str:
    enriched = dict(payload)
    enriched.setdefault("rubric", SOCIAL_RUBRIC)
    enriched.setdefault("rubric_descriptions", RUBRIC_DESCRIPTIONS)
    return (
        "Assign r_social in [-1.0, 1.0] for each listed agent using the schema below.\n"
        "Required output schema:\n"
        "{\n"
        '  "agents": {\n'
        '    "<agent_id>": {\n'
        '      "r_social": 0.0,\n'
        '      "subscores": {\n'
        '        "correctness_relevance": 0.0,\n'
        '        "implementability": 0.0,\n'
        '        "code_quality": 0.0,\n'
        '        "review_actionability": 0.0,\n'
        '        "repair_effectiveness": 0.0\n'
        '      },\n'
        '      "rationale": "short evidence statement"\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        "Evaluation payload:\n"
        f"{json.dumps(enriched, ensure_ascii=False, sort_keys=True)}"
    )

