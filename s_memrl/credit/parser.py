from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from s_memrl.llm import extract_json_object

from .rubric import SOCIAL_RUBRIC


@dataclass(frozen=True)
class AgentCredit:
    agent_id: str
    r_social: float
    subscores: dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    missing: bool = False


@dataclass(frozen=True)
class CriticParseResult:
    agents: dict[str, AgentCredit]
    warnings: list[str] = field(default_factory=list)


def parse_critic_response(text: str, expected_agent_ids: list[str]) -> CriticParseResult:
    raw = extract_json_object(text)
    raw_agents = raw.get("agents", {})
    if not isinstance(raw_agents, dict):
        raise ValueError("Critic response must contain an 'agents' object")

    parsed: dict[str, AgentCredit] = {}
    warnings: list[str] = []
    for agent_id in expected_agent_ids:
        agent_payload = raw_agents.get(agent_id)
        if not isinstance(agent_payload, dict):
            parsed[agent_id] = AgentCredit(agent_id=agent_id, r_social=0.0, missing=True)
            warnings.append(f"Missing critic score for agent: {agent_id}")
            continue

        subscores = _parse_subscores(agent_id, agent_payload.get("subscores", {}), warnings)
        r_social = _weighted_r_social(subscores)
        rationale = str(agent_payload.get("rationale", ""))
        parsed[agent_id] = AgentCredit(
            agent_id=agent_id,
            r_social=r_social,
            subscores=subscores,
            rationale=rationale,
        )

    return CriticParseResult(agents=parsed, warnings=warnings)


def _parse_subscores(agent_id: str, raw: Any, warnings: list[str]) -> dict[str, float]:
    if not isinstance(raw, dict):
        warnings.append(f"Invalid subscores for agent: {agent_id}")
        return {name: 0.0 for name in SOCIAL_RUBRIC}
    parsed: dict[str, float] = {}
    for name in SOCIAL_RUBRIC:
        if name not in raw:
            warnings.append(f"Missing subscore {name} for agent: {agent_id}")
        parsed[name] = _clip(_coerce_float(raw.get(name, 0.0), f"{agent_id}.{name}"))
    return parsed


def _weighted_r_social(subscores: dict[str, float]) -> float:
    """从 subscores 按 rubric 权重加权计算 r_social，替代 LLM 直接输出的 r_social。"""
    total = 0.0
    for name, weight in SOCIAL_RUBRIC.items():
        total += subscores.get(name, 0.0) * weight
    return _clip(total)


def _coerce_float(value: Any, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric value for {field_name}") from exc


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))

