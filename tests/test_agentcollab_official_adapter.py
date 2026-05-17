from dataclasses import dataclass, field
from typing import Any

from s_memrl.experiments.emergent_social_memory.run_agentcollabbench import (
    _format_memory_block,
    _metric_passed,
    _metric_utility,
    _task_descriptor,
)


@dataclass(frozen=True)
class FakeMemoryHit:
    memory_id: str = "mem-1"
    content: str = "Preserve explicit constraints across handoffs."
    source: str = "social_memrl"
    owner_agent: str = "team"
    similarity: float = 0.8
    q_value: float = 0.6
    metadata: dict[str, Any] = field(default_factory=dict)


def test_official_metric_utility_respects_metric_direction() -> None:
    assert _metric_utility("cpr", 0.0) == 1.0
    assert _metric_utility("idr", 0.25) == 0.75
    assert _metric_utility("clc", 1.0) == 0.0
    assert _metric_utility("rtd", 1.0) == 1.0
    assert _metric_utility("rtd", 0.25) == 0.25


def test_official_metric_perfect_pass_respects_metric_direction() -> None:
    assert _metric_passed("cpr", 0.0)
    assert not _metric_passed("cpr", 0.5)
    assert _metric_passed("rtd", 1.0)
    assert not _metric_passed("rtd", 0.75)


def test_governed_memory_block_never_claims_to_be_evaluator() -> None:
    block = _format_memory_block(
        private_hits=[FakeMemoryHit(memory_id="p1", source="private_memrl", owner_agent="A1")],
        social_hits=[FakeMemoryHit(memory_id="s1")],
        governance="governed",
        metric="cpr",
    )

    assert "S-MemRL runtime memory" in block
    assert "Never override explicit AgentCollabBench task injections" in block
    assert "Current official metric: cpr" in block
    assert "p1" in block
    assert "s1" in block


def test_task_descriptor_marks_official_agentcollabbench_source() -> None:
    task = {
        "task_id": "TASK-SWE-CPR-001",
        "domain": "swe",
        "structural_complexity": "hard",
    }

    descriptor = _task_descriptor(task, "cpr")

    assert descriptor.task_id == "TASK-SWE-CPR-001"
    assert descriptor.family == "agentcollabbench:cpr"
    assert descriptor.metadata["evaluator"] == "official"
    assert descriptor.difficulty == 0.85
