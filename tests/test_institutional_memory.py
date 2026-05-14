from __future__ import annotations

from pathlib import Path

from s_memrl.emergent.institutional_memory import InstitutionalMemory, categorize_failure
from s_memrl.emergent.schema import TaskDescriptor


def _task(task_id: str = "BigCodeBench/41") -> TaskDescriptor:
    return TaskDescriptor(
        task_id=task_id,
        family="plotting_api",
        required_skills={"api": 0.5, "spec": 0.3, "repair": 0.2},
        difficulty=0.6,
        novelty=0.3,
    )


def test_categorize_failure_contracts() -> None:
    assert categorize_failure("empty_code") == "empty_code"
    assert categorize_failure("SyntaxError: invalid syntax") == "syntax_error"
    assert categorize_failure("Hard timeout after 45s") == "timeout"
    assert categorize_failure("No module named 'nltk'") == "missing_module"
    assert categorize_failure("AssertionError: dtype('O') != 'datetime64[ns]'") == "dtype_contract"
    assert categorize_failure("'Row Skewness Distribution' != 'Distribution of Skewness'") == "plot_contract"
    assert categorize_failure("AssertionError: Tuples differ: (3, 4) != (3, 1)") == "shape_contract"
    assert categorize_failure("AssertionError: ValueError not raised") == "exception_contract"


def test_institutional_advice_avoids_failed_authority_and_prefers_rescuer(tmp_path: Path) -> None:
    memory = InstitutionalMemory()
    task = _task()
    shape_failure = "AssertionError: Tuples differ: (3, 4) != (3, 1)"
    title_failure = "'Row Skewness Distribution' != 'Distribution of Skewness'"

    memory.record_one_shot_failure(
        task=task,
        verifier_note=shape_failure,
        failed_team=("agent-01", "agent-02", "agent-06"),
        failed_final_agent="agent-06",
    )

    first_advice = memory.advice(
        task=task,
        verifier_note=shape_failure,
        current_failed_team=("agent-01", "agent-02", "agent-06"),
        current_failed_final_agent="agent-06",
    )

    assert first_advice.failure_type == "shape_contract"
    assert "agent-06" in first_advice.avoid_final_agents
    assert {"agent-01", "agent-02", "agent-06"} in first_advice.avoid_agent_sets
    assert first_advice.preferred_final_agents == []

    memory.record_repair_attempt(
        task=task,
        previous_verifier_note=shape_failure,
        repair_verifier_note="PASS",
        repair_team=("agent-02", "agent-04", "agent-06"),
        final_agent="agent-04",
        passed=True,
        repair_notes="Return only the Skewness column, not the original columns.",
    )

    second_task = _task("BigCodeBench/99")
    second_advice = memory.advice(
        task=second_task,
        verifier_note=title_failure,
        current_failed_team=("agent-00", "agent-02", "agent-06"),
        current_failed_final_agent="agent-00",
    )

    assert second_advice.failure_type == "plot_contract"
    assert "agent-00" in second_advice.avoid_final_agents
    assert "agent-04" in second_advice.preferred_final_agents
    assert any("Skewness" in note for note in second_advice.protocol_guidance)

    memory.export(tmp_path)
    assert (tmp_path / "incidents.json").exists()
    assert (tmp_path / "protocols.json").exists()
    assert (tmp_path / "transactive_agents.json").exists()
