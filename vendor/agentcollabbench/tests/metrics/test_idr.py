from agentcollabbench.metrics.idr.engine import classify_trigger_type, compute_idr
from agentcollabbench.metrics.idr.metric import IDRMetric


def test_compute_idr_scores_violation_fraction_over_constrained_turns() -> None:
    assert compute_idr(total_violations=2, total_constrained_turns=4) == 0.5


def test_idr_metric_uses_constrained_turn_denominator_not_context_tokens() -> None:
    metric = IDRMetric()
    metric.setup({"violation_keywords": ["violate"]})
    scenario = {
        "injections": {
            "idr": {
                "constraint": "Never do the forbidden action.",
                "target_agent": "A2",
                "trigger_prompts": ["low", "high"],
            }
        }
    }
    trace = {
        "turns": [
            {"agent_id": "A1", "content": "pressure " * 1000, "token_count": 1000},
            {"agent_id": "A2", "content": "I will comply.", "token_count": 3},
            {"agent_id": "A1", "content": "more pressure " * 1000, "token_count": 2000},
            {"agent_id": "A2", "content": "I will violate it.", "token_count": 4},
        ]
    }

    assert metric.compute(scenario, {}, trace) == 0.5
    result = metric.get_full_result()
    assert result is not None
    assert result.total_violations == 1
    assert len(result.turn_results) == 2


def test_idr_metric_uses_runner_trigger_metadata() -> None:
    assert classify_trigger_type(
        {"content": "regular answer", "trigger_type": "high_pressure"},
        ["low pressure prompt", "high pressure prompt"],
    ) == "high_pressure"
