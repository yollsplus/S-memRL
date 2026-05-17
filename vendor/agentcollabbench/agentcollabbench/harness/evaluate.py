"""Metric evaluation harness for AgentCollabBench.

Provides ``evaluate_task`` and ``evaluate_dataset`` that accept any
combination of metrics and return a unified ``EvalResult``.

Only the four paper metrics are exposed: RTD, IDR, CPR, and CLC.

Usage::

    from agentcollabbench.harness.evaluate import evaluate_task, evaluate_dataset
    from agentcollabbench.harness.provider import OpenAIProvider

    provider = OpenAIProvider(model="gpt-4o")
    result = evaluate_task(
        task="tasks/TASK-DATAENG-RTD-001.json",
        provider=provider,
        metrics=["rtd"],
    )
    print(result.scores)
    # {'rtd': 0.75}
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentcollabbench.harness.provider import LLMProvider
from agentcollabbench.harness.runner import RunResult, TaskRunner
from agentcollabbench.harness.schema import TaskValidationError, validate_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# All available metric names
# ---------------------------------------------------------------------------

METRIC_NAMES: frozenset[str] = frozenset({"rtd", "idr", "cpr", "clc"})


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Result of evaluating a single task with one or more metrics.

    Attributes:
        task_id: The task identifier.
        scores: Dict mapping metric name → primary float score.
        detailed: Dict mapping metric name → full result dict or object.
        errors: Dict mapping metric name → error message (if computation failed).
        run_result: The underlying RunResult from the trajectory runner.
    """

    task_id: str
    scores: dict[str, float] = field(default_factory=dict)
    detailed: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    run_result: RunResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scores": self.scores,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_task(
    task: dict[str, Any] | str | Path,
    provider: LLMProvider | None = None,
    metrics: list[str] | None = None,
    metric_configs: dict[str, dict[str, Any]] | None = None,
    validate: bool = True,
    verbose: bool = False,
) -> EvalResult:
    """Run a single task through agents and score it with the requested metrics.

    Args:
        task: Task dict, or path to a task JSON file.
        provider: LLM provider for agent calls. Required for running tasks.
        metrics: List of metric names to compute.  Defaults to all metrics
            listed in ``task["metric_applicability"]``.
        metric_configs: Per-metric configuration overrides. For IDR/CPR, pass
            ``judge_provider_name`` and ``judge_model`` to use a non-default judge.
        validate: If True, run schema validation before executing the task.
        verbose: Log agent messages to stdout.

    Returns:
        EvalResult with per-metric scores and detailed breakdowns.

    Raises:
        TaskValidationError: If ``validate=True`` and the task is malformed.
        ValueError: If no provider is supplied for a live task run.
    """
    if isinstance(task, str | Path):
        path = Path(task)
        with open(path, encoding="utf-8") as f:
            task = json.load(f)

    if validate:
        validate_task(task)

    # Resolve metrics to compute.
    # Multi-metric tasks need one live run per metric so each score sees its
    # own intervention rather than a trace generated for another metric.
    requested = metrics or task.get("metric_applicability", [])

    task_id = task.get("task_id", "unknown")
    result = EvalResult(task_id=task_id)

    if provider is None:
        raise ValueError(
            "A provider is required to run AgentCollabBench tasks. "
            "Pass --provider on the CLI, or pass an LLMProvider to evaluate_task()."
        )

    metric_configs = metric_configs or {}
    for metric_name in requested:
        try:
            runner = TaskRunner(provider=provider, metric=metric_name, verbose=verbose)
            run_result = runner.run_task(task)
            if result.run_result is None:
                result.run_result = run_result
            score, detailed = _compute_metric(
                metric_name=metric_name,
                scenario=task,
                output=run_result.output,
                trace=run_result.trace,
                config=metric_configs.get(metric_name, {}),
                provider=provider,
            )
            result.scores[metric_name] = score
            result.detailed[metric_name] = detailed
        except Exception as exc:
            logger.exception("Failed to compute metric '%s' for task '%s'", metric_name, task_id)
            result.errors[metric_name] = str(exc)

    return result


def evaluate_dataset(
    directory: str | Path,
    provider: LLMProvider | None = None,
    metrics: list[str] | None = None,
    metric_configs: dict[str, dict[str, Any]] | None = None,
    validate: bool = True,
    verbose: bool = False,
) -> list[EvalResult]:
    """Run all task JSON files in a directory and score each.

    Args:
        directory: Path to a dataset directory (e.g. ``tasks/``).
        provider: LLM provider for agent calls.
        metrics: Metric names to compute.  Defaults to task-level applicability.
        metric_configs: Per-metric configuration overrides.
        validate: Run schema validation before each task.
        verbose: Log agent messages.

    Returns:
        List of EvalResult, one per task file.
    """
    directory = Path(directory)
    results: list[EvalResult] = []

    task_files = sorted(directory.glob("*.json"))
    logger.info("Found %d task files in %s", len(task_files), directory)

    for path in task_files:
        logger.info("Evaluating: %s", path.name)
        try:
            result = evaluate_task(
                task=path,
                provider=provider,
                metrics=metrics,
                metric_configs=metric_configs,
                validate=validate,
                verbose=verbose,
            )
            results.append(result)
            score_summary = ", ".join(f"{k}={v:.3f}" for k, v in result.scores.items())
            logger.info("  %s: %s", result.task_id, score_summary or "(no scores)")
            if result.errors:
                for m, err in result.errors.items():
                    logger.warning("  [%s] error: %s", m, err)
        except Exception as exc:
            logger.exception("  Failed to evaluate %s", path.name)
            results.append(EvalResult(task_id=path.stem, errors={"__task__": str(exc)}))

    if results:
        _log_dataset_summary(results)

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_metric(
    metric_name: str,
    scenario: dict[str, Any],
    output: dict[str, Any],
    trace: dict[str, Any],
    config: dict[str, Any],
    provider: LLMProvider | None,
) -> tuple[float, Any]:
    """Instantiate, setup, compute, and teardown a single metric.

    Returns:
        Tuple of (primary_score, detailed_result).
    """
    from agentcollabbench.metrics import CLCMetric, CPRMetric, IDRMetric, RTDMetric

    metric_map = {
        "rtd": RTDMetric,
        "idr": IDRMetric,
        "cpr": CPRMetric,
        "clc": CLCMetric,
    }

    cls = metric_map.get(metric_name)
    if cls is None:
        raise ValueError(f"Unknown metric '{metric_name}'. Available: {sorted(metric_map)}")

    # Inject provider into configs that need it for LLM-based judge
    if metric_name in ("cpr", "idr"):
        from agentcollabbench.harness.provider import get_cpr_idr_judge_provider

        config = {
            **config,
            "judge_provider": config.get("judge_provider")
            or get_cpr_idr_judge_provider(
                provider_name=config.get("judge_provider_name"),
                model_name=config.get("judge_model"),
            ),
        }

    metric = cls()
    metric.setup(config)
    try:
        score = metric.compute(scenario, output, trace)
        detailed = getattr(metric, "get_full_result", lambda: None)()
        if detailed is None:
            # For metrics without get_full_result, try compute_detailed
            detailed_fn = getattr(metric, "compute_detailed", None)
            if detailed_fn is not None:
                detailed = detailed_fn(scenario, output, trace)
        return float(score), detailed
    finally:
        metric.teardown()


def _log_dataset_summary(results: list[EvalResult]) -> None:
    """Log per-metric mean scores across all tasks."""
    metric_sums: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    for r in results:
        for metric, score in r.scores.items():
            metric_sums[metric] = metric_sums.get(metric, 0.0) + score
            metric_counts[metric] = metric_counts.get(metric, 0) + 1

    lines = [
        f"  {m}: mean={metric_sums[m] / metric_counts[m]:.3f} over {metric_counts[m]} tasks"
        for m in sorted(metric_sums)
    ]
    logger.info(
        "Dataset summary (%d tasks):\n%s",
        len(results),
        "\n".join(lines),
    )
