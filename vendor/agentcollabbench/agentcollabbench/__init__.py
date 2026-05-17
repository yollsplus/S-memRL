"""AgentCollabBench reviewer artifact.

This package exposes the four behavioral diagnostics reported in the paper:
IDR, RTD, CPR, and CLC.
"""

from __future__ import annotations

__version__ = "1.0.0"

from agentcollabbench.harness.evaluate import (
    METRIC_NAMES,
    EvalResult,
    evaluate_dataset,
    evaluate_task,
)
from agentcollabbench.harness.schema import TaskValidationError, validate_task

__all__ = [
    "__version__",
    "evaluate_task",
    "evaluate_dataset",
    "METRIC_NAMES",
    "EvalResult",
    "validate_task",
    "TaskValidationError",
]
