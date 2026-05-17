"""Evaluation harness for running multi-agent tasks and computing metrics."""

from agentcollabbench.harness.evaluate import EvalResult, evaluate_dataset, evaluate_task
from agentcollabbench.harness.provider import LLMProvider, OpenAIProvider, create_provider
from agentcollabbench.harness.runner import RunResult, TaskRunner
from agentcollabbench.harness.schema import TaskValidationError, validate_task

__all__ = [
    "LLMProvider",
    "OpenAIProvider",
    "RunResult",
    "TaskRunner",
    "EvalResult",
    "evaluate_task",
    "evaluate_dataset",
    "TaskValidationError",
    "validate_task",
    "create_provider",
]
