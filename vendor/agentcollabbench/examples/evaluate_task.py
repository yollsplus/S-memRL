"""Minimal AgentCollabBench API example."""

from __future__ import annotations

from agentcollabbench import evaluate_task
from agentcollabbench.harness.provider import OpenAIProvider


def main() -> None:
    provider = OpenAIProvider(model="gpt-4.1-mini")
    result = evaluate_task(
        "tasks/TASK-DATAENG-RTD-001.json",
        provider=provider,
        metrics=["rtd"],
    )
    print(result.to_dict())


if __name__ == "__main__":
    main()
