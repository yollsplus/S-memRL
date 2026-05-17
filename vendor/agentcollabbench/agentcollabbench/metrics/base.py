"""Base classes for metric plugins."""

from abc import ABC, abstractmethod
from typing import Any


class MetricPlugin(ABC):
    """Abstract base class for all metric plugins.

    All metrics in AgentCollabBench must inherit from this class and implement
    the required methods. The plugin system allows for extensible metric
    computation across different evaluation scenarios.

    Attributes:
        name: The unique name identifier for this metric
        description: Human-readable description of what this metric measures
        version: Version string for the metric implementation
    """

    def __init__(
        self, name: str | None = None, description: str | None = None, version: str = "1.0.0"
    ):
        """Initialize the metric plugin.

        Args:
            name: Optional name override. If not provided, uses class name.
            description: Optional description of the metric.
            version: Version string for this metric implementation.
        """
        self._name = name or self.__class__.__name__
        self.description = description or f"Metric: {self._name}"
        self.version = version

    @abstractmethod
    def compute(
        self, scenario: dict[str, Any], output: dict[str, Any], trace: dict[str, Any]
    ) -> float:
        """Compute the metric value for a given scenario execution.

        Args:
            scenario: The evaluation scenario definition containing:
                - scenario_id: Unique identifier
                - domain: Domain type (e.g., "question_answering")
                - initial_context: Starting context for the scenario
                - ground_truth: Expected results for validation
            output: The agent system output containing:
                - result: The final output from agents
                - intermediate_steps: List of intermediate agent actions
            trace: Execution trace containing:
                - handoffs: List of inter-agent handoffs
                - api_calls: List of API invocations with costs/tokens
                - timestamps: Timing information
                - errors: Any errors encountered during execution

        Returns:
            The computed metric value as a float. Interpretation depends
            on the specific metric (higher may be better or vice versa).
        """
        pass

    @abstractmethod
    def name(self) -> str:
        """Return the unique name of this metric.

        Returns:
            String identifier for this metric.
        """
        return self._name

    @abstractmethod
    def setup(self, config: dict[str, Any] | None = None) -> None:
        """Optional setup hook called before metric computation.

        Override this method to perform initialization, load models,
        or configure resources needed for metric computation.

        Args:
            config: Optional configuration dictionary for the metric.
        """
        pass

    @abstractmethod
    def teardown(self) -> None:
        """Optional teardown hook called after metric computation.

        Override this method to clean up resources, close connections,
        or perform finalization tasks.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name()}', version='{self.version}')"
