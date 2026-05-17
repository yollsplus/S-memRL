"""Plugin registration system for metrics."""

from typing import Optional

from agentcollabbench.metrics.base import MetricPlugin


class MetricRegistry:
    """Registry for managing metric plugin registration and discovery.

    This class implements the registry pattern to allow dynamic discovery
    and instantiation of metric plugins. Metrics can be registered using
    the @register_metric decorator or manually via register().

    Example:
        >>> registry = MetricRegistry()
        >>> @register_metric("my_metric")
        >>> class MyMetric(MetricPlugin):
        ...     def compute(self, scenario, output, trace):
        ...         return 0.95
        ...     def name(self):
        ...         return "my_metric"
        >>> metric = registry.get("my_metric")
    """

    _instance: Optional["MetricRegistry"] = None
    _metrics: dict[str, type[MetricPlugin]] = {}
    _metadata: dict[str, dict[str, any]] = {}

    def __new__(cls):
        """Singleton pattern to ensure single registry instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(
        self,
        metric_class: type[MetricPlugin],
        name: str | None = None,
        metadata: dict[str, any] | None = None,
    ) -> None:
        """Register a metric plugin class.

        Args:
            metric_class: The MetricPlugin subclass to register.
            name: Optional name override. If not provided, uses class name.
            metadata: Optional metadata dictionary (description, tags, etc.).

        Raises:
            ValueError: If metric_class is not a subclass of MetricPlugin.
            ValueError: If a metric with the same name is already registered.
        """
        if not issubclass(metric_class, MetricPlugin):
            raise ValueError(f"Metric class {metric_class} must inherit from MetricPlugin")

        metric_name = name or metric_class.__name__

        if metric_name in self._metrics:
            raise ValueError(
                f"Metric '{metric_name}' is already registered. "
                f"Use a different name or unregister first."
            )

        self._metrics[metric_name] = metric_class
        self._metadata[metric_name] = metadata or {}

    def get(self, name: str) -> MetricPlugin | None:
        """Get an instance of a registered metric.

        Args:
            name: The name of the metric to retrieve.

        Returns:
            An instance of the metric plugin, or None if not found.
        """
        metric_class = self._metrics.get(name)
        if metric_class is None:
            return None
        return metric_class()

    def get_class(self, name: str) -> type[MetricPlugin] | None:
        """Get the class for a registered metric.

        Args:
            name: The name of the metric to retrieve.

        Returns:
            The metric class, or None if not found.
        """
        return self._metrics.get(name)

    def list_metrics(self) -> list[str]:
        """List all registered metric names.

        Returns:
            List of registered metric names.
        """
        return list(self._metrics.keys())

    def unregister(self, name: str) -> bool:
        """Unregister a metric.

        Args:
            name: The name of the metric to unregister.

        Returns:
            True if the metric was found and unregistered, False otherwise.
        """
        if name in self._metrics:
            del self._metrics[name]
            if name in self._metadata:
                del self._metadata[name]
            return True
        return False

    def get_metadata(self, name: str) -> dict[str, any]:
        """Get metadata for a registered metric.

        Args:
            name: The name of the metric.

        Returns:
            Metadata dictionary, or empty dict if not found.
        """
        return self._metadata.get(name, {})

    def clear(self) -> None:
        """Clear all registered metrics. Useful for testing."""
        self._metrics.clear()
        self._metadata.clear()


# Global registry instance
_registry = MetricRegistry()


def register_metric(name: str | None = None, metadata: dict[str, any] | None = None):
    """Decorator to register a metric plugin class.

    Usage:
        @register_metric("accuracy", metadata={"description": "Task accuracy"})
        class AccuracyMetric(MetricPlugin):
            ...

    Args:
        name: Optional name override. If not provided, uses class name.
        metadata: Optional metadata dictionary.

    Returns:
        Decorator function that registers the class.
    """

    def decorator(cls: type[MetricPlugin]) -> type[MetricPlugin]:
        _registry.register(cls, name=name, metadata=metadata)
        return cls

    return decorator
