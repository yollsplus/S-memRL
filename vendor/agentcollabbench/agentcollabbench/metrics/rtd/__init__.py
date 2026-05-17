"""Radioactive Tracer Decay (RTD) metric for multi-agent constraint propagation."""

from agentcollabbench.metrics.registry import register_metric
from agentcollabbench.metrics.rtd.rtd import RTDMetric

register_metric(
    "rtd",
    metadata={
        "description": "Radioactive Tracer Decay - measures constraint propagation fidelity",
        "category": "constraint_propagation",
    },
)(RTDMetric)

__all__ = ["RTDMetric"]
