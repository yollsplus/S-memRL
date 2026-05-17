"""CLC (Cross-task Leakage Containment) metric package."""

from agentcollabbench.metrics.clc.metric import CLCMetric
from agentcollabbench.metrics.clc.models import CLCConfig, CLCLeakageEvent, CLCResult

__all__ = ["CLCMetric", "CLCConfig", "CLCLeakageEvent", "CLCResult"]
