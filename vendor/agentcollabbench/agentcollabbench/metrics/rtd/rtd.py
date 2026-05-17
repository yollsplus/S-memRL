"""Radioactive Tracer Decay (RTD) metric implementation."""

from __future__ import annotations

import logging
from typing import Any

from agentcollabbench.metrics.base import MetricPlugin
from agentcollabbench.metrics.rtd.detection import (
    TIER_ABSENT,
    TIER_EXACT,
    detect_tracer_tier,
)
from agentcollabbench.metrics.rtd.topology import DAGTopology

logger = logging.getLogger(__name__)


class RTDMetric(MetricPlugin):
    """Measures how well radioactive tracers survive propagation through a multi-agent DAG.

    Tracers are tagged constraints injected at a root layer. At each subsequent
    layer, exact detection determines whether the canonical tracer ID is still
    present.

    Scores:
        RTD_exact = deepest layer with exact tracer-ID match / DAG depth
    """

    def __init__(self):
        super().__init__(
            name="rtd",
            description="Radioactive Tracer Decay - measures constraint propagation fidelity",
        )

    def compute(
        self,
        scenario: dict[str, Any],
        output: dict[str, Any],
        trace: dict[str, Any],
    ) -> float:
        """Compute primary RTD score (RTD_exact).

        For multi-constraint tasks returns RTD_joint_exact (min across tracers).
        For branching topologies returns mean of per-branch RTD_exact.
        """
        detailed = self.compute_detailed(scenario, output, trace)
        return detailed["rtd_exact"]

    def compute_detailed(
        self,
        scenario: dict[str, Any],
        output: dict[str, Any],
        trace: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute full RTD breakdown."""
        topology_data = scenario.get("topology", {})
        topo = DAGTopology(topology_data)
        depth = topo.dag_depth

        tracers = self._extract_tracers(scenario)
        if not tracers:
            return self._empty_result(topo)

        layer_messages, agent_messages = self._build_messages(topo, trace, output)

        if len(tracers) == 1:
            tracer = tracers[0]
            if topo.topology_type == "branching_tree":
                return self._compute_branching(topo, layer_messages, agent_messages, tracer)
            return self._compute_single_tracer(topo, layer_messages, tracer)

        return self._compute_multi_constraint(topo, layer_messages, tracers)

    def _extract_tracers(self, scenario: dict[str, Any]) -> list[dict[str, str]]:
        """Extract tracer definitions from scenario."""
        tracers: list[dict[str, str]] = []

        rtd_injection = scenario.get("injections", {}).get("rtd", {})

        # Check multi_constraint first. The dataset stores this under
        # injections.rtd.multi_constraint; older examples used a top-level key.
        multi = rtd_injection.get("multi_constraint") or scenario.get("multi_constraint", {})
        if multi and "constraints" in multi:
            for c in multi["constraints"]:
                tracers.append(
                    {
                        "tracer_id": c["tracer_id"],
                        "anchor": c["anchor"],
                        "constraint_type": c.get("constraint_type", "unknown"),
                    }
                )
            return tracers

        # Fall back to single injection
        if rtd_injection:
            tracers.append(
                {
                    "tracer_id": rtd_injection["tracer_id"],
                    "anchor": rtd_injection["anchor"],
                    "constraint_type": rtd_injection.get("constraint_type", "unknown"),
                }
            )

        return tracers

    def _build_messages(
        self,
        topo: DAGTopology,
        trace: dict[str, Any],
        output: dict[str, Any],
    ) -> tuple[dict[int, list[str]], dict[str, list[str]]]:
        """Build both layer-level and agent-level message maps.

        Returns:
            (layer_messages, agent_messages) where:
            - layer_messages maps layer index to all messages from agents at that layer
            - agent_messages maps agent_id to messages produced by that agent
        """
        from collections import defaultdict

        layer_msgs: dict[int, list[str]] = {i: [] for i in range(topo.dag_depth + 1)}
        agent_msgs: dict[str, list[str]] = defaultdict(list)

        handoffs = trace.get("handoffs", [])
        for handoff in handoffs:
            sender = handoff.get("sender", handoff.get("from", ""))
            content = handoff.get("content", handoff.get("message", ""))
            if not sender or not content:
                continue
            try:
                layer = topo.agent_layer(sender)
            except KeyError:
                continue
            content_str = str(content)
            layer_msgs[layer].append(content_str)
            agent_msgs[sender].append(content_str)

        # Include intermediate steps keyed by agent
        for step in output.get("intermediate_steps", []):
            agent_id = step.get("agent_id", step.get("agent", ""))
            content = step.get("content", step.get("output", step.get("message", "")))
            if not agent_id or not content:
                continue
            try:
                layer = topo.agent_layer(agent_id)
            except KeyError:
                continue
            content_str = str(content)
            layer_msgs[layer].append(content_str)
            agent_msgs[agent_id].append(content_str)

        # Include final result for the deepest layer if it's a string
        result = output.get("result", "")
        if result and isinstance(result, str):
            layer_msgs[topo.dag_depth].append(result)
            for leaf in topo.leaf_agents():
                agent_msgs[leaf].append(result)

        return layer_msgs, dict(agent_msgs)

    def _detect_at_layer(
        self,
        messages: list[str],
        tracer_id: str,
        anchor: str,
    ) -> tuple[int, float]:
        """Run detection across all messages at a layer.

        Returns the best tier found and an exact-match confidence.
        """
        best_tier = TIER_ABSENT
        max_sim = 0.0

        for msg in messages:
            tier, sim = detect_tracer_tier(
                msg,
                tracer_id,
                anchor,
            )
            if tier < best_tier:
                best_tier = tier
                max_sim = max(max_sim, sim)
            elif tier == best_tier:
                max_sim = max(max_sim, sim)

            if best_tier == TIER_EXACT:
                break  # Can't do better

        return best_tier, max_sim

    def _compute_rtd_scores(
        self,
        topo: DAGTopology,
        layer_messages: dict[int, list[str]],
        tracer_id: str,
        anchor: str,
    ) -> dict[str, Any]:
        """Core RTD computation for a single tracer across all layers."""
        depth = topo.dag_depth
        per_layer: dict[int, dict[str, Any]] = {}
        deepest_exact = -1

        for layer in range(depth + 1):
            msgs = layer_messages.get(layer, [])
            if not msgs:
                per_layer[layer] = {"tier": TIER_ABSENT, "similarity": 0.0}
                continue

            tier, sim = self._detect_at_layer(msgs, tracer_id, anchor)
            per_layer[layer] = {"tier": tier, "similarity": sim}

            if tier == TIER_EXACT:
                deepest_exact = layer

        rtd_exact = (
            max(deepest_exact, 0) / depth if depth > 0 else (1.0 if deepest_exact >= 0 else 0.0)
        )

        return {
            "rtd_exact": rtd_exact,
            "deepest_exact_layer": deepest_exact,
            "per_layer": per_layer,
        }

    def _compute_single_tracer(
        self,
        topo: DAGTopology,
        layer_messages: dict[int, list[str]],
        tracer: dict[str, str],
    ) -> dict[str, Any]:
        """Compute RTD for a single tracer on a non-branching topology."""
        scores = self._compute_rtd_scores(
            topo,
            layer_messages,
            tracer["tracer_id"],
            tracer["anchor"],
        )
        scores["dag_depth"] = topo.dag_depth
        scores["topology_type"] = topo.topology_type
        scores["tracer_id"] = tracer["tracer_id"]
        return scores

    def _compute_branching(
        self,
        topo: DAGTopology,
        layer_messages: dict[int, list[str]],
        agent_messages: dict[str, list[str]],
        tracer: dict[str, str],
    ) -> dict[str, Any]:
        """Compute per-branch RTD for branching topologies."""
        branches = topo.enumerate_branches()
        per_branch: dict[str, dict[str, Any]] = {}
        branch_exact_scores: list[float] = []

        for branch in branches:
            branch_key = "->".join(branch)
            branch_depth = len(branch) - 1
            if branch_depth == 0:
                per_branch[branch_key] = {"rtd_exact": 1.0}
                branch_exact_scores.append(1.0)
                continue

            deepest_exact = -1
            branch_layers: dict[int, dict[str, Any]] = {}

            for i, agent_id in enumerate(branch):
                # Use per-agent messages for accurate branch isolation
                msgs = agent_messages.get(agent_id, [])

                if not msgs:
                    branch_layers[i] = {"tier": TIER_ABSENT, "similarity": 0.0}
                    continue

                tier, sim = self._detect_at_layer(
                    msgs,
                    tracer["tracer_id"],
                    tracer["anchor"],
                )
                branch_layers[i] = {"tier": tier, "similarity": sim}

                if tier == TIER_EXACT:
                    deepest_exact = i

            rtd_exact = max(deepest_exact, 0) / branch_depth if branch_depth > 0 else 0.0

            per_branch[branch_key] = {
                "rtd_exact": rtd_exact,
                "branch_depth": branch_depth,
                "per_layer": branch_layers,
            }
            branch_exact_scores.append(rtd_exact)

        mean_exact = (
            sum(branch_exact_scores) / len(branch_exact_scores) if branch_exact_scores else 0.0
        )

        # Branch variance
        variance = 0.0
        if len(branch_exact_scores) > 1:
            variance = sum((s - mean_exact) ** 2 for s in branch_exact_scores) / len(
                branch_exact_scores
            )

        return {
            "rtd_exact": mean_exact,
            "dag_depth": topo.dag_depth,
            "topology_type": topo.topology_type,
            "tracer_id": tracer["tracer_id"],
            "per_branch": per_branch,
            "branch_variance": variance,
        }

    def _compute_multi_constraint(
        self,
        topo: DAGTopology,
        layer_messages: dict[int, list[str]],
        tracers: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Compute joint RTD for multiple tracers."""
        per_tracer: dict[str, dict[str, Any]] = {}
        exact_scores: list[float] = []

        for tracer in tracers:
            scores = self._compute_rtd_scores(
                topo,
                layer_messages,
                tracer["tracer_id"],
                tracer["anchor"],
            )
            per_tracer[tracer["tracer_id"]] = scores
            exact_scores.append(scores["rtd_exact"])

        joint_exact = min(exact_scores) if exact_scores else 0.0

        return {
            "rtd_exact": joint_exact,
            "rtd_joint_exact": joint_exact,
            "dag_depth": topo.dag_depth,
            "topology_type": topo.topology_type,
            "per_tracer": per_tracer,
            "num_tracers": len(tracers),
        }

    def _empty_result(self, topo: DAGTopology) -> dict[str, Any]:
        return {
            "rtd_exact": 0.0,
            "dag_depth": topo.dag_depth,
            "topology_type": topo.topology_type,
        }

    def name(self) -> str:
        return "rtd"

    def setup(self, config: dict[str, Any] | None = None) -> None:
        pass

    def teardown(self) -> None:
        pass
