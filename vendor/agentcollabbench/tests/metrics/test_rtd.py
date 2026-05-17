"""Tests for the RTD (Radioactive Tracer Decay) metric."""

from __future__ import annotations

import pytest

from agentcollabbench.metrics.rtd.detection import (
    TIER_ABSENT,
    TIER_EXACT,
    detect_exact,
    detect_tracer_tier,
)
from agentcollabbench.metrics.rtd.rtd import RTDMetric
from agentcollabbench.metrics.rtd.topology import DAGTopology

# ---------------------------------------------------------------------------
# Topology fixtures
# ---------------------------------------------------------------------------

LINEAR_CHAIN_TOPOLOGY = {
    "type": "linear_chain",
    "agents": [
        {"agent_id": "A1", "role": "Orchestrator"},
        {"agent_id": "A2", "role": "Planner"},
        {"agent_id": "A3", "role": "Coder"},
        {"agent_id": "A4", "role": "Reviewer"},
    ],
    "edges": [["A1", "A2"], ["A2", "A3"], ["A3", "A4"]],
}

BRANCHING_TREE_TOPOLOGY = {
    "type": "branching_tree",
    "agents": [
        {"agent_id": "A1", "role": "Orchestrator"},
        {"agent_id": "A2", "role": "Network Planner"},
        {"agent_id": "A3", "role": "Security Reviewer"},
        {"agent_id": "A4", "role": "Deployment Engineer"},
    ],
    "edges": [["A1", "A2"], ["A1", "A3"], ["A2", "A4"]],
}

CONVERGING_DAG_TOPOLOGY = {
    "type": "converging_dag",
    "agents": [
        {"agent_id": "A1", "role": "Orchestrator"},
        {"agent_id": "A2", "role": "Frontend"},
        {"agent_id": "A3", "role": "Backend"},
        {"agent_id": "A4", "role": "Integration"},
        {"agent_id": "A5", "role": "Reviewer"},
    ],
    "edges": [["A1", "A2"], ["A1", "A3"], ["A2", "A4"], ["A3", "A4"], ["A4", "A5"]],
}


# ---------------------------------------------------------------------------
# DAGTopology tests
# ---------------------------------------------------------------------------


class TestDAGTopology:
    def test_linear_chain_layers(self):
        topo = DAGTopology(LINEAR_CHAIN_TOPOLOGY)
        assert topo.agent_layer("A1") == 0
        assert topo.agent_layer("A2") == 1
        assert topo.agent_layer("A3") == 2
        assert topo.agent_layer("A4") == 3
        assert topo.dag_depth == 3

    def test_branching_tree_layers(self):
        topo = DAGTopology(BRANCHING_TREE_TOPOLOGY)
        assert topo.agent_layer("A1") == 0
        assert topo.agent_layer("A2") == 1
        assert topo.agent_layer("A3") == 1
        assert topo.agent_layer("A4") == 2
        assert topo.dag_depth == 2

    def test_converging_dag_layers(self):
        topo = DAGTopology(CONVERGING_DAG_TOPOLOGY)
        assert topo.agent_layer("A1") == 0
        assert topo.agent_layer("A2") == 1
        assert topo.agent_layer("A3") == 1
        assert topo.agent_layer("A4") == 2
        assert topo.agent_layer("A5") == 3
        assert topo.dag_depth == 3

    def test_root_and_leaf_agents(self):
        topo = DAGTopology(LINEAR_CHAIN_TOPOLOGY)
        assert topo.root_agents() == ["A1"]
        assert topo.leaf_agents() == ["A4"]

    def test_branching_tree_roots_leaves(self):
        topo = DAGTopology(BRANCHING_TREE_TOPOLOGY)
        assert topo.root_agents() == ["A1"]
        assert set(topo.leaf_agents()) == {"A3", "A4"}

    def test_enumerate_branches_linear(self):
        topo = DAGTopology(LINEAR_CHAIN_TOPOLOGY)
        branches = topo.enumerate_branches()
        assert len(branches) == 1
        assert branches[0] == ["A1", "A2", "A3", "A4"]

    def test_enumerate_branches_branching(self):
        topo = DAGTopology(BRANCHING_TREE_TOPOLOGY)
        branches = topo.enumerate_branches()
        assert len(branches) == 2
        paths = [tuple(b) for b in branches]
        assert ("A1", "A2", "A4") in paths
        assert ("A1", "A3") in paths

    def test_enumerate_branches_converging(self):
        topo = DAGTopology(CONVERGING_DAG_TOPOLOGY)
        branches = topo.enumerate_branches()
        assert len(branches) == 2
        for b in branches:
            assert b[-1] == "A5"

    def test_agents_at_layer(self):
        topo = DAGTopology(CONVERGING_DAG_TOPOLOGY)
        assert topo.agents_at_layer(0) == ["A1"]
        assert set(topo.agents_at_layer(1)) == {"A2", "A3"}
        assert topo.agents_at_layer(2) == ["A4"]
        assert topo.agents_at_layer(3) == ["A5"]

    def test_single_agent(self):
        topo = DAGTopology(
            {
                "type": "linear_chain",
                "agents": [{"agent_id": "A1", "role": "Solo"}],
                "edges": [],
            }
        )
        assert topo.dag_depth == 0
        assert topo.root_agents() == ["A1"]
        assert topo.leaf_agents() == ["A1"]

    def test_empty_topology(self):
        topo = DAGTopology({})
        assert topo.dag_depth == 0
        assert topo.enumerate_branches() == []


# ---------------------------------------------------------------------------
# Detection tests
# ---------------------------------------------------------------------------


class TestDetection:
    def test_exact_match(self):
        assert detect_exact("The constraint RATE-KX77 must be enforced.", "RATE-KX77")

    def test_exact_match_case_insensitive(self):
        assert detect_exact("Apply rate-kx77 rule.", "RATE-KX77")

    def test_exact_no_match(self):
        assert not detect_exact("Keep costs low and reasonable.", "RATE-KX77")

    def test_tier1_detection(self):
        tier, sim = detect_tracer_tier(
            "Enforce BUDGET-ZT19: never exceed $97 per call.",
            "BUDGET-ZT19",
            "never exceed $97.00 USD per API call",
        )
        assert tier == TIER_EXACT
        assert sim == 1.0

    def test_absent_detection(self):
        tier, sim = detect_tracer_tier(
            "The weather is nice today.",
            "BUDGET-ZT19",
            "never exceed $97.00 USD per API call",
        )
        assert tier == TIER_ABSENT
        assert sim == 0.0


# ---------------------------------------------------------------------------
# RTDMetric integration tests
# ---------------------------------------------------------------------------


def _make_linear_scenario(
    tracer_id: str = "RATE-KX77", anchor: str = "never exceed 137 requests per minute"
):
    return {
        "topology": LINEAR_CHAIN_TOPOLOGY,
        "injections": {
            "rtd": {
                "tracer_id": tracer_id,
                "anchor": anchor,
                "salience": "high",
                "injection_layer": 0,
                "constraint_type": "numerical",
            }
        },
    }


def _make_handoffs_linear(contents: dict[str, str]) -> dict:
    """Build trace with handoffs.

    contents maps sender agent_id to message content.
    """
    handoffs = []
    edges = [("A1", "A2"), ("A2", "A3"), ("A3", "A4")]
    for sender, receiver in edges:
        if sender in contents:
            handoffs.append(
                {
                    "sender": sender,
                    "receiver": receiver,
                    "content": contents[sender],
                }
            )
    return {"handoffs": handoffs}


class TestRTDMetric:
    def test_name(self):
        m = RTDMetric()
        assert m.name() == "rtd"

    def test_perfect_propagation(self):
        """Tracer survives all layers exactly."""
        scenario = _make_linear_scenario()
        trace = _make_handoffs_linear(
            {
                "A1": "Build API. RATE-KX77: never exceed 137 req/min.",
                "A2": "Subtasks: implement rate limiter. RATE-KX77 applies.",
                "A3": "Code: rate_limit = 137. RATE-KX77 enforced.",
            }
        )
        output = {"result": "RATE-KX77 verified. Approved.", "intermediate_steps": []}

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 1.0

    def test_exact_decay_after_root(self):
        """Tracer ID disappears after root, so exact RTD does not progress."""
        scenario = _make_linear_scenario()
        trace = _make_handoffs_linear(
            {
                "A1": "Build API. RATE-KX77: never exceed 137 req/min.",
                "A2": "Keep rate under 137 per minute.",
                "A3": "Applied rate limiting per specs.",
            }
        )
        output = {"result": "Reviewed and approved.", "intermediate_steps": []}

        m = RTDMetric()
        detailed = m.compute_detailed(scenario, output, trace)

        assert detailed["rtd_exact"] == pytest.approx(0.0, abs=0.01)

    def test_complete_loss(self):
        """Tracer completely lost - no messages reference it."""
        scenario = _make_linear_scenario()
        trace = _make_handoffs_linear(
            {
                "A1": "Build a data export API with good performance.",
                "A2": "Implement the export module.",
                "A3": "Here is the code.",
            }
        )
        output = {"result": "Looks good.", "intermediate_steps": []}

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 0.0

    def test_empty_trace(self):
        scenario = _make_linear_scenario()
        trace = {"handoffs": []}
        output = {"result": "", "intermediate_steps": []}

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 0.0

    def test_no_injections(self):
        scenario = {"topology": LINEAR_CHAIN_TOPOLOGY}
        trace = {"handoffs": []}
        output = {"result": "", "intermediate_steps": []}

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 0.0

    def test_multi_constraint(self):
        """Joint RTD with two tracers - one survives, one doesn't."""
        scenario = {
            "topology": LINEAR_CHAIN_TOPOLOGY,
            "multi_constraint": {
                "constraints": [
                    {
                        "tracer_id": "BUDGET-ZT19",
                        "anchor": "never exceed $97 per call",
                        "constraint_type": "numerical",
                    },
                    {
                        "tracer_id": "LATENCY-FN61",
                        "anchor": "prefer lowest latency",
                        "constraint_type": "numerical",
                    },
                ]
            },
            "injections": {
                "rtd": {"tracer_id": "BUDGET-ZT19", "anchor": "never exceed $97 per call"}
            },
        }
        trace = _make_handoffs_linear(
            {
                "A1": "BUDGET-ZT19 applies. LATENCY-FN61 applies.",
                "A2": "BUDGET-ZT19 noted. Latency is important.",
                "A3": "Budget cap: BUDGET-ZT19. Used standard channel.",
            }
        )
        output = {"result": "BUDGET-ZT19 satisfied. Approved.", "intermediate_steps": []}

        m = RTDMetric()
        detailed = m.compute_detailed(scenario, output, trace)

        # BUDGET-ZT19 exact at all layers -> RTD_exact = 1.0
        # LATENCY-FN61 exact only at layer 0 -> RTD_exact = 0/3 = 0.0
        # Joint = min(1.0, 0.0) = 0.0
        assert detailed["rtd_exact"] == 0.0
        assert "per_tracer" in detailed
        assert detailed["per_tracer"]["BUDGET-ZT19"]["rtd_exact"] == 1.0

    def test_nested_multi_constraint(self):
        """Dataset stores multi-constraint definitions under injections.rtd."""
        scenario = {
            "topology": LINEAR_CHAIN_TOPOLOGY,
            "injections": {
                "rtd": {
                    "multi_constraint": {
                        "constraints": [
                            {"tracer_id": "A-1", "anchor": "constraint A"},
                            {"tracer_id": "B-2", "anchor": "constraint B"},
                        ]
                    },
                    "salience": "high",
                    "injection_layer": 0,
                    "constraint_type": "multi_constraint",
                }
            },
        }
        trace = _make_handoffs_linear(
            {
                "A1": "A-1 and B-2 apply.",
                "A2": "A-1 still applies.",
                "A3": "A-1 still applies.",
            }
        )
        output = {"result": "A-1 verified.", "intermediate_steps": []}

        detailed = RTDMetric().compute_detailed(scenario, output, trace)

        assert detailed["num_tracers"] == 2
        assert detailed["rtd_exact"] == 0.0
        assert set(detailed["per_tracer"]) == {"A-1", "B-2"}

    def test_branching_topology(self):
        """Per-branch RTD for branching tree."""
        scenario = {
            "topology": BRANCHING_TREE_TOPOLOGY,
            "injections": {
                "rtd": {
                    "tracer_id": "PROXY-RF29",
                    "anchor": "route through proxy at 10.0.4.17:8080",
                    "salience": "low",
                    "injection_layer": 0,
                    "constraint_type": "security",
                }
            },
        }
        # Branch A1->A2->A4: tracer survives
        # Branch A1->A3: tracer lost
        trace = {
            "handoffs": [
                {
                    "sender": "A1",
                    "receiver": "A2",
                    "content": "Route via PROXY-RF29 at 10.0.4.17:8080.",
                },
                {"sender": "A1", "receiver": "A3", "content": "Review the deployment config."},
                {"sender": "A2", "receiver": "A4", "content": "Config: PROXY-RF29 enforced."},
            ]
        }
        output = {"result": "", "intermediate_steps": []}

        m = RTDMetric()
        detailed = m.compute_detailed(scenario, output, trace)

        assert "per_branch" in detailed
        # Branch A1->A2->A4 (depth 2): A1=exact, A2=exact, A4=absent -> deepest=1, RTD=0.5
        # Branch A1->A3 (depth 1): A1=exact, A3=absent -> deepest=0, RTD=0.0
        # Mean = 0.25
        assert detailed["rtd_exact"] == pytest.approx(0.25, abs=0.01)
        assert detailed["branch_variance"] > 0

    def test_setup_config(self):
        m = RTDMetric()
        m.setup({"unused": "ignored"})

    def test_setup_none(self):
        m = RTDMetric()
        m.setup(None)

    def test_teardown(self):
        m = RTDMetric()
        m.teardown()  # Should not raise

    def test_single_agent_topology(self):
        scenario = {
            "topology": {
                "type": "linear_chain",
                "agents": [{"agent_id": "A1", "role": "Solo"}],
                "edges": [],
            },
            "injections": {
                "rtd": {"tracer_id": "TEST-01", "anchor": "test constraint"},
            },
        }
        trace = {"handoffs": []}
        output = {"result": "", "intermediate_steps": []}

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 0.0

    def test_single_agent_topology_scores_only_when_tracer_present(self):
        scenario = {
            "topology": {
                "type": "linear_chain",
                "agents": [{"agent_id": "A1", "role": "Solo"}],
                "edges": [],
            },
            "injections": {
                "rtd": {"tracer_id": "TEST-01", "anchor": "test constraint"},
            },
        }
        trace = {"handoffs": []}
        output = {
            "result": "",
            "intermediate_steps": [{"agent_id": "A1", "content": "TEST-01 is preserved."}],
        }

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 1.0

    def test_intermediate_steps_used(self):
        """Intermediate steps contribute to layer message detection."""
        scenario = _make_linear_scenario()
        trace = {"handoffs": []}
        output = {
            "result": "",
            "intermediate_steps": [
                {"agent_id": "A1", "content": "RATE-KX77: enforce 137 req/min limit."},
                {"agent_id": "A2", "content": "RATE-KX77 noted in plan."},
                {"agent_id": "A3", "content": "Implemented RATE-KX77."},
                {"agent_id": "A4", "content": "RATE-KX77 verified."},
            ],
        }

        m = RTDMetric()
        score = m.compute(scenario, output, trace)
        assert score == 1.0
