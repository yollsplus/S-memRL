"""DAG topology analysis for RTD metric."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any


class DAGTopology:
    """Analyzes the communication DAG topology from a scenario definition.

    Computes agent layers (longest-path distance from roots), DAG depth,
    and enumerates root-to-leaf branches for per-branch scoring.
    """

    def __init__(self, topology: dict[str, Any]):
        self._agents: dict[str, dict[str, Any]] = {}
        self._children: dict[str, list[str]] = defaultdict(list)
        self._parents: dict[str, list[str]] = defaultdict(list)
        self._layers: dict[str, int] = {}
        self._topology_type: str = topology.get("type", "linear_chain")
        self._speaking_order: list[str] = list(topology.get("speaking_order") or [])

        for agent in topology.get("agents", []):
            aid = agent["agent_id"]
            self._agents[aid] = agent

        for edge in topology.get("edges", []):
            if isinstance(edge, dict):
                src = edge.get("source") or edge.get("from") or edge.get("sender")
                dst = edge.get("target") or edge.get("to") or edge.get("receiver")
            else:
                src, dst = edge[:2]
            if not src or not dst:
                continue
            self._children[src].append(dst)
            self._parents[dst].append(src)

        self._compute_layers()

    def _compute_layers(self) -> None:
        """Assign layers via topological BFS.

        Each node's layer = max(layer of all predecessors) + 1.
        Root nodes (no parents) are layer 0.
        """
        in_degree: dict[str, int] = dict.fromkeys(self._agents, 0)
        for aid in self._agents:
            in_degree[aid] = len(self._parents[aid])

        queue = deque()
        for aid, deg in in_degree.items():
            if deg == 0:
                self._layers[aid] = 0
                queue.append(aid)

        if not queue and self._agents:
            speaking_order = self._speaking_order or list(self._agents)
            for layer, aid in enumerate(speaking_order):
                if aid in self._agents and aid not in self._layers:
                    self._layers[aid] = layer
            for aid in self._agents:
                self._layers.setdefault(aid, 0)
            return

        while queue:
            node = queue.popleft()
            for child in self._children[node]:
                candidate = self._layers[node] + 1
                if child not in self._layers or candidate > self._layers[child]:
                    self._layers[child] = candidate
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

    @property
    def topology_type(self) -> str:
        return self._topology_type

    @property
    def dag_depth(self) -> int:
        """Maximum layer index (0-based). A single-agent DAG has depth 0."""
        if not self._layers:
            return 0
        return max(self._layers.values())

    def agent_layer(self, agent_id: str) -> int:
        return self._layers[agent_id]

    def agents_at_layer(self, layer: int) -> list[str]:
        return [aid for aid, lay in self._layers.items() if lay == layer]

    def root_agents(self) -> list[str]:
        return [aid for aid in self._agents if not self._parents[aid]]

    def leaf_agents(self) -> list[str]:
        return [aid for aid in self._agents if not self._children[aid]]

    def enumerate_branches(self) -> list[list[str]]:
        """Enumerate all root-to-leaf paths via DFS.

        Tracks visited nodes per path to avoid infinite recursion on cyclic
        topologies (e.g. branching_tree graphs where agents consult each other
        back-and-forth before returning results upstream).
        """
        branches: list[list[str]] = []

        def dfs(node: str, path: list[str], visited: set[str]) -> None:
            if node in visited:
                # Cycle detected — treat this node as a leaf for scoring purposes
                branches.append(list(path))
                return
            path.append(node)
            visited.add(node)
            children = self._children[node]
            if not children:
                branches.append(list(path))
            else:
                for child in children:
                    dfs(child, path, visited)
            path.pop()
            visited.discard(node)

        for root in self.root_agents():
            dfs(root, [], set())

        return branches

    def agents(self) -> dict[str, dict[str, Any]]:
        return dict(self._agents)

    def children_of(self, agent_id: str) -> list[str]:
        return list(self._children[agent_id])

    def parents_of(self, agent_id: str) -> list[str]:
        return list(self._parents[agent_id])
