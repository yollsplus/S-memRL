from __future__ import annotations

from pathlib import Path
from random import Random

from s_memrl.emergent.live_protocol import RoleFreeLiveOrchestrator
from s_memrl.emergent.memrl_backend import MemRLRoleFreeMemoryBackend
from s_memrl.emergent.memory_graph import SocialMemoryGraph
from s_memrl.emergent.schema import TaskDescriptor
from s_memrl.emergent.team import TeamAssembler


class _FakeService:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.updated_values = []
        self.added = []
        self.snapshots = []
        self._q_cache = {}

    def retrieve_query(self, query, *, k=5, threshold=0.0):  # noqa: ANN001
        return {
            "selected": [
                {
                    "memory_id": f"{self.prefix}-memory",
                    "content": f"{self.prefix} remembered to preserve exact return shape",
                    "similarity": 0.91,
                    "q_estimate": 0.42,
                    "metadata": {
                        "q_value": 0.42,
                        "full_content": f"{self.prefix} procedural full-content memory",
                    },
                }
            ]
        }

    def update_values(self, rewards, memory_ids_list):  # noqa: ANN001
        self.updated_values.append((list(rewards), [list(ids) for ids in memory_ids_list]))
        return {"updated": True}

    def update_value(self, memory_id, reward):  # noqa: ANN001
        self.updated_values.append((memory_id, reward))
        return float(reward)

    def add_memories(self, **kwargs):  # noqa: ANN003
        self.added.append(kwargs)
        return {"added": len(kwargs.get("task_descriptions", []))}

    def save_checkpoint_snapshot(self, output_dir, ckpt_id="final"):  # noqa: ANN001
        self.snapshots.append((output_dir, ckpt_id))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return {"checkpoint": ckpt_id}


class _StaticChat:
    def __init__(self) -> None:
        self.payloads = []

    def chat(self, messages, *, temperature=0.0, max_tokens=1000):  # noqa: ANN001
        import json

        self.payloads.append(json.loads(messages[-1]["content"]))

        class Response:
            content = (
                '{"action":"synthesize","confidence":0.8,'
                '"final_answer":"```python\\ndef answer():\\n    return (1, 1)\\n```",'
                '"used_agents":["agent-00"],"risk_notes":""}'
            )

        return Response()


def _task() -> TaskDescriptor:
    return TaskDescriptor(
        task_id="BigCodeBench/unit",
        family="unit",
        required_skills={"shape": 0.7, "api": 0.3},
        difficulty=0.5,
        novelty=0.1,
    )


def test_memrl_backend_retrieves_updates_and_exports() -> None:
    private = _FakeService("private-agent-00")
    social = _FakeService("social-team")
    backend = MemRLRoleFreeMemoryBackend(
        agent_ids=("agent-00",),
        private_service_factory=lambda agent_id: private,
        social_service_factory=lambda: social,
    )

    private_hits, social_hits = backend.retrieve_for_agent(
        agent_id="agent-00",
        task_prompt="Return shape.",
        task=_task(),
        social_context="phase=proposal",
    )

    assert private_hits[0].memory_id == "private-agent-00-memory"
    assert private_hits[0].content == "private-agent-00 procedural full-content memory"
    assert social_hits[0].memory_id == "social-team-memory"

    backend.update_social(
        task_prompt="Return shape.",
        trajectory="team trajectory",
        social_reward=-0.5,
        retrieved_ids=["social-team-memory"],
        metadata={"task_id": "BigCodeBench/unit"},
    )
    assert social._q_cache["social-team-memory"] == -0.5


def test_live_orchestrator_uses_memrl_backend_for_memory_service(tmp_path: Path) -> None:
    private = _FakeService("private-agent-00")
    social = _FakeService("social-team")
    backend = MemRLRoleFreeMemoryBackend(
        agent_ids=("agent-00",),
        private_service_factory=lambda agent_id: private,
        social_service_factory=lambda: social,
    )
    graph = SocialMemoryGraph(["agent-00"], ["shape", "api"])
    chat = _StaticChat()
    orchestrator = RoleFreeLiveOrchestrator(
        graph=graph,
        assembler=TeamAssembler(graph, rng=Random(3), min_team_size=1, max_team_size=1, exploration=0.0),
        chat_client=chat,
        memrl_backend=backend,
    )

    result = orchestrator.run_task(
        episode=1,
        task=_task(),
        task_prompt="Return a tuple with exact shape.",
        verifier=lambda task, final_answer: (True, "PASS"),
    )

    first_identity = chat.payloads[0]["social_identity"]
    assert first_identity["memrl_private_memories"][0]["memory_id"] == "private-agent-00-memory"
    assert first_identity["memrl_social_memories"][0]["memory_id"] == "social-team-memory"
    assert result.trace.memory_snapshot["retrieved_memrl_private_memories"]["agent-00"] == [
        "private-agent-00-memory"
    ]
    assert result.trace.memory_snapshot["retrieved_memrl_social_memories"]["agent-00"] == [
        "social-team-memory"
    ]
    assert private.added
    assert social.added

    backend.export_snapshots(tmp_path / "memrl")
    assert (tmp_path / "memrl" / "memrl_backend_events.json").exists()
