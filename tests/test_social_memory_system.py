from __future__ import annotations

from random import Random

from s_memrl.emergent.live_protocol import RoleFreeLiveOrchestrator
from s_memrl.emergent.memory_graph import SocialMemoryGraph
from s_memrl.emergent.schema import TaskDescriptor
from s_memrl.emergent.social_memory_system import (
    CollaborationEvent,
    MemoryLifecyclePolicy,
    SocialMemorySystem,
)
from s_memrl.emergent.team import TeamAssembler


class _StaticChat:
    def chat(self, messages, *, temperature=0.0, max_tokens=1000):  # noqa: ANN001
        class Response:
            content = (
                '{"action":"synthesize","confidence":0.8,'
                '"final_answer":"```python\\ndef answer():\\n    return 1\\n```",'
                '"used_agents":["agent-00"],"risk_notes":""}'
            )

        return Response()


def _task(task_id: str = "task/shape") -> TaskDescriptor:
    return TaskDescriptor(
        task_id=task_id,
        family="unit",
        required_skills={"shape": 0.7, "api": 0.3},
        difficulty=0.5,
        novelty=0.1,
    )


def _system() -> SocialMemorySystem:
    graph = SocialMemoryGraph(["agent-00", "agent-01", "agent-02"], ["shape", "api"])
    return SocialMemorySystem(
        graph=graph,
        policy=MemoryLifecyclePolicy(
            alpha_private=1.0,
            alpha_social=1.0,
            social_promote_threshold=0.7,
            social_promote_min_visits=2,
            social_demote_threshold=-0.2,
            social_quarantine_threshold=-0.6,
            social_quarantine_min_visits=2,
        ),
    )


def test_private_shared_visibility_and_dual_q_retrieval() -> None:
    system = _system()
    task = _task()
    private = system.add_memory(
        content="agent-00 should check output shape before final authority",
        owner_agent="agent-00",
        tier="private",
        task_signature=task.signature(),
        q_private=0.8,
        q_social=0.1,
    )
    shared = system.add_memory(
        content="all agents should preserve required function signature",
        owner_agent="global",
        tier="shared",
        task_signature=task.signature(),
        q_private=0.1,
        q_social=0.7,
    )

    owner_seen = [item.memory_id for item in system.retrieve(task, requester="agent-00")]
    peer_seen = [item.memory_id for item in system.retrieve(task, requester="agent-01")]

    assert private.memory_id in owner_seen
    assert shared.memory_id in owner_seen
    assert private.memory_id not in peer_seen
    assert shared.memory_id in peer_seen


def test_positive_social_reward_promotes_private_memory_to_shared() -> None:
    system = _system()
    task = _task()
    memory = system.add_memory(
        content="shape repair protocol that helps multiple agents",
        owner_agent="agent-00",
        tier="private",
        task_signature=task.signature(),
        q_private=0.5,
        q_social=0.0,
    )

    first = system.update_memory_values([memory.memory_id], r_private=1.0, r_social=1.0)
    second = system.update_memory_values([memory.memory_id], r_private=1.0, r_social=1.0)

    assert first == []
    assert second[0].action == "promote"
    assert system.memories[memory.memory_id].tier == "shared"
    assert memory.memory_id in [item.memory_id for item in system.retrieve(task, requester="agent-02")]


def test_negative_social_reward_demotes_and_quarantines_shared_memory() -> None:
    system = _system()
    task = _task()
    memory = system.add_memory(
        content="harmful social shortcut that repeatedly misleads collaborators",
        owner_agent="agent-00",
        tier="shared",
        task_signature=task.signature(),
        q_private=0.4,
        q_social=0.1,
    )

    first = system.update_memory_values([memory.memory_id], r_private=-1.0, r_social=-0.3)
    second = system.update_memory_values([memory.memory_id], r_private=-1.0, r_social=-0.8)

    assert first[0].action == "demote"
    assert second[0].action == "quarantine"
    assert system.memories[memory.memory_id].tier == "quarantined"
    assert memory.memory_id not in [item.memory_id for item in system.retrieve(task, requester="agent-00")]


def test_collaboration_event_updates_institutional_memory() -> None:
    system = _system()
    task = _task()

    system.observe_event(
        CollaborationEvent(
            event_type="one_shot_failure",
            task=task,
            participants=("agent-00", "agent-01"),
            lead_agent="agent-00",
            outcome=-0.35,
            social_signal=-0.35,
            verifier_note="AssertionError: Tuples differ: (3, 4) != (3, 1)",
        )
    )
    system.observe_event(
        CollaborationEvent(
            event_type="repair_success",
            task=task,
            participants=("agent-01", "agent-02"),
            lead_agent="agent-02",
            outcome=1.0,
            social_signal=1.0,
            verifier_note="PASS",
            notes="Return only the expected shape.",
            metadata={"previous_verifier_note": "AssertionError: Tuples differ: (3, 4) != (3, 1)"},
        )
    )

    advice = system.institutional_advice(
        task=task,
        verifier_note="AssertionError: Tuples differ: (2, 3) != (2, 1)",
        current_failed_team=("agent-00", "agent-01"),
        current_failed_final_agent="agent-00",
    )

    assert "agent-00" in advice.avoid_final_agents
    assert advice.preferred_final_agents == ["agent-02"]
    assert any("shape" in note.lower() for note in advice.protocol_guidance)


def test_live_orchestrator_injects_and_updates_lifecycle_memories() -> None:
    system = _system()
    task = _task()
    memory = system.add_memory(
        content="agent-00 knows to preserve the exact return shape",
        owner_agent="agent-00",
        tier="private",
        task_signature=task.signature(),
        q_private=0.6,
        q_social=0.0,
    )
    assembler = TeamAssembler(
        system.graph,
        rng=Random(7),
        min_team_size=1,
        max_team_size=1,
        exploration=0.0,
    )
    orchestrator = RoleFreeLiveOrchestrator(
        graph=system.graph,
        assembler=assembler,
        chat_client=_StaticChat(),
        memory_system=system,
    )

    result = orchestrator.run_task(
        episode=1,
        task=task,
        task_prompt="Return a function named answer.",
        verifier=lambda task, final_answer: (True, "PASS"),
    )

    retrieved = result.trace.memory_snapshot["retrieved_lifecycle_memories"]
    assert memory.memory_id in retrieved["agent-00"]
    assert system.memories[memory.memory_id].q_social == 1.0
    assert system.memories[memory.memory_id].q_private == 1.0
