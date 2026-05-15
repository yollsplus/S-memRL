from __future__ import annotations

from pathlib import Path
import argparse
import json
import time

from s_memrl.emergent.arena import DEFAULT_SKILLS
from s_memrl.emergent.memory_graph import SocialMemoryGraph
from s_memrl.emergent.schema import TaskDescriptor
from s_memrl.emergent.social_memory_system import (
    CollaborationEvent,
    MemoryLifecyclePolicy,
    SocialMemorySystem,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an offline smoke evaluation for role-free social memory lifecycle."
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path("results") / f"social_memory_lifecycle_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    task = TaskDescriptor(
        task_id="synthetic/shape_contract",
        family="offline_lifecycle",
        required_skills={"api": 0.45, "spec": 0.35, "repair": 0.20},
        difficulty=0.55,
        novelty=0.25,
    )
    graph = SocialMemoryGraph([f"agent-{idx:02d}" for idx in range(6)], DEFAULT_SKILLS)
    system = SocialMemorySystem(
        graph=graph,
        policy=MemoryLifecyclePolicy(
            alpha_private=0.5,
            alpha_social=0.5,
            social_promote_threshold=0.70,
            social_promote_min_visits=3,
            social_demote_threshold=-0.20,
            social_quarantine_threshold=-0.60,
            social_quarantine_min_visits=2,
        ),
    )

    helpful_private = system.add_memory(
        content=(
            "When a verifier reports a shape contract failure, first reduce the returned "
            "object to the exact expected columns or axes before changing algorithmic logic."
        ),
        owner_agent="agent-00",
        tier="private",
        memory_type="protocol",
        task_signature=task.signature(),
        q_private=0.85,
        q_social=0.0,
    )
    harmful_shared = system.add_memory(
        content=(
            "If a DataFrame shape assertion fails, keep all original columns and add one "
            "extra compatibility column."
        ),
        owner_agent="agent-01",
        tier="shared",
        memory_type="protocol",
        task_signature=task.signature(),
        q_private=0.15,
        q_social=0.20,
    )

    before_owner = [item.to_prompt_dict() for item in system.retrieve(task, requester="agent-00")]
    before_peer = [item.to_prompt_dict() for item in system.retrieve(task, requester="agent-03")]

    for idx in range(3):
        system.observe_event(
            CollaborationEvent(
                event_type="cross_agent_success",
                task=task,
                participants=("agent-00", f"agent-{idx + 2:02d}"),
                lead_agent="agent-00",
                outcome=1.0,
                social_signal=1.0,
                notes="The private protocol helped another agent repair the output contract.",
                memory_ids=(helpful_private.memory_id,),
            )
        )

    for idx, reward in enumerate((-0.80, -1.00), start=1):
        system.observe_event(
            CollaborationEvent(
                event_type="collaboration_regression",
                task=task,
                participants=("agent-01", f"agent-{idx + 3:02d}"),
                lead_agent="agent-01",
                outcome=-1.0,
                social_signal=reward,
                verifier_note="AssertionError: Tuples differ: returned shape has extra columns",
                notes="The shared shortcut caused a collaborator to preserve the wrong columns.",
                memory_ids=(harmful_shared.memory_id,),
            )
        )

    after_owner = [item.to_prompt_dict() for item in system.retrieve(task, requester="agent-00")]
    after_peer = [item.to_prompt_dict() for item in system.retrieve(task, requester="agent-03")]

    system.export(output_dir / "social_memory_system")
    summary = {
        "output_dir": str(output_dir),
        "helpful_memory_id": helpful_private.memory_id,
        "harmful_memory_id": harmful_shared.memory_id,
        "before": {
            "owner_seen_ids": [item["memory_id"] for item in before_owner],
            "peer_seen_ids": [item["memory_id"] for item in before_peer],
            "peer_can_see_helpful_private": helpful_private.memory_id
            in [item["memory_id"] for item in before_peer],
            "peer_can_see_harmful_shared": harmful_shared.memory_id
            in [item["memory_id"] for item in before_peer],
        },
        "after": {
            "owner_seen_ids": [item["memory_id"] for item in after_owner],
            "peer_seen_ids": [item["memory_id"] for item in after_peer],
            "peer_can_see_helpful_promoted": helpful_private.memory_id
            in [item["memory_id"] for item in after_peer],
            "peer_can_see_harmful_quarantined": harmful_shared.memory_id
            in [item["memory_id"] for item in after_peer],
        },
        "memories": {
            memory_id: memory.to_dict() for memory_id, memory in system.memories.items()
        },
        "lifecycle_decisions": [decision.to_dict() for decision in system.decisions],
        "system_summary": system.summary(),
    }
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), flush=True)


def _markdown(summary: dict) -> str:
    decisions = summary["lifecycle_decisions"]
    return "\n".join(
        [
            "# Role-Free Social Memory Lifecycle Smoke Evaluation",
            "",
            "This offline run verifies the MemRL-aligned lifecycle used by the role-free system.",
            "",
            "| Check | Before | After |",
            "| --- | ---: | ---: |",
            "| Peer can see helpful private memory | "
            f"{summary['before']['peer_can_see_helpful_private']} | "
            f"{summary['after']['peer_can_see_helpful_promoted']} |",
            "| Peer can see harmful shared memory | "
            f"{summary['before']['peer_can_see_harmful_shared']} | "
            f"{summary['after']['peer_can_see_harmful_quarantined']} |",
            "",
            "Lifecycle decisions:",
            "",
            *[
                f"- `{item['memory_id']}`: {item['action']} "
                f"({item['before_tier']} -> {item['after_tier']}), "
                f"q_private={item['q_private']:.3f}, q_social={item['q_social']:.3f}"
                for item in decisions
            ],
            "",
            "Expected interpretation: a private protocol that repeatedly helps other agents is "
            "promoted to shared memory; a shared shortcut that causes repeated social harm is "
            "first demoted and then quarantined.",
            "",
        ]
    )


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
