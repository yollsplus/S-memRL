"""
Structural scope replay for S-MemRL.

This is a small pilot tool for testing whether a fixed memory's utility changes
when its visibility scope changes. It reuses the counterfactual replay runner so
the generation/evaluation path stays identical to the existing audit scripts.

Example:
    python s_memrl/experiments/structural_scope_replay/replay_scope.py \
      --run-dir results/.../social_memory/20260712_184405_gpt-4o-mini_social-rl-on \
      --memory-ids c48c7d53-90f4-4513-a3f3-f04b5d38b1ca \
      --task-ids BigCodeBench/395 BigCodeBench/310 \
      --conditions no_memory private_original_role shared_all_roles wrong_role_only revoked \
      --repeats 5 \
      --output results/scope_replay_pilot
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from s_memrl.experiments.counterfactual_replay.replay import (  # noqa: E402
    MemorySlot,
    load_run_config,
    load_snapshot_cube,
    run_one_condition,
)

from s_memrl.experiments.structural_scope_replay.phase0_protocol import (  # noqa: E402
    load_manifest,
    randomized_condition_order,
    text_hash,
)

ROLES = ("planner", "coder", "reviewer")
CONDITIONS = (
    "no_memory",
    "private_original_role",
    "owner_plus_planner",
    "owner_plus_reviewer",
    "shared_all_roles",
    "wrong_role_only",
    "revoked",
)
LOGGER = logging.getLogger("scope_replay")


def _payload(entry: Dict[str, Any]) -> Dict[str, Any]:
    payload = entry.get("payload")
    return payload if isinstance(payload, dict) else entry


def _metadata(entry: Dict[str, Any]) -> Dict[str, Any]:
    payload = _payload(entry)
    meta = payload.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _memory_text(entry: Dict[str, Any]) -> str:
    payload = _payload(entry)
    for key in ("memory", "content", "text"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    value = entry.get("memory")
    return value if isinstance(value, str) else ""


def _normalise_role(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip().lower()
    aliases = {
        "plan": "planner",
        "planner": "planner",
        "coder": "coder",
        "code": "coder",
        "review": "reviewer",
        "reviewer": "reviewer",
    }
    return aliases.get(text)


def infer_owner_role(entry: Dict[str, Any], fallback: str = "coder") -> str:
    meta = _metadata(entry)
    candidates = [
        meta.get("s_memrl_owner_role"),
        meta.get("s_memrl_agent_id"),
        meta.get("agent_id"),
        meta.get("role"),
    ]
    text = _memory_text(entry)
    if "Owner role:" in text:
        for line in text.splitlines():
            if line.strip().lower().startswith("owner role:"):
                candidates.append(line.split(":", 1)[1].strip())
                break
    for candidate in candidates:
        role = _normalise_role(candidate)
        if role in ROLES:
            return role
    return fallback


def choose_wrong_role(owner_role: str, memory_id: str) -> str:
    candidates = [role for role in ROLES if role != owner_role]
    rng = random.Random(int(memory_id.replace("-", "")[:8], 16))
    return rng.choice(candidates)


def slot_for(entry: Dict[str, Any], *, memory_id: str, role: str) -> MemorySlot:
    meta = _metadata(entry)
    return MemorySlot(
        role=role,
        memory_id=memory_id,
        memory_type=str(meta.get("memory_type") or "procedural"),
        source_task_id=meta.get("source_task_id") or meta.get("s_memrl_parent_task_id") or meta.get("task_id"),
        source_status=meta.get("source_status"),
        rule_text=str(meta.get("procedural") or _memory_text(entry)),
    )


def scope_slots(condition: str, entry: Dict[str, Any], memory_id: str) -> List[MemorySlot]:
    owner_role = infer_owner_role(entry)
    if condition in {"no_memory", "revoked"}:
        return []
    if condition == "private_original_role":
        return [slot_for(entry, memory_id=memory_id, role=owner_role)]
    if condition == "owner_plus_planner":
        roles = [role for role in ROLES if role in {owner_role, "planner"}]
        return [slot_for(entry, memory_id=memory_id, role=role) for role in roles]
    if condition == "owner_plus_reviewer":
        roles = [role for role in ROLES if role in {owner_role, "reviewer"}]
        return [slot_for(entry, memory_id=memory_id, role=role) for role in roles]
    if condition == "shared_all_roles":
        return [slot_for(entry, memory_id=memory_id, role=role) for role in ROLES]
    if condition == "wrong_role_only":
        return [slot_for(entry, memory_id=memory_id, role=choose_wrong_role(owner_role, memory_id))]
    raise ValueError(f"Unknown scope condition: {condition}")


def slots_to_dict(slots: Iterable[MemorySlot]) -> tuple[Dict[str, List[str]], Dict[str, List[MemorySlot]]]:
    memory_by_role: Dict[str, List[str]] = {}
    slots_by_role: Dict[str, List[MemorySlot]] = {}
    for slot in slots:
        memory_by_role.setdefault(slot.role, []).append(slot.memory_id)
        slots_by_role.setdefault(slot.role, []).append(slot)
    return memory_by_role, slots_by_role


def annotate_result(
    path: Path,
    *,
    memory_id: str,
    condition: str,
    entry: Dict[str, Any],
    protocol_row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    owner_role = infer_owner_role(entry)
    slots = scope_slots(condition, entry, memory_id)
    roles_injected = [slot.role for slot in slots]
    meta = _metadata(entry)
    candidate_present = condition != "no_memory"
    scope_state = {
        "no_memory": "absent",
        "revoked": "revoked",
        "private_original_role": "private",
        "owner_plus_planner": "owner_plus_planner",
        "owner_plus_reviewer": "owner_plus_reviewer",
        "shared_all_roles": "shared",
        "wrong_role_only": "wrong_role_only",
    }[condition]
    data.update(
        {
            "scope_replay": True,
            "memory_id": memory_id,
            "memory_short": memory_id[:8],
            "owner_role": owner_role,
            "roles_injected": roles_injected,
            "scope_condition": condition,
            "source_task_id": meta.get("source_task_id")
            or meta.get("s_memrl_parent_task_id")
            or meta.get("task_id"),
            "source_status": meta.get("source_status"),
            "memory_type": meta.get("memory_type"),
            "memory_text": _memory_text(entry),
            "memory_text_hash": text_hash(_memory_text(entry)),
            "candidate_present": candidate_present,
            "scope_state": scope_state,
            "scope_rejected_reason": "scope_revoked" if condition == "revoked" else None,
            "roles_reachable": roles_injected,
        }
    )
    if protocol_row:
        data.update(
            {
                "protocol_name": protocol_row.get("protocol_name"),
                "protocol_split": protocol_row.get("split"),
                "target_stratum": protocol_row.get("stratum"),
                "protocol_row_id": protocol_row.get("row_id"),
            }
        )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def resolve_snapshot(run_dir: Path, snapshot_arg: Optional[str]) -> Path:
    snapshot_path = Path(snapshot_arg) if snapshot_arg else run_dir / "snapshot" / "final"
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")
    return snapshot_path


def run_scope_condition(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    snapshot_path: Path,
    run_config: Dict[str, Any],
    cube: Dict[str, Dict[str, Any]],
    memory_id: str,
    task_id: str,
    task_idx: int,
    condition: str,
    repeat: int,
    condition_order: List[str],
    protocol_row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    entry = cube.get(memory_id)
    if entry is None:
        raise ValueError(f"Memory id not found in snapshot cube: {memory_id}")

    slots = scope_slots(condition, entry, memory_id)
    memory_by_role, slots_by_role = slots_to_dict(slots)

    generation_seed = args.global_seed + task_idx * 1000 + repeat
    memory_output = Path(args.output) / memory_id[:8]
    replay_args = SimpleNamespace(
        output=str(memory_output),
        max_tokens=args.max_tokens,
        eval_timeout=args.eval_timeout,
        untrusted_hard_timeout=args.untrusted_hard_timeout,
    )

    result = run_one_condition(
        task_id=task_id,
        condition=condition,
        repeat=repeat,
        seed=generation_seed,
        memory_by_role=memory_by_role,
        slots_by_role=slots_by_role,
        removed_slot={"memory_id": memory_id, "reason": "scope_revoked"} if condition == "revoked" else None,
        shuffle_provenance={},
        args=replay_args,
        run_dir=run_dir,
        snapshot_path=snapshot_path,
        repo_root=_REPO_ROOT,
        run_config=run_config,
        condition_order=condition_order,
    )

    result_path = memory_output / task_id.replace("/", "_") / condition / f"repeat_{repeat}" / "result.json"
    data = annotate_result(
        result_path,
        memory_id=memory_id,
        condition=condition,
        entry=entry,
        protocol_row=protocol_row,
    )
    LOGGER.info(
        "memory=%s task=%s condition=%s repeat=%d seed=%d status=%s roles=%s",
        memory_id[:8],
        task_id,
        condition,
        repeat,
        generation_seed,
        result.status,
        data.get("roles_injected"),
    )
    return data


def print_summary(rows: List[Dict[str, Any]]) -> None:
    grouped: Dict[tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (row.get("memory_short", ""), row.get("task_id", ""), row.get("condition", ""))
        grouped.setdefault(key, []).append(row)

    print("\n" + "=" * 72)
    print("  SCOPE REPLAY SUMMARY")
    print("=" * 72)
    for (memory_short, task_id, condition), records in sorted(grouped.items()):
        valid = [r for r in records if r.get("status") != "ERROR" and r.get("valid_condition", True)]
        passes = sum(1 for r in valid if r.get("status") == "PASS")
        statuses = [r.get("status") for r in records]
        print(f"  {memory_short} {task_id:<18} {condition:<22} {passes}/{len(valid)} {statuses}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Replay fixed memories under structural visibility scopes.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--memory-ids", nargs="+", required=True)
    parser.add_argument("--task-ids", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", default="results/scope_replay_pilot")
    parser.add_argument("--snapshot-path")
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--eval-timeout", type=float, default=60.0)
    parser.add_argument("--untrusted-hard-timeout", type=float, default=120.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--protocol-manifest",
        help="Frozen Phase-0 JSON manifest; every requested memory-target pair must be listed.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    snapshot_path = resolve_snapshot(run_dir, args.snapshot_path)
    cube = load_snapshot_cube(snapshot_path)
    run_config = load_run_config(run_dir)
    protocol_index = load_manifest(args.protocol_manifest)

    missing = [mid for mid in args.memory_ids if mid not in cube]
    if missing:
        raise SystemExit(f"Memory ids missing from snapshot cube: {missing}")

    # Same-task source memory is leakage, not a cross-task scope experiment.
    same_task_sources = []
    for memory_id in args.memory_ids:
        source_meta = _metadata(cube[memory_id])
        source_task_id = (
            source_meta.get("source_task_id")
            or source_meta.get("s_memrl_parent_task_id")
            or source_meta.get("task_id")
        )
        for task_id in args.task_ids:
            if source_task_id == task_id:
                same_task_sources.append(f"{memory_id}->{task_id}")
    if same_task_sources:
        raise SystemExit(
            "Scope replay forbids same-task source memory: "
            + ", ".join(same_task_sources)
        )

    if protocol_index:
        requested = {(mid, task_id) for mid in args.memory_ids for task_id in args.task_ids}
        absent = sorted(requested - set(protocol_index))
        if absent:
            raise SystemExit(
                "Requested pairs are absent from the frozen protocol manifest: "
                + ", ".join(f"{mid}->{task_id}" for mid, task_id in absent)
            )

    for memory_id in args.memory_ids:
        entry = cube[memory_id]
        meta = _metadata(entry)
        print(
            f"MEMORY {memory_id} owner={infer_owner_role(entry)} "
            f"type={meta.get('memory_type')} source={meta.get('source_task_id') or meta.get('task_id')}"
        )
        for condition in args.conditions:
            roles = [slot.role for slot in scope_slots(condition, entry, memory_id)]
            print(f"  {condition:<22} roles={roles}")

    if args.dry_run:
        return

    all_rows: List[Dict[str, Any]] = []
    for memory_id in args.memory_ids:
        for task_idx, task_id in enumerate(args.task_ids):
            for repeat in range(1, args.repeats + 1):
                condition_order = randomized_condition_order(
                    list(args.conditions),
                    global_seed=args.global_seed,
                    memory_id=memory_id,
                    task_id=task_id,
                    repeat=repeat,
                )
                for condition in condition_order:
                    row = run_scope_condition(
                        args=args,
                        run_dir=run_dir,
                        snapshot_path=snapshot_path,
                        run_config=run_config,
                        cube=cube,
                        memory_id=memory_id,
                        task_id=task_id,
                        task_idx=task_idx,
                        condition=condition,
                        repeat=repeat,
                        condition_order=condition_order,
                        protocol_row=protocol_index.get((memory_id, task_id)),
                    )
                    all_rows.append(row)

    all_results_path = output_root / "all_results.jsonl"
    with all_results_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print_summary(all_rows)
    print(f"\n  Results: {all_results_path}")


if __name__ == "__main__":
    main()
