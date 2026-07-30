#!/usr/bin/env python3
"""Run Phase-2 scope screening exactly on manifest rows.

The single-pair replay driver accepts lists of memory and task ids, which would
create a Cartesian product if it were called on a Phase-2 manifest directly.
This wrapper deliberately invokes it once per manifest entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_CONDITIONS = ["no_memory", "private_original_role", "shared_all_roles"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_seed(global_seed: int, row_id: str) -> int:
    """Give each manifest row a deterministic, independent seed block."""
    offset = int(hashlib.sha256(row_id.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000
    return global_seed + offset


def is_complete(row_dir: Path, expected: int) -> bool:
    results = row_dir / "all_results.jsonl"
    if not results.exists():
        return False
    try:
        return sum(1 for line in results.open(encoding="utf-8") if line.strip()) == expected
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifest-row Phase-2 screening runner")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-dir", required=True, help="Source role_retrieval run directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["evidence", "eval"], default="evidence")
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS,
                        choices=DEFAULT_CONDITIONS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--eval-timeout", type=float, default=60)
    parser.add_argument("--untrusted-hard-timeout", type=float, default=120)
    parser.add_argument("--max-entries", type=int, default=None,
                        help="Cap entries for a smoke run; default: all selected rows")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")

    manifest_path = Path(args.manifest)
    source_run = Path(args.run_dir)
    output_dir = Path(args.output)
    manifest = read_json(manifest_path)
    entries = manifest.get("entries") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise SystemExit("Manifest must contain an entries list")
    selected = [x for x in entries if isinstance(x, dict) and x.get("split") == args.split]
    if args.max_entries is not None:
        selected = selected[:args.max_entries]
    if not selected:
        raise SystemExit(f"No active entries for split={args.split}")

    required = {"row_id", "memory_id", "target_task_id", "source_task_id", "owner_role"}
    for entry in selected:
        missing = sorted(required - set(entry))
        if missing:
            raise SystemExit(f"{entry.get('row_id', '<unknown>')} missing fields: {missing}")
        if entry["target_task_id"] == entry["source_task_id"]:
            raise SystemExit(f"Same-task leakage in {entry['row_id']}: {entry['source_task_id']}")

    replay = Path(__file__).with_name("replay_scope.py")
    if not replay.exists():
        raise SystemExit(f"Missing replay driver: {replay}")
    expected = args.repeats * len(args.conditions)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "screening_config.json").write_text(json.dumps({
        "manifest": str(manifest_path),
        "source_run": str(source_run),
        "split": args.split,
        "conditions": args.conditions,
        "repeats": args.repeats,
        "global_seed": args.global_seed,
        "active_entries_selected": [x["row_id"] for x in selected],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    aggregate: list[dict[str, Any]] = []
    for index, entry in enumerate(selected, start=1):
        row_id = str(entry["row_id"])
        row_dir = output_dir / row_id
        row_seed = stable_seed(args.global_seed, row_id)
        if args.resume and is_complete(row_dir, expected):
            print(f"[{index}/{len(selected)}] {row_id}: already complete; skipping")
        else:
            command = [
                sys.executable, str(replay),
                "--run-dir", str(source_run),
                "--memory-ids", str(entry["memory_id"]),
                "--task-ids", str(entry["target_task_id"]),
                "--conditions", *args.conditions,
                "--repeats", str(args.repeats),
                "--global-seed", str(row_seed),
                "--max-tokens", str(args.max_tokens),
                "--eval-timeout", str(args.eval_timeout),
                "--untrusted-hard-timeout", str(args.untrusted_hard_timeout),
                "--output", str(row_dir),
            ]
            print(f"[{index}/{len(selected)}] {row_id} memory={entry['memory_id'][:8]} target={entry['target_task_id']}")
            if args.dry_run:
                print(" ", subprocess.list2cmdline(command))
                continue
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                raise SystemExit(f"{row_id} failed with exit code {completed.returncode}; resume is safe after fixing it")
            if not is_complete(row_dir, expected):
                raise SystemExit(f"{row_id} returned success but has incomplete results; expected {expected} rows")

        row_results = row_dir / "all_results.jsonl"
        if row_results.exists():
            for line in row_results.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                result = json.loads(line)
                result["phase2_row_id"] = row_id
                result["phase2_split"] = entry["split"]
                result["phase2_stratum"] = entry["stratum"]
                result["phase2_source_task_id"] = entry["source_task_id"]
                result["phase2_owner_role"] = entry["owner_role"]
                result["phase2_entry_seed"] = row_seed
                aggregate.append(result)

    if not args.dry_run:
        aggregate_path = output_dir / "all_results.jsonl"
        aggregate_path.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in aggregate),
            encoding="utf-8",
        )
        print(f"aggregate results: {aggregate_path}")
        print(f"aggregate rows: {len(aggregate)}")


if __name__ == "__main__":
    main()
