#!/usr/bin/env python3
"""Validate a frozen Phase-2 structural scope manifest without model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


VALID_ROLES = {"planner", "coder", "reviewer"}
VALID_SPLITS = {"evidence", "eval"}
VALID_STRATA = {"similar", "hard_negative", "hard_negative_candidate", "random"}


def payload(entry: dict[str, Any]) -> dict[str, Any]:
    value = entry.get("payload")
    return value if isinstance(value, dict) else entry


def metadata(entry: dict[str, Any]) -> dict[str, Any]:
    value = payload(entry).get("metadata")
    return value if isinstance(value, dict) else {}


def memory_text(entry: dict[str, Any]) -> str:
    meta = metadata(entry)
    return str(meta.get("procedural") or payload(entry).get("memory") or entry.get("memory") or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--allow-draft", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest.get("entries") or []
    if not entries:
        raise SystemExit("Manifest has no entries")

    source_task_ids = {line.strip() for line in Path(args.source_task_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    cube_path = Path(args.run_dir) / "snapshot" / "final" / "cube" / "textual_memory.json"
    cube_data = json.loads(cube_path.read_text(encoding="utf-8"))
    cube = {str(x.get("id") or x.get("memory_id")): x for x in cube_data}

    errors: list[str] = []
    warnings: list[str] = []
    row_ids: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    source_to_memory: dict[str, set[str]] = defaultdict(set)
    target_splits: dict[str, set[str]] = defaultdict(set)
    counts = Counter()

    for row in entries:
        row_id = str(row.get("row_id") or "")
        memory_id = str(row.get("memory_id") or "")
        source = str(row.get("source_task_id") or "")
        target = str(row.get("target_task_id") or "")
        split = str(row.get("split") or "")
        stratum = str(row.get("stratum") or "")
        role = str(row.get("owner_role") or "")
        if not row_id or row_id in row_ids:
            errors.append(f"duplicate/missing row_id: {row_id}")
        row_ids.add(row_id)
        if split not in VALID_SPLITS:
            errors.append(f"{row_id}: invalid split {split}")
        if stratum not in VALID_STRATA:
            errors.append(f"{row_id}: invalid stratum {stratum}")
        if stratum == "hard_negative_candidate" and not args.allow_draft:
            errors.append(f"{row_id}: hard-negative candidate has not been manually confirmed")
        if role not in VALID_ROLES:
            errors.append(f"{row_id}: invalid owner role {role}")
        if source == target:
            errors.append(f"{row_id}: same-task source leakage {source}")
        if target in source_task_ids:
            errors.append(f"{row_id}: target is part of source-run task set {target}")
        pair = (memory_id, target)
        if pair in pairs:
            errors.append(f"{row_id}: duplicate memory-target pair {pair}")
        pairs.add(pair)
        source_to_memory[source].add(memory_id)
        target_splits[target].add(split)
        counts[(split, stratum)] += 1
        entry = cube.get(memory_id)
        if entry is None:
            errors.append(f"{row_id}: memory id absent from final cube {memory_id}")
        else:
            actual_hash = hashlib.sha256(memory_text(entry).encode("utf-8")).hexdigest()
            if actual_hash != row.get("memory_text_hash"):
                errors.append(f"{row_id}: memory text hash does not match snapshot")

    for target, splits in target_splits.items():
        if len(splits) > 1:
            errors.append(f"target appears in both evidence and eval: {target}")
    for source, memory_ids in source_to_memory.items():
        if len(memory_ids) != 1:
            errors.append(f"source has multiple canonical memories: {source} -> {sorted(memory_ids)}")

    expected_sources = set(source_to_memory)
    canonical_sources = {str(x.get("source_task_id") or "") for x in manifest.get("canonical_memories") or []}
    if expected_sources != canonical_sources:
        errors.append("manifest entries and canonical_memories disagree on source task set")
    if len(expected_sources) < 6:
        warnings.append(f"only {len(expected_sources)} independent source tasks; treat as pilot scale")

    print("independent source tasks:", len(expected_sources))
    print("entries:", len(entries))
    for key, value in sorted(counts.items()):
        print(f"{key[0]} / {key[1]}: {value}")
    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print("ERROR:", error)
        raise SystemExit(1)
    print("PHASE-2 MANIFEST: ALL OK")


if __name__ == "__main__":
    main()
