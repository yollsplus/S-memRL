#!/usr/bin/env python3
"""Merge deterministic candidate pools into a target-disjoint Wave-2 manifest."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any


ALLOWED = {"similar", "random"}


def load(path: str) -> dict[str, Any]:
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("entries"), list):
        raise SystemExit(f"Invalid candidate manifest: {path}")
    return result


def get_prior_targets(manifest: dict[str, Any]) -> set[str]:
    targets = {str(x["target_task_id"]) for x in manifest["entries"] if x.get("target_task_id")}
    for x in manifest.get("hard_negative_unavailable", []) or []:
        entry = x.get("entry", {}) if isinstance(x, dict) else {}
        if isinstance(entry, dict) and entry.get("target_task_id"):
            targets.add(str(entry["target_task_id"]))
    return targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifests", nargs="+", required=True)
    parser.add_argument("--prior-manifest", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-entries", type=int, default=18)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output}")
    prior = load(args.prior_manifest)
    pools = [load(path) for path in args.candidate_manifests]
    source_ids = {x.strip() for x in Path(args.source_task_file).read_text(encoding="utf-8").splitlines() if x.strip()}
    forbidden = get_prior_targets(prior) | source_ids
    expected_slots = {(str(x["source_task_id"]), stratum) for x in prior.get("canonical_memories", []) for stratum in ALLOWED}
    if len(expected_slots) != 18:
        # canonical_memories has varied shapes historically; infer source ids from pool entries.
        expected_slots = {(str(x["source_task_id"]), stratum) for x in pools[0]["entries"] for stratum in ALLOWED}

    selected: list[dict[str, Any]] = []
    selected_slots: set[tuple[str, str]] = set()
    used_targets: set[str] = set()
    audit: list[dict[str, str]] = []
    for pool_index, pool in enumerate(pools):
        for entry in pool["entries"]:
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source_task_id", ""))
            target = str(entry.get("target_task_id", ""))
            stratum = str(entry.get("stratum", ""))
            slot = (source, stratum)
            if entry.get("split") != "evidence" or stratum not in ALLOWED or entry.get("requires_manual_review"):
                continue
            if slot in selected_slots:
                audit.append({"pool": str(pool_index), "row_id": str(entry.get("row_id")), "reason": "slot_already_filled"})
                continue
            if target in forbidden:
                audit.append({"pool": str(pool_index), "row_id": str(entry.get("row_id")), "reason": "target_seen_before_wave2"})
                continue
            if target in used_targets or target == source:
                audit.append({"pool": str(pool_index), "row_id": str(entry.get("row_id")), "reason": "target_duplicate_or_same_source"})
                continue
            new = copy.deepcopy(entry)
            new["row_id"] = f"W2_{source.rsplit('/', 1)[-1]}_{stratum}"
            new["wave"] = 2
            new["candidate_pool_index"] = pool_index
            selected.append(new)
            selected_slots.add(slot)
            used_targets.add(target)

    missing = sorted(expected_slots - selected_slots)
    if len(selected) < args.expected_entries or missing:
        raise SystemExit(f"Only {len(selected)} selected; missing slots={missing}. Add another candidate seed.")
    if len(selected) != args.expected_entries:
        raise SystemExit(f"Expected exactly {args.expected_entries} entries, got {len(selected)}")

    result = {
        "manifest_version": "s_memrl.phase2.wave2.v2",
        "run_dir": pools[0].get("run_dir"),
        "source_task_file": args.source_task_file,
        "selection_is_outcome_blind": True,
        "wave": 2,
        "hard_negative_status": "not_sampled_in_wave2",
        "canonical_memories": pools[0].get("canonical_memories"),
        "entries": sorted(selected, key=lambda x: x["row_id"]),
        "active_entry_count": len(selected),
        "wave2_selection": {
            "candidate_manifests": args.candidate_manifests,
            "prior_manifest": args.prior_manifest,
            "excluded_prior_or_source_targets": len(forbidden),
            "selection_rule": "first target-disjoint candidate per source_task_id x {similar,random}, ordered by supplied pool list",
            "audit": audit,
        },
    }
    output.mkdir(parents=True)
    out = output / "phase2_wave2_manifest.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("selected:", len(selected))
    print("by stratum:", dict(sorted(Counter(x["stratum"] for x in selected).items())))
    print("by owner role:", dict(sorted(Counter(x["owner_role"] for x in selected).items())))
    print("manifest:", out)


if __name__ == "__main__":
    main()
