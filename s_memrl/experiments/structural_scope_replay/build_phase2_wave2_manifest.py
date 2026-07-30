#!/usr/bin/env python3
"""Select an outcome-blind, target-disjoint Wave-2 evidence manifest.

Input is a fresh deterministic draft produced by build_phase2_manifest_balanced.
Wave 2 intentionally uses only already-safe ``similar`` and ``random`` evidence
rows; hard-negative construction remains a separately audited data process.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any


ALLOWED_STRATA = {"similar", "random"}


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise SystemExit(f"Invalid manifest: {path}")
    return data


def prior_targets(manifest: dict[str, Any]) -> set[str]:
    targets = {
        str(entry["target_task_id"])
        for entry in manifest.get("entries", [])
        if isinstance(entry, dict) and entry.get("target_task_id")
    }
    for item in manifest.get("hard_negative_unavailable", []) or []:
        if isinstance(item, dict):
            entry = item.get("entry") or item.get("candidate") or {}
            if isinstance(entry, dict) and entry.get("target_task_id"):
                targets.add(str(entry["target_task_id"]))
    return targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--prior-manifest", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-entries", type=int, default=18)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output}")
    candidate = load(Path(args.candidate_manifest))
    prior = load(Path(args.prior_manifest))
    source_ids = {x.strip() for x in Path(args.source_task_file).read_text(encoding="utf-8").splitlines() if x.strip()}
    forbidden_targets = prior_targets(prior) | source_ids

    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    used_targets: set[str] = set()
    for entry in candidate["entries"]:
        if not isinstance(entry, dict):
            continue
        row_id = str(entry.get("row_id", ""))
        target = str(entry.get("target_task_id", ""))
        if entry.get("split") != "evidence" or entry.get("stratum") not in ALLOWED_STRATA:
            rejected.append({"row_id": row_id, "reason": "not_wave2_similar_or_random_evidence"})
            continue
        if entry.get("requires_manual_review"):
            rejected.append({"row_id": row_id, "reason": "requires_manual_review"})
            continue
        if target in forbidden_targets:
            rejected.append({"row_id": row_id, "reason": "target_seen_in_prior_or_source_pool"})
            continue
        if target in used_targets:
            rejected.append({"row_id": row_id, "reason": "duplicate_target_in_wave2"})
            continue
        if target == str(entry.get("source_task_id")):
            rejected.append({"row_id": row_id, "reason": "same_task_source_target"})
            continue
        new_entry = copy.deepcopy(entry)
        new_entry["row_id"] = f"W2_{row_id}"
        new_entry["wave"] = 2
        selected.append(new_entry)
        used_targets.add(target)

    if len(selected) < args.min_entries:
        counts = Counter(x["reason"] for x in rejected)
        raise SystemExit(
            f"Only {len(selected)} new entries; require {args.min_entries}. "
            f"Try another draft seed. Rejections: {dict(counts)}"
        )

    result = {
        "manifest_version": "s_memrl.phase2.wave2.v1",
        "run_dir": candidate.get("run_dir"),
        "source_task_file": str(args.source_task_file),
        "selection_is_outcome_blind": True,
        "wave": 2,
        "hard_negative_status": "not_sampled_in_wave2",
        "canonical_memories": candidate.get("canonical_memories"),
        "entries": selected,
        "active_entry_count": len(selected),
        "wave2_selection": {
            "candidate_manifest": str(args.candidate_manifest),
            "prior_manifest": str(args.prior_manifest),
            "excluded_prior_target_count": len(forbidden_targets),
            "allowed_strata": sorted(ALLOWED_STRATA),
            "rejected_candidate_rows": rejected,
        },
    }
    output.mkdir(parents=True)
    (output / "phase2_wave2_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("selected:", len(selected))
    print("by stratum:", dict(sorted(Counter(x["stratum"] for x in selected).items())))
    print("by owner role:", dict(sorted(Counter(x["owner_role"] for x in selected).items())))
    print("manifest:", output / "phase2_wave2_manifest.json")


if __name__ == "__main__":
    main()
