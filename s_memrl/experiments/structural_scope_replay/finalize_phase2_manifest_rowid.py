#!/usr/bin/env python3
"""Close exhausted Phase-2 hard-negative rows by their manifest ``row_id``.

Use after the preregistered cap of distinct, outcome-blind hard-negative
candidates has been reviewed.  Rejected exhausted rows leave ``entries`` so
they cannot accidentally be replayed; their full provenance is retained in a
separate audit field and file.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--decisions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-candidates", type=int, default=3)
    args = parser.parse_args()

    source_manifest = Path(args.manifest)
    decision_path = Path(args.decisions)
    output_dir = Path(args.output)
    if output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output_dir}")

    manifest = read_json(source_manifest)
    decision_doc = read_json(decision_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise SystemExit("Manifest must be an object containing an 'entries' list.")
    decisions = decision_doc.get("decisions") if isinstance(decision_doc, dict) else None
    if not isinstance(decisions, dict):
        raise SystemExit("Decision file must contain an object named 'decisions'.")

    pending = [row_id for row_id, x in decisions.items()
               if not isinstance(x, dict) or x.get("decision") == "PENDING"]
    invalid = [row_id for row_id, x in decisions.items()
               if not isinstance(x, dict) or x.get("decision") not in {"REJECT", "ACCEPT_HARD_NEGATIVE"}]
    if pending or invalid:
        raise SystemExit(f"Unfinalized decisions: pending={sorted(pending)}, invalid={sorted(invalid)}")

    exhausted = {row_id: x for row_id, x in decisions.items() if x["decision"] == "REJECT"}
    if not exhausted:
        raise SystemExit("No rejected rows to mark unavailable.")

    rows_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for entry in manifest["entries"]:
        if not isinstance(entry, dict) or not entry.get("row_id"):
            raise SystemExit("Every manifest entry must be an object with row_id.")
        row_id = str(entry["row_id"])
        if row_id in rows_by_id:
            duplicate_ids.append(row_id)
        rows_by_id[row_id] = entry
    if duplicate_ids:
        raise SystemExit(f"Duplicate row_id values in manifest: {sorted(set(duplicate_ids))}")

    missing = sorted(set(exhausted) - set(rows_by_id))
    if missing:
        raise SystemExit(f"Decision IDs do not exist in manifest entries: {missing}")

    unavailable = []
    kept = []
    for entry in manifest["entries"]:
        row_id = str(entry["row_id"])
        if row_id not in exhausted:
            kept.append(entry)
            continue
        if not entry.get("requires_manual_review", False):
            raise SystemExit(f"{row_id} is not marked requires_manual_review; refusing to deactivate it.")
        unavailable.append({
            "row_id": row_id,
            "selection_status": "NO_HARD_NEGATIVE_AVAILABLE",
            "active": False,
            "reason": f"{args.max_candidates}_distinct_candidates_rejected",
            "entry": copy.deepcopy(entry),
            "review": copy.deepcopy(exhausted[row_id]),
        })

    final_manifest = copy.deepcopy(manifest)
    final_manifest["entries"] = kept
    final_manifest["hard_negative_status"] = "final_with_unavailable_hard_negative_slots"
    final_manifest["hard_negative_unavailable"] = unavailable
    final_manifest["protocol_amendments"] = list(final_manifest.get("protocol_amendments") or []) + [{
        "name": "bounded_hard_negative_review",
        "max_distinct_candidates": args.max_candidates,
        "effect": "Rejected exhausted rows were excluded from active replay and retained in audit.",
        "unavailable_row_ids": sorted(exhausted),
    }]
    final_manifest["active_entry_count"] = len(kept)

    output_dir.mkdir(parents=True)
    manifest_out = output_dir / "phase2_manifest.json"
    audit_out = output_dir / "hard_negative_unavailable.json"
    manifest_out.write_text(json.dumps(final_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit_out.write_text(json.dumps({
        "schema_version": "s_memrl.phase2.hard_negative_unavailable.v1",
        "max_distinct_candidates": args.max_candidates,
        "unavailable": unavailable,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"active manifest: {manifest_out}")
    print(f"unavailable audit: {audit_out}")
    print(f"active entries: {len(kept)}")
    print(f"unavailable rows: {len(unavailable)}")


if __name__ == "__main__":
    main()
