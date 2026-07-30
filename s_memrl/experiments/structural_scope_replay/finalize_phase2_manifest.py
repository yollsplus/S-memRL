#!/usr/bin/env python3
"""Finalize a Phase-2 manifest after bounded hard-negative review.

This is deliberately separate from ``freeze_phase2_manifest.py``.  The latter
implements one review/replacement round; this tool closes an exhausted review
slot without inventing another candidate.  A rejected row is removed from the
active replay pool and retained verbatim in ``hard_negative_unavailable`` for
audit.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


UNAVAILABLE = "NO_HARD_NEGATIVE_AVAILABLE"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def remove_exhausted_rows(
    node: Any,
    exhausted: dict[str, dict[str, Any]],
    removed: list[dict[str, Any]],
) -> Any:
    """Recursively remove manifest list entries addressed by pair_id.

    The manifest has historically stored replay candidates in lists.  Keeping
    the traversal schema-tolerant makes the finalizer compatible with both the
    draft and frozen manifest versions without guessing a top-level list name.
    """
    if isinstance(node, list):
        kept = []
        for item in node:
            if isinstance(item, dict) and item.get("pair_id") in exhausted:
                pair_id = str(item["pair_id"])
                removed.append({
                    "pair_id": pair_id,
                    "candidate": copy.deepcopy(item),
                    "review": copy.deepcopy(exhausted[pair_id]),
                })
                continue
            kept.append(remove_exhausted_rows(item, exhausted, removed))
        return kept
    if isinstance(node, dict):
        return {
            key: remove_exhausted_rows(value, exhausted, removed)
            for key, value in node.items()
            if key != "hard_negative_unavailable"
        }
    return node


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Close exhausted Phase-2 hard-negative slots without replacement."
    )
    parser.add_argument("--manifest", required=True, help="Current frozen-v2 manifest")
    parser.add_argument("--decisions", required=True, help="Round-3 reviewed decision file")
    parser.add_argument("--output", required=True, help="Output directory for final manifest")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=3,
        help="Documented candidate-review cap; default: 3",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    decisions_path = Path(args.decisions)
    output_dir = Path(args.output)
    if output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output_dir}")

    manifest = load_json(manifest_path)
    decision_doc = load_json(decisions_path)
    decisions = decision_doc.get("decisions") if isinstance(decision_doc, dict) else None
    if not isinstance(decisions, dict):
        raise SystemExit("Decision file must contain an object named 'decisions'.")

    pending = [
        pair_id for pair_id, entry in decisions.items()
        if not isinstance(entry, dict) or entry.get("decision") == "PENDING"
    ]
    if pending:
        raise SystemExit(f"Pending review decisions: {', '.join(sorted(pending))}")

    invalid = [
        pair_id for pair_id, entry in decisions.items()
        if not isinstance(entry, dict) or entry.get("decision") not in {"REJECT", "ACCEPT_HARD_NEGATIVE"}
    ]
    if invalid:
        raise SystemExit(f"Invalid review decisions: {', '.join(sorted(invalid))}")

    exhausted = {
        str(pair_id): entry
        for pair_id, entry in decisions.items()
        if entry.get("decision") == "REJECT"
    }
    if not exhausted:
        raise SystemExit("No REJECT decisions to close as unavailable.")

    removed: list[dict[str, Any]] = []
    final_manifest = remove_exhausted_rows(copy.deepcopy(manifest), exhausted, removed)
    removed_ids = [entry["pair_id"] for entry in removed]
    missing = sorted(set(exhausted) - set(removed_ids))
    duplicates = sorted({pair_id for pair_id in removed_ids if removed_ids.count(pair_id) > 1})
    if missing or duplicates:
        raise SystemExit(
            "Manifest/decision mismatch; no output written. "
            f"missing={missing}, duplicate_rows={duplicates}"
        )

    unavailable = []
    for entry in sorted(removed, key=lambda x: x["pair_id"]):
        candidate = entry["candidate"]
        review = entry["review"]
        unavailable.append({
            "pair_id": entry["pair_id"],
            "selection_status": UNAVAILABLE,
            "active": False,
            "reason": f"{args.max_candidates}_distinct_candidates_rejected",
            "candidate": candidate,
            "review": review,
        })

    if not isinstance(final_manifest, dict):
        raise SystemExit("Top-level manifest must be a JSON object.")
    final_manifest["hard_negative_unavailable"] = unavailable
    final_manifest["phase2_manifest_status"] = "FINAL_WITH_UNAVAILABLE_HARD_NEGATIVE_SLOTS"
    final_manifest["protocol_amendments"] = list(final_manifest.get("protocol_amendments") or []) + [{
        "name": "bounded_hard_negative_review",
        "max_distinct_candidates": args.max_candidates,
        "decision": "After the cap, rejected hard-negative slots are excluded from replay and retained for audit.",
        "unavailable_pair_ids": sorted(exhausted),
    }]

    output_dir.mkdir(parents=True)
    out_manifest = output_dir / "phase2_manifest.json"
    out_audit = output_dir / "hard_negative_unavailable.json"
    out_manifest.write_text(json.dumps(final_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_audit.write_text(json.dumps({
        "schema_version": "s_memrl.phase2.hard_negative_unavailable.v1",
        "max_distinct_candidates": args.max_candidates,
        "unavailable": unavailable,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"active manifest: {out_manifest}")
    print(f"unavailable audit: {out_audit}")
    print(f"closed unavailable slots: {len(unavailable)}")


if __name__ == "__main__":
    main()
