#!/usr/bin/env python3
"""Create a fixed 10x confirmation manifest from Phase-2 screening output."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Final Phase-2 manifest")
    parser.add_argument("--screening-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--controls", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output}")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    summaries = list(csv.DictReader(open(args.screening_csv, encoding="utf-8")))
    evidence = {str(x["row_id"]): x for x in manifest.get("entries", []) if x.get("split") == "evidence"}
    if not evidence:
        raise SystemExit("No evidence entries in manifest")

    nominated_ids = [r["row_id"] for r in summaries if r["nomination"] == "NOMINATE"]
    if not nominated_ids or any(row_id not in evidence for row_id in nominated_ids):
        raise SystemExit("Screening nominees do not match active evidence entries")
    hold_ids = [r["row_id"] for r in summaries if r["nomination"] == "HOLD" and r["row_id"] in evidence]
    if args.controls > len(hold_ids):
        raise SystemExit(f"Requested {args.controls} controls but only {len(hold_ids)} HOLD rows exist")

    rng = random.Random(args.seed)
    control_ids = sorted(rng.sample(sorted(hold_ids), args.controls))
    selected_ids = nominated_ids + control_ids
    selected_entries = [evidence[row_id] for row_id in selected_ids]

    confirmation = dict(manifest)
    confirmation["entries"] = selected_entries
    confirmation["phase2_manifest_status"] = "fixed_independent_10x_confirmation"
    confirmation["confirmation_selection"] = {
        "screening_result": str(args.screening_csv),
        "screening_nominees": nominated_ids,
        "control_selection": "uniform_without_replacement_from_screening_HOLD_evidence_rows",
        "control_seed": args.seed,
        "control_row_ids": control_ids,
        "all_row_ids": selected_ids,
        "independent_confirmation_global_seed": 10042,
        "repeats": 10,
        "conditions": ["no_memory", "private_original_role", "shared_all_roles"],
    }
    output.mkdir(parents=True)
    (output / "phase2_confirmation_manifest.json").write_text(
        json.dumps(confirmation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("nominated:", len(nominated_ids), nominated_ids)
    print("controls:", len(control_ids), control_ids)
    print("total:", len(selected_entries))
    print("manifest:", output / "phase2_confirmation_manifest.json")


if __name__ == "__main__":
    main()
