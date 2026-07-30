#!/usr/bin/env python3
"""Strict analysis for independently seeded Phase-2 10x confirmation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CONDITIONS = ("no_memory", "private_original_role", "shared_all_roles")


def passed(row: dict[str, Any]) -> bool:
    return str(row.get("status_category") or row.get("status") or "").upper() == "PASS"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase-2 independent confirmation")
    parser.add_argument("results", help="Aggregate confirmation all_results.jsonl")
    parser.add_argument("--confirmation-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--margin", type=float, default=0.30)
    parser.add_argument("--baseline-tolerance", type=float, default=0.20)
    args = parser.parse_args()

    rows = [json.loads(x) for x in Path(args.results).read_text(encoding="utf-8").splitlines() if x.strip()]
    manifest = json.loads(Path(args.confirmation_manifest).read_text(encoding="utf-8"))
    selection = manifest.get("confirmation_selection") or {}
    controls = set(selection.get("control_row_ids") or [])
    nominees = set(selection.get("screening_nominees") or [])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row_id = row.get("phase2_row_id")
        if not row_id:
            raise SystemExit("Result missing phase2_row_id")
        grouped[str(row_id)].append(row)

    out_rows: list[dict[str, Any]] = []
    for row_id, records in sorted(grouped.items()):
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if record.get("condition") in CONDITIONS:
                by_condition[str(record["condition"])].append(record)
        n = {c: len(by_condition[c]) for c in CONDITIONS}
        if any(n[c] != args.repeats for c in CONDITIONS):
            raise SystemExit(f"{row_id} incomplete: {n}; expected {args.repeats} each")
        success = {c: sum(passed(x) for x in by_condition[c]) for c in CONDITIONS}
        rate = {c: success[c] / args.repeats for c in CONDITIONS}
        p_minus_s = rate["private_original_role"] - rate["shared_all_roles"]
        p_minus_n = rate["private_original_role"] - rate["no_memory"]
        s_minus_n = rate["shared_all_roles"] - rate["no_memory"]

        # A scope choice must beat the alternative and not materially harm
        # performance relative to the no-memory baseline.  Both conditions are
        # intentionally required to avoid promoting a less-bad toxic memory.
        if p_minus_s >= args.margin and p_minus_n >= -args.baseline_tolerance:
            label = "KEEP_PRIVATE"
            reason = "private_beats_shared_within_baseline_tolerance"
        elif -p_minus_s >= args.margin and s_minus_n >= -args.baseline_tolerance:
            label = "SHARE_CANDIDATE"
            reason = "shared_beats_private_within_baseline_tolerance"
        elif p_minus_n <= -args.margin and s_minus_n <= -args.margin:
            label = "REVOKE_CANDIDATE"
            reason = "both_memory_scopes_harm_relative_to_no_memory"
        else:
            label = "HOLD"
            reason = "no_confirmed_nonharmful_scope_advantage"

        first = records[0]
        out_rows.append({
            "row_id": row_id,
            "selection_group": "control" if row_id in controls else "screening_nominee" if row_id in nominees else "unknown",
            "source_task_id": first.get("phase2_source_task_id"),
            "target_task_id": first.get("task_id"),
            "memory_id": first.get("memory_id"),
            "owner_role": first.get("phase2_owner_role"),
            "stratum": first.get("phase2_stratum"),
            "no_memory_pass": success["no_memory"],
            "no_memory_rate": rate["no_memory"],
            "private_pass": success["private_original_role"],
            "private_rate": rate["private_original_role"],
            "shared_pass": success["shared_all_roles"],
            "shared_rate": rate["shared_all_roles"],
            "private_minus_shared": p_minus_s,
            "private_minus_no_memory": p_minus_n,
            "shared_minus_no_memory": s_minus_n,
            "confirmation_label": label,
            "confirmation_reason": reason,
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fields = list(out_rows[0])
    with (output / "confirmation_row_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    counts = Counter(x["confirmation_label"] for x in out_rows)
    group_counts = Counter(x["selection_group"] for x in out_rows)
    policy = {
        "schema_version": "s_memrl.phase2.confirmation_policy.v1",
        "evidence_only": True,
        "independent_confirmation": {"repeats": args.repeats, "margin": args.margin, "baseline_tolerance": args.baseline_tolerance},
        "rows": out_rows,
    }
    (output / "confirmation_policy_evidence_only.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# Phase-2 independent 10x confirmation",
        "",
        f"- Rows: {len(out_rows)} ({dict(sorted(group_counts.items()))})",
        f"- Labels: {dict(sorted(counts.items()))}",
        f"- Criterion: scope margin ≥ {args.margin:.2f}; selected scope may be at most {args.baseline_tolerance:.2f} below no-memory.",
        "- This is evidence-only. It defines no held-out evaluation result.",
        "",
        "| row | group | no-memory | private | shared | label |",
        "|---|---|---:|---:|---:|---|",
    ]
    for x in out_rows:
        md.append(f"| {x['row_id']} | {x['selection_group']} | {x['no_memory_rate']:.1%} | {x['private_rate']:.1%} | {x['shared_rate']:.1%} | {x['confirmation_label']} |")
    (output / "confirmation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("rows:", len(out_rows))
    print("labels:", dict(sorted(counts.items())))
    print("summary:", output / "confirmation_summary.md")
    print("policy:", output / "confirmation_policy_evidence_only.json")


if __name__ == "__main__":
    main()
