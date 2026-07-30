#!/usr/bin/env python3
"""Summarize Phase-2 3x evidence screening and nominate confirmation pairs.

Screening is deliberately high-recall.  Its labels are not conclusions: only
the independently seeded 10x confirmation block can establish a confirmed
scope-direction label.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CONDITIONS = ("no_memory", "private_original_role", "shared_all_roles")


def is_pass(record: dict[str, Any]) -> bool:
    return str(record.get("status_category") or record.get("status") or "").upper() == "PASS"


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase-2 evidence screening")
    parser.add_argument("results", help="Aggregate all_results.jsonl from run_phase2_screening.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-repeats", type=int, default=3)
    parser.add_argument("--margin", type=float, default=1 / 3)
    args = parser.parse_args()

    if args.min_repeats < 1 or not 0 <= args.margin <= 1:
        raise SystemExit("Invalid --min-repeats or --margin")
    records = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise SystemExit("No result rows")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        row_id = record.get("phase2_row_id")
        if not row_id:
            raise SystemExit("Result is missing phase2_row_id; use run_phase2_screening.py aggregate output")
        grouped[str(row_id)].append(record)

    summary_rows: list[dict[str, Any]] = []
    nominees: list[dict[str, Any]] = []
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)

    for row_id, rows in sorted(grouped.items()):
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_repeat: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in rows:
            condition = str(row.get("condition"))
            if condition not in CONDITIONS:
                continue
            by_condition[condition].append(row)
            by_repeat[int(row.get("repeat", -1))][condition] = row

        counts = {condition: len(by_condition[condition]) for condition in CONDITIONS}
        passes = {condition: sum(is_pass(x) for x in by_condition[condition]) for condition in CONDITIONS}
        rates = {condition: (passes[condition] / counts[condition] if counts[condition] else None) for condition in CONDITIONS}
        complete = all(counts[c] >= args.min_repeats for c in CONDITIONS)

        paired = Counter()
        for repeat_rows in by_repeat.values():
            baseline = repeat_rows.get("no_memory")
            if baseline is None:
                continue
            for condition, prefix in (("private_original_role", "private"), ("shared_all_roles", "shared")):
                treatment = repeat_rows.get(condition)
                if treatment is None:
                    continue
                if not is_pass(baseline) and is_pass(treatment):
                    paired[f"{prefix}_help"] += 1
                if is_pass(baseline) and not is_pass(treatment):
                    paired[f"{prefix}_hurt"] += 1

        private_minus_shared = None if not complete else rates["private_original_role"] - rates["shared_all_roles"]
        private_minus_no = None if not complete else rates["private_original_role"] - rates["no_memory"]
        shared_minus_no = None if not complete else rates["shared_all_roles"] - rates["no_memory"]
        reasons: list[str] = []
        if complete and abs(private_minus_shared) >= args.margin:
            reasons.append("private_shared_margin")
        if paired["private_help"] or paired["private_hurt"]:
            reasons.append("private_vs_no_flip")
        if paired["shared_help"] or paired["shared_hurt"]:
            reasons.append("shared_vs_no_flip")
        nomination = "NOMINATE" if reasons else ("INCOMPLETE" if not complete else "HOLD")

        first = rows[0]
        row = {
            "row_id": row_id,
            "memory_id": first.get("memory_id"),
            "source_task_id": first.get("phase2_source_task_id"),
            "target_task_id": first.get("task_id"),
            "owner_role": first.get("phase2_owner_role"),
            "stratum": first.get("phase2_stratum"),
            "no_memory_n": counts["no_memory"],
            "no_memory_pass": passes["no_memory"],
            "no_memory_rate": rates["no_memory"],
            "private_n": counts["private_original_role"],
            "private_pass": passes["private_original_role"],
            "private_rate": rates["private_original_role"],
            "shared_n": counts["shared_all_roles"],
            "shared_pass": passes["shared_all_roles"],
            "shared_rate": rates["shared_all_roles"],
            "private_minus_shared": private_minus_shared,
            "private_minus_no_memory": private_minus_no,
            "shared_minus_no_memory": shared_minus_no,
            "private_help": paired["private_help"],
            "private_hurt": paired["private_hurt"],
            "shared_help": paired["shared_help"],
            "shared_hurt": paired["shared_hurt"],
            "nomination": nomination,
            "nomination_reasons": ";".join(reasons),
        }
        summary_rows.append(row)
        source_stats[str(first.get("phase2_source_task_id"))][nomination] += 1
        if nomination == "NOMINATE":
            nominees.append(row)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fields = list(summary_rows[0])
    write_csv(output / "screening_row_summary.csv", summary_rows, fields)
    nominee_path = output / "confirmation_nominees.json"
    nominee_path.write_text(json.dumps({
        "schema_version": "s_memrl.phase2.screening_nominees.v1",
        "screening_only": True,
        "min_repeats": args.min_repeats,
        "margin": args.margin,
        "nominees": nominees,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    source_rows = [
        {"source_task_id": source, "nominate": counter["NOMINATE"], "hold": counter["HOLD"], "incomplete": counter["INCOMPLETE"]}
        for source, counter in sorted(source_stats.items())
    ]
    write_csv(output / "screening_source_summary.csv", source_rows, ["source_task_id", "nominate", "hold", "incomplete"])
    strata = Counter(row["stratum"] for row in summary_rows)
    markdown = [
        "# Phase-2 evidence screening (3x)",
        "",
        f"- Active evidence rows: {len(summary_rows)}",
        f"- Nominated for independent 10x confirmation: {len(nominees)}",
        f"- Margin: {args.margin:.3f}",
        "- This is a high-recall screening result, not a causal or final performance claim.",
        "",
        "## Rows by stratum",
        "",
    ]
    markdown += [f"- {key}: {value}" for key, value in sorted(strata.items())]
    markdown += ["", "## Nominees", ""]
    markdown += [
        f"- {row['row_id']} ({row['stratum']}): private={row['private_rate']:.3f}, shared={row['shared_rate']:.3f}, no_memory={row['no_memory_rate']:.3f}; {row['nomination_reasons']}"
        for row in nominees
    ] or ["- None"]
    (output / "screening_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"rows: {len(summary_rows)}")
    print(f"nominees: {len(nominees)}")
    print(f"row summary: {output / 'screening_row_summary.csv'}")
    print(f"nominee manifest: {nominee_path}")


if __name__ == "__main__":
    main()
