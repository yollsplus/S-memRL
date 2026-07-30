#!/usr/bin/env python3
"""Analyze structural scope replay results.

Input:
    One or more all_results.jsonl files produced by replay_scope.py.

Output:
    case_policy_comparison.csv
    condition_summary.csv
    structural_scope_summary.md

This script is deliberately offline: it does not rerun generation or evaluation.
It only compares observed outcomes under different visibility scopes.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PASS = "PASS"
DEFAULT_POLICY_CONDITIONS = (
    "no_memory",
    "private_original_role",
    "shared_all_roles",
    "revoked",
)


def norm_status(row: Dict[str, Any]) -> str:
    status = str(row.get("status_category") or row.get("status") or "").upper()
    return status or "INVALID"


def is_valid(row: Dict[str, Any]) -> bool:
    return norm_status(row) != "ERROR" and bool(row.get("valid_condition", True))


def short_id(row: Dict[str, Any]) -> str:
    return str(row.get("memory_short") or row.get("memory_id") or "")[:8]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            row["_input_file"] = str(path)
            rows.append(row)
    return rows


def load_rows(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    return rows


def group_by_case(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not is_valid(row):
            continue
        mid = short_id(row)
        task_id = str(row.get("task_id") or "")
        if not mid or not task_id:
            continue
        grouped[(mid, task_id)].append(row)
    return grouped


def summarize_condition(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    statuses = [norm_status(row) for row in rows]
    pass_count = sum(1 for status in statuses if status == PASS)
    return {
        "n": len(rows),
        "pass": pass_count,
        "pass_rate": pass_count / len(rows) if rows else 0.0,
        "statuses": statuses,
    }


def majority_status(rows: List[Dict[str, Any]]) -> str:
    summary = summarize_condition(rows)
    return PASS if summary["pass_rate"] >= 0.5 else "FAIL"


def delta_vs_baseline(baseline: str, status: str) -> str:
    if baseline != PASS and status == PASS:
        return "HELP"
    if baseline == PASS and status != PASS:
        return "HURT"
    return "SAME"


def policy_for_case(condition_rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summaries = {cond: summarize_condition(rows) for cond, rows in condition_rows.items()}
    no_memory = summaries.get("no_memory", {"pass_rate": 0.0, "n": 0, "pass": 0})
    private = summaries.get("private_original_role", {"pass_rate": 0.0, "n": 0, "pass": 0})
    shared = summaries.get("shared_all_roles", {"pass_rate": 0.0, "n": 0, "pass": 0})
    revoked = summaries.get("revoked", {"pass_rate": 0.0, "n": 0, "pass": 0})

    candidates = {
        "no_memory": no_memory,
        "private_original_role": private,
        "shared_all_roles": shared,
        "revoked": revoked,
    }
    best_condition = max(candidates.items(), key=lambda item: (item[1]["pass_rate"], item[1]["pass"]))[0]

    if shared["pass_rate"] > private["pass_rate"]:
        relation = "shared>private"
    elif shared["pass_rate"] < private["pass_rate"]:
        relation = "private>shared"
    else:
        relation = "shared=private"

    return {
        "best_condition": best_condition,
        "private_minus_shared": private["pass_rate"] - shared["pass_rate"],
        "shared_minus_private": shared["pass_rate"] - private["pass_rate"],
        "shared_vs_private": relation,
        "shared_hurt_vs_no_memory": shared["pass_rate"] < no_memory["pass_rate"],
        "private_help_vs_no_memory": private["pass_rate"] > no_memory["pass_rate"],
        "revoked_minus_no_memory": revoked["pass_rate"] - no_memory["pass_rate"],
    }


def write_condition_summary(rows: List[Dict[str, Any]], out_path: Path) -> None:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not is_valid(row):
            continue
        grouped[(short_id(row), str(row.get("task_id") or ""), str(row.get("condition") or ""))].append(row)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "memory_short",
                "task_id",
                "condition",
                "n",
                "pass",
                "pass_rate",
                "statuses",
            ],
        )
        writer.writeheader()
        for (mid, task_id, condition), rs in sorted(grouped.items()):
            summary = summarize_condition(rs)
            writer.writerow(
                {
                    "memory_short": mid,
                    "task_id": task_id,
                    "condition": condition,
                    "n": summary["n"],
                    "pass": summary["pass"],
                    "pass_rate": f"{summary['pass_rate']:.4f}",
                    "statuses": " ".join(summary["statuses"]),
                }
            )


def write_policy_comparison(rows: List[Dict[str, Any]], out_path: Path) -> List[Dict[str, Any]]:
    case_rows: List[Dict[str, Any]] = []
    for (mid, task_id), rs in sorted(group_by_case(rows).items()):
        by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rs:
            by_condition[str(row.get("condition") or "")].append(row)
        summaries = {cond: summarize_condition(by_condition.get(cond, [])) for cond in DEFAULT_POLICY_CONDITIONS}
        policy = policy_for_case(by_condition)
        source_task_id = next((row.get("source_task_id") for row in rs if row.get("source_task_id")), "")
        owner_role = next((row.get("owner_role") for row in rs if row.get("owner_role")), "")
        memory_id = next((row.get("memory_id") for row in rs if row.get("memory_id")), mid)
        record = {
            "memory_short": mid,
            "memory_id": memory_id,
            "source_task_id": source_task_id,
            "owner_role": owner_role,
            "target_task_id": task_id,
            "no_memory_pass": summaries["no_memory"]["pass"],
            "no_memory_n": summaries["no_memory"]["n"],
            "no_memory_rate": summaries["no_memory"]["pass_rate"],
            "private_pass": summaries["private_original_role"]["pass"],
            "private_n": summaries["private_original_role"]["n"],
            "private_rate": summaries["private_original_role"]["pass_rate"],
            "shared_pass": summaries["shared_all_roles"]["pass"],
            "shared_n": summaries["shared_all_roles"]["n"],
            "shared_rate": summaries["shared_all_roles"]["pass_rate"],
            "revoked_pass": summaries["revoked"]["pass"],
            "revoked_n": summaries["revoked"]["n"],
            "revoked_rate": summaries["revoked"]["pass_rate"],
            **policy,
        }
        case_rows.append(record)

    fieldnames = [
        "memory_short",
        "memory_id",
        "source_task_id",
        "owner_role",
        "target_task_id",
        "no_memory_pass",
        "no_memory_n",
        "no_memory_rate",
        "private_pass",
        "private_n",
        "private_rate",
        "shared_pass",
        "shared_n",
        "shared_rate",
        "revoked_pass",
        "revoked_n",
        "revoked_rate",
        "best_condition",
        "private_minus_shared",
        "shared_minus_private",
        "shared_vs_private",
        "shared_hurt_vs_no_memory",
        "private_help_vs_no_memory",
        "revoked_minus_no_memory",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in case_rows:
            row = dict(record)
            for key, value in list(row.items()):
                if isinstance(value, float):
                    row[key] = f"{value:.4f}"
            writer.writerow(row)
    return case_rows


def write_markdown(case_rows: List[Dict[str, Any]], out_path: Path) -> None:
    shared_gt_private = [row for row in case_rows if row["shared_vs_private"] == "shared>private"]
    private_gt_shared = [row for row in case_rows if row["shared_vs_private"] == "private>shared"]

    lines: List[str] = []
    lines.append("# Structural Scope Replay Summary")
    lines.append("")
    lines.append("This offline summary compares observed pass rates under structural visibility scopes.")
    lines.append("")
    lines.append("## Policy Comparison")
    lines.append("")
    lines.append("| memory | target | owner | no_memory | private | shared | revoked | best | shared vs private |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|---|")
    for row in case_rows:
        lines.append(
            "| {memory_short} | {target_task_id} | {owner_role} | "
            "{no_memory_pass}/{no_memory_n} | {private_pass}/{private_n} | "
            "{shared_pass}/{shared_n} | {revoked_pass}/{revoked_n} | "
            "{best_condition} | {shared_vs_private} |".format(**row)
        )
    lines.append("")
    lines.append("## Pilot Takeaway")
    lines.append("")
    lines.append(f"- Cases where private beats shared: {len(private_gt_shared)}")
    lines.append(f"- Cases where shared beats private: {len(shared_gt_private)}")
    lines.append("")
    if private_gt_shared:
        lines.append("Observed private>shared cases support the claim that promotion to shared scope can invert memory utility.")
    if not shared_gt_private:
        lines.append("No shared>private case is present in this input set; the next pilot should deliberately search for positive promotion examples.")
    lines.append("")
    lines.append("## Next Search Target")
    lines.append("")
    lines.append("To show structural credit is not just a demotion filter, run the same replay on candidate memories where shared visibility is expected to help, such as cross-role constraints or reviewer-oriented edge-case memories.")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze S-MemRL structural scope replay outputs.")
    parser.add_argument("inputs", nargs="+", help="all_results.jsonl files")
    parser.add_argument("--output", default="results/structural_scope_analysis")
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    rows = load_rows(input_paths)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    condition_summary = out_dir / "condition_summary.csv"
    policy_comparison = out_dir / "case_policy_comparison.csv"
    markdown_summary = out_dir / "structural_scope_summary.md"

    write_condition_summary(rows, condition_summary)
    case_rows = write_policy_comparison(rows, policy_comparison)
    write_markdown(case_rows, markdown_summary)

    print(f"rows: {len(rows)}")
    print(f"cases: {len(case_rows)}")
    print(f"condition summary: {condition_summary}")
    print(f"policy comparison: {policy_comparison}")
    print(f"markdown summary: {markdown_summary}")


if __name__ == "__main__":
    main()
