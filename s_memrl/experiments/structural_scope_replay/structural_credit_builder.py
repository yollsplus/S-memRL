#!/usr/bin/env python3
"""Build auditable, target-local structural-scope policies from scope replay.

This is deliberately offline.  It does not call an LLM or change a memory
store; it converts verified replay outcomes into a policy proposal that can be
reviewed before any runtime enforcement is enabled.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PASS = "PASS"
REQUIRED = ("no_memory", "private_original_role", "shared_all_roles")


def status(row: dict[str, Any]) -> str:
    return str(row.get("status_category") or row.get("status") or "").upper()


def valid(row: dict[str, Any]) -> bool:
    return bool(row.get("valid_condition", True)) and status(row) != "ERROR"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
        row["_input_file"] = str(path)
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(status(row) == PASS for row in rows)
    count = len(rows)
    return {"n": count, "pass": passed, "rate": passed / count if count else None}


def decide(
    summaries: dict[str, dict[str, Any]], *, owner_role: str, min_repeats: int,
    margin: float, tolerance: float,
) -> tuple[str, list[str], str]:
    """Return recommendation, allowed roles and a fully auditable reason."""
    missing = [name for name in REQUIRED if summaries[name]["n"] < min_repeats]
    if missing:
        return "HOLD", [], "insufficient_confirmed_repeats:" + ",".join(missing)

    baseline = summaries["no_memory"]["rate"]
    private = summaries["private_original_role"]["rate"]
    shared = summaries["shared_all_roles"]["rate"]
    assert baseline is not None and private is not None and shared is not None

    # A policy only acts on clear, repeated differences.  Ambiguity is HOLD.
    if private <= baseline - margin and shared <= baseline - margin:
        return "REVOKE", [], "both_private_and_shared_harm_vs_no_memory"
    if shared >= baseline - tolerance and shared >= private + margin:
        return "PROMOTE_SHARED", ["planner", "coder", "reviewer"], "shared_beats_private_without_baseline_harm"
    if private >= baseline - tolerance and private >= shared + margin:
        return "KEEP_PRIVATE", [owner_role], "private_beats_shared_within_baseline_tolerance"
    return "HOLD", [], "no_scope_has_a_clear_nonharmful_advantage"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="scope replay all_results.jsonl files")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--min-repeats", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    if args.min_repeats < 1 or not 0.0 <= args.margin <= 1.0 or not 0.0 <= args.tolerance <= 1.0:
        raise SystemExit("min-repeats must be positive; margin/tolerance must be in [0, 1]")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for input_name in args.inputs:
        for row in read_jsonl(Path(input_name)):
            if not valid(row):
                continue
            memory_id, task_id = str(row.get("memory_id") or ""), str(row.get("task_id") or "")
            if memory_id and task_id:
                grouped[(memory_id, task_id)].append(row)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    evidence: list[dict[str, Any]] = []
    policies: list[dict[str, Any]] = []
    for (memory_id, task_id), rows in sorted(grouped.items()):
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_condition[str(row.get("condition") or "")].append(row)
        summaries = {condition: summarize(by_condition[condition]) for condition in REQUIRED}
        exemplar = rows[0]
        owner_role = str(exemplar.get("owner_role") or "coder")
        recommendation, allowed_roles, reason = decide(
            summaries, owner_role=owner_role, min_repeats=args.min_repeats,
            margin=args.margin, tolerance=args.tolerance,
        )
        record = {
            "memory_id": memory_id,
            "memory_text_hash": exemplar.get("memory_text_hash"),
            "source_task_id": exemplar.get("source_task_id"),
            "target_task_id": task_id,
            "owner_role": owner_role,
            "protocol_split": exemplar.get("protocol_split"),
            "target_stratum": exemplar.get("target_stratum"),
            "no_memory_n": summaries["no_memory"]["n"], "no_memory_rate": summaries["no_memory"]["rate"],
            "private_n": summaries["private_original_role"]["n"], "private_rate": summaries["private_original_role"]["rate"],
            "shared_n": summaries["shared_all_roles"]["n"], "shared_rate": summaries["shared_all_roles"]["rate"],
            "private_minus_shared": (summaries["private_original_role"]["rate"] or 0) - (summaries["shared_all_roles"]["rate"] or 0),
            "recommendation": recommendation,
            "allowed_roles": ";".join(allowed_roles),
            "reason": reason,
        }
        evidence.append(record)
        policies.append({
            "memory_id": memory_id,
            "memory_text_hash": exemplar.get("memory_text_hash"),
            "scope_key": {"target_task_id": task_id},
            "recommendation": recommendation,
            "allowed_roles": allowed_roles,
            "reason": reason,
            "evidence": {name: summaries[name] for name in REQUIRED},
        })

    fields = list(evidence[0]) if evidence else ["memory_id", "target_task_id", "recommendation"]
    with (output / "structural_credit_evidence.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(evidence)
    payload = {
        "schema_version": "s_memrl.structural_scope_policy.v1",
        "policy_scope": "target_local_only",
        "enforcement": "offline_proposal_only",
        "decision_rule": {"min_repeats": args.min_repeats, "margin": args.margin, "tolerance": args.tolerance},
        "inputs": args.inputs,
        "policies": policies,
    }
    (output / "structural_scope_policy.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cases: {len(policies)}")
    print(f"evidence: {output / 'structural_credit_evidence.csv'}")
    print(f"policy: {output / 'structural_scope_policy.json'}")


if __name__ == "__main__":
    main()
