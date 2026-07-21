#!/usr/bin/env python3
"""Build lightweight counterfactual evidence tables for S-MemRL replay runs.

This script is intentionally offline and conservative. It does not claim to
observe token-level memory use. Instead, it records observable evidence:

    retrieved/injected memory -> counterfactual outcome delta -> LOO attribution

Typical input:
    results/<counterfactual_run>/all_results.jsonl

Typical outputs:
    memory_evidence.jsonl
    memory_utility.csv
    role_utility.csv
    source_task_utility.csv
    task_summary.csv
    update_suggestions.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PASS = "PASS"


def norm_status(row: Dict[str, Any]) -> str:
    status = str(row.get("status_category") or row.get("status") or "").upper()
    if status == PASS:
        return PASS
    if not status:
        return "INVALID"
    return status


def outcome_delta(baseline_status: str, condition_status: str) -> str:
    base_pass = baseline_status == PASS
    cond_pass = condition_status == PASS
    if (not base_pass) and cond_pass:
        return "HELP"
    if base_pass and (not cond_pass):
        return "HURT"
    return "SAME"


def short_id(memory_id: str) -> str:
    return str(memory_id or "")[:8]


def condition_kind(condition: str) -> str:
    if condition == "no_memory":
        return "baseline"
    if condition == "original_memory":
        return "original"
    if condition == "shuffled_memory":
        return "shuffled"
    if condition.startswith("loo_"):
        return "leave_one_out"
    return "other"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
    return rows


def iter_injected(row: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    by_role = row.get("injected_rules_by_role") or {}
    if not isinstance(by_role, dict):
        return
    for role, items in by_role.items():
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                yield str(role), item


def memory_key(role: str, item: Dict[str, Any]) -> Tuple[str, str]:
    return role, str(item.get("memory_id") or "")


def make_memory_record(
    *,
    row: Dict[str, Any],
    baseline: Dict[str, Any],
    role: str,
    item: Dict[str, Any],
    evidence_type: str,
    attribution: str = "",
) -> Dict[str, Any]:
    baseline_status = norm_status(baseline)
    status = norm_status(row)
    delta = outcome_delta(baseline_status, status)
    memory_id = str(item.get("memory_id") or "")
    source_task_id = item.get("source_task_id") or item.get("task_id")
    return {
        "task_id": row.get("task_id"),
        "repeat": row.get("repeat"),
        "seed": row.get("seed"),
        "condition": row.get("condition"),
        "condition_kind": condition_kind(str(row.get("condition") or "")),
        "baseline_status": baseline_status,
        "status": status,
        "delta": delta,
        "role": role,
        "memory_id": memory_id,
        "memory_short_id": short_id(memory_id),
        "source_task_id": source_task_id,
        "source_status": item.get("source_status"),
        "evidence_type": evidence_type,
        "attribution": attribution,
        "valid_condition": bool(row.get("valid_condition", True)),
        "error": row.get("error"),
        "text": item.get("text", ""),
    }


def aggregate(records: Iterable[Dict[str, Any]], key_fields: List[str]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[Any, ...], Counter] = defaultdict(Counter)
    examples: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for r in records:
        key = tuple(r.get(k) for k in key_fields)
        buckets[key][r["delta"]] += 1
        buckets[key]["TOTAL"] += 1
        examples.setdefault(key, r)

    out: List[Dict[str, Any]] = []
    for key, c in buckets.items():
        row = {field: value for field, value in zip(key_fields, key)}
        help_n = int(c.get("HELP", 0))
        hurt_n = int(c.get("HURT", 0))
        same_n = int(c.get("SAME", 0))
        total = int(c.get("TOTAL", 0))
        # Smoothed utility is easier to rank when evidence is sparse.
        utility = help_n - hurt_n
        smoothed_help_rate = (help_n + 1) / (help_n + hurt_n + 2)
        row.update(
            {
                "HELP": help_n,
                "HURT": hurt_n,
                "SAME": same_n,
                "TOTAL": total,
                "utility": utility,
                "smoothed_help_rate": round(smoothed_help_rate, 4),
            }
        )
        ex = examples[key]
        for optional in ["source_task_id", "memory_short_id", "role"]:
            if optional not in row and optional in ex:
                row[optional] = ex[optional]
        out.append(row)
    out.sort(key=lambda r: (r["utility"], -r["HURT"], r.get("memory_id") or r.get("role") or ""))
    return out


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], include_text: bool) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            obj = dict(r)
            if not include_text:
                obj.pop("text", None)
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_loo_removed(row: Dict[str, Any]) -> Tuple[str, str]:
    removed = row.get("removed_slot") or {}
    if isinstance(removed, dict):
        return str(removed.get("role") or ""), str(removed.get("memory_id") or "")

    # Fallback for condition names like loo_coder_c48c7d53.
    cond = str(row.get("condition") or "")
    m = re.match(r"loo_([^_]+)_([0-9a-fA-F]+)", cond)
    if m:
        return m.group(1), m.group(2)
    return "", ""


def build_evidence(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    valid_rows = [r for r in rows if r.get("valid_condition", True) and norm_status(r) != "INVALID"]
    by_pair: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in valid_rows:
        by_pair[(str(r.get("task_id")), int(r.get("repeat") or 0))][str(r.get("condition"))] = r

    evidence: List[Dict[str, Any]] = []
    task_summary: List[Dict[str, Any]] = []

    for (task_id, repeat), conds in sorted(by_pair.items()):
        baseline = conds.get("no_memory")
        if not baseline:
            continue

        baseline_status = norm_status(baseline)
        for cond_name, row in sorted(conds.items()):
            if cond_name == "no_memory":
                continue
            status = norm_status(row)
            delta = outcome_delta(baseline_status, status)
            task_summary.append(
                {
                    "task_id": task_id,
                    "repeat": repeat,
                    "condition": cond_name,
                    "condition_kind": condition_kind(cond_name),
                    "baseline_status": baseline_status,
                    "status": status,
                    "delta": delta,
                    "seed": row.get("seed"),
                }
            )

            if cond_name in {"original_memory", "shuffled_memory"}:
                for role, item in iter_injected(row):
                    evidence.append(
                        make_memory_record(
                            row=row,
                            baseline=baseline,
                            role=role,
                            item=item,
                            evidence_type="counterfactual_outcome",
                        )
                    )

        # LOO attribution compares original vs each leave-one-out condition.
        original = conds.get("original_memory")
        if not original:
            continue
        original_status = norm_status(original)
        original_items = {
            memory_key(role, item): item
            for role, item in iter_injected(original)
            if item.get("memory_id")
        }
        for cond_name, row in sorted(conds.items()):
            if not cond_name.startswith("loo_"):
                continue
            loo_status = norm_status(row)
            removed_role, removed_id = extract_loo_removed(row)
            if not removed_id:
                continue

            matched_key: Optional[Tuple[str, str]] = None
            for key in original_items:
                role, mid = key
                if role == removed_role and (mid == removed_id or mid.startswith(removed_id)):
                    matched_key = key
                    break
            if matched_key is None:
                for key in original_items:
                    _, mid = key
                    if mid == removed_id or mid.startswith(removed_id):
                        matched_key = key
                        break
            if matched_key is None:
                continue

            removed_item = original_items[matched_key]
            if original_status != PASS and loo_status == PASS:
                attribution = "removed_memory_likely_harmful"
            elif original_status == PASS and loo_status != PASS:
                attribution = "removed_memory_likely_helpful"
            else:
                attribution = "removed_memory_no_clear_flip"

            # Treat LOO as the baseline and original as adding the removed
            # memory back, so delta measures that memory's marginal effect.
            record = make_memory_record(
                row=original,
                baseline=row,
                role=matched_key[0],
                item=removed_item,
                evidence_type="leave_one_out",
                attribution=attribution,
            )
            record["loo_condition"] = cond_name
            record["loo_status"] = loo_status
            evidence.append(record)

    return evidence, task_summary


def write_q_update(path: Path, evidence: List[Dict[str, Any]]) -> None:
    """Write S-MemRL-style q_private/q_social updates from replay evidence.

    q_private is role-specific: role:memory_id.
    q_social is team-level: memory_id aggregated across roles.
    This is an offline estimate from counterfactual replay, not an online model update.
    """
    # Keep the two evidence surfaces separate: q_private is the role-specific
    # LOO marginal effect; q_social is the team-level injected-memory effect.
    private_evidence = [r for r in evidence if r.get("evidence_type") == "leave_one_out"]
    social_evidence = [r for r in evidence if r.get("evidence_type") == "counterfactual_outcome"]
    private_rows = aggregate(private_evidence, ["role", "memory_id"])
    social_rows = aggregate(social_evidence, ["memory_id"])

    q_private: Dict[str, Dict[str, Any]] = {}
    for r in private_rows:
        role = str(r.get("role") or "unknown")
        memory_id = str(r.get("memory_id") or "")
        if not memory_id:
            continue
        q_private[f"{role}:{memory_id}"] = {
            "role": role,
            "memory_id": memory_id,
            "help": int(r.get("HELP", 0)),
            "hurt": int(r.get("HURT", 0)),
            "same": int(r.get("SAME", 0)),
            "total": int(r.get("TOTAL", 0)),
            "utility": float(r.get("utility", 0)),
            "smoothed_help_rate": float(r.get("smoothed_help_rate", 0.5)),
            "evidence_basis": "leave_one_out_marginal",
        }

    q_social: Dict[str, Dict[str, Any]] = {}
    for r in social_rows:
        memory_id = str(r.get("memory_id") or "")
        if not memory_id:
            continue
        q_social[memory_id] = {
            "memory_id": memory_id,
            "help": int(r.get("HELP", 0)),
            "hurt": int(r.get("HURT", 0)),
            "same": int(r.get("SAME", 0)),
            "total": int(r.get("TOTAL", 0)),
            "utility": float(r.get("utility", 0)),
            "smoothed_help_rate": float(r.get("smoothed_help_rate", 0.5)),
            "evidence_basis": "injected_vs_no_memory",
        }

    payload = {
        "schema": "s_memrl.counterfactual_q_update.v1",
        "source": "counterfactual_evidence_audit",
        "q_private": q_private,
        "q_social": q_social,
        "notes": [
            "q_private keys are '<role>:<memory_id>'.",
            "utility = HELP - HURT from replay evidence.",
            "q_private is estimated from leave-one-out marginal effects.",
            "q_social is estimated from injected-memory versus no-memory outcomes.",
            "Use as retrieval-time evidence only; this does not imply token-level memory use.",
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_suggestions(path: Path, evidence: List[Dict[str, Any]]) -> None:
    original = [r for r in evidence if r["evidence_type"] == "counterfactual_outcome"]
    loo = [r for r in evidence if r["evidence_type"] == "leave_one_out"]
    mem_util = aggregate(evidence, ["memory_id"])
    role_util = aggregate(evidence, ["role"])
    source_util = aggregate(evidence, ["source_task_id"])

    harmful = [r for r in mem_util if r["HURT"] > r["HELP"]]
    helpful = [r for r in mem_util if r["HELP"] > r["HURT"]]
    loo_harm = [r for r in loo if r.get("attribution") == "removed_memory_likely_harmful"]
    loo_help = [r for r in loo if r.get("attribution") == "removed_memory_likely_helpful"]

    lines: List[str] = []
    lines.append("# Counterfactual Evidence Audit Suggestions")
    lines.append("")
    lines.append("This report uses observable replay evidence only. It does not claim token-level memory usage.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Counterfactual evidence rows: {len(original)}")
    lines.append(f"- Leave-one-out evidence rows: {len(loo)}")
    lines.append(f"- LOO likely harmful flips: {len(loo_harm)}")
    lines.append(f"- LOO likely helpful flips: {len(loo_help)}")
    lines.append("")

    lines.append("## Highest-priority memory actions")
    lines.append("")
    if not harmful:
        lines.append("- No memory has more HURT than HELP in this replay set.")
    else:
        for r in harmful[:10]:
            action = "prune/demote or refine boundary"
            lines.append(
                f"- `{short_id(r['memory_id'])}`: HELP={r['HELP']} HURT={r['HURT']} "
                f"SAME={r['SAME']} utility={r['utility']} -> {action}"
            )
    lines.append("")

    lines.append("## Candidate memories to preserve or promote")
    lines.append("")
    if not helpful:
        lines.append("- No memory has more HELP than HURT in this replay set.")
    else:
        for r in sorted(helpful, key=lambda x: (-x["utility"], -x["HELP"]))[:10]:
            lines.append(
                f"- `{short_id(r['memory_id'])}`: HELP={r['HELP']} HURT={r['HURT']} "
                f"SAME={r['SAME']} utility={r['utility']} -> keep/refine"
            )
    lines.append("")

    lines.append("## Role-level evidence")
    lines.append("")
    for r in role_util:
        lines.append(
            f"- `{r.get('role')}`: HELP={r['HELP']} HURT={r['HURT']} SAME={r['SAME']} utility={r['utility']}"
        )
    lines.append("")

    lines.append("## Source-task evidence")
    lines.append("")
    for r in source_util[:20]:
        lines.append(
            f"- `{r.get('source_task_id')}`: HELP={r['HELP']} HURT={r['HURT']} SAME={r['SAME']} utility={r['utility']}"
        )
    lines.append("")

    lines.append("## How to interpret")
    lines.append("")
    lines.append("- `HELP`: no_memory failed but memory condition passed under the same task/repeat.")
    lines.append("- `HURT`: no_memory passed but memory condition failed under the same task/repeat.")
    lines.append("- `SAME`: no observable outcome flip.")
    lines.append("- `removed_memory_likely_harmful`: original failed, but removing this role-memory slot passed.")
    lines.append("- `removed_memory_likely_helpful`: original passed, but removing this role-memory slot failed.")
    lines.append("")
    lines.append("Recommended next step: inspect high-HURT memories and refine their operation signature / applicability boundary before adding new memories.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to replay all_results.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory for audit outputs")
    parser.add_argument("--include-text", action="store_true", help="Keep full memory text in memory_evidence.jsonl")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(input_path)
    evidence, task_summary = build_evidence(rows)

    write_jsonl(output_dir / "memory_evidence.jsonl", evidence, include_text=args.include_text)
    write_csv(output_dir / "task_summary.csv", task_summary)
    write_csv(output_dir / "memory_utility.csv", aggregate(evidence, ["memory_id"]))
    write_csv(output_dir / "role_utility.csv", aggregate(evidence, ["role"]))
    write_csv(output_dir / "source_task_utility.csv", aggregate(evidence, ["source_task_id"]))
    write_csv(output_dir / "memory_role_utility.csv", aggregate(evidence, ["memory_id", "role"]))
    write_q_update(output_dir / "q_update.json", evidence)
    write_suggestions(output_dir / "update_suggestions.md", evidence)

    print(f"input_rows: {len(rows)}")
    print(f"evidence_rows: {len(evidence)}")
    print(f"task_summary_rows: {len(task_summary)}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()


