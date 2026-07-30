#!/usr/bin/env python3
"""Offline diagnostics for Phase-3 held-out structural scope evaluation.

This script is intentionally post-hoc and diagnostic. It does not define or
train a deployable policy from held-out outcomes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ARM_TO_ACTION = {
    "no_memory": "REVOKE",
    "private_original_role": "PRIVATE",
    "shared_all_roles": "SHARE",
}
ACTION_TO_ARM = {value: key for key, value in ARM_TO_ACTION.items()}
SCOPE_TO_ACTION = {
    "private_original_role": "PRIVATE",
    "shared_all_roles": "SHARE",
}
ARMS = tuple(ARM_TO_ACTION)
EPSILON = 1e-12


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected JSON object")
    return data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pass_value(row: dict[str, Any]) -> int:
    return int(str(row.get("status", "")).upper() == "PASS")


def best_actions(rates: dict[str, float]) -> list[str]:
    best = max(rates.values())
    return sorted(
        ARM_TO_ACTION[arm]
        for arm, rate in rates.items()
        if abs(rate - best) <= EPSILON
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    records = list(rows)
    if not records:
        raise SystemExit(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence-policies", required=True, nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    raw = load_jsonl(args.results)
    policy_doc = load_json(args.policy)
    manifest = load_json(args.manifest)
    if policy_doc.get("status") != "FROZEN_BEFORE_HELDOUT_EVAL":
        raise SystemExit("Policy was not frozen before held-out evaluation")

    policy_by_memory = {
        row["memory_id"]: row for row in policy_doc.get("policies", [])
    }
    eval_manifest = {
        row["row_id"]: row
        for row in manifest.get("entries", [])
        if row.get("split") == "eval"
    }
    if len(eval_manifest) != 17:
        raise SystemExit(f"Expected 17 eval manifest rows, got {len(eval_manifest)}")

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in raw:
        row_id = str(row.get("phase2_row_id") or "")
        arm = str(row.get("condition") or "")
        if row_id not in eval_manifest:
            raise SystemExit(f"Unknown held-out row: {row_id!r}")
        if arm not in ARMS:
            raise SystemExit(f"Unexpected held-out arm: {arm!r}")
        grouped[row_id][arm].append(row)

    if set(grouped) != set(eval_manifest):
        raise SystemExit(
            f"Held-out row mismatch: missing={sorted(set(eval_manifest)-set(grouped))}"
        )

    row_records: list[dict[str, Any]] = []
    for row_id in sorted(grouped):
        entry = eval_manifest[row_id]
        for arm in ARMS:
            rows = grouped[row_id].get(arm, [])
            repeats = {int(row["repeat"]) for row in rows}
            if len(rows) != args.repeats or repeats != set(range(1, args.repeats + 1)):
                raise SystemExit(
                    f"{row_id}/{arm}: expected repeats 1..{args.repeats}, "
                    f"got rows={len(rows)}, repeats={sorted(repeats)}"
                )
            if any(str(row.get("status", "")).upper() == "ERROR" for row in rows):
                raise SystemExit(f"{row_id}/{arm}: contains infrastructure ERROR")

        rates = {
            arm: mean(pass_value(row) for row in grouped[row_id][arm])
            for arm in ARMS
        }
        memory_id = entry["memory_id"]
        frozen = policy_by_memory.get(memory_id)
        if frozen is None:
            raise SystemExit(f"No frozen policy for memory {memory_id}")
        frozen_action = SCOPE_TO_ACTION[frozen["runtime_scope"]]
        frozen_arm = ACTION_TO_ARM[frozen_action]
        oracle_actions = best_actions(rates)
        oracle_rate = max(rates.values())

        row_records.append(
            {
                "row_id": row_id,
                "source_task_id": entry["source_task_id"],
                "target_task_id": entry["target_task_id"],
                "memory_id": memory_id,
                "owner_role": entry["owner_role"],
                "stratum": entry["stratum"],
                "no_memory_rate": rates["no_memory"],
                "private_rate": rates["private_original_role"],
                "shared_rate": rates["shared_all_roles"],
                "frozen_action": frozen_action,
                "frozen_rate": rates[frozen_arm],
                "oracle_actions": "|".join(oracle_actions),
                "oracle_rate": oracle_rate,
                "frozen_oracle_compatible": frozen_action in oracle_actions,
                "frozen_regret": oracle_rate - rates[frozen_arm],
                "best_memory_minus_revoke": max(
                    rates["private_original_role"],
                    rates["shared_all_roles"],
                )
                - rates["no_memory"],
                "private_minus_shared": (
                    rates["private_original_role"] - rates["shared_all_roles"]
                ),
                "revoke_strictly_best": (
                    rates["no_memory"]
                    > max(
                        rates["private_original_role"],
                        rates["shared_all_roles"],
                    )
                ),
            }
        )

    by_source_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in row_records:
        by_source_records[row["source_task_id"]].append(row)

    evidence_rows: list[dict[str, Any]] = []
    evidence_inputs = []
    for path in args.evidence_policies:
        doc = load_json(path)
        evidence_rows.extend(doc.get("rows", []))
        evidence_inputs.append({"path": str(path), "sha256": sha256(path)})

    directional_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence_rows:
        if row.get("confirmation_label") in {
            "SHARE_CANDIDATE",
            "KEEP_PRIVATE",
        }:
            directional_evidence[row["source_task_id"]].append(row)

    source_records: list[dict[str, Any]] = []
    target_variation_sources = 0
    for source in sorted(by_source_records):
        rows = by_source_records[source]
        arm_rates = {
            "no_memory": mean(row["no_memory_rate"] for row in rows),
            "private_original_role": mean(row["private_rate"] for row in rows),
            "shared_all_roles": mean(row["shared_rate"] for row in rows),
        }
        memory_ids = {row["memory_id"] for row in rows}
        frozen_actions = {row["frozen_action"] for row in rows}
        if len(memory_ids) != 1 or len(frozen_actions) != 1:
            raise SystemExit(f"{source}: inconsistent memory or frozen action")
        memory_id = next(iter(memory_ids))
        frozen_action = next(iter(frozen_actions))
        frozen_arm = ACTION_TO_ARM[frozen_action]
        oracle_actions = best_actions(arm_rates)
        oracle_rate = max(arm_rates.values())

        row_best_sets = [
            set(row["oracle_actions"].split("|"))
            for row in rows
        ]
        common_best = set.intersection(*row_best_sets)
        target_dependent = len(rows) > 1 and not common_best
        if target_dependent:
            target_variation_sources += 1

        expected_direction = ""
        evidence_margin: float | str = ""
        heldout_direction_margin: float | str = ""
        direction_reversal: bool | str = ""
        directional = directional_evidence.get(source, [])
        if frozen_action == "SHARE" and directional:
            expected_direction = "SHARE_OVER_PRIVATE"
            evidence_margin = max(
                float(row["shared_rate"]) - float(row["private_rate"])
                for row in directional
                if row["confirmation_label"] == "SHARE_CANDIDATE"
            )
            heldout_direction_margin = (
                arm_rates["shared_all_roles"]
                - arm_rates["private_original_role"]
            )
            direction_reversal = heldout_direction_margin < 0
        elif frozen_action == "PRIVATE" and directional:
            expected_direction = "PRIVATE_OVER_SHARE"
            evidence_margin = max(
                float(row["private_rate"]) - float(row["shared_rate"])
                for row in directional
                if row["confirmation_label"] == "KEEP_PRIVATE"
            )
            heldout_direction_margin = (
                arm_rates["private_original_role"]
                - arm_rates["shared_all_roles"]
            )
            direction_reversal = heldout_direction_margin < 0

        source_records.append(
            {
                "source_task_id": source,
                "memory_id": memory_id,
                "eval_target_count": len(rows),
                "no_memory_rate": arm_rates["no_memory"],
                "private_rate": arm_rates["private_original_role"],
                "shared_rate": arm_rates["shared_all_roles"],
                "frozen_action": frozen_action,
                "frozen_rate": arm_rates[frozen_arm],
                "source_oracle_actions": "|".join(oracle_actions),
                "source_oracle_rate": oracle_rate,
                "frozen_oracle_compatible": frozen_action in oracle_actions,
                "frozen_regret": oracle_rate - arm_rates[frozen_arm],
                "target_dependent_best_action": target_dependent,
                "expected_direction": expected_direction,
                "evidence_direction_margin": evidence_margin,
                "heldout_direction_margin": heldout_direction_margin,
                "direction_reversal": direction_reversal,
            }
        )

    # Observed systems.
    observed_micro = {
        "REVOKE": mean(row["no_memory_rate"] for row in row_records),
        "PRIVATE": mean(row["private_rate"] for row in row_records),
        "SHARE": mean(row["shared_rate"] for row in row_records),
        "FROZEN_POLICY": mean(row["frozen_rate"] for row in row_records),
    }
    observed_macro = {
        "REVOKE": mean(row["no_memory_rate"] for row in source_records),
        "PRIVATE": mean(row["private_rate"] for row in source_records),
        "SHARE": mean(row["shared_rate"] for row in source_records),
        "FROZEN_POLICY": mean(row["frozen_rate"] for row in source_records),
    }

    # Post-hoc upper bounds. TARGET_ORACLE can choose per target row;
    # SOURCE_ORACLE chooses one action per canonical source memory.
    target_oracle_micro = mean(row["oracle_rate"] for row in row_records)
    target_oracle_macro = mean(
        mean(row["oracle_rate"] for row in rows)
        for rows in by_source_records.values()
    )
    source_oracle_macro = mean(row["source_oracle_rate"] for row in source_records)
    source_choice = {
        row["source_task_id"]: row["source_oracle_actions"].split("|")[0]
        for row in source_records
    }
    source_oracle_micro = mean(
        row[
            {
                "REVOKE": "no_memory_rate",
                "PRIVATE": "private_rate",
                "SHARE": "shared_rate",
            }[source_choice[row["source_task_id"]]]
        ]
        for row in row_records
    )

    system_records = [
        {
            "system": system,
            "rollout_micro_rate": observed_micro[system],
            "source_macro_rate": observed_macro[system],
            "delta_micro_vs_revoke": (
                observed_micro[system] - observed_micro["REVOKE"]
            ),
            "delta_macro_vs_revoke": (
                observed_macro[system] - observed_macro["REVOKE"]
            ),
            "interpretation": "observed",
        }
        for system in ("REVOKE", "PRIVATE", "SHARE", "FROZEN_POLICY")
    ]
    system_records += [
        {
            "system": "SOURCE_ORACLE",
            "rollout_micro_rate": source_oracle_micro,
            "source_macro_rate": source_oracle_macro,
            "delta_micro_vs_revoke": source_oracle_micro - observed_micro["REVOKE"],
            "delta_macro_vs_revoke": source_oracle_macro - observed_macro["REVOKE"],
            "interpretation": "post_hoc_upper_bound",
        },
        {
            "system": "TARGET_ORACLE",
            "rollout_micro_rate": target_oracle_micro,
            "source_macro_rate": target_oracle_macro,
            "delta_micro_vs_revoke": target_oracle_micro - observed_micro["REVOKE"],
            "delta_macro_vs_revoke": target_oracle_macro - observed_macro["REVOKE"],
            "interpretation": "post_hoc_upper_bound",
        },
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "row_scope_diagnostics.csv", row_records)
    write_csv(args.output / "source_scope_diagnostics.csv", source_records)
    write_csv(args.output / "scope_oracle_upper_bounds.csv", system_records)

    directional_sources = [
        row for row in source_records if row["expected_direction"]
    ]
    reversals = [
        row for row in directional_sources if row["direction_reversal"] is True
    ]
    source_agreement = mean(
        int(row["frozen_oracle_compatible"]) for row in source_records
    )
    row_agreement = mean(
        int(row["frozen_oracle_compatible"]) for row in row_records
    )
    revoke_best_rows = sum(row["revoke_strictly_best"] for row in row_records)

    report = [
        "# Phase-3.5 offline scope diagnostics",
        "",
        "## Protocol status",
        "",
        "- This analysis is post-hoc and diagnostic.",
        "- Held-out outcomes are not used to claim a newly trained policy result.",
        "- SOURCE_ORACLE and TARGET_ORACLE are descriptive upper bounds.",
        f"- Held-out rows: {len(row_records)}.",
        f"- Independent source clusters: {len(source_records)}.",
        f"- Frozen policy SHA256: `{sha256(args.policy)}`.",
        "",
        "## Observed systems and oracle headroom",
        "",
        "| system | rollout micro | source macro | macro Δ vs REVOKE | status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in system_records:
        report.append(
            f"| {row['system']} | {row['rollout_micro_rate']:.1%} | "
            f"{row['source_macro_rate']:.1%} | "
            f"{row['delta_macro_vs_revoke']:+.1%} | "
            f"{row['interpretation']} |"
        )
    report += [
        "",
        "## Generalization diagnostics",
        "",
        f"- Frozen-policy agreement with row-level held-out optimum: "
        f"**{row_agreement:.1%}**.",
        f"- Frozen-policy agreement with source-level held-out optimum: "
        f"**{source_agreement:.1%}**.",
        f"- Strict REVOKE-optimal held-out rows: **{revoke_best_rows}/{len(row_records)}**.",
        f"- Directional evidence sources: **{len(directional_sources)}**.",
        f"- Direction reversals on held-out targets: "
        f"**{len(reversals)}/{len(directional_sources)}**.",
        f"- Multi-target sources with no common best action: "
        f"**{target_variation_sources}**.",
        "",
        "## Per-source audit",
        "",
        "| source | frozen | no memory | private | shared | held-out best | "
        "regret | reversal |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for row in source_records:
        report.append(
            f"| {row['source_task_id']} | {row['frozen_action']} | "
            f"{row['no_memory_rate']:.1%} | {row['private_rate']:.1%} | "
            f"{row['shared_rate']:.1%} | {row['source_oracle_actions']} | "
            f"{row['frozen_regret']:.1%} | "
            f"{row['direction_reversal']} |"
        )
    report += [
        "",
        "## Decision",
        "",
        "- The persistent per-memory policy is rejected as a generalizing method.",
        "- The next action space must include REVOKE, PRIVATE, and SHARE.",
        "- Any next selector must be conditioned on the current target context.",
        "- The current held-out set remains diagnostic-only for the next method.",
    ]
    (args.output / "phase3_scope_diagnostics.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    audit = {
        "schema_version": "s_memrl.phase3.offline_diagnostics.v1",
        "post_hoc_diagnostic_only": True,
        "inputs": {
            "results": {"path": str(args.results), "sha256": sha256(args.results)},
            "policy": {"path": str(args.policy), "sha256": sha256(args.policy)},
            "manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
            "evidence_policies": evidence_inputs,
        },
        "counts": {
            "heldout_rows": len(row_records),
            "source_clusters": len(source_records),
            "directional_sources": len(directional_sources),
            "direction_reversals": len(reversals),
            "strict_revoke_best_rows": revoke_best_rows,
            "target_variation_sources": target_variation_sources,
        },
        "rates": {
            "row_policy_agreement": row_agreement,
            "source_policy_agreement": source_agreement,
            "target_oracle_macro_headroom_vs_revoke": (
                target_oracle_macro - observed_macro["REVOKE"]
            ),
            "source_oracle_macro_headroom_vs_revoke": (
                source_oracle_macro - observed_macro["REVOKE"]
            ),
        },
    }
    audit_path = args.output / "diagnostic_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    checksums = []
    for path in sorted(args.output.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            checksums.append(f"{sha256(path)}  {path.name}")
    (args.output / "SHA256SUMS").write_text(
        "\n".join(checksums) + "\n", encoding="utf-8"
    )

    print("\n".join(report))
    print(f"\nArtifacts: {args.output}")


if __name__ == "__main__":
    main()
