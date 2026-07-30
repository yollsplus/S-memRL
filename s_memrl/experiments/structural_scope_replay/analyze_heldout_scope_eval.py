#!/usr/bin/env python3
"""Evaluate a pre-frozen persistent scope policy from three-arm replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ARMS = ("no_memory", "private_original_role", "shared_all_roles")
POLICY_ARM = "evidence_guided"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pass_value(row: dict[str, Any]) -> int:
    return int(str(row.get("status", "")).upper() == "PASS")


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    index = round((len(values) - 1) * q)
    return values[index]


def cluster_bootstrap_delta(
    source_arm_rates: dict[str, dict[str, float]],
    treatment: str,
    baseline: str,
    *,
    samples: int = 10000,
    seed: int = 20260729,
) -> tuple[float, float]:
    sources = sorted(source_arm_rates)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        chosen = [rng.choice(sources) for _ in sources]
        draws.append(
            mean(
                source_arm_rates[source][treatment]
                - source_arm_rates[source][baseline]
                for source in chosen
            )
        )
    return percentile(draws, 0.025), percentile(draws, 0.975)


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--repeats", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    actual_hash = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    if actual_hash != args.policy_sha256:
        raise SystemExit(
            f"Policy hash mismatch: expected {args.policy_sha256}, got {actual_hash}"
        )
    policy_doc = json.loads(args.policy.read_text(encoding="utf-8"))
    if policy_doc.get("status") != "FROZEN_BEFORE_HELDOUT_EVAL":
        raise SystemExit("Policy is not marked FROZEN_BEFORE_HELDOUT_EVAL")
    scope_by_memory = {
        row["memory_id"]: row["runtime_scope"] for row in policy_doc["policies"]
    }

    raw = read_jsonl(args.results)
    if not raw:
        raise SystemExit("No result rows")
    if any(row.get("phase2_split") != "eval" for row in raw):
        raise SystemExit("Results contain non-eval rows")

    keyed: dict[tuple[str, str, int], dict[str, Any]] = {}
    row_metadata: dict[str, dict[str, str]] = {}
    for row in raw:
        row_id = str(row["phase2_row_id"])
        condition = str(row["condition"])
        repeat = int(row["repeat"])
        if condition not in ARMS:
            raise SystemExit(f"Unexpected condition: {condition}")
        key = (row_id, condition, repeat)
        if key in keyed:
            raise SystemExit(f"Duplicate result: {key}")
        keyed[key] = row
        row_metadata[row_id] = {
            "memory_id": str(row["memory_id"]),
            "source_task_id": str(row["phase2_source_task_id"]),
            "target_task_id": str(row["task_id"]),
            "stratum": str(row["phase2_stratum"]),
        }

    for row_id in row_metadata:
        for condition in ARMS:
            for repeat in range(1, args.repeats + 1):
                if (row_id, condition, repeat) not in keyed:
                    raise SystemExit(f"Missing result: {(row_id, condition, repeat)}")

    long_rows: list[dict[str, Any]] = []
    for row_id, meta in sorted(row_metadata.items()):
        memory_id = meta["memory_id"]
        if memory_id not in scope_by_memory:
            raise SystemExit(f"No frozen policy for memory {memory_id}")
        selected = scope_by_memory[memory_id]
        for repeat in range(1, args.repeats + 1):
            for arm in ARMS:
                source = keyed[(row_id, arm, repeat)]
                long_rows.append(
                    {
                        "row_id": row_id,
                        **meta,
                        "repeat": repeat,
                        "arm": arm,
                        "selected_condition": arm,
                        "pass": pass_value(source),
                        "status": source["status"],
                    }
                )
            source = keyed[(row_id, selected, repeat)]
            long_rows.append(
                {
                    "row_id": row_id,
                    **meta,
                    "repeat": repeat,
                    "arm": POLICY_ARM,
                    "selected_condition": selected,
                    "pass": pass_value(source),
                    "status": source["status"],
                }
            )

    arms = (*ARMS, POLICY_ARM)
    micro = {
        arm: mean(row["pass"] for row in long_rows if row["arm"] == arm)
        for arm in arms
    }
    by_source_values: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in long_rows:
        by_source_values[row["source_task_id"]][row["arm"]].append(row["pass"])
    source_arm_rates = {
        source: {arm: mean(values[arm]) for arm in arms}
        for source, values in by_source_values.items()
    }
    macro = {
        arm: mean(source_arm_rates[source][arm] for source in source_arm_rates)
        for arm in arms
    }

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "heldout_policy_rollouts.csv", long_rows)
    write_csv(
        args.output / "heldout_source_summary.csv",
        [
            {"source_task_id": source, **source_arm_rates[source]}
            for source in sorted(source_arm_rates)
        ],
    )

    comparisons = []
    for baseline in ARMS:
        lo, hi = cluster_bootstrap_delta(source_arm_rates, POLICY_ARM, baseline)
        comparisons.append(
            {
                "comparison": f"{POLICY_ARM}_minus_{baseline}",
                "micro_delta": micro[POLICY_ARM] - micro[baseline],
                "source_macro_delta": macro[POLICY_ARM] - macro[baseline],
                "cluster_bootstrap_95_low": lo,
                "cluster_bootstrap_95_high": hi,
            }
        )
    write_csv(args.output / "heldout_policy_comparisons.csv", comparisons)

    lines = [
        "# Held-out structural scope evaluation",
        "",
        f"- Frozen policy SHA256: `{actual_hash}`",
        f"- Eval rows: {len(row_metadata)}",
        f"- Independent source clusters: {len(source_arm_rates)}",
        f"- Repeats per row/condition: {args.repeats}",
        "- Evidence-guided results are off-policy composition of the exact private/shared replay arms.",
        "- Confidence intervals resample source-task clusters, not individual rollouts.",
        "",
        "| arm | rollout pass rate | source-macro pass rate |",
        "|---|---:|---:|",
    ]
    for arm in arms:
        lines.append(f"| {arm} | {micro[arm]:.1%} | {macro[arm]:.1%} |")
    lines += [
        "",
        "| comparison | micro Δ | source-macro Δ | cluster-bootstrap 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['comparison']} | {row['micro_delta']:+.1%} | "
            f"{row['source_macro_delta']:+.1%} | "
            f"[{row['cluster_bootstrap_95_low']:+.1%}, "
            f"{row['cluster_bootstrap_95_high']:+.1%}] |"
        )
    (args.output / "heldout_scope_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
