#!/usr/bin/env python3
"""Freeze a source-memory scope policy before held-out evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LABEL_TO_SCOPE = {
    "SHARE_CANDIDATE": "shared_all_roles",
    "KEEP_PRIVATE": "private_original_role",
    "HOLD": "private_original_role",
}


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a JSON object")
    return data


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence-policies", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    canonical = manifest.get("canonical_memories")
    if not isinstance(canonical, list) or not canonical:
        raise SystemExit("Manifest has no canonical_memories list")

    evidence_rows: list[dict[str, Any]] = []
    evidence_inputs: list[dict[str, str]] = []
    for path in args.evidence_policies:
        doc = load_json(path)
        if doc.get("evidence_only") is not True:
            raise SystemExit(f"{path}: evidence_only must be true")
        rows = doc.get("rows")
        if not isinstance(rows, list):
            raise SystemExit(f"{path}: missing rows list")
        evidence_rows.extend(rows)
        evidence_inputs.append({"path": str(path), "sha256": sha256_file(path)})

    by_memory: dict[str, list[dict[str, Any]]] = {}
    for row in evidence_rows:
        memory_id = str(row.get("memory_id") or "")
        label = str(row.get("confirmation_label") or "")
        if not memory_id or label not in LABEL_TO_SCOPE:
            raise SystemExit(f"Malformed confirmation row: {row!r}")
        by_memory.setdefault(memory_id, []).append(row)

    policies: list[dict[str, Any]] = []
    for memory in sorted(canonical, key=lambda x: str(x["source_task_id"])):
        memory_id = str(memory["memory_id"])
        rows = by_memory.get(memory_id, [])
        directional = {
            str(row["confirmation_label"])
            for row in rows
            if row["confirmation_label"] != "HOLD"
        }
        if len(directional) > 1:
            raise SystemExit(
                f"Conflicting confirmed labels for {memory_id}: {sorted(directional)}"
            )

        if directional:
            decision = next(iter(directional))
            decision_basis = "confirmed_directional_evidence"
        else:
            decision = "HOLD"
            decision_basis = "conservative_default_no_directional_evidence"

        support = [
            {
                "row_id": row["row_id"],
                "target_task_id": row["target_task_id"],
                "selection_group": row.get("selection_group"),
                "label": row["confirmation_label"],
                "no_memory_rate": row["no_memory_rate"],
                "private_rate": row["private_rate"],
                "shared_rate": row["shared_rate"],
            }
            for row in rows
        ]
        policies.append(
            {
                "memory_id": memory_id,
                "memory_text_hash": memory["memory_text_hash"],
                "source_task_id": memory["source_task_id"],
                "owner_role": memory["owner_role"],
                "evidence_decision": decision,
                "runtime_scope": LABEL_TO_SCOPE[decision],
                "decision_basis": decision_basis,
                "evidence_rows": support,
            }
        )

    document = {
        "schema_version": "s_memrl.persistent_scope_policy.v1",
        "status": "FROZEN_BEFORE_HELDOUT_EVAL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_unit": "canonical_source_memory",
        "hold_runtime_default": "private_original_role",
        "heldout_eval_was_read": False,
        "decision_rule": {
            "confirmed_labels": ["SHARE_CANDIDATE", "KEEP_PRIVATE"],
            "hold_policy": "private_original_role",
            "conflict_policy": "fail_closed",
        },
        "manifest": {
            "path": str(args.manifest),
            "sha256": sha256_file(args.manifest),
        },
        "evidence_inputs": evidence_inputs,
        "policies": policies,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "persistent_scope_policy.json"
    out.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    digest = sha256_file(out)
    (args.output / "persistent_scope_policy.sha256").write_text(
        f"{digest}  persistent_scope_policy.json\n", encoding="utf-8"
    )

    counts: dict[str, int] = {}
    for row in policies:
        counts[row["evidence_decision"]] = counts.get(row["evidence_decision"], 0) + 1
    print("policies:", len(policies))
    print("decisions:", counts)
    print("policy:", out)
    print("sha256:", digest)


if __name__ == "__main__":
    main()
