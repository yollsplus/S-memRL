#!/usr/bin/env python3
"""Outcome-blind Phase-2 draft builder with balanced canonical owner roles.

This wraps the original builder rather than overwriting it.  It selects one
rule-text cluster per source task exactly as before, but assigns the available
private copy roles as evenly as the snapshot permits.  It deliberately rejects
the old global --confirm-hard-negatives switch: all hard negatives require
row-level human review through freeze_phase2_manifest.py.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import build_phase2_manifest as base


def select_canonical_memories_balanced(cube: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for entry in cube:
        meta = base.metadata(entry)
        if meta.get("memory_type") != "procedural":
            continue
        text = base.memory_text(entry)
        source = base.source_task_id(entry)
        role = base.owner_role(entry)
        status = str(meta.get("source_status") or "PASS").upper()
        if text and source and role in base.ROLE_ORDER and status == "PASS":
            groups[source][base.digest(text)].append(entry)

    provisional: list[dict[str, Any]] = []
    for source in sorted(groups):
        choices = groups[source]

        def quality(item: tuple[str, list[dict[str, Any]]]) -> tuple[int, str]:
            text_hash, entries = item
            return (-len({base.owner_role(entry) for entry in entries}), text_hash)

        text_hash, members = min(choices.items(), key=quality)
        copies: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entry in members:
            copies[base.owner_role(entry)].append(entry)
        for entries in copies.values():
            entries.sort(key=base.entry_id)
        provisional.append(
            {
                "memory_text_hash": text_hash,
                "source_task_id": source,
                "memory_type": "procedural",
                "rule_text": base.memory_text(members[0]),
                "duplicate_role_coverage": sorted(copies),
                "same_source_rule_versions": len(choices),
                "_copies": copies,
            }
        )

    roles = base.ROLE_ORDER
    quotas = {role: len(provisional) // len(roles) for role in roles}
    for role in roles[: len(provisional) % len(roles)]:
        quotas[role] += 1
    ordered = sorted(provisional, key=lambda row: (len(row["_copies"]), row["source_task_id"]))
    assignment: dict[str, str] = {}

    def search(index: int, counts: dict[str, int]) -> bool:
        if index == len(ordered):
            return True
        row = ordered[index]
        for role in roles:
            if role not in row["_copies"] or counts[role] >= quotas[role]:
                continue
            assignment[row["source_task_id"]] = role
            counts[role] += 1
            if search(index + 1, counts):
                return True
            counts[role] -= 1
            assignment.pop(row["source_task_id"], None)
        return False

    if not search(0, {role: 0 for role in roles}):
        availability = {row["source_task_id"]: row["duplicate_role_coverage"] for row in provisional}
        raise RuntimeError(f"Cannot satisfy balanced role quotas {quotas}; availability={availability}")

    selected: list[dict[str, Any]] = []
    for row in sorted(provisional, key=lambda item: item["source_task_id"]):
        role = assignment[row["source_task_id"]]
        chosen = row.pop("_copies")[role][0]
        row.update(
            {
                "memory_id": base.entry_id(chosen),
                "owner_role": role,
                "selection_rule": "max_role_coverage_then_hash_then_balanced_owner_assignment",
            }
        )
        selected.append(row)
    return selected


def main() -> None:
    if "--confirm-hard-negatives" in sys.argv:
        raise SystemExit(
            "Global hard-negative confirmation is disabled. Build a draft, then use "
            "freeze_phase2_manifest.py with row-level human review decisions."
        )
    base.select_canonical_memories = select_canonical_memories_balanced
    base.main()


if __name__ == "__main__":
    main()
