#!/usr/bin/env python3
"""Build a deterministic draft manifest for Phase-2 structural scope replay.

The builder selects at most one non-global procedural memory per source task,
then allocates disjoint evidence/eval targets from BigCodeBench.  It is offline:
it never calls a model and never reads replay outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ROLE_ORDER = ("planner", "coder", "reviewer")
TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "using", "use",
    "function", "task", "input", "output", "when", "then", "into", "must",
    "should", "write", "code", "file", "files", "data", "return",
}


def payload(entry: dict[str, Any]) -> dict[str, Any]:
    value = entry.get("payload")
    return value if isinstance(value, dict) else entry


def metadata(entry: dict[str, Any]) -> dict[str, Any]:
    value = payload(entry).get("metadata")
    return value if isinstance(value, dict) else {}


def memory_text(entry: dict[str, Any]) -> str:
    meta = metadata(entry)
    value = meta.get("procedural") or payload(entry).get("memory") or entry.get("memory")
    return str(value or "").strip()


def source_task_id(entry: dict[str, Any]) -> str:
    meta = metadata(entry)
    return str(meta.get("source_task_id") or meta.get("s_memrl_parent_task_id") or meta.get("task_id") or "")


def owner_role(entry: dict[str, Any]) -> str:
    meta = metadata(entry)
    raw = meta.get("s_memrl_owner_role") or meta.get("s_memrl_agent_id") or meta.get("agent_id") or meta.get("role")
    text = str(raw or "").strip().lower()
    aliases = {"plan": "planner", "code": "coder", "review": "reviewer"}
    return aliases.get(text, text)


def entry_id(entry: dict[str, Any]) -> str:
    return str(entry.get("id") or entry.get("memory_id") or "")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokens(text: str) -> set[str]:
    return {x.lower() for x in TOKEN_RE.findall(text) if x.lower() not in STOPWORDS}


def field_text(text: str, fields: tuple[str, ...]) -> str:
    selected: list[str] = []
    for line in text.splitlines():
        low = line.strip().lower()
        if any(low.startswith(field) for field in fields):
            selected.append(line)
    return "\n".join(selected)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    return rows


def task_prompt(task: dict[str, Any]) -> str:
    for key in ("prompt", "instruct_prompt", "complete_prompt", "text"):
        value = task.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def select_canonical_memories(cube: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for entry in cube:
        meta = metadata(entry)
        if meta.get("memory_type") != "procedural":
            continue
        text = memory_text(entry)
        source = source_task_id(entry)
        role = owner_role(entry)
        status = str(meta.get("source_status") or "PASS").upper()
        if not text or not source or role not in ROLE_ORDER or status != "PASS":
            continue
        groups[source][digest(text)].append(entry)

    selected: list[dict[str, Any]] = []
    for source in sorted(groups):
        choices = groups[source]

        def quality(item: tuple[str, list[dict[str, Any]]]) -> tuple[int, str]:
            text_hash, entries = item
            coverage = len({owner_role(entry) for entry in entries})
            return (-coverage, text_hash)

        text_hash, members = min(choices.items(), key=quality)
        members.sort(key=lambda entry: (ROLE_ORDER.index(owner_role(entry)), entry_id(entry)))
        chosen = members[0]
        selected.append(
            {
                "memory_id": entry_id(chosen),
                "memory_text_hash": text_hash,
                "source_task_id": source,
                "owner_role": owner_role(chosen),
                "memory_type": "procedural",
                "rule_text": memory_text(chosen),
                "duplicate_role_coverage": sorted({owner_role(entry) for entry in members}),
                "same_source_rule_versions": len(choices),
                "selection_rule": "max_role_coverage_then_hash_then_role_priority",
            }
        )
    return selected


def rank_targets(rule: str, tasks: dict[str, str], available: set[str]) -> list[dict[str, Any]]:
    rule_tokens = tokens(rule)
    action_tokens = tokens(field_text(rule, ("action:", "required apis:", "main operation:")))
    rows: list[dict[str, Any]] = []
    for task_id in sorted(available):
        prompt_tokens = tokens(tasks[task_id])
        union = rule_tokens | prompt_tokens
        lexical = len(rule_tokens & prompt_tokens) / len(union) if union else 0.0
        action_overlap = len(action_tokens & prompt_tokens) / len(action_tokens) if action_tokens else 0.0
        rows.append({"task_id": task_id, "lexical_jaccard": lexical, "action_overlap": action_overlap})
    return sorted(rows, key=lambda row: (-row["lexical_jaccard"], row["task_id"]))


def pop_similar(ranked: list[dict[str, Any]], available: set[str]) -> dict[str, Any]:
    for row in ranked:
        if row["task_id"] in available:
            available.remove(row["task_id"])
            return row
    raise RuntimeError("No target remains for similar selection")


def pop_hard_candidate(ranked: list[dict[str, Any]], available: set[str]) -> dict[str, Any]:
    eligible = [row for row in ranked if row["task_id"] in available]
    if not eligible:
        raise RuntimeError("No target remains for hard-negative candidate selection")
    top = eligible[0]["lexical_jaccard"]
    near = [row for row in eligible if row["lexical_jaccard"] >= 0.40 * top] if top > 0 else eligible
    chosen = min(near, key=lambda row: (row["action_overlap"], -row["lexical_jaccard"], row["task_id"]))
    available.remove(chosen["task_id"])
    return chosen


def pop_random(available: set[str], rng: random.Random) -> dict[str, Any]:
    if not available:
        raise RuntimeError("No target remains for random selection")
    chosen = rng.choice(sorted(available))
    available.remove(chosen)
    return {"task_id": chosen, "lexical_jaccard": None, "action_overlap": None}


def make_entry(
    *, row_id: str, memory: dict[str, Any], target: dict[str, Any], split: str,
    stratum: str, confirmed_hard_negative: bool,
) -> dict[str, Any]:
    requires_review = stratum == "hard_negative_candidate" and not confirmed_hard_negative
    if stratum == "hard_negative_candidate" and confirmed_hard_negative:
        stratum = "hard_negative"
    return {
        "row_id": row_id,
        "memory_id": memory["memory_id"],
        "memory_text_hash": memory["memory_text_hash"],
        "source_task_id": memory["source_task_id"],
        "owner_role": memory["owner_role"],
        "memory_type": memory["memory_type"],
        "target_task_id": target["task_id"],
        "split": split,
        "stratum": stratum,
        "selection": {
            "method": "offline_lexical_rule_prompt_matching_v1",
            "lexical_jaccard": target["lexical_jaccard"],
            "action_overlap": target["action_overlap"],
        },
        "requires_manual_review": requires_review,
    }


def write_review(path: Path, entries: list[dict[str, Any]], memories: dict[str, dict[str, Any]], prompts: dict[str, str]) -> None:
    lines = ["# Phase-2 hard-negative review", "", "Review each candidate before running with `--confirm-hard-negatives`.", ""]
    for entry in entries:
        if entry["stratum"] != "hard_negative_candidate":
            continue
        memory = memories[entry["memory_id"]]
        lines.extend(
            [
                f"## {entry['row_id']}: {entry['source_task_id']} -> {entry['target_task_id']}",
                "",
                f"Owner role: `{entry['owner_role']}`",
                "",
                "Rule excerpt:",
                "```text",
                memory["rule_text"][:1200],
                "```",
                "",
                "Target prompt excerpt:",
                "```text",
                prompts[entry["target_task_id"]][:1200],
                "```",
                "",
                "Decision: confirm only if this is surface-related but operation-mismatched; otherwise rerun builder after revising the target pool.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--confirm-hard-negatives", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cube_path = run_dir / "snapshot" / "final" / "cube" / "textual_memory.json"
    if not cube_path.exists():
        raise SystemExit(f"Missing final cube: {cube_path}")
    source_task_file = Path(args.source_task_file)
    source_task_ids = {line.strip() for line in source_task_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not source_task_ids:
        raise SystemExit("source-task-file is empty")

    cube = json.loads(cube_path.read_text(encoding="utf-8"))
    canonical = select_canonical_memories(cube)
    if not canonical:
        raise SystemExit("No PASS procedural non-global memories found")

    raw_tasks = load_jsonl(Path(args.data_path))
    prompts = {str(row.get("task_id")): task_prompt(row) for row in raw_tasks if row.get("task_id") and task_prompt(row)}
    if len(prompts) < 50:
        raise SystemExit("Task data did not yield enough prompt-bearing BigCodeBench tasks")

    available = set(prompts) - source_task_ids - {memory["source_task_id"] for memory in canonical}
    if len(available) < len(canonical) * 5:
        raise SystemExit("Insufficient target tasks after source-task exclusion")

    rng = random.Random(args.seed)
    entries: list[dict[str, Any]] = []
    row_number = 1
    canonical_by_id = {memory["memory_id"]: memory for memory in canonical}

    # Evidence uses one similar, one lexical near-miss candidate, and one random target.
    for memory in canonical:
        ranked = rank_targets(memory["rule_text"], prompts, available)
        for stratum, selector in (("similar", "similar"), ("hard_negative_candidate", "hard"), ("random", "random")):
            target = pop_similar(ranked, available) if selector == "similar" else pop_hard_candidate(ranked, available) if selector == "hard" else pop_random(available, rng)
            entries.append(make_entry(row_id=f"E{row_number:03d}", memory=memory, target=target, split="evidence", stratum=stratum, confirmed_hard_negative=args.confirm_hard_negatives))
            row_number += 1

    # Eval has two disjoint targets per memory; cyclic allocation balances the three strata globally.
    eval_pattern = (("similar", "hard"), ("similar", "random"), ("hard", "random"))
    for index, memory in enumerate(canonical):
        ranked = rank_targets(memory["rule_text"], prompts, available)
        for selector in eval_pattern[index % len(eval_pattern)]:
            stratum = "similar" if selector == "similar" else "hard_negative_candidate" if selector == "hard" else "random"
            target = pop_similar(ranked, available) if selector == "similar" else pop_hard_candidate(ranked, available) if selector == "hard" else pop_random(available, rng)
            entries.append(make_entry(row_id=f"V{row_number:03d}", memory=memory, target=target, split="eval", stratum=stratum, confirmed_hard_negative=args.confirm_hard_negatives))
            row_number += 1

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_version": "s_memrl.phase2_scope_screen.v1",
        "selection_seed": args.seed,
        "run_dir": str(run_dir),
        "source_task_file": str(source_task_file),
        "selection_is_outcome_blind": True,
        "hard_negative_status": "confirmed" if args.confirm_hard_negatives else "draft_requires_manual_review",
        "canonical_memories": canonical,
        "entries": entries,
    }
    (output / "phase2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "canonical_memories.json").write_text(json.dumps(canonical, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review(output / "hard_negative_review.md", entries, canonical_by_id, prompts)
    print(f"canonical memories: {len(canonical)}")
    print(f"evidence pairs: {sum(x['split'] == 'evidence' for x in entries)}")
    print(f"eval pairs: {sum(x['split'] == 'eval' for x in entries)}")
    print(f"manifest: {output / 'phase2_manifest.json'}")
    print(f"review: {output / 'hard_negative_review.md'}")


if __name__ == "__main__":
    main()
