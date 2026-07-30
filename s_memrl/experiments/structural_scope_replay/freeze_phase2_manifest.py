#!/usr/bin/env python3
"""Apply auditable row-level human review to a Phase-2 draft manifest.

Accepted hard-negative candidates are frozen.  Rejected candidates are replaced
outcome-blind with the next lexical near-miss candidate and sent back for human
review.  A replacement can never be frozen in the same invocation that creates
it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import build_phase2_manifest as base


ACCEPT = "ACCEPT_HARD_NEGATIVE"
REJECT = "REJECT"
PENDING = "PENDING"


def candidate_fingerprint(row: dict[str, Any]) -> str:
    raw = "|".join(
        [str(row.get("row_id") or ""), str(row.get("memory_text_hash") or ""), str(row.get("target_task_id") or "")]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def task_prompts(data_path: Path) -> dict[str, str]:
    prompts: dict[str, str] = {}
    for row in base.load_jsonl(data_path):
        task_id = str(row.get("task_id") or "")
        prompt = base.task_prompt(row)
        if task_id and prompt:
            prompts[task_id] = prompt
    return prompts


def write_template(path: Path, entries: list[dict[str, Any]]) -> None:
    decisions = {}
    for row in entries:
        if row.get("stratum") == "hard_negative_candidate":
            decisions[row["row_id"]] = {
                "candidate_fingerprint": candidate_fingerprint(row),
                "decision": PENDING,
                "reviewers": [],
                "note": "",
            }
    path.write_text(json.dumps({"schema_version": "s_memrl.phase2.review.v1", "decisions": decisions}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"review template: {path}")
    print(f"pending decisions: {len(decisions)}")


def require_decision(row: dict[str, Any], decisions: dict[str, Any]) -> dict[str, Any]:
    decision = decisions.get(row["row_id"])
    if not isinstance(decision, dict):
        raise SystemExit(f"Missing review decision for {row['row_id']}")
    if decision.get("candidate_fingerprint") != candidate_fingerprint(row):
        raise SystemExit(f"Stale/mismatched review decision for {row['row_id']}; regenerate the template")
    if decision.get("decision") not in {ACCEPT, REJECT}:
        raise SystemExit(f"{row['row_id']} must be {ACCEPT} or {REJECT}, not {decision.get('decision')!r}")
    reviewers = decision.get("reviewers")
    if not isinstance(reviewers, list) or not [x for x in reviewers if str(x).strip()]:
        raise SystemExit(f"{row['row_id']} requires at least one named human reviewer")
    return decision


def replacement_target(
    *, row: dict[str, Any], manifest: dict[str, Any], prompts: dict[str, str],
    source_task_ids: set[str], used_targets: set[str],
) -> dict[str, Any]:
    canonical = {x["memory_id"]: x for x in manifest["canonical_memories"]}
    memory = canonical[row["memory_id"]]
    excluded = set(source_task_ids) | {x["source_task_id"] for x in manifest["canonical_memories"]} | used_targets
    available = set(prompts) - excluded
    ranked = base.rank_targets(memory["rule_text"], prompts, available)
    return base.pop_hard_candidate(ranked, available)


def write_review_markdown(path: Path, entries: list[dict[str, Any]], manifest: dict[str, Any], prompts: dict[str, str]) -> None:
    memories = {x["memory_id"]: x for x in manifest["canonical_memories"]}
    base.write_review(path, entries, memories, prompts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--write-template")
    parser.add_argument("--decisions")
    parser.add_argument("--output")
    args = parser.parse_args()

    manifest = load_json(Path(args.draft))
    entries = manifest.get("entries") or []
    if args.write_template:
        write_template(Path(args.write_template), entries)
        return
    if not args.decisions or not args.output:
        raise SystemExit("Use --write-template, or provide both --decisions and --output")

    review_doc = load_json(Path(args.decisions))
    decisions = review_doc.get("decisions") if isinstance(review_doc, dict) else None
    if not isinstance(decisions, dict):
        raise SystemExit("Decision file must contain an object named 'decisions'")
    prompts = task_prompts(Path(args.data_path))
    source_task_ids = {line.strip() for line in Path(args.source_task_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    used_targets = {str(row.get("target_task_id") or "") for row in entries}
    replacements = 0

    for row in entries:
        if row.get("stratum") != "hard_negative_candidate":
            continue
        decision = require_decision(row, decisions)
        if decision["decision"] == ACCEPT:
            row["stratum"] = "hard_negative"
            row["requires_manual_review"] = False
            row["manual_review"] = decision
            continue

        original_target = row["target_task_id"]
        candidate = replacement_target(
            row=row,
            manifest=manifest,
            prompts=prompts,
            source_task_ids=source_task_ids,
            used_targets=used_targets,
        )
        used_targets.add(candidate["task_id"])
        row["target_task_id"] = candidate["task_id"]
        row["selection"] = {
            "method": "offline_lexical_rule_prompt_matching_v1_replacement",
            "lexical_jaccard": candidate["lexical_jaccard"],
            "action_overlap": candidate["action_overlap"],
        }
        row["requires_manual_review"] = True
        row["replacement_of"] = {
            "target_task_id": original_target,
            "rejected_review": decision,
        }
        replacements += 1

    pending = sum(row.get("stratum") == "hard_negative_candidate" for row in entries)
    manifest["entries"] = entries
    manifest["hard_negative_status"] = "frozen_after_row_level_review" if pending == 0 else "draft_requires_review_of_replacements"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "phase2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review_markdown(output / "hard_negative_review.md", entries, manifest, prompts)
    print(f"accepted hard negatives: {sum(row.get('stratum') == 'hard_negative' for row in entries)}")
    print(f"replacements requiring new review: {pending}")
    print(f"rejected rows replaced this round: {replacements}")
    print(f"manifest: {output / 'phase2_manifest.json'}")


if __name__ == "__main__":
    main()
