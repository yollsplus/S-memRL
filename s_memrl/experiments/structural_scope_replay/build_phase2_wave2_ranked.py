#!/usr/bin/env python3
"""Build a target-disjoint Wave-2 manifest with next-best similar targets."""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any


TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def load_manifest(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise SystemExit(f"Invalid manifest: {path}")
    return data


def tokens(text: str) -> set[str]:
    return {x.lower() for x in TOKEN.findall(text or "")}


def jaccard(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def prior_targets(manifest: dict[str, Any]) -> set[str]:
    result = {str(x["target_task_id"]) for x in manifest["entries"] if x.get("target_task_id")}
    for item in manifest.get("hard_negative_unavailable", []) or []:
        entry = item.get("entry", {}) if isinstance(item, dict) else {}
        if isinstance(entry, dict) and entry.get("target_task_id"):
            result.add(str(entry["target_task_id"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-manifest", required=True)
    parser.add_argument("--candidate-manifests", nargs="+", required=True)
    parser.add_argument("--source-task-file", required=True)
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {output}")
    prior = load_manifest(args.prior_manifest)
    pools = [load_manifest(x) for x in args.candidate_manifests]
    canonical = prior.get("canonical_memories") or []
    if len(canonical) != 9:
        raise SystemExit(f"Expected 9 canonical memories, got {len(canonical)}")
    source_ids = {x.strip() for x in Path(args.source_task_file).read_text(encoding="utf-8").splitlines() if x.strip()}
    forbidden = prior_targets(prior) | source_ids

    tasks: dict[str, str] = {}
    for line in Path(args.data_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        task_id = str(item.get("task_id") or "")
        prompt = str(item.get("instruct_prompt") or item.get("code_prompt") or "")
        if task_id and prompt:
            tasks[task_id] = prompt
    if not tasks:
        raise SystemExit("No task prompts loaded")

    used: set[str] = set()
    selected: list[dict[str, Any]] = []
    ranking_audit: list[dict[str, Any]] = []

    # Similar is selected first so a random draw cannot consume the best
    # remaining semantic neighbor.
    for memory in sorted(canonical, key=lambda x: str(x["source_task_id"])):
        source = str(memory["source_task_id"])
        rule = str(memory.get("rule_text") or "")
        ranked = sorted(
            ((jaccard(rule, prompt), task_id) for task_id, prompt in tasks.items()
             if task_id not in forbidden and task_id != source),
            key=lambda x: (-x[0], x[1]),
        )
        choice = next(((score, task_id) for score, task_id in ranked if task_id not in used), None)
        if choice is None:
            raise SystemExit(f"No unseen similar target for {source}")
        score, target = choice
        selected.append({
            "row_id": f"W2_{source.rsplit('/', 1)[-1]}_similar",
            "memory_id": memory["memory_id"],
            "memory_text_hash": memory["memory_text_hash"],
            "memory_type": memory["memory_type"],
            "owner_role": memory["owner_role"],
            "source_task_id": source,
            "target_task_id": target,
            "split": "evidence",
            "stratum": "similar",
            "selection": {
                "method": "next_best_lexical_jaccard_after_global_target_exclusion_v1",
                "lexical_jaccard": score,
                "prompt_field": "instruct_prompt_fallback_code_prompt",
            },
            "requires_manual_review": False,
            "wave": 2,
        })
        used.add(target)
        ranking_audit.append({"source_task_id": source, "target_task_id": target, "score": score})

    # Select a fresh random row for each source from supplied deterministic
    # pools, preserving pool order as the preregistered tie-break.
    for memory in sorted(canonical, key=lambda x: str(x["source_task_id"])):
        source = str(memory["source_task_id"])
        picked = None
        for pool_index, pool in enumerate(pools):
            for entry in pool["entries"]:
                if (entry.get("split") == "evidence"
                        and entry.get("stratum") == "random"
                        and str(entry.get("source_task_id")) == source):
                    target = str(entry.get("target_task_id"))
                    if target not in forbidden and target not in used and target != source:
                        picked = (pool_index, entry)
                        break
            if picked:
                break
        if picked is None:
            raise SystemExit(f"No fresh random target for {source}; add another candidate pool")
        pool_index, entry = picked
        new = copy.deepcopy(entry)
        new["row_id"] = f"W2_{source.rsplit('/', 1)[-1]}_random"
        new["wave"] = 2
        new["candidate_pool_index"] = pool_index
        selected.append(new)
        used.add(str(new["target_task_id"]))

    if len(selected) != 18 or len(used) != 18:
        raise SystemExit(f"Expected 18 unique Wave-2 entries, got entries={len(selected)} targets={len(used)}")
    result = {
        "manifest_version": "s_memrl.phase2.wave2.ranked.v1",
        "run_dir": prior.get("run_dir"),
        "source_task_file": args.source_task_file,
        "selection_is_outcome_blind": True,
        "wave": 2,
        "hard_negative_status": "not_sampled_in_wave2",
        "canonical_memories": canonical,
        "entries": sorted(selected, key=lambda x: x["row_id"]),
        "active_entry_count": 18,
        "wave2_selection": {
            "prior_manifest": args.prior_manifest,
            "candidate_manifests": args.candidate_manifests,
            "excluded_prior_or_source_target_count": len(forbidden),
            "similar_ranking_audit": ranking_audit,
            "outcomes_read": False,
        },
    }
    output.mkdir(parents=True)
    out = output / "phase2_wave2_manifest.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("selected: 18")
    print("similar: 9")
    print("random: 9")
    print("unique targets: 18")
    print("manifest:", out)


if __name__ == "__main__":
    main()
