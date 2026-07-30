"""Shared Phase-0 protocol helpers for structural scope experiments."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_SPLITS = {"evidence", "eval"}
VALID_STRATA = {"similar", "hard_negative", "random"}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def randomized_condition_order(
    conditions: List[str], *, global_seed: int, memory_id: str, task_id: str, repeat: int
) -> List[str]:
    """Block-randomize run order while preserving the requested generation seed."""
    material = f"{global_seed}|{memory_id}|{task_id}|{repeat}".encode("utf-8")
    order_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    order = list(conditions)
    random.Random(order_seed).shuffle(order)
    return order


def load_manifest(path_arg: Optional[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Load a frozen manifest, indexed by (memory_id, target_task_id)."""
    if not path_arg:
        return {}
    path = Path(path_arg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("Manifest must be a JSON list or an object with a 'rows' list.")

    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    targets_to_splits: Dict[str, set[str]] = defaultdict(set)
    errors: List[str] = []
    for line_no, raw in enumerate(rows, 1):
        if not isinstance(raw, dict):
            errors.append(f"row {line_no}: not an object")
            continue
        memory_id = str(raw.get("memory_id") or "")
        source = str(raw.get("source_task_id") or "")
        target = str(raw.get("target_task_id") or "")
        split = str(raw.get("split") or "")
        stratum = str(raw.get("stratum") or "")
        if not memory_id or not source or not target:
            errors.append(f"row {line_no}: memory_id, source_task_id, target_task_id are required")
        if split not in VALID_SPLITS:
            errors.append(f"row {line_no}: invalid split {split!r}")
        if stratum not in VALID_STRATA:
            errors.append(f"row {line_no}: invalid stratum {stratum!r}")
        if source and source == target:
            errors.append(f"row {line_no}: source_task_id equals target_task_id ({target})")
        key = (memory_id, target)
        if key in index:
            errors.append(f"row {line_no}: duplicate pair {memory_id}->{target}")
        row = dict(raw)
        row.setdefault("row_id", f"pair_{line_no:04d}")
        row.setdefault("protocol_name", path.stem)
        index[key] = row
        if target and split in VALID_SPLITS:
            targets_to_splits[target].add(split)

    leaked = sorted(target for target, splits in targets_to_splits.items() if len(splits) > 1)
    if leaked:
        errors.append("target task is present in both evidence and eval: " + ", ".join(leaked))
    if errors:
        raise ValueError("Phase-0 manifest invalid:\n- " + "\n- ".join(errors))
    return index


def summarize_manifest(index: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Counter[str]]:
    counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for row in index.values():
        counts[str(row["split"])][str(row["stratum"])] += 1
    return counts
