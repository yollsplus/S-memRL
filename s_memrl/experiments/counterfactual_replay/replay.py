"""
Counterfactual Replay for S-MemRL.

冻结原实验的 snapshot + memory UUID，绕过向量检索直接注入固定记忆，
对比 no_memory / original / shuffled / leave-one-out 四类条件下的结果差异。

用法：python s_memrl/experiments/counterfactual_replay/replay.py --run-dir ... --task-ids ...
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "vendor" / "memrl"))

from memrl.run.social_bcb_runner import SocialBCBRunner
from memrl.run.bcb_runner import BCBSelection
from memrl.service.memory_service import MemoryService
from memrl.service.strategies import BuildStrategy, RetrieveStrategy, UpdateStrategy, StrategyConfiguration
from memrl.providers.llm import OpenAILLM
from memrl.providers.embedding import OpenAIEmbedder
from memrl.bigcodebench_eval.task_wrappers import load_bcb_data, get_prompt
from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response

CONDITIONS = ("no_memory", "original_memory", "shuffled_memory", "leave_one_out")
LOGGER = logging.getLogger("cf_replay")


@dataclass
class MemorySlot:
    role: str
    memory_id: str
    memory_type: str
    source_task_id: Optional[str]
    source_status: Optional[str]
    rule_text: str = ""
    rule_hash: str = ""

    def __hash__(self) -> int:
        return hash((self.role, self.memory_id))

    def __eq__(self, other) -> bool:
        if not isinstance(other, MemorySlot):
            return NotImplemented
        return self.role == other.role and self.memory_id == other.memory_id


@dataclass
class ReplayResult:
    task_id: str
    condition: str
    repeat: int
    seed: int
    memory_by_role: Dict[str, List[str]] = field(default_factory=dict)
    injected_rules_by_role: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    removed_slot: Optional[Dict[str, Any]] = None
    shuffle_provenance: Dict[str, Any] = field(default_factory=dict)
    condition_order: List[str] = field(default_factory=list)
    status: str = ""
    status_category: str = ""
    solution: str = ""
    error: Optional[str] = None
    actual_model: str = ""
    latency_seconds: float = 0.0
    valid_condition: bool = True


class SeededOpenAILLM(OpenAILLM):
    """Replay-local provider: forwards the requested seed on every call."""

    def __init__(self, replay_seed: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._replay_seed = replay_seed

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        kwargs.setdefault("seed", self._replay_seed)
        return super().generate(messages, **kwargs)


class FixedMemoryRunner(SocialBCBRunner):
    """Injects fixed memory IDs per role instead of vector retrieval."""

    def __init__(self, *, fixed_memory_by_role=None, role_slots=None, **kwargs):
        super().__init__(**kwargs)
        self._fixed_memory_by_role = fixed_memory_by_role or {}
        self._role_slots = role_slots or {}
        self._injected_rules_by_role: Dict[str, List[Dict[str, Any]]] = {}

    def _retrieve_memory_for_generation(self, prompt, task_id=None):
        self._active_role_memory_contexts = {}
        self._active_role_retrievals = {}
        self._injected_rules_by_role = {}

        combined_parts = []
        selected_union = []
        selected_seen = set()
        role_traces = []

        for agent_id in ("planner", "coder", "reviewer"):
            mids = self._fixed_memory_by_role.get(agent_id, [])
            slots = self._role_slots.get(agent_id, [])

            if not mids and not slots:
                role_traces.append({"agent_id": agent_id, "role": agent_id.capitalize(),
                                    "selected_ids": [], "selected_memory_map": [],
                                    "retrieved_count": 0, "simmax": 0.0})
                continue

            if len(mids) != len(slots):
                raise ValueError(f"mids/slots mismatch for {agent_id}: {len(mids)} vs {len(slots)}")

            selected_mems = []
            role_memory_map = []
            for mid, slot in zip(mids, slots):
                mem_obj = self.mem.mos.get(
                    mem_cube_id=self.mem.default_cube_id, memory_id=mid, user_id=self.mem.user_id)
                if mem_obj is None:
                    raise ValueError(f"Memory {mid} not found")
                selected_mems.append({
                    "memory_id": mid,
                    "metadata": getattr(mem_obj, "metadata", {}),
                    "memory_item": mem_obj,
                    "similarity": 1.0,
                    "content": getattr(mem_obj, "memory", ""),
                })
                role_memory_map.append({"selected_id": mid, "memory_type": slot.memory_type,
                                        "source_task_id": slot.source_task_id,
                                        "source_status": slot.source_status})

            ctx = self._format_memory_context(selected_mems, current_role=agent_id)
            if not ctx:
                raise ValueError(f"FormatMemoryContext returned empty for {agent_id} with {len(mids)} memories")
            ctx = f"# Role-specific memory for {agent_id.capitalize()}\n\n{ctx}"
            self._active_role_memory_contexts[agent_id] = ctx
            combined_parts.append(ctx)
            self._injected_rules_by_role[agent_id] = [
                {
                    "memory_id": mid,
                    "source_task_id": slot.source_task_id,
                    "source_status": slot.source_status,
                    "text": str(item.get("content", "")),
                }
                for mid, slot, item in zip(mids, slots, selected_mems)
            ]

            for mid in mids:
                if mid not in selected_seen:
                    selected_seen.add(mid)
                    selected_union.append(mid)

            role_traces.append({"agent_id": agent_id, "role": agent_id.capitalize(),
                                "selected_ids": mids, "selected_memory_map": role_memory_map,
                                "retrieved_count": len(mids), "simmax": 0.0})

        return {"selected_ids": selected_union, "retrieved_topk_queries": None,
                "memory_context": "\n\n".join(combined_parts),
                "retrieval_trace": {"mode": "cf_replay", "retrieved_count": len(selected_union),
                                   "simmax": 0.0, "roles": role_traces}}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_snapshot_cube(snapshot_path):
    cube_file = snapshot_path / "cube" / "textual_memory.json"
    if not cube_file.exists():
        raise FileNotFoundError(f"Snapshot cube not found: {cube_file}")
    with open(cube_file) as f:
        raw = json.load(f)
    indexed = {}
    for entry in raw:
        mid = entry.get("id") or entry.get("memory_id")
        if mid:
            indexed[str(mid)] = entry
    return indexed


def load_run_config(run_dir):
    cfg_file = run_dir / "run_config.json"
    if cfg_file.exists():
        with open(cfg_file) as f:
            return json.load(f)
    LOGGER.warning("run_config.json not found at %s", cfg_file)
    return {}


def load_original_memory_slots(run_dir, task_id):
    credit_file = run_dir / "epoch2" / "train" / "social_credit.jsonl"
    if not credit_file.exists():
        return []
    with open(credit_file) as f:
        for line in f:
            d = json.loads(line)
            if d.get("task_id") != task_id:
                continue
            trace = d.get("retrieval_trace", {})
            slots = []
            for role_entry in trace.get("roles", []):
                agent_id = role_entry.get("agent_id", "")
                for m in role_entry.get("selected_memory_map", []):
                    slots.append(MemorySlot(
                        role=agent_id,
                        memory_id=str(m["selected_id"]),
                        memory_type=m.get("memory_type", "procedural"),
                        source_task_id=m.get("source_task_id"),
                        source_status=m.get("source_status"),
                    ))
            return slots
    return []


def load_all_slots_for_shuffle(run_dir, all_task_ids, exclude_task_id, role,
                                exclude_uuids, cube, count):
    candidates = []
    seen_ids = set(exclude_uuids)
    for tid in all_task_ids:
        if tid == exclude_task_id:
            continue
        slots = load_original_memory_slots(run_dir, tid)
        for s in slots:
            if s.role == role and s.memory_id not in seen_ids:
                if s.memory_id in cube and s.memory_type == "procedural" and s.source_status == "PASS":
                    if s.source_task_id == exclude_task_id:
                        continue
                    candidates.append((s.memory_id, s.source_task_id or tid))
                    seen_ids.add(s.memory_id)
    if len(candidates) < count:
        for mem_id, entry in cube.items():
            if mem_id in seen_ids:
                continue
            payload = entry.get("payload", {})
            meta = payload.get("metadata", {})
            if not isinstance(meta, dict):
                continue
            if meta.get("memory_type") != "procedural":
                continue
            if meta.get("s_memrl_owner_role", "") != role:
                continue
            src = meta.get("source_task_id", "")
            if src == exclude_task_id:
                continue
            candidates.append((mem_id, src or "snapshot_fallback"))
            seen_ids.add(mem_id)
            if len(candidates) >= count:
                break
    return candidates


def build_shuffle_mapping(original_slots, all_task_ids, exclude_task_id, run_dir, cube, global_seed):
    role_counts = {}
    for s in original_slots:
        role_counts[s.role] = role_counts.get(s.role, 0) + 1

    result = {}
    provenance = {}
    for role, count in role_counts.items():
        if count == 0:
            continue
        candidates = load_all_slots_for_shuffle(run_dir, all_task_ids, exclude_task_id,
                                                 role, {s.memory_id for s in original_slots}, cube, count)
        if len(candidates) < count:
            LOGGER.error("Shuffle insufficient for %s: need %d, have %d", role, count, len(candidates))
            return {}, {"invalid": True, "reason": f"Not enough for {role}"}
        seed = int(hashlib.md5(f"{global_seed}:{exclude_task_id}:{role}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        sampled = rng.sample(candidates, count)
        result[role] = [mid for mid, _ in sampled]
        provenance[role] = {"candidate_pool_size": len(candidates),
                            "sampled_from": [src for _, src in sampled], "seed": seed}
    return result, provenance


def build_loo_conditions(original_slots):
    if not original_slots:
        return []
    conditions = []
    seen_pairs = set()
    for s in original_slots:
        pair = (s.role, s.memory_id)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        remaining = [x for x in original_slots if not (x.role == s.role and x.memory_id == s.memory_id)]
        conditions.append((f"loo_{s.role}_{s.memory_id[:8]}", s.role, s.memory_id, remaining))
    return conditions


def slots_to_dict(slot_list):
    by_role = {}
    slots_by_role = {}
    for s in slot_list:
        by_role.setdefault(s.role, []).append(s.memory_id)
        slots_by_role.setdefault(s.role, []).append(s)
    return by_role, slots_by_role


# ---------------------------------------------------------------------------
# Run one condition
# ---------------------------------------------------------------------------

def run_one_condition(task_id, condition, repeat, seed, memory_by_role, slots_by_role,
                       removed_slot, shuffle_provenance, args, run_dir, snapshot_path,
                       repo_root, run_config, condition_order=None):
    out_dir = Path(args.output) / task_id.replace("/", "_") / condition / f"repeat_{repeat}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = None
    memsvc = None
    runner = None
    t0 = time.time()

    result = ReplayResult(task_id=task_id, condition=condition, repeat=repeat, seed=seed,
                           memory_by_role=memory_by_role, removed_slot=removed_slot,
                           shuffle_provenance=shuffle_provenance,
                           actual_model=run_config.get("model", "unknown"),
                           condition_order=condition_order or [],
                           valid_condition=True)

    try:
        model_name = run_config.get("model", "gpt-4o-mini")
        temperature = run_config.get("temperature", 0.0)
        max_tokens = run_config.get("max_tokens", args.max_tokens)
        enable_repair = run_config.get("enable_repair_loop", True)
        mem_budget = run_config.get("memory_budget_tokens", 0)

        llm = SeededOpenAILLM(
            replay_seed=seed,api_key=os.environ.get("OPENAI_API_KEY", ""),
                        base_url=os.environ.get("OPENAI_BASE_URL", ""),
                        model=model_name, default_temperature=temperature,
                        default_max_tokens=max_tokens)
        embedder = OpenAIEmbedder(api_key=os.environ.get("OPENAI_API_KEY", ""),
                                  base_url=os.environ.get("S_MEMRL_EMBEDDING_BASE_URL", ""),
                                  model="text-embedding-3-large", max_text_len=8196)

        tmp_dir = tempfile.mkdtemp(prefix="cf_")
        mos_cfg = {"chat_model": {"backend": "openai",
                                  "config": {"model_name_or_path": model_name,
                                             "api_key": os.environ.get("OPENAI_API_KEY", ""),
                                             "api_base": os.environ.get("OPENAI_BASE_URL", "")}},
                   "mem_reader": {"backend": "simple_struct",
                                  "config": {
                                      "llm": {"backend": "openai",
                                              "config": {"model_name_or_path": model_name,
                                                         "api_key": os.environ.get("OPENAI_API_KEY", ""),
                                                         "api_base": os.environ.get("OPENAI_BASE_URL", "")}},
                                      "embedder": {"backend": "universal_api",
                                                   "config": {"provider": "openai",
                                                              "model_name_or_path": "text-embedding-3-large",
                                                              "api_key": os.environ.get("OPENAI_API_KEY", ""),
                                                              "base_url": os.environ.get("OPENAI_BASE_URL", "")}},
                                      "chunker": {"backend": "sentence", "config": {"chunk_size": 500}},
                                  }},
                   "user_manager": {"backend": "sqlite",
                                    "config": {"db_path": os.path.join(tmp_dir, "users.db")}},
                   "top_k": 1}
        with open(os.path.join(tmp_dir, "mos_config.json"), "w") as f:
            json.dump(mos_cfg, f)

        memsvc = MemoryService(
            mos_config_path=os.path.join(tmp_dir, "mos_config.json"),
            llm_provider=llm, embedding_provider=embedder,
            strategy_config=StrategyConfiguration(
                BuildStrategy(run_config.get("build_strategy", "proceduralization")),
                RetrieveStrategy(run_config.get("retrieve_strategy", "query")),
                UpdateStrategy(run_config.get("update_strategy", "adjustment"))),
            user_id=f"cf_{os.getpid()}_{repeat}", num_workers=1, max_keywords=8,
            add_similarity_threshold=0.9, enable_value_driven=False, rl_config=None,
            db_max_concurrency=1, sim_norm_mean=0.1856827586889267,
            sim_norm_std=0.09407906234264374,
            mem_cube_root=str(out_dir / "runtime" / "mem_cubes"),
            memos_base_path=str(out_dir / "runtime" / "memos_home"), dedup_by_task_id=True)
        memsvc.load_checkpoint_snapshot(str(snapshot_path))

        bcb_path = repo_root / "vendor" / "memrl" / "data" / "bigcodebench" / "bigcodebench_full.jsonl"
        problems = load_bcb_data(subset="full", data_path=str(bcb_path))
        task = problems.get(task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")

        sel = BCBSelection(subset="full", split="instruct", train_ratio=1.0, seed=42)
        runner = FixedMemoryRunner(
            fixed_memory_by_role=memory_by_role, role_slots=slots_by_role,
            root=repo_root, selection=sel, llm=llm, memory_service=memsvc,
            output_dir=str(out_dir), model_name=model_name, num_epochs=1,
            run_validation=False, temperature=temperature, max_tokens=max_tokens,
            retrieve_k=0 if condition == "no_memory" else 1,
            retrieve_threshold=0.0, memory_budget_tokens=mem_budget,
            bcb_repo=str(repo_root / "vendor" / "memrl" / "3rdparty" / "bigcodebench-main"),
            untrusted_hard_timeout_s=args.untrusted_hard_timeout,
            eval_timeout_s=args.eval_timeout,
            enable_social_critic=False, enable_role_retrieval=True,
            enable_repair_loop=enable_repair)
        runner._problems = problems

        # Inject fixed memories
        prompt = get_prompt(task, split="instruct")
        retrieval = runner._retrieve_memory_for_generation(prompt, task_id=task_id)
        memory_context = str(retrieval.get("memory_context", "") or "")

        if memory_by_role and not memory_context.strip():
            raise ValueError("Injected memory is non-empty but memory context is empty")

        result.injected_rules_by_role = dict(runner._injected_rules_by_role)

        # Generate (memory_context="") so each role only sees its own _active_role_memory_contexts
        raw = runner._generate_raw(prompt, memory_context="")
        code = extract_code_from_response(raw)
        eval_res = runner._evaluate_one(task=task, code=code)

        t1 = time.time()
        result.status = eval_res.get("status", "UNKNOWN")
        result.status_category = eval_res.get("category", eval_res.get("status", "UNKNOWN"))
        result.solution = code or ""
        result.error = str(eval_res.get("error", "")) if eval_res.get("error") else None
        result.latency_seconds = round(t1 - t0, 2)

        with open(out_dir / "result.json", "w") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)

        LOGGER.info("%s %s repeat=%d: %s", task_id, condition, repeat, result.status)
        print(f"  [{condition}] repeat={repeat}: {result.status}")

    except Exception as e:
        t1 = time.time()
        result.status = "ERROR"
        result.error = f"{type(e).__name__}: {e}"
        result.latency_seconds = round(t1 - t0, 2)
        result.valid_condition = False
        LOGGER.error("CF replay failed: %s", e, exc_info=True)
        with open(out_dir / "result.json", "w") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)
    finally:
        if runner:
            try: del runner
            except: pass
        if memsvc:
            try:
                # Forcefully clear the in-memory dict cache so Qdrant client releases locks
                if hasattr(memsvc, "dict_memory"):
                    memsvc.dict_memory.clear()
                if hasattr(memsvc, "query_embeddings"):
                    memsvc.query_embeddings.clear()
                if hasattr(memsvc, "_mem_cache"):
                    memsvc._mem_cache.clear()
                if hasattr(memsvc, "_q_cache"):
                    memsvc._q_cache.clear()
                del memsvc
            except: pass
        gc.collect()
        if tmp_dir and os.path.isdir(tmp_dir):
            try: shutil.rmtree(tmp_dir, ignore_errors=True)
            except: pass
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    p = argparse.ArgumentParser(description="S-MemRL counterfactual replay")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--task-ids", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--output", default="results/counterfactual_replay")
    p.add_argument("--snapshot-path", default=None)
    p.add_argument("--global-seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--eval-timeout", type=float, default=20.0)
    p.add_argument("--untrusted-hard-timeout", type=float, default=40.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    repo_root = _REPO_ROOT
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    snapshot_path = Path(args.snapshot_path) if args.snapshot_path else run_dir / "snapshot" / "final"
    if not snapshot_path.exists():
        LOGGER.error("Snapshot not found: %s", snapshot_path)
        sys.exit(1)

    cube = load_snapshot_cube(snapshot_path)
    run_config = load_run_config(run_dir)
    LOGGER.info("Snapshot: %s (%d entries)", snapshot_path, len(cube))
    LOGGER.info("Run config model: %s", run_config.get("model", "unknown"))
    LOGGER.info("Tasks: %s", args.task_ids)

    all_results = []
    all_slots = {}

    any_shuffle_invalid = False

    for task_id in args.task_ids:
        slots = load_original_memory_slots(run_dir, task_id)
        all_slots[task_id] = slots
        print(f"\
{'='*60}")
        print(f"  {task_id}: {len(slots)} original slots")
        print(f"{'='*60}")
        for s in slots:
            print(f"    role={s.role:<10} id={s.memory_id[:12]:<12} src={s.source_task_id or '?'}")

        # UUID existence
        missing = [s.memory_id for s in slots if s.memory_id not in cube]
        if missing:
            LOGGER.error("DRY-RUN FAIL: %u missing UUIDs", len(missing))
            sys.exit(1)

        # Metadata validation
        for s in slots:
            entry = cube.get(s.memory_id)
            if not entry:
                continue
            payload = entry.get("payload", {})
            meta = payload.get("metadata", {})
            if not isinstance(meta, dict):
                LOGGER.error("DRY-RUN FAIL: slot %s metadata not dict", s.memory_id)
                sys.exit(1)
            if meta.get("memory_type") != "procedural":
                LOGGER.error("DRY-RUN FAIL: slot %s memory_type=%s", s.memory_id, meta.get("memory_type"))
                sys.exit(1)

    if args.dry_run:
        # Cross-task UUID overlap
        for ti, tid_a in enumerate(args.task_ids):
            for tj, tid_b in enumerate(args.task_ids):
                if ti >= tj:
                    continue
                uuids_a = {s.memory_id for s in all_slots[tid_a]}
                uuids_b = {s.memory_id for s in all_slots[tid_b]}
                overlap = uuids_a & uuids_b
                if overlap:
                    LOGGER.warning("DRY-RUN: UUID overlap %s - %s: %d", tid_a, tid_b, len(overlap))

        # Shuffle verification
        for task_id in args.task_ids:
            original_slots = all_slots[task_id]
            if not original_slots:
                continue
            shuffle_by_role, shuffle_prov = build_shuffle_mapping(
                original_slots, args.task_ids, task_id, run_dir, cube, args.global_seed)
            if not shuffle_by_role or shuffle_prov.get("invalid"):
                LOGGER.error("DRY-RUN FAIL: %s shuffle invalid - %s", task_id, shuffle_prov.get("reason", "no candidates"))
                any_shuffle_invalid = True
                continue
            for role in shuffle_by_role:
                orig_count = sum(1 for s in original_slots if s.role == role)
                shuf_count = len(shuffle_by_role.get(role, []))
                if shuf_count != orig_count:
                    LOGGER.error("DRY-RUN FAIL: %s %s shuffle count %d != %d", task_id, role, shuf_count, orig_count)
                    sys.exit(1)
                shuf_uuids = set(shuffle_by_role[role])
                orig_uuids = {s.memory_id for s in original_slots if s.role == role}
                if shuf_uuids & orig_uuids:
                    LOGGER.error("DRY-RUN FAIL: %s %s shuffle overlaps original", task_id, role)
                    sys.exit(1)
                for mid in shuf_uuids:
                    entry = cube.get(mid)
                    if not entry:
                        LOGGER.error("DRY-RUN FAIL: shuffle %s not in cube", mid)
                        sys.exit(1)
                    payload = entry.get("payload", {})
                    meta = payload.get("metadata", {})
                    if not isinstance(meta, dict) or meta.get("memory_type") != "procedural":
                        LOGGER.error("DRY-RUN FAIL: shuffle %s not procedural", mid)
                        sys.exit(1)

            # LOO verification
            loo_list = build_loo_conditions(original_slots)
            for label, rem_role, rem_uuid, remaining in loo_list:
                remaining_pairs = {(rs.role, rs.memory_id) for rs in remaining}
                if (rem_role, rem_uuid) in remaining_pairs:
                    LOGGER.error("DRY-RUN FAIL: LOO %s still contains (%s, %s)", label, rem_role, rem_uuid)
                    sys.exit(1)
                if len(remaining) != len(original_slots) - 1:
                    LOGGER.error("DRY-RUN FAIL: LOO %s remaining %d != %d - 1", label, len(remaining), len(original_slots))
                    sys.exit(1)

        if any_shuffle_invalid:
            LOGGER.error("DRY-RUN FAIL: one or more shuffles invalid")
            sys.exit(1)

        LOGGER.info("Dry-run ALL CHECKS PASSED.")
        return

    # ---- ACTUAL RUN ----
    for task_idx, task_id in enumerate(args.task_ids):
        original_slots = all_slots[task_id]
        original_by_role, original_slots_by_role = slots_to_dict(original_slots)

        shuffle_by_role, shuffle_provenance = build_shuffle_mapping(
            original_slots, args.task_ids, task_id, run_dir, cube, args.global_seed,
        )

        shuffle_slots_by_role = {}
        if shuffle_by_role:
            for role, memory_ids in shuffle_by_role.items():
                role_slots = []
                for memory_id in memory_ids:
                    entry = cube.get(memory_id, {})
                    payload = entry.get("payload", {})
                    meta = payload.get("metadata", {})
                    role_slots.append(MemorySlot(
                        role=role, memory_id=memory_id,
                        memory_type=meta.get("memory_type", "procedural"),
                        source_task_id=meta.get("source_task_id", "snapshot_fallback"),
                        source_status=meta.get("source_status", "PASS"),
                    ))
                shuffle_slots_by_role[role] = role_slots

        loo_conditions = build_loo_conditions(original_slots)

        specs = []
        if "no_memory" in args.conditions:
            specs.append(("no_memory", {}, {}, None, {}))
        if "original_memory" in args.conditions:
            specs.append(("original_memory", original_by_role, original_slots_by_role, None, {}))
        if "shuffled_memory" in args.conditions:
            if shuffle_by_role:
                specs.append(("shuffled_memory", shuffle_by_role, shuffle_slots_by_role, None, shuffle_provenance))
            else:
                rec = ReplayResult(task_id=task_id, condition="shuffled_memory", repeat=0, seed=0, valid_condition=False)
                rec.error = shuffle_provenance.get("reason", "Insufficient shuffle candidates")
                all_results.append(rec)
        if "leave_one_out" in args.conditions:
            if not loo_conditions:
                rec = ReplayResult(task_id=task_id, condition="leave_one_out", repeat=0, seed=0, valid_condition=False)
                rec.error = "No slots to leave out"
                all_results.append(rec)
            else:
                for loo_label, loo_role, loo_uuid, loo_remaining in loo_conditions:
                    loo_by_role, loo_slots_by_role = slots_to_dict(loo_remaining)
                    specs.append((loo_label, loo_by_role, loo_slots_by_role, {"role": loo_role, "memory_id": loo_uuid}, {}))

        for repeat in range(1, args.repeats + 1):
            generation_seed = args.global_seed + task_idx * 1000 + repeat
            order_seed = int(hashlib.md5(f"{args.global_seed}:{task_id}:{repeat}:condition_order".encode()).hexdigest()[:8], 16)
            ordered_specs = list(specs)
            random.Random(order_seed).shuffle(ordered_specs)
            condition_order = [spec[0] for spec in ordered_specs]

            LOGGER.info("task=%s repeat=%d generation_seed=%d condition_order=%s", task_id, repeat, generation_seed, condition_order)

            for condition_label, memory_by_role, slots_by_role, removed_slot, spec_shuffle_provenance in ordered_specs:
                result = run_one_condition(
                    task_id=task_id, condition=condition_label, repeat=repeat, seed=generation_seed,
                    memory_by_role=memory_by_role, slots_by_role=slots_by_role,
                    removed_slot=removed_slot, shuffle_provenance=spec_shuffle_provenance,
                    args=args, run_dir=run_dir, snapshot_path=snapshot_path,
                    repo_root=repo_root, run_config=run_config,
                    condition_order=condition_order,
                )
                all_results.append(result)

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")

    grouped = {}
    for result in all_results:
        grouped.setdefault(result.condition, []).append(result)

    for condition, records in sorted(grouped.items()):
        valid_records = [record for record in records if record.valid_condition]
        pass_count = sum(record.status == "PASS" for record in valid_records)
        error_count = sum(record.status == "ERROR" for record in records)
        skipped_count = len(records) - len(valid_records) - error_count
        rate = pass_count / len(valid_records) if valid_records else 0.0
        print(f"  {condition:<30}: {pass_count}/{len(valid_records)} = {rate:.1%}  errors={error_count} skipped={skipped_count}")

    all_results_path = output_root / "all_results.jsonl"
    with open(all_results_path, "w", encoding="utf-8") as f:
        for result in all_results:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")

    LOGGER.info("All results saved to %s", all_results_path)
if __name__ == "__main__":
        main()