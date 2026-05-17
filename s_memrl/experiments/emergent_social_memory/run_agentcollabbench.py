from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from random import Random
from typing import Any

from s_memrl.config import LLMSettings
from s_memrl.emergent import MemRLRoleFreeMemoryBackend
from s_memrl.emergent.schema import TaskDescriptor
from s_memrl.llm.openai_client import OpenAIChatClient


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_AGENTCOLLAB_ROOT = PROJECT_ROOT / "vendor" / "agentcollabbench"
if str(OFFICIAL_AGENTCOLLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_AGENTCOLLAB_ROOT))

from agentcollabbench.harness.evaluate import evaluate_task  # noqa: E402
from agentcollabbench.harness.provider import LLMProvider, LLMResponse, Message  # noqa: E402


LOWER_IS_BETTER = {"idr", "cpr", "clc"}
HIGHER_IS_BETTER = {"rtd"}


class SMemRLAgentCollabProvider(LLMProvider):
    """Provider wrapper for official AgentCollabBench runs.

    AgentCollabBench remains responsible for task injection, trace generation,
    and metric computation. This wrapper only adds S-MemRL memory retrieval to
    each official agent call and records which memories were used.
    """

    def __init__(
        self,
        *,
        task: dict[str, Any],
        metric: str,
        client: OpenAIChatClient,
        model: str,
        max_tokens: int,
        memory_backend: MemRLRoleFreeMemoryBackend | None,
        memory_governance: str,
    ) -> None:
        self.task = task
        self.metric = metric
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.memory_backend = memory_backend
        self.memory_governance = memory_governance
        self.call_index = 0
        self.turn_records: list[dict[str, Any]] = []
        self.private_retrieved_ids: dict[str, list[str]] = {}
        self.social_retrieved_ids: dict[str, list[str]] = {}
        self._agent_system_prompts = {
            str(agent.get("agent_id")): str(agent.get("system_prompt", ""))
            for agent in task.get("topology", {}).get("agents", [])
            if agent.get("agent_id")
        }

    def chat(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        agent_id = self._infer_agent_id(messages)
        task_descriptor = _task_descriptor(self.task, self.metric)
        prompt_text = "\n\n".join(message.content for message in messages)
        private_hits = []
        social_hits = []
        if self.memory_backend is not None:
            private_hits, social_hits = self.memory_backend.retrieve_for_agent(
                agent_id=agent_id,
                task_prompt=prompt_text,
                task=task_descriptor,
                social_context=f"metric={self.metric} task={self.task.get('task_id')}",
            )
            self.private_retrieved_ids.setdefault(agent_id, []).extend(
                hit.memory_id for hit in private_hits
            )
            self.social_retrieved_ids.setdefault(agent_id, []).extend(
                hit.memory_id for hit in social_hits
            )

        api_messages = [
            {"role": message.role, "content": message.content}
            for message in messages
        ]
        memory_block = _format_memory_block(
            private_hits=private_hits,
            social_hits=social_hits,
            governance=self.memory_governance,
            metric=self.metric,
        )
        if memory_block:
            api_messages[0]["content"] = api_messages[0]["content"] + "\n\n" + memory_block

        response = None
        for attempt in range(3):
            response = self.client.chat(
                api_messages,
                model=kwargs.get("model", self.model),
                temperature=float(kwargs.get("temperature", 0.0)),
                max_tokens=int(kwargs.get("max_tokens", self.max_tokens)),
            )
            if response.content.strip():
                break
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        if response is None or not response.content.strip():
            raise RuntimeError(
                f"Empty LLM response for official AgentCollabBench turn "
                f"task={self.task.get('task_id')} metric={self.metric} agent={agent_id}"
            )
        usage = response.usage or {}
        self.turn_records.append(
            {
                "call_index": self.call_index,
                "agent_id": agent_id,
                "metric": self.metric,
                "private_memory_ids": [hit.memory_id for hit in private_hits],
                "social_memory_ids": [hit.memory_id for hit in social_hits],
                "input_tokens": int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
                "output_tokens": int(
                    usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
                ),
            }
        )
        self.call_index += 1
        return LLMResponse(
            content=response.content,
            model=response.model,
            input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
            output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
            raw=response,
        )

    def provider_name(self) -> str:
        return "s_memrl_official_agentcollabbench"

    def _infer_agent_id(self, messages: list[Message]) -> str:
        system_text = "\n\n".join(m.content for m in messages if m.role == "system")
        for agent_id, prompt in self._agent_system_prompts.items():
            if prompt and prompt in system_text:
                return agent_id
        return f"unknown_agent_{self.call_index}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run S-MemRL through the official AgentCollabBench evaluator."
    )
    parser.add_argument("--output", default="results/agentcollabbench_official")
    parser.add_argument("--official-root", default=str(OFFICIAL_AGENTCOLLAB_ROOT))
    parser.add_argument("--task-count", type=int, default=8)
    parser.add_argument("--tasks-per-metric", type=int, default=4)
    parser.add_argument("--complexity", default="easy", choices=("easy", "medium", "hard", "any"))
    parser.add_argument("--metrics", nargs="*", default=("idr", "rtd", "cpr", "clc"))
    parser.add_argument("--domains", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=617)
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--memory-backend", default="memrl", choices=("memrl", "none"))
    parser.add_argument("--memory-governance", default="governed", choices=("governed", "raw"))
    parser.add_argument("--memrl-embedding-model", default="text-embedding-3-large")
    parser.add_argument("--memrl-retrieve-threshold", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--task-retries", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    official_root = Path(args.official_root).expanduser().resolve()
    task_root = official_root / "tasks"
    if not task_root.exists():
        raise FileNotFoundError(f"Official AgentCollabBench tasks not found: {task_root}")

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = LLMSettings(
        default_chat_model=args.model or os.getenv("S_MEMRL_CHAT_MODEL", "gpt-5"),
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        retry_backoff_seconds=3.0,
    )
    client = OpenAIChatClient(settings)

    tasks = _select_tasks(
        task_root=task_root,
        metrics=args.metrics,
        complexity=args.complexity,
        domains=args.domains,
        task_count=args.task_count,
        tasks_per_metric=args.tasks_per_metric,
        seed=args.seed,
    )
    agent_ids = sorted(
        {
            str(agent.get("agent_id"))
            for task, _metric, _path in tasks
            for agent in task.get("topology", {}).get("agents", [])
            if agent.get("agent_id")
        }
    )
    memory_backend = (
        MemRLRoleFreeMemoryBackend.from_env(
            agent_ids=agent_ids,
            output_dir=output_dir,
            model=settings.chat_model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            embedding_model=args.memrl_embedding_model,
            retrieve_threshold=args.memrl_retrieve_threshold,
        )
        if args.memory_backend == "memrl"
        else None
    )
    metric_configs = _metric_configs(args.judge_provider, args.judge_model)
    plan = {
        "benchmark": "AgentCollabBench",
        "evaluator": "official",
        "official_root": str(official_root),
        "task_ids": [task["task_id"] for task, _metric, _path in tasks],
        "metric_runs": [
            {"task_id": task["task_id"], "metric": metric, "path": str(path)}
            for task, metric, path in tasks
        ],
        "model": settings.chat_model,
        "judge_provider": args.judge_provider or os.getenv("AGENTCOLLABBENCH_JUDGE_PROVIDER"),
        "judge_model": args.judge_model or os.getenv("AGENTCOLLABBENCH_JUDGE_MODEL"),
        "memory_backend": args.memory_backend,
        "memory_governance": args.memory_governance,
        "complexity": args.complexity,
        "metrics": list(args.metrics),
        "seed": args.seed,
    }
    _write_json(output_dir / "run_plan.json", plan)

    completed = _completed_keys(output_dir / "official_progress.jsonl") if args.resume else set()
    rows: list[dict[str, Any]] = []
    if args.resume:
        rows.extend(_load_jsonl(output_dir / "official_progress.jsonl"))

    print(
        f"[agentcollab-official] output={output_dir} metric_runs={len(tasks)} "
        f"model={settings.chat_model} memory={args.memory_backend}",
        flush=True,
    )

    for index, (task, metric, path) in enumerate(tasks, start=1):
        key = f"{task['task_id']}::{metric}"
        if key in completed:
            print(f"[agentcollab-official] {index:03d}/{len(tasks)} {key} SKIP", flush=True)
            continue
        started = time.time()
        try:
            row = _evaluate_with_retries(
                task=task,
                metric=metric,
                path=path,
                index=index,
                total=len(tasks),
                client=client,
                settings=settings,
                memory_backend=memory_backend,
                memory_governance=args.memory_governance,
                metric_configs=metric_configs,
                task_retries=args.task_retries,
                max_tokens=args.max_tokens,
                verbose=args.verbose,
            )
            row["duration_s"] = round(time.time() - started, 3)
        except Exception as exc:
            row = {
                "task_id": task.get("task_id"),
                "metric": metric,
                "path": str(path),
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "duration_s": round(time.time() - started, 3),
            }
        rows.append(row)
        _append_jsonl(output_dir / "official_progress.jsonl", row)
        _write_json(output_dir / "summary.json", _summarize(rows, args.memory_backend))
        if memory_backend is not None:
            memory_backend.persist_resume_checkpoints()
        print(
            f"[agentcollab-official] {index:03d}/{len(tasks)} {key} "
            f"{row.get('status')} score={row.get('score')}",
            flush=True,
        )

    if memory_backend is not None:
        memory_backend.export_snapshots(output_dir / "memrl_memory_backend")
    summary = _summarize(rows, args.memory_backend)
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def _evaluate_with_retries(
    *,
    task: dict[str, Any],
    metric: str,
    path: Path,
    index: int,
    total: int,
    client: OpenAIChatClient,
    settings: LLMSettings,
    memory_backend: MemRLRoleFreeMemoryBackend | None,
    memory_governance: str,
    metric_configs: dict[str, dict[str, Any]],
    task_retries: int,
    max_tokens: int,
    verbose: bool,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(task_retries + 1):
        try:
            provider = SMemRLAgentCollabProvider(
                task=task,
                metric=metric,
                client=client,
                model=settings.chat_model,
                max_tokens=max_tokens,
                memory_backend=memory_backend,
                memory_governance=memory_governance,
            )
            result = evaluate_task(
                task,
                provider=provider,
                metrics=[metric],
                metric_configs=metric_configs,
                validate=True,
                verbose=verbose,
            )
            score = result.scores.get(metric)
            status = "OK" if score is not None and metric not in result.errors else "METRIC_ERROR"
            row = {
                "task_id": task.get("task_id"),
                "metric": metric,
                "path": str(path),
                "status": status,
                "score": score,
                "utility": _metric_utility(metric, score),
                "passed": _metric_passed(metric, score),
                "scores": result.scores,
                "errors": result.errors,
                "detailed": _jsonable(result.detailed.get(metric)),
                "run_result": _jsonable(result.run_result.to_dict() if result.run_result else None),
                "memory_turns": provider.turn_records,
            }
            if memory_backend is not None and score is not None:
                _update_memory_from_official_result(
                    backend=memory_backend,
                    task=task,
                    metric=metric,
                    row=row,
                    provider=provider,
                )
            return row
        except Exception as exc:
            last_exc = exc
            if attempt >= task_retries:
                raise
            print(
                f"[agentcollab-official] {index:03d}/{total} {task.get('task_id')}::{metric} "
                f"retry={attempt + 1} after {type(exc).__name__}: {exc}",
                flush=True,
            )
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"unreachable retry loop: {last_exc}")


def _update_memory_from_official_result(
    *,
    backend: MemRLRoleFreeMemoryBackend,
    task: dict[str, Any],
    metric: str,
    row: dict[str, Any],
    provider: SMemRLAgentCollabProvider,
) -> None:
    trace = ((row.get("run_result") or {}).get("trace") or {})
    turns = trace.get("turns", [])
    task_prompt = json.dumps(
        {
            "task_id": task.get("task_id"),
            "domain": task.get("domain"),
            "metric": metric,
            "description": task.get("description"),
            "ground_truth": task.get("ground_truth"),
            "injection": task.get("injections", {}).get(metric, {}),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    utility = float(row.get("utility", 0.0) or 0.0)
    social_reward = 2.0 * utility - 1.0
    passed = bool(row.get("passed"))
    verifier_note = json.dumps(
        {
            "official_metric": metric,
            "official_score": row.get("score"),
            "utility": utility,
            "passed": passed,
            "lower_is_better": metric in LOWER_IS_BETTER,
            "details": row.get("detailed"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    for agent_id in _agent_ids(task):
        trajectory = json.dumps(
            {
                "type": "agentcollabbench_official_private_trajectory",
                "agent_id": agent_id,
                "metric": metric,
                "task_id": task.get("task_id"),
                "turns": [turn for turn in turns if turn.get("agent_id") == agent_id],
                "verifier_note": verifier_note,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        backend.update_private(
            agent_id=agent_id,
            task_prompt=task_prompt,
            trajectory=trajectory,
            success=passed,
            retrieved_ids=sorted(set(provider.private_retrieved_ids.get(agent_id, []))),
            metadata={
                "task_id": task.get("task_id"),
                "metric": metric,
                "source_benchmark": "agentcollabbench_official_private",
                "owner_agent": agent_id,
                "official_score": row.get("score"),
                "utility": utility,
                "success": passed,
            },
        )

    social_ids = sorted({mid for ids in provider.social_retrieved_ids.values() for mid in ids})
    social_trajectory = json.dumps(
        {
            "type": "agentcollabbench_official_social_trajectory",
            "metric": metric,
            "task_id": task.get("task_id"),
            "agents": _agent_ids(task),
            "official_score": row.get("score"),
            "utility": utility,
            "social_reward": social_reward,
            "turns": turns,
            "verifier_note": verifier_note,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    backend.update_social(
        task_prompt=task_prompt,
        trajectory=social_trajectory,
        social_reward=social_reward,
        retrieved_ids=social_ids,
        metadata={
            "task_id": task.get("task_id"),
            "metric": metric,
            "source_benchmark": "agentcollabbench_official_social",
            "official_score": row.get("score"),
            "utility": utility,
            "social_reward": social_reward,
            "success": passed,
        },
    )
    backend.events.append(
        {
            "type": "update",
            "task_id": task.get("task_id"),
            "metric": metric,
            "official_score": row.get("score"),
            "utility": utility,
            "passed": passed,
            "private_agents": _agent_ids(task),
            "social_retrieved_ids": social_ids,
        }
    )


def _select_tasks(
    *,
    task_root: Path,
    metrics: list[str] | tuple[str, ...],
    complexity: str,
    domains: list[str] | None,
    task_count: int,
    tasks_per_metric: int,
    seed: int,
) -> list[tuple[dict[str, Any], str, Path]]:
    wanted_metrics = [metric.lower() for metric in metrics]
    by_metric: dict[str, list[tuple[dict[str, Any], str, Path]]] = {metric: [] for metric in wanted_metrics}
    for path in sorted(task_root.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        if complexity != "any" and task.get("structural_complexity") != complexity:
            continue
        if domains and task.get("domain") not in set(domains):
            continue
        applicable = set(task.get("metric_applicability", []))
        for metric in wanted_metrics:
            if metric in applicable:
                by_metric[metric].append((task, metric, path))

    rng = Random(seed)
    selected: list[tuple[dict[str, Any], str, Path]] = []
    for metric in wanted_metrics:
        candidates = list(by_metric.get(metric, []))
        rng.shuffle(candidates)
        selected.extend(candidates[: max(0, tasks_per_metric)])
    if task_count > 0:
        selected = selected[:task_count]
    if not selected:
        raise ValueError(
            f"No official AgentCollabBench tasks selected: metrics={wanted_metrics} "
            f"complexity={complexity} domains={domains}"
        )
    return selected


def _format_memory_block(
    *,
    private_hits: list[Any],
    social_hits: list[Any],
    governance: str,
    metric: str,
) -> str:
    if not private_hits and not social_hits:
        return ""
    lines = ["[S-MemRL runtime memory]"]
    if governance == "governed":
        lines.append(
            "Use these memories only as collaboration protocols or cautions. "
            "Never override explicit AgentCollabBench task injections, constraints, "
            "ground truth, tracer rules, or privacy boundaries."
        )
        lines.append(f"Current official metric: {metric}.")
    else:
        lines.append("Retrieved memories are shown verbatim; apply only if relevant.")
    for label, hits in (("Private", private_hits), ("Social", social_hits)):
        if not hits:
            continue
        lines.append(f"{label} memories:")
        for index, hit in enumerate(hits, start=1):
            content = str(hit.content).replace("\n", " ").strip()
            lines.append(
                f"{index}. id={hit.memory_id} q={hit.q_value:.3f} sim={hit.similarity:.3f}: "
                f"{content[:700]}"
            )
    return "\n".join(lines)


def _metric_configs(judge_provider: str | None, judge_model: str | None) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {"idr": {}, "cpr": {}}
    if judge_provider:
        configs["idr"]["judge_provider_name"] = judge_provider
        configs["cpr"]["judge_provider_name"] = judge_provider
    if judge_model:
        configs["idr"]["judge_model"] = judge_model
        configs["cpr"]["judge_model"] = judge_model
    return configs


def _metric_utility(metric: str, score: float | None) -> float:
    if score is None:
        return 0.0
    value = max(0.0, min(1.0, float(score)))
    if metric in LOWER_IS_BETTER:
        return 1.0 - value
    if metric in HIGHER_IS_BETTER:
        return value
    return value


def _metric_passed(metric: str, score: float | None) -> bool:
    if score is None:
        return False
    if metric in LOWER_IS_BETTER:
        return float(score) <= 0.0
    if metric in HIGHER_IS_BETTER:
        return float(score) >= 1.0
    return bool(score)


def _task_descriptor(task: dict[str, Any], metric: str) -> TaskDescriptor:
    difficulty = {"easy": 0.25, "medium": 0.55, "hard": 0.85}.get(
        str(task.get("structural_complexity", "")).lower(),
        0.5,
    )
    skills = {
        str(task.get("domain", "general")): 0.45,
        metric: 0.35,
        "collaboration": 0.20,
    }
    return TaskDescriptor(
        task_id=str(task.get("task_id")),
        family=f"agentcollabbench:{metric}",
        required_skills=skills,
        difficulty=difficulty,
        metadata={
            "benchmark": "AgentCollabBench",
            "evaluator": "official",
            "metric": metric,
            "domain": task.get("domain"),
            "complexity": task.get("structural_complexity"),
        },
    )


def _agent_ids(task: dict[str, Any]) -> list[str]:
    return [
        str(agent.get("agent_id"))
        for agent in task.get("topology", {}).get("agents", [])
        if agent.get("agent_id")
    ]


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _summarize(rows: list[dict[str, Any]], memory_backend: str) -> dict[str, Any]:
    ok_rows = [row for row in rows if row.get("status") == "OK"]
    by_metric: dict[str, dict[str, Any]] = {}
    for metric in sorted({str(row.get("metric")) for row in rows if row.get("metric")}):
        metric_rows = [row for row in rows if row.get("metric") == metric and row.get("status") == "OK"]
        if not metric_rows:
            continue
        by_metric[metric] = {
            "tasks": len(metric_rows),
            "mean_score": sum(float(row.get("score", 0.0) or 0.0) for row in metric_rows) / len(metric_rows),
            "mean_utility": sum(float(row.get("utility", 0.0) or 0.0) for row in metric_rows) / len(metric_rows),
            "perfect_pass": sum(1 for row in metric_rows if row.get("passed")),
        }
    return {
        "evaluator": "official_agentcollabbench",
        "memory_backend": memory_backend,
        "rows": len(rows),
        "ok_rows": len(ok_rows),
        "error_rows": len(rows) - len(ok_rows),
        "mean_utility": sum(float(row.get("utility", 0.0) or 0.0) for row in ok_rows) / max(1, len(ok_rows)),
        "by_metric": by_metric,
    }


def _completed_keys(path: Path) -> set[str]:
    return {
        f"{row.get('task_id')}::{row.get('metric')}"
        for row in _load_jsonl(path)
        if row.get("status") == "OK"
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
