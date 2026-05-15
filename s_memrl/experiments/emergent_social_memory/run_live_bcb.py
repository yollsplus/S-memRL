from __future__ import annotations

from pathlib import Path
from random import Random
from typing import Any
import argparse
import json
import os
import sys
import time
import traceback

from s_memrl.config import LLMSettings
from s_memrl.emergent import (
    LiveProtocolConfig,
    MemRLRoleFreeMemoryBackend,
    RoleFreeLiveOrchestrator,
    SocialMemoryGraph,
    SocialMemorySystem,
    TeamAssembler,
)
from s_memrl.emergent.arena import DEFAULT_SKILLS
from s_memrl.emergent.reporting import write_episode_jsonl, write_summary_markdown, write_svg_dashboard
from s_memrl.emergent.schema import AgentContribution, EpisodeTrace, TaskDescriptor
from s_memrl.llm.openai_client import OpenAIChatClient

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.bigcodebench_eval.eval_utils import (
    ensure_bigcodebench_on_path,
    run_untrusted_check_with_hard_timeout,
    sanitize_code,
)
from memrl.bigcodebench_eval.task_wrappers import get_prompt, load_bcb_data


SKILL_KEYWORDS = {
    "spec": ("should", "must", "return", "output", "raise", "default", "exact"),
    "api": ("pandas", "numpy", "matplotlib", "requests", "json", "csv", "path", "file", "datetime"),
    "edge_cases": ("empty", "none", "negative", "duplicate", "invalid", "missing", "zero"),
    "implementation": ("calculate", "parse", "convert", "filter", "sort", "group", "merge"),
    "testing": ("unittest", "mock", "assert", "seed", "random"),
    "repair": ("error", "exception", "fix", "handle", "fallback"),
    "performance": ("large", "efficient", "complexity", "fast", "memory"),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run role-free live social memory agents on BigCodeBench."
    )
    parser.add_argument("--output", default="results/emergent_social_memory_live_bcb_50")
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--task-count", type=int, default=50)
    parser.add_argument("--task-offset", type=int, default=1)
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument("--agent-count", type=int, default=8)
    parser.add_argument("--min-team-size", type=int, default=2)
    parser.add_argument("--max-team-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--proposal-max-tokens", type=int, default=1800)
    parser.add_argument("--critique-max-tokens", type=int, default=1000)
    parser.add_argument("--synthesis-max-tokens", type=int, default=3600)
    parser.add_argument("--format-retry-max-tokens", type=int, default=8192)
    parser.add_argument("--empty-response-retries", type=int, default=2)
    parser.add_argument("--disable-format-retry", action="store_true")
    parser.add_argument(
        "--memory-backend",
        default="memrl",
        choices=("memrl", "lifecycle", "none"),
        help=(
            "Long-term memory service. 'memrl' delegates build/retrieve/update to "
            "vendored MemRL; 'lifecycle' uses the older lightweight S-MemRL memory."
        ),
    )
    parser.add_argument("--memrl-embedding-model", default="text-embedding-3-large")
    parser.add_argument("--memrl-retrieve-threshold", type=float, default=0.0)
    parser.add_argument("--eval-timeout", type=float, default=20.0)
    parser.add_argument("--hard-timeout", type=float, default=45.0)
    parser.add_argument("--bcb-repo", default="vendor/memrl/3rdparty/bigcodebench-main")
    parser.add_argument(
        "--team-policy",
        default="governed_social_memory",
        choices=(
            "social_memory",
            "governed_social_memory",
            "self_rated_team",
            "random_team",
            "fixed_three_proxy",
            "static_all",
        ),
        help="Dynamic team selection policy used by the role-free live orchestrator.",
    )
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing output directory by replaying prior episodes into social memory.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_bigcodebench_on_path(args.bcb_repo)

    settings = LLMSettings(
        default_chat_model=args.model or os.getenv("S_MEMRL_CHAT_MODEL", "gpt-5"),
        max_tokens=args.synthesis_max_tokens,
        max_retries=args.max_retries,
        retry_backoff_seconds=3.0,
    )
    chat_client = OpenAIChatClient(settings)
    problems = load_bcb_data("full", data_path=args.data_path)
    task_ids = args.task_ids or _select_task_ids(problems, count=args.task_count, offset=args.task_offset)
    agent_ids = tuple(f"agent-{idx:02d}" for idx in range(args.agent_count))
    graph = SocialMemoryGraph(agent_ids, DEFAULT_SKILLS)
    memory_system = SocialMemorySystem(graph=graph) if args.memory_backend == "lifecycle" else None
    memrl_backend = (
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
    assembler = TeamAssembler(
        graph,
        rng=Random(args.seed),
        min_team_size=args.min_team_size,
        max_team_size=args.max_team_size,
        exploration=0.08,
    )
    orchestrator = RoleFreeLiveOrchestrator(
        graph=graph,
        assembler=assembler,
        chat_client=chat_client,
        memory_system=memory_system,
        memrl_backend=memrl_backend,
        config=LiveProtocolConfig(
            proposal_max_tokens=args.proposal_max_tokens,
            critique_max_tokens=args.critique_max_tokens,
            synthesis_max_tokens=args.synthesis_max_tokens,
            format_retry_max_tokens=args.format_retry_max_tokens,
            empty_response_retries=args.empty_response_retries,
            enable_format_retry=not args.disable_format_retry,
            temperature=0.2,
            team_policy=args.team_policy,
        ),
    )

    progress_path = output_dir / "progress.jsonl"
    trace_path = output_dir / "episodes.jsonl"
    sample_path = output_dir / "samples.jsonl"
    traces: list[EpisodeTrace] = []
    completed_task_ids: set[str] = set()
    pass_count = 0
    prior_progress = _read_jsonl(progress_path) if args.resume else []
    if args.resume:
        prior_traces = [_episode_trace_from_dict(item) for item in _read_jsonl(trace_path)]
        for trace in prior_traces:
            if memory_system is not None:
                memory_system.remember_episode(trace, verifier_note="replayed from resume")
            else:
                graph.remember_episode(trace)
        traces.extend(prior_traces)
        completed_task_ids = {
            str(item["task_id"])
            for item in prior_progress
            if item.get("status") in {"PASS", "FAIL", "ERROR"} and "task_id" in item
        }
        pass_count = sum(1 for item in prior_progress if item.get("status") == "PASS")

    run_plan = {
        "task_ids": task_ids,
        "agent_ids": list(agent_ids),
        "model": settings.chat_model,
        "base_url": settings.base_url,
        "task_count": len(task_ids),
        "task_offset": args.task_offset,
        "min_team_size": args.min_team_size,
        "max_team_size": args.max_team_size,
        "seed": args.seed,
        "team_policy": args.team_policy,
        "memory_backend": args.memory_backend,
        "memrl_embedding_model": args.memrl_embedding_model if memrl_backend is not None else None,
        "memrl_retrieve_threshold": args.memrl_retrieve_threshold if memrl_backend is not None else None,
        "empty_response_retries": args.empty_response_retries,
        "empty_response_retry_phases": ["synthesis"],
        "format_retry_enabled": not args.disable_format_retry,
        "format_retry_max_tokens": args.format_retry_max_tokens,
        "resume": args.resume,
        "resumed_completed_tasks": len(completed_task_ids),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    plan_path = output_dir / ("resume_plan.json" if args.resume else "run_plan.json")
    _write_json(plan_path, run_plan)

    print(f"[live_bcb] output={output_dir}")
    print(f"[live_bcb] model={settings.chat_model} tasks={len(task_ids)} team_policy={args.team_policy}")
    if args.resume:
        print(
            f"[live_bcb] resume=true completed={len(completed_task_ids)} "
            f"loaded_traces={len(traces)} pass_count={pass_count}",
            flush=True,
        )
        if memrl_backend is not None:
            print(
                "[live_bcb] resume note: relation graph was replayed, but MemRL "
                "memories are not reconstructed from prior sample turns.",
                flush=True,
            )

    for episode, task_id in enumerate(task_ids):
        if task_id in completed_task_ids:
            continue
        task = problems[task_id]
        task_desc = _task_descriptor(task, episode)
        prompt = get_prompt(task, split="instruct")
        started = time.time()
        try:
            result = orchestrator.run_task(
                episode=episode,
                task=task_desc,
                task_prompt=_live_task_prompt(task, prompt),
                verifier=lambda _desc, final_answer, task=task: _verify_bcb(
                    task=task,
                    final_answer=final_answer,
                    eval_timeout=args.eval_timeout,
                    hard_timeout=args.hard_timeout,
                    bcb_repo=args.bcb_repo,
                ),
            )
            trace = result.trace
            pass_count += int(trace.passed)
            traces.append(trace)
            _append_jsonl(trace_path, trace.to_dict())
            _append_jsonl(
                sample_path,
                {
                    "task_id": task_id,
                    "episode": episode,
                    "selected_agents": list(trace.selected_agents),
                    "final_agent": trace.final_agent,
                    "passed": trace.passed,
                    "final_answer": result.final_answer,
                    "verifier_note": result.verifier_note,
                    "proposal_turns": [turn.__dict__ for turn in result.proposal_turns],
                    "critique_turns": [turn.__dict__ for turn in result.critique_turns],
                    "synthesis_turn": result.synthesis_turn.__dict__,
                    "format_retry_turn": result.format_retry_turn.__dict__
                    if result.format_retry_turn is not None
                    else None,
                },
            )
            status = "PASS" if trace.passed else "FAIL"
            record = {
                "episode": episode,
                "task_id": task_id,
                "status": status,
                "pass_count": pass_count,
                "pass_rate_so_far": pass_count / (episode + 1),
                "team": list(trace.selected_agents),
                "final_agent": trace.final_agent,
                "duration_s": round(time.time() - started, 2),
                "verifier_note": result.verifier_note[:500],
                "format_retry_used": result.format_retry_turn is not None,
            }
            _append_jsonl(progress_path, record)
            print(
                "[live_bcb] {idx:03d}/{total} {task_id} {status} "
                "pass@1={rate:.3f} team={team} final={final} {dur:.1f}s".format(
                    idx=episode + 1,
                    total=len(task_ids),
                    task_id=task_id,
                    status=status,
                    rate=record["pass_rate_so_far"],
                    team="+".join(trace.selected_agents),
                    final=trace.final_agent,
                    dur=record["duration_s"],
                ),
                flush=True,
            )
        except Exception as exc:
            record = {
                "episode": episode,
                "task_id": task_id,
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "pass_count": pass_count,
                "pass_rate_so_far": pass_count / max(1, episode + 1),
                "duration_s": round(time.time() - started, 2),
            }
            _append_jsonl(progress_path, record)
            print(f"[live_bcb] {episode + 1:03d}/{len(task_ids)} {task_id} ERROR {type(exc).__name__}: {exc}", flush=True)
            if not args.continue_on_error:
                raise

    graph.export(output_dir / "social_memory_graph")
    if memory_system is not None:
        memory_system.export(output_dir / "social_memory_system")
    if memrl_backend is not None:
        memrl_backend.export_snapshots(output_dir / "memrl_memory_backend")
    if traces:
        write_episode_jsonl(output_dir / "episodes.final.jsonl", traces)
        write_summary_markdown(
            output_dir / "summary.md",
            traces=traces,
            graphs={"live_role_free_social_memory": graph},
            command=" ".join(sys.argv),
        )
        write_svg_dashboard(
            output_dir / "dashboard.svg",
            traces=traces,
            graphs={"live_role_free_social_memory": graph},
        )
    summary = {
        "output_dir": str(output_dir),
        "tasks_requested": len(task_ids),
        "tasks_completed": len(traces),
        "pass_count": pass_count,
        "pass_at_1": pass_count / max(1, len(traces)),
        "graph_snapshot": graph.snapshot().to_dict(),
        "memory_backend": args.memory_backend,
        "social_memory_system": memory_system.summary() if memory_system is not None else None,
        "memrl_memory_backend": memrl_backend.summary() if memrl_backend is not None else None,
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _select_task_ids(problems: dict[str, dict[str, Any]], *, count: int, offset: int) -> list[str]:
    ids = sorted(problems, key=lambda value: int(value.split("/")[-1]))
    return ids[offset : offset + count]


def _task_descriptor(task: dict[str, Any], episode: int) -> TaskDescriptor:
    prompt = " ".join(
        str(task.get(key, "")) for key in ("instruct_prompt", "doc_struct", "libs", "entry_point")
    ).lower()
    weights: dict[str, float] = {}
    for skill, words in SKILL_KEYWORDS.items():
        score = sum(prompt.count(word) for word in words)
        if score:
            weights[skill] = min(1.0, 0.25 + 0.12 * score)
    if not weights:
        weights = {"implementation": 0.6, "spec": 0.4}
    total = sum(weights.values())
    weights = {skill: value / total for skill, value in weights.items()}
    difficulty = min(0.9, 0.35 + 0.08 * len(str(task.get("test", "") or "")) / 1000)
    return TaskDescriptor(
        task_id=str(task["task_id"]),
        family=_task_family(task),
        required_skills=weights,
        difficulty=difficulty,
        novelty=0.25 + 0.35 * ((episode % 7) / 6),
        metadata={
            "entry_point": task.get("entry_point"),
            "libs": task.get("libs"),
            "source": "bigcodebench",
        },
    )


def _task_family(task: dict[str, Any]) -> str:
    libs = str(task.get("libs", "") or "").lower()
    if "pandas" in libs:
        return "pandas_api"
    if "numpy" in libs:
        return "numpy_api"
    if "matplotlib" in libs or "seaborn" in libs:
        return "plotting_api"
    if "json" in libs or "csv" in libs:
        return "serialization_api"
    if "path" in libs or "os" in libs:
        return "filesystem_api"
    return "python_standard"


def _live_task_prompt(task: dict[str, Any], prompt: str) -> str:
    return (
        "Solve this BigCodeBench task. Return complete executable Python code in the final answer.\n\n"
        f"Task id: {task.get('task_id')}\n"
        f"Entry point: {task.get('entry_point')}\n"
        f"Required code prefix:\n```python\n{task.get('code_prompt', '')}\n```\n\n"
        f"Instruction prompt:\n{prompt}\n"
    )


def _verify_bcb(
    *,
    task: dict[str, Any],
    final_answer: str,
    eval_timeout: float,
    hard_timeout: float,
    bcb_repo: str,
) -> tuple[bool, str]:
    code = extract_code_from_response(final_answer)
    if not code.strip():
        return False, "empty_code"
    try:
        compile(code, "<live_role_free_bcb>", "exec")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"
    entry_point = str(task.get("entry_point", "task_func"))
    clean_code = sanitize_code(code, entry_point, bcb_repo=bcb_repo)
    from bigcodebench.eval import FAIL, PASS, TIMEOUT  # type: ignore

    stat, details, err, hard_timed_out = run_untrusted_check_with_hard_timeout(
        code=clean_code,
        test_code=str(task.get("test", "") or ""),
        entry_point=entry_point,
        max_as_limit=30 * 1024,
        max_data_limit=30 * 1024,
        max_stack_limit=10,
        min_time_limit=1.0,
        gt_time_limit=float(eval_timeout),
        hard_timeout_s=float(hard_timeout),
        bcb_repo=bcb_repo,
    )
    if hard_timed_out:
        return False, f"hard_timeout: {err}"
    if err:
        return False, f"runtime_error: {err}"
    if stat == PASS:
        return True, "PASS"
    if stat == TIMEOUT:
        return False, "TIMEOUT"
    if stat == FAIL:
        return False, f"FAIL: {str(details)[:500]}"
    return False, f"UNKNOWN: {stat}"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _episode_trace_from_dict(data: dict[str, Any]) -> EpisodeTrace:
    task = data["task"]
    return EpisodeTrace(
        episode=int(data["episode"]),
        variant=str(data["variant"]),
        task=TaskDescriptor(
            task_id=str(task["task_id"]),
            family=str(task["family"]),
            required_skills={str(key): float(value) for key, value in task["required_skills"].items()},
            difficulty=float(task.get("difficulty", 0.5)),
            novelty=float(task.get("novelty", 0.0)),
            metadata=dict(task.get("metadata", {})),
        ),
        selected_agents=tuple(str(agent_id) for agent_id in data["selected_agents"]),
        final_agent=str(data["final_agent"]),
        passed=bool(data["passed"]),
        utility=float(data["utility"]),
        base_quality=float(data["base_quality"]),
        final_quality=float(data["final_quality"]),
        cost=float(data["cost"]),
        contributions=tuple(
            AgentContribution(
                agent_id=str(item["agent_id"]),
                proposal_quality=float(item["proposal_quality"]),
                critique_quality=float(item["critique_quality"]),
                final_influence=float(item["final_influence"]),
                rescued=bool(item.get("rescued", False)),
                regressed=bool(item.get("regressed", False)),
                cost=float(item.get("cost", 1.0)),
            )
            for item in data["contributions"]
        ),
        coalition_id=str(data["coalition_id"]),
        rationale=str(data.get("rationale", "")),
        memory_snapshot=dict(data.get("memory_snapshot", {})),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
