from __future__ import annotations

from collections import Counter
from pathlib import Path
from random import Random
from typing import Any
import argparse
import json
import os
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
from s_memrl.emergent.institutional_memory import InstitutionalMemory
from s_memrl.experiments.emergent_social_memory.repair_failed_bcb import (
    _repair_trace,
    _run_social_repair_attempt,
)
from s_memrl.experiments.emergent_social_memory.run_live_bcb import (
    _live_task_prompt,
    _select_task_ids,
    _task_descriptor,
    _verify_bcb,
)
from s_memrl.llm.openai_client import OpenAIChatClient

from memrl.bigcodebench_eval.eval_utils import ensure_bigcodebench_on_path
from memrl.bigcodebench_eval.task_wrappers import get_prompt, load_bcb_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run held-out BigCodeBench transfer for role-free social memory."
    )
    parser.add_argument("--output", default="results/emergent_social_memory_bcb_transfer")
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--train-count", type=int, default=20)
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--train-offset", type=int, default=1)
    parser.add_argument("--test-offset", type=int, default=None)
    parser.add_argument("--agent-count", type=int, default=8)
    parser.add_argument("--min-team-size", type=int, default=2)
    parser.add_argument("--max-team-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--proposal-max-tokens", type=int, default=1800)
    parser.add_argument("--critique-max-tokens", type=int, default=1000)
    parser.add_argument("--synthesis-max-tokens", type=int, default=3600)
    parser.add_argument("--format-retry-max-tokens", type=int, default=8192)
    parser.add_argument("--empty-response-retries", type=int, default=2)
    parser.add_argument("--repair-attempts", type=int, default=2)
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
    )
    parser.add_argument(
        "--update-memory-during-test",
        action="store_true",
        help="Allow held-out one-shot test tasks to update the long-term social graph.",
    )
    parser.add_argument(
        "--update-memory-during-repair",
        action="store_true",
        help="Allow held-out repair attempts to update the long-term social graph.",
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
    test_offset = args.test_offset if args.test_offset is not None else args.train_offset + args.train_count
    train_task_ids = _select_task_ids(problems, count=args.train_count, offset=args.train_offset)
    test_task_ids = _select_task_ids(problems, count=args.test_count, offset=test_offset)
    overlap = set(train_task_ids) & set(test_task_ids)
    if overlap:
        raise ValueError(f"Train/test task overlap is not allowed: {sorted(overlap)}")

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

    plan = {
        "model": settings.chat_model,
        "base_url": settings.base_url,
        "team_policy": args.team_policy,
        "agent_ids": list(agent_ids),
        "train_task_ids": train_task_ids,
        "test_task_ids": test_task_ids,
        "train_count": len(train_task_ids),
        "test_count": len(test_task_ids),
        "train_offset": args.train_offset,
        "test_offset": test_offset,
        "seed": args.seed,
        "memory_backend": args.memory_backend,
        "memrl_embedding_model": args.memrl_embedding_model if memrl_backend is not None else None,
        "memrl_retrieve_threshold": args.memrl_retrieve_threshold if memrl_backend is not None else None,
        "repair_attempts": args.repair_attempts,
        "test_memory_updates": args.update_memory_during_test,
        "repair_memory_updates": args.update_memory_during_repair,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_json(output_dir / "transfer_plan.json", plan)

    print(f"[transfer] output={output_dir}")
    print(
        f"[transfer] model={settings.chat_model} train={len(train_task_ids)} "
        f"test={len(test_task_ids)} policy={args.team_policy}"
    )

    train_records = _run_phase(
        phase="train",
        phase_dir=output_dir / "train",
        problems=problems,
        task_ids=train_task_ids,
        orchestrator=orchestrator,
        update_memory=True,
        eval_timeout=args.eval_timeout,
        hard_timeout=args.hard_timeout,
        bcb_repo=args.bcb_repo,
    )
    graph.export(output_dir / "train_social_memory_graph")
    if memory_system is not None:
        memory_system.export(output_dir / "train_social_memory_system")
    if memrl_backend is not None:
        memrl_backend.export_snapshots(output_dir / "train_memrl_memory_backend")

    test_records = _run_phase(
        phase="test",
        phase_dir=output_dir / "test",
        problems=problems,
        task_ids=test_task_ids,
        orchestrator=orchestrator,
        update_memory=args.update_memory_during_test,
        eval_timeout=args.eval_timeout,
        hard_timeout=args.hard_timeout,
        bcb_repo=args.bcb_repo,
    )
    graph.export(output_dir / "final_social_memory_graph")
    if memory_system is not None:
        memory_system.export(output_dir / "final_social_memory_system")
    if memrl_backend is not None:
        memrl_backend.export_snapshots(output_dir / "final_memrl_memory_backend")

    repair_records = []
    if args.repair_attempts > 0:
        repair_records = _run_repairs(
            repair_dir=output_dir / f"test_social_repair_{args.repair_attempts}attempt",
            problems=problems,
            test_phase_dir=output_dir / "test",
            test_records=test_records,
            orchestrator=orchestrator,
            max_attempts=args.repair_attempts,
            update_memory=args.update_memory_during_repair,
            eval_timeout=args.eval_timeout,
            hard_timeout=args.hard_timeout,
            bcb_repo=args.bcb_repo,
        )
        graph.export(output_dir / "post_repair_social_memory_graph")
        if memory_system is not None:
            memory_system.export(output_dir / "post_repair_social_memory_system")
        if memrl_backend is not None:
            memrl_backend.export_snapshots(output_dir / "post_repair_memrl_memory_backend")

    summary = _build_transfer_summary(
        output_dir=output_dir,
        train_records=train_records,
        test_records=test_records,
        repair_records=repair_records,
        graph_snapshot=graph.snapshot().to_dict(),
        memory_backend=args.memory_backend,
        social_memory_summary=memory_system.summary() if memory_system is not None else None,
        memrl_memory_summary=memrl_backend.summary() if memrl_backend is not None else None,
    )
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _run_phase(
    *,
    phase: str,
    phase_dir: Path,
    problems: dict[str, dict[str, Any]],
    task_ids: list[str],
    orchestrator: RoleFreeLiveOrchestrator,
    update_memory: bool,
    eval_timeout: float,
    hard_timeout: float,
    bcb_repo: str,
) -> list[dict[str, Any]]:
    phase_dir.mkdir(parents=True, exist_ok=True)
    progress_path = phase_dir / "progress.jsonl"
    trace_path = phase_dir / "episodes.jsonl"
    sample_path = phase_dir / "samples.jsonl"
    records: list[dict[str, Any]] = []
    pass_count = 0
    for index, task_id in enumerate(task_ids):
        task = problems[task_id]
        task_desc = _task_descriptor(task, index)
        prompt = get_prompt(task, split="instruct")
        started = time.time()
        try:
            result = orchestrator.run_task(
                episode=index,
                task=task_desc,
                task_prompt=_live_task_prompt(task, prompt),
                update_memory=update_memory,
                verifier=lambda _desc, final_answer, task=task: _verify_bcb(
                    task=task,
                    final_answer=final_answer,
                    eval_timeout=eval_timeout,
                    hard_timeout=hard_timeout,
                    bcb_repo=bcb_repo,
                ),
            )
            trace = result.trace
            pass_count += int(trace.passed)
            _append_jsonl(trace_path, trace.to_dict())
            _append_jsonl(
                sample_path,
                {
                    "task_id": task_id,
                    "phase": phase,
                    "episode": index,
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
            record = {
                "phase": phase,
                "episode": index,
                "task_id": task_id,
                "status": "PASS" if trace.passed else "FAIL",
                "pass_count": pass_count,
                "pass_rate_so_far": pass_count / (index + 1),
                "team": list(trace.selected_agents),
                "final_agent": trace.final_agent,
                "duration_s": round(time.time() - started, 2),
                "verifier_note": result.verifier_note[:500],
                "format_retry_used": result.format_retry_turn is not None,
                "memory_updated": update_memory,
            }
        except Exception as exc:
            record = {
                "phase": phase,
                "episode": index,
                "task_id": task_id,
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "pass_count": pass_count,
                "pass_rate_so_far": pass_count / max(1, index + 1),
                "duration_s": round(time.time() - started, 2),
                "memory_updated": update_memory,
            }
        records.append(record)
        _append_jsonl(progress_path, record)
        print(
            f"[transfer:{phase}] {index + 1:03d}/{len(task_ids)} {task_id} "
            f"{record['status']} pass@1={record['pass_rate_so_far']:.3f} "
            f"team={'+'.join(record.get('team', []))} final={record.get('final_agent', '')} "
            f"{record['duration_s']:.1f}s",
            flush=True,
        )
    return records


def _run_repairs(
    *,
    repair_dir: Path,
    problems: dict[str, dict[str, Any]],
    test_phase_dir: Path,
    test_records: list[dict[str, Any]],
    orchestrator: RoleFreeLiveOrchestrator,
    max_attempts: int,
    update_memory: bool,
    eval_timeout: float,
    hard_timeout: float,
    bcb_repo: str,
) -> list[dict[str, Any]]:
    repair_dir.mkdir(parents=True, exist_ok=True)
    sample_by_task = {
        str(row["task_id"]): row for row in _read_jsonl(test_phase_dir / "samples.jsonl")
    }
    failed = [row for row in test_records if row.get("status") == "FAIL"]
    attempt_path = repair_dir / "repair_attempts.jsonl"
    trace_path = repair_dir / "repair_traces.jsonl"
    task_results: list[dict[str, Any]] = []
    institution = (
        orchestrator.memory_system.institution
        if orchestrator.memory_system is not None
        else InstitutionalMemory()
    )
    print(f"[transfer:repair] failed_test_tasks={len(failed)} max_attempts={max_attempts}")
    for index, row in enumerate(failed, start=1):
        task_id = str(row["task_id"])
        task = problems[task_id]
        sample = sample_by_task.get(task_id, {})
        task_desc = _task_descriptor(task, int(row.get("episode", index - 1)))
        task_prompt = _live_task_prompt(task, get_prompt(task, split="instruct"))
        final_answer = str(sample.get("final_answer", "") or "")
        final_note = str(row.get("verifier_note", "") or "")
        institution.record_one_shot_failure(
            task=task_desc,
            verifier_note=final_note,
            failed_team=row.get("team", []),
            failed_final_agent=str(row.get("final_agent", "") or ""),
            phase="held_out_test",
        )
        failed_final_agents: set[str] = set()
        source_final_agent = str(row.get("final_agent", "") or "")
        if source_final_agent:
            failed_final_agents.add(source_final_agent)
        passed_after_repair = False
        attempts_for_task = 0
        for attempt in range(1, max_attempts + 1):
            started = time.time()
            attempts_for_task = attempt
            try:
                advice = institution.advice(
                    task=task_desc,
                    verifier_note=final_note,
                    current_failed_team=row.get("team", []),
                    current_failed_final_agent=str(row.get("final_agent", "") or ""),
                )
                repair = _run_social_repair_attempt(
                    orchestrator=orchestrator,
                    task=task_desc,
                    task_prompt=task_prompt,
                    failed_answer=final_answer,
                    verifier_note=final_note,
                    attempt=attempt,
                    team_policy=orchestrator.config.team_policy,
                    repair_max_tokens=orchestrator.config.format_retry_max_tokens,
                    avoid_final_agents=failed_final_agents | advice.avoid_final_agents,
                    avoid_agent_sets=advice.avoid_agent_sets,
                    preferred_final_agents=advice.preferred_final_agents,
                    protocol_guidance=advice.protocol_guidance,
                )
                passed, note = _verify_bcb(
                    task=task,
                    final_answer=repair["final_answer"],
                    eval_timeout=eval_timeout,
                    hard_timeout=hard_timeout,
                    bcb_repo=bcb_repo,
                )
                trace = _repair_trace(
                    original_episode=int(row.get("episode", index - 1)),
                    attempt=attempt,
                    task=task_desc,
                    repair=repair,
                    passed=passed,
                    verifier_note=note,
                )
                if update_memory:
                    if orchestrator.memrl_backend is not None:
                        orchestrator.graph.remember_episode(trace)
                        orchestrator.memrl_backend.update_from_episode(
                            trace=trace,
                            task_prompt=task_prompt,
                            verifier_note=note,
                            proposal_turns=(),
                            critique_turns=repair["diagnosis_turns"],
                            synthesis_turn=repair["repair_turn"],
                            private_retrieved_ids=orchestrator.active_memrl_private_ids(),
                            social_retrieved_ids=orchestrator.active_memrl_social_ids(),
                        )
                    elif orchestrator.memory_system is not None:
                        orchestrator.memory_system.remember_episode(trace, verifier_note=note)
                    else:
                        orchestrator.graph.remember_episode(trace)
                _append_jsonl(trace_path, trace.to_dict())
                record = {
                    "task_id": task_id,
                    "source_episode": row.get("episode"),
                    "attempt": attempt,
                    "passed": passed,
                    "team": list(repair["team"]),
                    "final_agent": repair["final_agent"],
                    "duration_s": round(time.time() - started, 2),
                    "previous_verifier_note": final_note[:1000],
                    "verifier_note": note[:1000],
                    "diagnosis_turns": [turn.__dict__ for turn in repair["diagnosis_turns"]],
                    "repair_turn": repair["repair_turn"].__dict__,
                    "final_answer": repair["final_answer"],
                    "memory_updated": update_memory,
                }
                _append_jsonl(attempt_path, record)
                institution.record_repair_attempt(
                    task=task_desc,
                    previous_verifier_note=final_note,
                    repair_verifier_note=note,
                    repair_team=repair["team"],
                    final_agent=str(repair["final_agent"]),
                    passed=passed,
                    repair_notes=str(repair["repair_turn"].payload.get("repair_notes", "")),
                )
                final_answer = repair["final_answer"]
                final_note = note
                passed_after_repair = passed
                if not passed:
                    failed_final_agents.add(str(repair["final_agent"]))
                print(
                    f"[transfer:repair] {index:03d}/{len(failed)} {task_id} "
                    f"attempt={attempt} {'PASS' if passed else 'FAIL'} "
                    f"team={'+'.join(repair['team'])} final={repair['final_agent']} "
                    f"{record['duration_s']:.1f}s",
                    flush=True,
                )
                if passed:
                    break
            except Exception as exc:
                record = {
                    "task_id": task_id,
                    "source_episode": row.get("episode"),
                    "attempt": attempt,
                    "passed": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "memory_updated": update_memory,
                }
                _append_jsonl(attempt_path, record)
                final_note = str(exc)
                print(
                    f"[transfer:repair] {index:03d}/{len(failed)} {task_id} "
                    f"ERROR {type(exc).__name__}: {exc}",
                    flush=True,
                )
        task_results.append(
            {
                "task_id": task_id,
                "source_episode": row.get("episode"),
                "passed_after_repair": passed_after_repair,
                "attempts": attempts_for_task,
                "final_verifier_note": final_note[:1000],
            }
        )
    _write_json(repair_dir / "repair_summary.json", _repair_summary(test_records, task_results))
    institution.export(repair_dir / "institutional_memory")
    return task_results


def _build_transfer_summary(
    *,
    output_dir: Path,
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    repair_records: list[dict[str, Any]],
    graph_snapshot: dict[str, Any],
    memory_backend: str,
    social_memory_summary: dict[str, Any] | None,
    memrl_memory_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    train_pass = _count_status(train_records, "PASS")
    test_pass = _count_status(test_records, "PASS")
    test_fail = _count_status(test_records, "FAIL")
    repair_success = sum(1 for row in repair_records if row.get("passed_after_repair"))
    return {
        "output_dir": str(output_dir),
        "train_tasks": len(train_records),
        "train_pass": train_pass,
        "train_pass_at_1": train_pass / max(1, len(train_records)),
        "test_tasks": len(test_records),
        "test_pass": test_pass,
        "test_pass_at_1": test_pass / max(1, len(test_records)),
        "test_failures": test_fail,
        "repair_attempted_failures": len(repair_records),
        "repair_success": repair_success,
        "repair_success_rate": repair_success / max(1, len(repair_records)),
        "test_final_solved_with_repair": test_pass + repair_success,
        "test_final_rate_with_repair": (test_pass + repair_success) / max(1, len(test_records)),
        "test_status_counts": dict(Counter(row.get("status", "") for row in test_records)),
        "graph_snapshot": graph_snapshot,
        "memory_backend": memory_backend,
        "social_memory_system": social_memory_summary,
        "memrl_memory_backend": memrl_memory_summary,
    }


def _repair_summary(test_records: list[dict[str, Any]], repair_records: list[dict[str, Any]]) -> dict[str, Any]:
    test_pass = _count_status(test_records, "PASS")
    repair_success = sum(1 for row in repair_records if row.get("passed_after_repair"))
    return {
        "test_pass": test_pass,
        "test_failures": _count_status(test_records, "FAIL"),
        "repair_attempted_failures": len(repair_records),
        "repair_success": repair_success,
        "final_solved_with_repair": test_pass + repair_success,
        "final_rate_with_repair": (test_pass + repair_success) / max(1, len(test_records)),
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Role-Free Social Memory BigCodeBench Transfer Summary",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Train pass@1 | {summary['train_pass']}/{summary['train_tasks']} = {summary['train_pass_at_1']:.3f} |",
            f"| Held-out test pass@1 | {summary['test_pass']}/{summary['test_tasks']} = {summary['test_pass_at_1']:.3f} |",
            f"| Test repair success | {summary['repair_success']}/{summary['repair_attempted_failures']} = {summary['repair_success_rate']:.3f} |",
            f"| Test final solved with repair | {summary['test_final_solved_with_repair']}/{summary['test_tasks']} = {summary['test_final_rate_with_repair']:.3f} |",
            "",
            "Test and repair memory updates are controlled by the run plan. When both are false, "
            "the held-out phase uses a frozen social memory graph learned from train tasks.",
            "",
            f"Graph snapshot: `{json.dumps(summary['graph_snapshot'], sort_keys=True)}`",
            "",
            "Social memory lifecycle snapshot: "
            f"`{json.dumps(summary.get('social_memory_system', {}), sort_keys=True)}`",
            "",
            "MemRL memory backend snapshot: "
            f"`{json.dumps(summary.get('memrl_memory_backend', {}), sort_keys=True)}`",
            "",
        ]
    )


def _count_status(records: list[dict[str, Any]], status: str) -> int:
    return sum(1 for row in records if row.get("status") == status)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
