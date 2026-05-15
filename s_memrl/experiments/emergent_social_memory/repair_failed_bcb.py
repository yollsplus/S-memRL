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
    RoleFreeLiveOrchestrator,
    SocialMemoryGraph,
    SocialMemorySystem,
    TeamAssembler,
)
from s_memrl.emergent.arena import DEFAULT_SKILLS
from s_memrl.emergent.live_protocol import _coerce_final_answer
from s_memrl.emergent.schema import AgentContribution, EpisodeTrace, TaskDescriptor, coalition_id
from s_memrl.emergent.team import TeamChoice
from s_memrl.experiments.emergent_social_memory.run_live_bcb import (
    _live_task_prompt,
    _task_descriptor,
    _verify_bcb,
)
from s_memrl.llm.openai_client import OpenAIChatClient

from memrl.bigcodebench_eval.eval_utils import ensure_bigcodebench_on_path
from memrl.bigcodebench_eval.task_wrappers import get_prompt, load_bcb_data


DIAGNOSIS_SCHEMA = {
    "action": "diagnose|abstain",
    "confidence": 0.0,
    "root_cause": "specific reason the previous code failed",
    "repair_plan": "minimal changes needed to satisfy the tests",
    "risk_notes": "remaining uncertainty",
}

REPAIR_SCHEMA = {
    "action": "repair",
    "confidence": 0.0,
    "final_answer": "```python\ncomplete repaired executable Python code here\n```",
    "used_agents": ["agent-00"],
    "repair_notes": "what changed and why",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a social-memory repair sweep over failed live BigCodeBench tasks."
    )
    parser.add_argument("source_run", help="Completed live BCB run directory.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--bcb-repo", default="vendor/memrl/3rdparty/bigcodebench-main")
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--team-policy", default="governed_social_memory")
    parser.add_argument("--min-team-size", type=int, default=2)
    parser.add_argument("--max-team-size", type=int, default=4)
    parser.add_argument("--max-repair-tasks", type=int, default=0)
    parser.add_argument("--repair-attempts", type=int, default=1)
    parser.add_argument("--diagnosis-max-tokens", type=int, default=1000)
    parser.add_argument("--repair-max-tokens", type=int, default=8192)
    parser.add_argument("--eval-timeout", type=float, default=20.0)
    parser.add_argument("--hard-timeout", type=float, default=45.0)
    args = parser.parse_args()

    source_run = Path(args.source_run).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve() if args.output else source_run / "social_repair_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_bigcodebench_on_path(args.bcb_repo)

    settings = LLMSettings(
        default_chat_model=args.model or os.getenv("S_MEMRL_CHAT_MODEL", "gpt-5"),
        max_tokens=args.repair_max_tokens,
        max_retries=4,
        retry_backoff_seconds=3.0,
    )
    chat_client = OpenAIChatClient(settings)
    problems = load_bcb_data("full", data_path=args.data_path)

    progress = _read_jsonl(source_run / "progress.jsonl")
    samples = {str(row["task_id"]): row for row in _read_jsonl(source_run / "samples.jsonl")}
    initial_traces = [_trace_from_dict(row) for row in _read_jsonl(source_run / "episodes.jsonl")]
    agent_ids = _agent_ids_from_run(source_run, initial_traces)
    graph = SocialMemoryGraph(agent_ids, DEFAULT_SKILLS)
    memory_system = SocialMemorySystem(graph=graph)
    for trace in initial_traces:
        memory_system.remember_episode(trace, verifier_note="replayed from source repair run")

    assembler = TeamAssembler(
        graph,
        rng=Random(args.seed),
        min_team_size=args.min_team_size,
        max_team_size=args.max_team_size,
        exploration=0.10,
    )
    orchestrator = RoleFreeLiveOrchestrator(
        graph=graph,
        assembler=assembler,
        chat_client=chat_client,
        memory_system=memory_system,
        config=LiveProtocolConfig(
            critique_max_tokens=args.diagnosis_max_tokens,
            synthesis_max_tokens=args.repair_max_tokens,
            format_retry_max_tokens=args.repair_max_tokens,
            empty_response_retries=2,
            temperature=0.15,
            team_policy=args.team_policy,
        ),
    )

    failed_rows = [row for row in progress if row.get("status") == "FAIL"]
    if args.max_repair_tasks > 0:
        failed_rows = failed_rows[: args.max_repair_tasks]

    plan = {
        "source_run": str(source_run),
        "model": settings.chat_model,
        "base_url": settings.base_url,
        "team_policy": args.team_policy,
        "failed_tasks_available": sum(1 for row in progress if row.get("status") == "FAIL"),
        "failed_tasks_selected": len(failed_rows),
        "repair_attempts": args.repair_attempts,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_json(output_dir / "repair_plan.json", plan)

    attempt_path = output_dir / "repair_attempts.jsonl"
    repair_trace_path = output_dir / "repair_traces.jsonl"
    repair_results: list[dict[str, Any]] = []
    institution = memory_system.institution
    print(f"[repair] source={source_run}")
    print(f"[repair] output={output_dir} failed_tasks={len(failed_rows)} model={settings.chat_model}")

    for index, row in enumerate(failed_rows, start=1):
        task_id = str(row["task_id"])
        task = problems[task_id]
        sample = samples.get(task_id, {})
        task_desc = _task_descriptor(task, int(row.get("episode", index - 1)))
        task_prompt = _live_task_prompt(task, get_prompt(task, split="instruct"))
        failed_answer = str(sample.get("final_answer", "") or "")
        verifier_note = str(row.get("verifier_note", "") or "")
        institution.record_one_shot_failure(
            task=task_desc,
            verifier_note=verifier_note,
            failed_team=row.get("team", []),
            failed_final_agent=str(row.get("final_agent", "") or ""),
        )
        task_passed = False
        final_note = verifier_note
        final_answer = failed_answer
        repair_records: list[dict[str, Any]] = []
        failed_final_agents: set[str] = set()

        for attempt in range(1, args.repair_attempts + 1):
            started = time.time()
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
                    team_policy=args.team_policy,
                    repair_max_tokens=args.repair_max_tokens,
                    avoid_final_agents=failed_final_agents | advice.avoid_final_agents,
                    avoid_agent_sets=advice.avoid_agent_sets,
                    preferred_final_agents=advice.preferred_final_agents,
                    protocol_guidance=advice.protocol_guidance,
                )
                passed, note = _verify_bcb(
                    task=task,
                    final_answer=repair["final_answer"],
                    eval_timeout=args.eval_timeout,
                    hard_timeout=args.hard_timeout,
                    bcb_repo=args.bcb_repo,
                )
                trace = _repair_trace(
                    original_episode=int(row.get("episode", index - 1)),
                    attempt=attempt,
                    task=task_desc,
                    repair=repair,
                    passed=passed,
                    verifier_note=note,
                )
                memory_system.remember_episode(trace, verifier_note=note)
                _append_jsonl(repair_trace_path, trace.to_dict())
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
                }
                _append_jsonl(attempt_path, record)
                repair_records.append(record)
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
                task_passed = passed
                if not passed:
                    failed_final_agents.add(str(repair["final_agent"]))
                print(
                    f"[repair] {index:03d}/{len(failed_rows)} {task_id} "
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
                }
                _append_jsonl(attempt_path, record)
                repair_records.append(record)
                print(f"[repair] {index:03d}/{len(failed_rows)} {task_id} ERROR {type(exc).__name__}: {exc}", flush=True)

        repair_results.append(
            {
                "task_id": task_id,
                "source_episode": row.get("episode"),
                "initial_verifier_note": verifier_note[:1000],
                "passed_after_repair": task_passed,
                "attempts": len(repair_records),
                "final_verifier_note": final_note[:1000],
            }
        )

    graph.export(output_dir / "social_memory_graph_after_repair")
    memory_system.export(output_dir / "social_memory_system_after_repair")
    institution.export(output_dir / "institutional_memory")
    summary = _build_summary(progress, repair_results, output_dir)
    _write_json(output_dir / "repair_summary.json", summary)
    _write_repair_markdown(output_dir / "repair_summary.md", summary, repair_results)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _run_social_repair_attempt(
    *,
    orchestrator: RoleFreeLiveOrchestrator,
    task: TaskDescriptor,
    task_prompt: str,
    failed_answer: str,
    verifier_note: str,
    attempt: int,
    team_policy: str,
    repair_max_tokens: int,
    avoid_final_agents: set[str] | None = None,
    avoid_agent_sets: list[set[str]] | None = None,
    preferred_final_agents: list[str] | None = None,
    protocol_guidance: list[str] | None = None,
) -> dict[str, Any]:
    orchestrator.reset_active_memory_context()
    avoid_final_agents = avoid_final_agents or set()
    avoid_agent_sets = avoid_agent_sets or []
    preferred_final_agents = preferred_final_agents or []
    protocol_guidance = protocol_guidance or []
    team = orchestrator.assembler.choose(task, policy=team_policy)
    team = _diversify_repair_team(
        orchestrator=orchestrator,
        team=team,
        task=task,
        team_policy=team_policy,
        avoid_agent_sets=avoid_agent_sets,
    )
    diagnosis_turns = tuple(
        orchestrator._chat_json(
            agent_id,
            "critique",
            {
                "phase": "social_repair_diagnosis",
                "attempt": attempt,
                "agent_id": agent_id,
                "team": list(team.agent_ids),
                "task": task.to_dict(),
                "task_prompt": task_prompt,
                "social_identity": orchestrator._identity_summary(
                    agent_id,
                    task,
                    task_prompt=task_prompt,
                    social_context=(
                        f"phase=social_repair_diagnosis attempt={attempt} "
                        f"team={'+'.join(team.agent_ids)} verifier_note={verifier_note[:300]}"
                    ),
                ),
                "failed_answer": failed_answer,
                "verifier_note": verifier_note,
                "avoid_final_agents": sorted(avoid_final_agents),
                "preferred_final_agents": preferred_final_agents,
                "institutional_protocol_guidance": protocol_guidance,
                "output_schema": DIAGNOSIS_SCHEMA,
                "hard_requirements": [
                    "Diagnose the concrete semantic cause of failure.",
                    "Propose the smallest repair that preserves the required entry point.",
                    "Do not invent external dependencies not required by the prompt.",
                ],
            },
            orchestrator.config.critique_max_tokens,
        )
        for agent_id in team.agent_ids
    )
    final_candidates = tuple(agent_id for agent_id in team.agent_ids if agent_id not in avoid_final_agents)
    if not final_candidates:
        final_candidates = team.agent_ids
    preferred_candidates = tuple(
        agent_id for agent_id in preferred_final_agents if agent_id in final_candidates
    )
    if preferred_candidates:
        final_candidates = preferred_candidates
    final_agent = max(
        final_candidates,
        key=lambda agent_id: (
            _turn_confidence(diagnosis_turns, agent_id)
            + 0.35 * orchestrator.graph.agents[agent_id].rescue_rate
            + 0.25 * orchestrator.graph.agents[agent_id].reliability
            - 0.25 * orchestrator.graph.agents[agent_id].regression_rate
        ),
    )
    repair_turn = orchestrator._chat_json(
        final_agent,
        "synthesis",
        {
            "phase": "social_repair_synthesis",
            "attempt": attempt,
            "agent_id": final_agent,
            "team": list(team.agent_ids),
            "task": task.to_dict(),
            "task_prompt": task_prompt,
            "social_identity": orchestrator._identity_summary(
                final_agent,
                task,
                task_prompt=task_prompt,
                social_context=(
                    f"phase=social_repair_synthesis attempt={attempt} "
                    f"team={'+'.join(team.agent_ids)} verifier_note={verifier_note[:300]}"
                ),
            ),
            "failed_answer": failed_answer,
            "verifier_note": verifier_note,
            "avoid_final_agents": sorted(avoid_final_agents),
            "preferred_final_agents": preferred_final_agents,
            "institutional_protocol_guidance": protocol_guidance,
            "diagnoses": [
                {
                    "agent_id": turn.agent_id,
                    "confidence": turn.confidence(),
                    "payload": turn.payload,
                }
                for turn in diagnosis_turns
            ],
            "output_schema": REPAIR_SCHEMA,
            "hard_requirements": [
                "Return JSON only.",
                "The final_answer field must contain one complete fenced Python code block.",
                "Preserve the exact required function signature and entry point.",
                "Use verifier_note to repair semantics, not just formatting.",
                "If avoid_final_agents is non-empty, do not copy their failed repair strategy.",
                "If institutional_protocol_guidance is non-empty, treat it as team memory from prior incidents.",
                "The repaired code must be self-contained and executable.",
            ],
        },
        repair_max_tokens,
    )
    return {
        "team": team.agent_ids,
        "team_rationale": team.rationale,
        "team_score": team.predicted_score,
        "final_agent": final_agent,
        "diagnosis_turns": diagnosis_turns,
        "repair_turn": repair_turn,
        "final_answer": _coerce_final_answer(repair_turn),
        "retrieved_lifecycle_memory_ids": orchestrator.active_lifecycle_memory_ids(),
        "retrieved_memrl_private_ids": orchestrator.active_memrl_private_ids(),
        "retrieved_memrl_social_ids": orchestrator.active_memrl_social_ids(),
    }


def _diversify_repair_team(
    *,
    orchestrator: RoleFreeLiveOrchestrator,
    team: TeamChoice,
    task: TaskDescriptor,
    team_policy: str,
    avoid_agent_sets: list[set[str]],
) -> TeamChoice:
    if not avoid_agent_sets:
        return team
    selected = set(team.agent_ids)
    if all(selected != avoid for avoid in avoid_agent_sets):
        return team

    all_agents = tuple(orchestrator.graph.agents)
    outside = [agent_id for agent_id in all_agents if agent_id not in selected]
    if not outside:
        return team

    candidates: list[tuple[float, tuple[str, ...]]] = []
    governed = team_policy == "governed_social_memory"
    for removed in team.agent_ids:
        for added in outside:
            candidate = tuple(sorted((selected - {removed}) | {added}))
            if any(set(candidate) == avoid for avoid in avoid_agent_sets):
                continue
            try:
                score = orchestrator.assembler._team_score(
                    candidate,
                    task,
                    include_edges=team_policy in {"social_memory", "governed_social_memory"},
                    governed=governed,
                )
            except Exception:
                score = sum(orchestrator.graph.agent_fit(agent_id, task) for agent_id in candidate)
            candidates.append((score, candidate))
    if not candidates:
        return team
    score, candidate = max(candidates)
    return TeamChoice(
        agent_ids=candidate,
        rationale=team.rationale + "; repair diversified away from a previously failed coalition",
        predicted_score=score,
    )


def _repair_trace(
    *,
    original_episode: int,
    attempt: int,
    task: TaskDescriptor,
    repair: dict[str, Any],
    passed: bool,
    verifier_note: str,
) -> EpisodeTrace:
    diagnosis_conf = {turn.agent_id: min(1.0, max(0.0, turn.confidence())) for turn in repair["diagnosis_turns"]}
    used_agents = set(repair["repair_turn"].payload.get("used_agents") or [])
    final_agent = str(repair["final_agent"])
    contributions = []
    for agent_id in repair["team"]:
        influence = 0.55 * diagnosis_conf.get(agent_id, 0.0) + (0.2 if agent_id in used_agents else 0.0)
        if agent_id == final_agent:
            influence = max(influence, min(1.0, max(0.0, repair["repair_turn"].confidence())))
        contributions.append(
            AgentContribution(
                agent_id=agent_id,
                proposal_quality=0.0,
                critique_quality=diagnosis_conf.get(agent_id, 0.0),
                final_influence=min(1.0, max(0.0, influence)),
                rescued=bool(passed and influence >= 0.62),
                regressed=bool(not passed and influence <= 0.34),
                cost=1.0,
            )
        )
    return EpisodeTrace(
        episode=100000 + original_episode * 10 + attempt,
        variant="live_role_free_social_repair",
        task=task,
        selected_agents=tuple(repair["team"]),
        final_agent=final_agent,
        passed=passed,
        utility=1.0 if passed else -0.25,
        base_quality=max(diagnosis_conf.values(), default=0.0),
        final_quality=min(1.0, max(0.0, repair["repair_turn"].confidence())),
        cost=float(len(repair["team"])),
        contributions=tuple(contributions),
        coalition_id=coalition_id(tuple(repair["team"])),
        rationale=str(repair["team_rationale"]),
        memory_snapshot={
            "live_protocol": "role_free_social_repair_v1",
            "repair_attempt": attempt,
            "predicted_team_score": repair["team_score"],
            "verifier_note": verifier_note[:500],
            "retrieved_lifecycle_memories": repair.get("retrieved_lifecycle_memory_ids", {}),
            "retrieved_memrl_private_memories": repair.get("retrieved_memrl_private_ids", {}),
            "retrieved_memrl_social_memories": repair.get("retrieved_memrl_social_ids", {}),
        },
    )


def _build_summary(
    progress: list[dict[str, Any]],
    repair_results: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    status_counts = Counter(row.get("status") for row in progress)
    initial_pass = status_counts.get("PASS", 0)
    repair_success = sum(1 for row in repair_results if row.get("passed_after_repair"))
    tasks_completed = len(progress)
    return {
        "output_dir": str(output_dir),
        "tasks_completed": tasks_completed,
        "initial_pass": initial_pass,
        "initial_pass_at_1": initial_pass / max(1, tasks_completed),
        "failed_tasks_attempted": len(repair_results),
        "repair_success": repair_success,
        "repair_success_rate_on_failures": repair_success / max(1, len(repair_results)),
        "final_pass_if_repair_allowed": initial_pass + repair_success,
        "final_pass_rate_if_repair_allowed": (initial_pass + repair_success) / max(1, tasks_completed),
    }


def _write_repair_markdown(path: Path, summary: dict[str, Any], repair_results: list[dict[str, Any]]) -> None:
    lines = [
        "# Social Repair Sweep Summary",
        "",
        f"- Initial pass@1: `{summary['initial_pass']}/{summary['tasks_completed']} = {summary['initial_pass_at_1']:.3f}`",
        f"- Repaired failed tasks: `{summary['repair_success']}/{summary['failed_tasks_attempted']} = {summary['repair_success_rate_on_failures']:.3f}`",
        f"- Final pass rate if social repair is allowed: `{summary['final_pass_if_repair_allowed']}/{summary['tasks_completed']} = {summary['final_pass_rate_if_repair_allowed']:.3f}`",
        "",
        "| Task | Repaired | Attempts | Final note |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in repair_results:
        note = str(row.get("final_verifier_note", "")).replace("\n", " ")[:160]
        lines.append(
            f"| `{row['task_id']}` | `{row['passed_after_repair']}` | `{row['attempts']}` | {note} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _agent_ids_from_run(source_run: Path, traces: list[EpisodeTrace]) -> tuple[str, ...]:
    run_plan = _read_json(source_run / "run_plan.json")
    if run_plan.get("agent_ids"):
        return tuple(str(agent_id) for agent_id in run_plan["agent_ids"])
    agents = sorted({agent_id for trace in traces for agent_id in trace.selected_agents})
    return tuple(agents)


def _turn_confidence(turns: tuple[Any, ...], agent_id: str) -> float:
    for turn in turns:
        if turn.agent_id == agent_id:
            return min(1.0, max(0.0, turn.confidence()))
    return 0.0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _trace_from_dict(data: dict[str, Any]) -> EpisodeTrace:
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


if __name__ == "__main__":
    main()
