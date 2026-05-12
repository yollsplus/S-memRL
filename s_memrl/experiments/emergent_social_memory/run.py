from __future__ import annotations

from pathlib import Path
from random import Random
import argparse
import json
import sys

from s_memrl.emergent import EmergentArena, SocialMemoryGraph, TeamAssembler
from s_memrl.emergent.arena import DEFAULT_SKILLS
from s_memrl.emergent.reporting import (
    summarize_variants,
    write_episode_jsonl,
    write_metrics_csv,
    write_summary_markdown,
    write_svg_dashboard,
)
from s_memrl.emergent.schema import EpisodeTrace


DEFAULT_VARIANTS = (
    "random_team",
    "fixed_three_proxy",
    "self_rated_team",
    "static_all",
    "social_memory",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a role-free emergent social memory arena experiment."
    )
    parser.add_argument("--output", default="results/emergent_social_memory")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--agent-count", type=int, default=10)
    parser.add_argument("--min-team-size", type=int, default=2)
    parser.add_argument("--max-team-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    args = parser.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_plan = {
        "episodes": args.episodes,
        "agent_count": args.agent_count,
        "min_team_size": args.min_team_size,
        "max_team_size": args.max_team_size,
        "seed": args.seed,
        "variants": list(args.variants),
        "skills": list(DEFAULT_SKILLS),
    }
    (output_dir / "run_plan.json").write_text(json.dumps(run_plan, indent=2), encoding="utf-8")

    all_traces: list[EpisodeTrace] = []
    graphs: dict[str, SocialMemoryGraph] = {}
    for variant_index, variant in enumerate(args.variants):
        arena = EmergentArena(agent_count=args.agent_count, seed=args.seed)
        agent_ids = tuple(arena.hidden_agents)
        graph = SocialMemoryGraph(agent_ids, DEFAULT_SKILLS)
        assembler = TeamAssembler(
            graph,
            rng=Random(args.seed + 101 * (variant_index + 1)),
            min_team_size=args.min_team_size,
            max_team_size=args.max_team_size,
        )
        traces = run_variant(
            arena=arena,
            graph=graph,
            assembler=assembler,
            variant=variant,
            episodes=args.episodes,
        )
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        graph.export(variant_dir)
        write_episode_jsonl(variant_dir / "episodes.jsonl", traces)
        graphs[variant] = graph
        all_traces.extend(traces)

    write_episode_jsonl(output_dir / "episodes.jsonl", all_traces)
    write_metrics_csv(output_dir / "metrics.csv", all_traces)
    summary_rows = summarize_variants(all_traces)
    (output_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    command = " ".join(sys.argv)
    write_summary_markdown(output_dir / "summary.md", traces=all_traces, graphs=graphs, command=command)
    write_svg_dashboard(output_dir / "dashboard.svg", traces=all_traces, graphs=graphs)
    print(json.dumps({"output": str(output_dir), "summary": summary_rows}, indent=2, sort_keys=True))


def run_variant(
    *,
    arena: EmergentArena,
    graph: SocialMemoryGraph,
    assembler: TeamAssembler,
    variant: str,
    episodes: int,
) -> list[EpisodeTrace]:
    traces: list[EpisodeTrace] = []
    for episode in range(episodes):
        task = arena.generate_task(episode)
        team = assembler.choose(task, policy=variant)
        trace = arena.run_episode(episode=episode, variant=variant, task=task, team=team)
        graph.remember_episode(trace)
        traces.append(trace)
    return traces


if __name__ == "__main__":
    main()

