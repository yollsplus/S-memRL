from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable
import csv
import json

from .memory_graph import SocialMemoryGraph
from .schema import EpisodeTrace


def write_episode_jsonl(path: Path, traces: Iterable[EpisodeTrace]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for trace in traces:
            f.write(json.dumps(trace.to_dict(), sort_keys=True) + "\n")


def write_metrics_csv(path: Path, traces: list[EpisodeTrace]) -> None:
    rows = []
    for trace in traces:
        rows.append(
            {
                "episode": trace.episode,
                "variant": trace.variant,
                "task_id": trace.task.task_id,
                "task_family": trace.task.family,
                "task_signature": trace.task.signature(),
                "team_size": len(trace.selected_agents),
                "team": "+".join(trace.selected_agents),
                "final_agent": trace.final_agent,
                "passed": int(trace.passed),
                "utility": trace.utility,
                "base_quality": trace.base_quality,
                "final_quality": trace.final_quality,
                "quality_delta": trace.final_quality - trace.base_quality,
                "cost": trace.cost,
                "rescues": sum(int(c.rescued) for c in trace.contributions),
                "regressions": sum(int(c.regressed) for c in trace.contributions),
            }
        )
    _write_csv(path, rows)


def summarize_variants(traces: list[EpisodeTrace]) -> list[dict[str, float | str | int]]:
    by_variant: dict[str, list[EpisodeTrace]] = defaultdict(list)
    for trace in traces:
        by_variant[trace.variant].append(trace)
    rows = []
    for variant, variant_traces in sorted(by_variant.items()):
        sorted_traces = sorted(variant_traces, key=lambda trace: trace.episode)
        midpoint = max(1, len(sorted_traces) // 2)
        early = sorted_traces[:midpoint]
        late = sorted_traces[midpoint:]
        rows.append(
            {
                "variant": variant,
                "episodes": len(sorted_traces),
                "pass_rate": _mean(t.passed for t in sorted_traces),
                "early_pass_rate": _mean(t.passed for t in early),
                "late_pass_rate": _mean(t.passed for t in late),
                "mean_utility": _mean(t.utility for t in sorted_traces),
                "mean_team_size": _mean(len(t.selected_agents) for t in sorted_traces),
                "mean_cost": _mean(t.cost for t in sorted_traces),
                "mean_quality_delta": _mean(t.final_quality - t.base_quality for t in sorted_traces),
                "rescue_episodes": sum(any(c.rescued for c in t.contributions) for t in sorted_traces),
                "regression_episodes": sum(any(c.regressed for c in t.contributions) for t in sorted_traces),
            }
        )
    return rows


def write_summary_markdown(
    path: Path,
    *,
    traces: list[EpisodeTrace],
    graphs: dict[str, SocialMemoryGraph],
    command: str,
) -> None:
    summary_rows = summarize_variants(traces)
    lines = [
        "# Emergent Social Memory Run",
        "",
        "This report studies social memory as dynamic team formation rather than fixed role prompting.",
        "",
        "## Command",
        "",
        f"`{command}`",
        "",
        "## Variant Metrics",
        "",
        "| Variant | Episodes | Pass Rate | Early | Late | Utility | Team Size | Cost | Quality Delta | Rescue Episodes | Regression Episodes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            "| {variant} | {episodes} | {pass_rate:.3f} | {early_pass_rate:.3f} | "
            "{late_pass_rate:.3f} | {mean_utility:.3f} | {mean_team_size:.2f} | "
            "{mean_cost:.2f} | {mean_quality_delta:.3f} | {rescue_episodes} | "
            "{regression_episodes} |".format(**row)
        )

    lines.extend(["", "## Learned Social Structure", ""])
    for variant, graph in sorted(graphs.items()):
        snapshot = graph.snapshot()
        lines.extend(
            [
                f"### {variant}",
                "",
                f"- Mean reliability: `{snapshot.mean_reliability:.3f}`",
                f"- Positive influence edges: `{snapshot.positive_edges}`",
                f"- Negative influence edges: `{snapshot.negative_edges}`",
                f"- Coalition memories: `{snapshot.coalition_count}`",
                f"- Specialization entropy: `{snapshot.specialization_entropy:.3f}`",
                "",
                "| Agent | Emergent label | Reliability | Rescue | Regression | Top remembered skill |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        profiles = sorted(graph.agents.values(), key=lambda p: p.reliability + p.rescue_rate, reverse=True)
        for profile in profiles[:8]:
            top_skill, top_value = max(profile.skill_beliefs.items(), key=lambda item: item[1])
            data = profile.to_dict()
            lines.append(
                f"| {profile.agent_id} | {data['emergent_label']} | {profile.reliability:.3f} | "
                f"{profile.rescue_rate:.3f} | {profile.regression_rate:.3f} | {top_skill} `{top_value:.2f}` |"
            )
        lines.extend(["", "| Source -> Target | q_edge | Helpful | Harmful | Last task |", "| --- | ---: | ---: | ---: | --- |"])
        for edge in graph.strongest_edges(limit=8):
            lines.append(
                f"| {edge.source} -> {edge.target} | {edge.q_edge:.3f} | {edge.helpful} | "
                f"{edge.harmful} | {edge.last_task_id or ''} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Reading The Result",
            "",
            "A good outcome is not only higher pass rate. The stronger evidence is a combined pattern:",
            "",
            "- late-stage improvement over early-stage performance",
            "- smaller or better targeted teams at comparable pass rate",
            "- a non-random positive influence graph",
            "- recurring coalitions on similar task signatures",
            "- identifiable post-hoc agent specializations without assigning roles in the prompt",
            "",
            "This is the research story the branch is trying to make visible.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_svg_dashboard(
    path: Path,
    *,
    traces: list[EpisodeTrace],
    graphs: dict[str, SocialMemoryGraph],
) -> None:
    summary = summarize_variants(traces)
    width = 1200
    height = 760
    palette = ["#2F6F73", "#C05A3F", "#5C6BC0", "#7A8B3A", "#A14D7A"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#F7F5EF"/>',
        '<text x="48" y="52" font-family="Arial" font-size="26" font-weight="700" fill="#202124">Emergent Social Memory Dashboard</text>',
        '<text x="48" y="82" font-family="Arial" font-size="14" fill="#555">Pass rate, utility, and learned influence topology across role-free teams</text>',
    ]
    _bar_chart(lines, summary, x=48, y=120, w=520, h=220, field="pass_rate", title="Pass Rate", palette=palette)
    _bar_chart(lines, summary, x=632, y=120, w=520, h=220, field="mean_utility", title="Mean Utility", palette=palette)
    _bar_chart(lines, summary, x=48, y=410, w=520, h=220, field="mean_cost", title="Mean Cost", palette=palette)
    _edge_panel(lines, graphs, x=632, y=410, w=520, h=220, palette=palette)
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _bar_chart(
    lines: list[str],
    rows: list[dict[str, float | str | int]],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    field: str,
    title: str,
    palette: list[str],
) -> None:
    lines.append(f'<text x="{x}" y="{y - 18}" font-family="Arial" font-size="18" font-weight="700" fill="#202124">{title}</text>')
    lines.append(f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" stroke="#999"/>')
    max_value = max(abs(float(row[field])) for row in rows) if rows else 1.0
    max_value = max(max_value, 1.0 if field == "pass_rate" else max_value)
    bar_w = w / max(1, len(rows)) * 0.62
    gap = w / max(1, len(rows))
    for idx, row in enumerate(rows):
        value = float(row[field])
        color = palette[idx % len(palette)]
        bar_h = (abs(value) / max_value) * h
        bx = x + idx * gap + gap * 0.18
        by = y + h - bar_h if value >= 0 else y + h
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}" rx="3"/>')
        lines.append(f'<text x="{bx:.1f}" y="{y + h + 24}" font-family="Arial" font-size="11" fill="#333">{row["variant"]}</text>')
        lines.append(f'<text x="{bx:.1f}" y="{by - 6:.1f}" font-family="Arial" font-size="12" fill="#222">{value:.2f}</text>')


def _edge_panel(
    lines: list[str],
    graphs: dict[str, SocialMemoryGraph],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    palette: list[str],
) -> None:
    lines.append(f'<text x="{x}" y="{y - 18}" font-family="Arial" font-size="18" font-weight="700" fill="#202124">Learned Influence Edges</text>')
    rows = []
    for variant, graph in sorted(graphs.items()):
        snapshot = graph.snapshot()
        rows.append((variant, snapshot.positive_edges, snapshot.negative_edges, snapshot.coalition_count))
    max_value = max([pos + neg for _, pos, neg, _ in rows] + [1])
    for idx, (variant, pos, neg, coalitions) in enumerate(rows):
        yy = y + 34 + idx * 40
        pos_w = (pos / max_value) * (w * 0.55)
        neg_w = (neg / max_value) * (w * 0.35)
        lines.append(f'<text x="{x}" y="{yy}" font-family="Arial" font-size="12" fill="#333">{variant}</text>')
        lines.append(f'<rect x="{x + 150}" y="{yy - 15}" width="{pos_w:.1f}" height="14" fill="{palette[0]}" rx="2"/>')
        lines.append(f'<rect x="{x + 150 + pos_w + 4}" y="{yy - 15}" width="{neg_w:.1f}" height="14" fill="{palette[1]}" rx="2"/>')
        lines.append(f'<text x="{x + 150 + w * 0.68}" y="{yy - 3}" font-family="Arial" font-size="12" fill="#333">+{pos} / -{neg}, teams {coalitions}</text>')


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float | int | bool]) -> float:
    values = [float(value) for value in values]
    return mean(values) if values else 0.0

