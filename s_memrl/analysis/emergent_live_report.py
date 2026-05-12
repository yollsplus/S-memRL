from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any
import argparse
import csv
import json
import re


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a live emergent social memory run.")
    parser.add_argument("run_dir")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    report_path = Path(args.output).expanduser().resolve() if args.output else run_dir / "diagnostic_report.md"
    report = build_report(run_dir)
    report_path.write_text(report, encoding="utf-8")
    print(str(report_path))


def build_report(run_dir: Path) -> str:
    progress = _read_jsonl(run_dir / "progress.jsonl")
    samples = _read_jsonl(run_dir / "samples.jsonl")
    agents = _read_csv(run_dir / "social_memory_graph" / "agent_profiles.csv")
    edges = _read_csv(run_dir / "social_memory_graph" / "edge_memory.csv")
    coalitions = _read_csv(run_dir / "social_memory_graph" / "coalition_memory.csv")
    summary = _read_json(run_dir / "summary.json")
    run_plan = _read_json(run_dir / "run_plan.json")

    status_counts = Counter(row.get("status", "") for row in progress)
    empty_code = [row["task_id"] for row in progress if row.get("verifier_note") == "empty_code"]
    format_retry_count = sum(1 for row in progress if row.get("format_retry_used"))
    missing_modules = [
        (row["task_id"], _missing_module(row.get("verifier_note", "")))
        for row in progress
        if "No module named" in row.get("verifier_note", "")
    ]
    missing_modules = [(task_id, module) for task_id, module in missing_modules if module]
    final_agents = Counter(row.get("final_agent", "") for row in progress)
    teams = Counter("+".join(row.get("team", [])) for row in progress)
    pass_curve = [1 if row.get("status") == "PASS" else 0 for row in progress]
    midpoint = max(1, len(pass_curve) // 2)

    lines = [
        "# Live Emergent Social Memory Diagnostic Report",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "## Summary",
        "",
        f"- Model: `{run_plan.get('model', '')}`",
        f"- Team policy: `{run_plan.get('team_policy', 'unknown')}`",
        f"- Tasks completed: `{len(progress)}`",
        f"- Pass count: `{status_counts.get('PASS', 0)}`",
        f"- Pass@1: `{_safe_rate(status_counts.get('PASS', 0), len(progress)):.3f}`",
        f"- Early pass rate: `{mean(pass_curve[:midpoint]) if pass_curve else 0.0:.3f}`",
        f"- Late pass rate: `{mean(pass_curve[midpoint:]) if pass_curve[midpoint:] else 0.0:.3f}`",
        f"- Empty-code failures: `{len(empty_code)}`",
        f"- Format retries used: `{format_retry_count}`",
        f"- Missing-module failures: `{len(missing_modules)}`",
        "",
        "## Failure Hygiene",
        "",
        f"- Empty code tasks: `{', '.join(empty_code) if empty_code else 'none'}`",
        f"- Missing modules: `{', '.join(f'{task}:{module}' for task, module in missing_modules) if missing_modules else 'none'}`",
        "",
        "## Team Concentration",
        "",
        "| Team | Uses |",
        "| --- | ---: |",
    ]
    for team, uses in teams.most_common(12):
        lines.append(f"| `{team}` | {uses} |")

    lines.extend(["", "## Final Agent Concentration", "", "| Agent | Final selections |", "| --- | ---: |"])
    for agent, uses in final_agents.most_common():
        lines.append(f"| `{agent}` | {uses} |")

    lines.extend(["", "## Top Agents", "", "| Agent | Label | Reliability | Rescue | Regression | Attempts |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in sorted(agents, key=lambda r: float(r.get("reliability") or 0), reverse=True)[:10]:
        lines.append(
            f"| `{row.get('agent_id')}` | {row.get('emergent_label')} | "
            f"{_float(row.get('reliability')):.3f} | {_float(row.get('rescue_rate')):.3f} | "
            f"{_float(row.get('regression_rate')):.3f} | {row.get('attempts')} |"
        )

    lines.extend(["", "## Coalition Memory", "", "| Coalition | Uses | q | Recent q | Recent failure |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in sorted(coalitions, key=lambda r: int(r.get("uses") or 0), reverse=True)[:12]:
        lines.append(
            f"| `{row.get('coalition_id')}` | {row.get('uses')} | {_float(row.get('q_coalition')):.3f} | "
            f"{_float(row.get('q_recent')):.3f} | {_float(row.get('recent_failure_rate')):.3f} |"
        )

    lines.extend(["", "## Strongest Directed Edges", "", "| Source -> Target | Uses | q_edge | Helpful | Harmful |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in sorted(edges, key=lambda r: _float(r.get("q_edge")), reverse=True)[:12]:
        lines.append(
            f"| `{row.get('source')} -> {row.get('target')}` | {row.get('uses')} | "
            f"{_float(row.get('q_edge')):.3f} | {row.get('helpful')} | {row.get('harmful')} |"
        )

    lines.extend(["", "## Most Harmful Directed Edges", "", "| Source -> Target | Uses | q_edge | Helpful | Harmful |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in sorted(edges, key=lambda r: _float(r.get("q_edge")))[:12]:
        lines.append(
            f"| `{row.get('source')} -> {row.get('target')}` | {row.get('uses')} | "
            f"{_float(row.get('q_edge')):.3f} | {row.get('helpful')} | {row.get('harmful')} |"
        )

    lines.extend(["", "## Notes", ""])
    if summary:
        graph = summary.get("graph_snapshot", {})
        lines.append(f"- Graph snapshot: `{json.dumps(graph, sort_keys=True)}`")
    parse_failed = _count_parse_failed(samples)
    lines.append(f"- Parse-failed turns in sample logs: `{parse_failed}`")
    return "\n".join(lines) + "\n"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _missing_module(note: str) -> str | None:
    match = re.search(r"No module named ['\"]([^'\"]+)['\"]", note)
    return match.group(1) if match else None


def _count_parse_failed(samples: list[dict[str, Any]]) -> int:
    count = 0
    for sample in samples:
        turns = []
        turns.extend(sample.get("proposal_turns") or [])
        turns.extend(sample.get("critique_turns") or [])
        if sample.get("synthesis_turn"):
            turns.append(sample["synthesis_turn"])
        for turn in turns:
            payload = turn.get("payload") if isinstance(turn, dict) else None
            if isinstance(payload, dict) and payload.get("action") == "parse_failed":
                count += 1
    return count


def _safe_rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


if __name__ == "__main__":
    main()
