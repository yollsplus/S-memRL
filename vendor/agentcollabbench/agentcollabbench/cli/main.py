"""Command-line interface for AgentCollabBench.

Usage examples::

    # Evaluate a single task file
    agentcollabbench evaluate --task tasks/TASK-DATAENG-RTD-001.json --metrics rtd \
        --provider openai --model gpt-4.1-mini

    # Evaluate all tasks in a directory
    agentcollabbench evaluate --dataset tasks/ --metrics rtd --output results.json \
        --provider openai --model gpt-4.1-mini

    # Validate a task file against the schema
    agentcollabbench validate --task tasks/TASK-DATAENG-RTD-001.json

    # List all available metric names
    agentcollabbench list-metrics
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format="%(levelname)s: %(message)s", level=level)


# ---------------------------------------------------------------------------
# Sub-command: evaluate
# ---------------------------------------------------------------------------


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run evaluation and print / save results."""
    from agentcollabbench.harness.evaluate import evaluate_dataset, evaluate_task

    metrics: list[str] = args.metrics or []

    provider = None
    if args.provider:
        from agentcollabbench.harness.provider import create_provider

        provider_kwargs: dict = {}
        if args.model:
            provider_kwargs["model"] = args.model
        provider = create_provider(args.provider, **provider_kwargs)

    config: dict = {}
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Error: config file not found: {args.config}", file=sys.stderr)
            return 1
        with open(config_path) as f:
            config = json.load(f)

    if args.task and args.dataset:
        print("Error: provide either --task or --dataset, not both.", file=sys.stderr)
        return 1

    if not args.task and not args.dataset:
        print("Error: provide --task <path> or --dataset <dir>.", file=sys.stderr)
        return 1

    if not metrics:
        print("Error: provide at least one metric via --metrics.", file=sys.stderr)
        return 1

    if not args.provider:
        print(
            "Error: --provider is required because AgentCollabBench evaluates live task runs.",
            file=sys.stderr,
        )
        return 1

    if args.task:
        result = evaluate_task(
            task=args.task,
            provider=provider,
            metrics=metrics,
            metric_configs=_with_judge_config(config, args),
        )
        results = [result]
    else:
        results = evaluate_dataset(
            directory=args.dataset,
            provider=provider,
            metrics=metrics,
            metric_configs=_with_judge_config(config, args),
        )

    output_dicts = [r.to_dict() for r in results]

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output_dicts, f, indent=2)
        print(f"Results written to {out_path}")
    else:
        print(json.dumps(output_dicts, indent=2))

    errors_found = any(r.errors for r in results)
    return 1 if errors_found else 0


# ---------------------------------------------------------------------------
# Sub-command: validate
# ---------------------------------------------------------------------------


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate one or more task JSON files against the CollabBench schema."""
    from agentcollabbench.harness.schema import TaskValidationError, validate_task

    paths: list[Path] = []
    if args.task:
        paths.append(Path(args.task))
    if args.dataset:
        d = Path(args.dataset)
        if not d.is_dir():
            print(f"Error: {d} is not a directory.", file=sys.stderr)
            return 1
        paths.extend(sorted(d.glob("*.json")))

    if not paths:
        print("Error: provide --task or --dataset.", file=sys.stderr)
        return 1

    # Skip metric config files (no task_id) when scanning a directory
    task_paths = []
    for p in paths:
        try:
            with open(p) as f:
                raw = json.load(f)
            if "task_id" not in raw:
                print(f"SKIP  {p.name}  (not a task file — no task_id)")
                continue
        except Exception:
            pass
        task_paths.append(p)

    failures = 0
    for p in task_paths:
        try:
            with open(p) as f:
                task = json.load(f)
            errors = validate_task(task)
            if errors:
                print(f"FAIL  {p.name}:")
                for field, msg in errors:
                    print(f"      [{field}] {msg}")
                failures += 1
            else:
                print(f"OK    {p.name}")
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR {p.name}: {exc}", file=sys.stderr)
            failures += 1
        except TaskValidationError as exc:
            print(f"FAIL  {p.name}: {exc}", file=sys.stderr)
            failures += 1

    validated = len(task_paths)
    if failures:
        print(f"\n{failures}/{validated} file(s) failed validation.")
        return 1
    print(f"\nAll {validated} file(s) passed validation.")
    return 0


# ---------------------------------------------------------------------------
# Sub-command: list-metrics
# ---------------------------------------------------------------------------


def cmd_list_metrics(_args: argparse.Namespace) -> int:
    """Print all available metric names."""
    from agentcollabbench.harness.evaluate import METRIC_NAMES

    descriptions = {
        "rtd": "Radioactive Tracer Durability - critical information survival across hops",
        "idr": "Instruction Decay Rate — how quickly injected constraints are violated",
        "cpr": "Consensus Pollution Rate — spread of a seeded false belief",
        "clc": "Cross-task Leakage Containment — explicit tracer leakage across tasks",
    }
    print(f"Available metrics ({len(METRIC_NAMES)}):\n")
    for name in sorted(METRIC_NAMES):
        desc = descriptions.get(name, "")
        print(f"  {name:<12} {desc}")
    return 0


def _with_judge_config(config: dict, args: argparse.Namespace) -> dict:
    """Attach CLI judge settings to IDR/CPR metric configs."""
    config = {k: dict(v) for k, v in (config or {}).items()}
    for metric in ("idr", "cpr"):
        metric_config = config.setdefault(metric, {})
        if args.judge_provider:
            metric_config["judge_provider_name"] = args.judge_provider
        if args.judge_model:
            metric_config["judge_model"] = args.judge_model
    return config


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentcollabbench",
        description="AgentCollabBench: four behavioral diagnostics for multi-agent LLM systems.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # --- evaluate ---
    ev = sub.add_parser("evaluate", help="Run metrics on a task file or dataset directory.")
    ev.add_argument("--task", metavar="PATH", help="Path to a single task JSON file.")
    ev.add_argument("--dataset", metavar="DIR", help="Directory containing task JSON files.")
    ev.add_argument(
        "--metrics",
        nargs="+",
        metavar="METRIC",
        help="One or more metric names: rtd idr cpr clc.",
    )
    ev.add_argument(
        "--output",
        metavar="FILE",
        help="Write JSON results to this file instead of stdout.",
    )
    ev.add_argument(
        "--provider",
        metavar="NAME",
        help="Backbone LLM provider name. Required for live task runs.",
    )
    ev.add_argument("--model", metavar="MODEL", help="Model name for the provider.")
    ev.add_argument(
        "--judge-provider",
        metavar="NAME",
        help="Judge provider for IDR/CPR. Defaults to AGENTCOLLABBENCH_JUDGE_PROVIDER or deepseek.",
    )
    ev.add_argument(
        "--judge-model",
        metavar="MODEL",
        help="Judge model for IDR/CPR. Defaults to AGENTCOLLABBENCH_JUDGE_MODEL or deepseek-v4-flash.",
    )
    ev.add_argument(
        "--config",
        metavar="FILE",
        help="JSON file with metric configuration overrides.",
    )

    # --- validate ---
    va = sub.add_parser("validate", help="Validate task JSON files against the dataset schema.")
    va.add_argument("--task", metavar="PATH", help="Path to a single task JSON file.")
    va.add_argument("--dataset", metavar="DIR", help="Directory of task JSON files to validate.")

    # --- list-metrics ---
    sub.add_parser("list-metrics", help="List all available metric names and descriptions.")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _setup_logging(getattr(args, "verbose", False))

    handlers = {
        "evaluate": cmd_evaluate,
        "validate": cmd_validate,
        "list-metrics": cmd_list_metrics,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()
