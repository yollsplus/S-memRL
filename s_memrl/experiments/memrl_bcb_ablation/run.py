from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import argparse
import csv
import json
import os
import subprocess
import sys
import time


DEFAULT_VARIANTS = ("no_memory", "shared_retrieval", "role_retrieval")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    retrieve_k: int
    disable_role_retrieval: bool = False


VARIANT_SPECS: dict[str, VariantSpec] = {
    "no_memory": VariantSpec("no_memory", retrieve_k=0),
    "shared_retrieval": VariantSpec(
        "shared_retrieval",
        retrieve_k=1,
        disable_role_retrieval=True,
    ),
    "role_retrieval": VariantSpec("role_retrieval", retrieve_k=1),
    "role_retrieval_k3": VariantSpec("role_retrieval_k3", retrieve_k=3),
    "role_retrieval_k5": VariantSpec("role_retrieval_k5", retrieve_k=5),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run vendored MemRL social BigCodeBench ablation variants."
    )
    parser.add_argument("--retrieve-threshold", type=float, default=None)
    parser.add_argument("--config", default="vendor/memrl/configs/social_bcb_config.yaml")
    parser.add_argument("--data-path", default="vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl")
    parser.add_argument("--output", default="results/memrl_bcb_ablation")
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument("--task-count", type=int, default=10)
    parser.add_argument("--task-offset", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--variants", nargs="*", choices=tuple(VARIANT_SPECS), default=list(DEFAULT_VARIANTS))
    parser.add_argument("--model", default=None, help="Override S_MEMRL_CHAT_MODEL for this suite.")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--critic-max-tokens", type=int, default=4096)
    parser.add_argument("--critic-temperature", type=float, default=0.0,
                        help="Temperature for social critic. Small value (~0.1) adds variability to social scores.")
    parser.add_argument("--eval-timeout", type=float, default=20.0)
    parser.add_argument("--untrusted-hard-timeout", type=float, default=40.0)
    parser.add_argument(
        "--disable-repair-loop",
        action="store_true",
        help="Disable the Reviewer -> Coder Repair step for all variants.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a failed variant and continue with the remaining variants.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip variants that already have a completed MemRL summary.json.",
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=60.0,
        help="Print variant progress heartbeats while child output is written to runner.log.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write split/config artifacts without launching runs.")
    parser.add_argument("--snapshot-path", type=str, default=None, help="Path to a previous run snapshot to load memory from.")
    parser.add_argument("--q-utility-path", type=str, default=None, help="Path to evidence-audit q_update.json for utility-guided retrieval.")
    parser.add_argument("--q-private-threshold", type=float, default=None, help="Reject role-memory slots with q_private below this value.")
    parser.add_argument("--q-social-threshold", type=float, default=None, help="Reject memories with q_social below this value.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    split_file = resolve_split_file(
        output_dir=output_dir,
        data_path=repo_root / args.data_path,
        explicit_split_file=Path(args.split_file).expanduser() if args.split_file else None,
        task_ids=tuple(args.task_ids) if args.task_ids else None,
        task_count=args.task_count,
        task_offset=args.task_offset,
    )

    run_plan = {
        "config": args.config,
        "data_path": args.data_path,
        "split_file": str(split_file),
        "task_ids": load_split_task_ids(split_file),
        "epochs": args.epochs,
        "variants": list(args.variants),
        "max_tokens": args.max_tokens,
        "critic_max_tokens": args.critic_max_tokens,
        "critic_temperature": args.critic_temperature,
        "eval_timeout": args.eval_timeout,
        "untrusted_hard_timeout": args.untrusted_hard_timeout,
        "enable_repair_loop": not args.disable_repair_loop,
        "continue_on_error": args.continue_on_error,
        "skip_existing": args.skip_existing,
        "heartbeat_seconds": args.heartbeat_seconds,
        "retrieve_threshold": args.retrieve_threshold,
        "q_utility_path": args.q_utility_path,
        "q_private_threshold": args.q_private_threshold,
        "q_social_threshold": args.q_social_threshold,
    }
    (output_dir / "run_plan.json").write_text(json.dumps(run_plan, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(run_plan, indent=2))
        return

    for variant in args.variants:
        spec = VARIANT_SPECS[variant]
        try:
            run_variant(
                repo_root=repo_root,
                output_dir=output_dir,
                config_path=repo_root / args.config,
                data_path=repo_root / args.data_path,
                split_file=split_file,
                spec=spec,
                epochs=args.epochs,
                model=args.model,
                max_tokens=args.max_tokens,
                critic_max_tokens=args.critic_max_tokens,
                critic_temperature=args.critic_temperature,
                eval_timeout=args.eval_timeout,
                untrusted_hard_timeout=args.untrusted_hard_timeout,
                enable_repair_loop=not args.disable_repair_loop,
                skip_existing=args.skip_existing,
                snapshot_path=args.snapshot_path if hasattr(args, "snapshot_path") else None,
                heartbeat_seconds=args.heartbeat_seconds,
                retrieve_threshold=args.retrieve_threshold,
                q_utility_path=args.q_utility_path,
                q_private_threshold=args.q_private_threshold,
                q_social_threshold=args.q_social_threshold,
            )
        except subprocess.CalledProcessError as exc:
            if not args.continue_on_error:
                raise
            record_variant_failure(output_dir / spec.name, spec.name, exc.returncode, exc.cmd)

    summary = summarize_suite(output_dir, variants=args.variants)
    print(json.dumps(summary, indent=2, sort_keys=True))


def resolve_split_file(
    *,
    output_dir: Path,
    data_path: Path,
    explicit_split_file: Path | None,
    task_ids: tuple[str, ...] | None,
    task_count: int,
    task_offset: int,
) -> Path:
    if explicit_split_file is not None:
        return explicit_split_file.resolve()
    selected_ids = list(task_ids) if task_ids else load_task_ids(data_path, count=task_count, offset=task_offset)
    split_file = output_dir / "splits" / f"bcb_{len(selected_ids)}_offset_{task_offset}.json"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(
        json.dumps({"train_ids": selected_ids, "val_ids": []}, indent=2),
        encoding="utf-8",
    )
    return split_file


def load_task_ids(path: Path, *, count: int, offset: int = 0) -> list[str]:
    if count <= 0:
        raise ValueError("task count must be positive")
    if offset < 0:
        raise ValueError("task offset must be non-negative")
    task_ids: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < offset:
                continue
            row = json.loads(line)
            task_ids.append(str(row["task_id"]))
            if len(task_ids) >= count:
                break
    if len(task_ids) < count:
        raise ValueError(f"Only found {len(task_ids)} tasks in {path}, requested {count}")
    return task_ids


def load_split_task_ids(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [str(item) for item in data.get("train_ids", [])]


def run_variant(
    *,
    repo_root: Path,
    output_dir: Path,
    config_path: Path,
    data_path: Path,
    split_file: Path,
    spec: VariantSpec,
    epochs: int,
    model: str | None,
    max_tokens: int,
    critic_max_tokens: int,
    critic_temperature: float,
    eval_timeout: float,
    untrusted_hard_timeout: float,
    enable_repair_loop: bool,
    skip_existing: bool,
    heartbeat_seconds: float,
    snapshot_path: str | None = None,
    retrieve_threshold=None,
    q_utility_path: str | None = None,
    q_private_threshold: float | None = None,
    q_social_threshold: float | None = None,
) -> None:
    variant_output = output_dir / spec.name
    variant_output.mkdir(parents=True, exist_ok=True)
    failure_path = variant_output / "variant_failure.json"
    if failure_path.exists():
        failure_path.unlink()
    log_path = variant_output / "runner.log"
    if skip_existing and has_completed_run(variant_output):
        print(f"[{spec.name}] Existing completed run found; skipping.")
        return
    command = [
        sys.executable,
        "vendor/memrl/run/run_social_bcb.py",
        "--config",
        str(config_path),
        "--subset",
        "full",
        "--split",
        "instruct",
        "--epochs",
        str(epochs),
        "--split_file",
        str(split_file),
        "--data_path",
        str(data_path),
        "--retrieve_k",
        str(spec.retrieve_k),
        "--max_tokens",
        str(max_tokens),
        "--critic_max_tokens",
        str(critic_max_tokens),
        "--critic_temperature",
        str(critic_temperature),
        "--eval_timeout",
        str(eval_timeout),
        "--untrusted_hard_timeout",
        str(untrusted_hard_timeout),
        "--output_dir",
        str(variant_output),
    ]
    if spec.disable_role_retrieval:
        command.append("--disable_role_retrieval")
    if not enable_repair_loop:
        command.append("--disable_repair_loop")
    if snapshot_path:
        command.extend(["--snapshot_path", str(snapshot_path)])
    if retrieve_threshold is not None:
        command.extend(["--retrieve_threshold", str(retrieve_threshold)])
    if q_utility_path:
        command.extend(["--q_utility_path", str(q_utility_path)])
    if q_private_threshold is not None:
        command.extend(["--q_private_threshold", str(q_private_threshold)])
    if q_social_threshold is not None:
        command.extend(["--q_social_threshold", str(q_social_threshold)])

    env = os.environ.copy()
    vendor_path = str((repo_root / "vendor/memrl").resolve())
    env["PYTHONPATH"] = vendor_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if model:
        env["S_MEMRL_CHAT_MODEL"] = model

    stale_limit = 1800.0  # 30 min without new log → assume stuck, kill
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(command) + "\n\n")
        log_file.flush()
        print(f"[{spec.name}] Started. Log: {log_path}")
        started_at = time.monotonic()
        last_heartbeat = started_at
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        last_log_mtime = log_path.stat().st_mtime
        while True:
            return_code = process.poll()
            now = time.monotonic()
            if return_code is not None:
                break
            if heartbeat_seconds > 0 and now - last_heartbeat >= heartbeat_seconds:
                elapsed = int(now - started_at)
                last_line = tail_last_nonempty_line(log_path)
                suffix = f" Last log: {last_line}" if last_line else ""
                print(f"[{spec.name}] Still running after {elapsed}s.{suffix}")
                last_heartbeat = now
                # 日志超时检测：超过 stale_limit 没写入 → 认为进程挂死
                try:
                    current_mtime = log_path.stat().st_mtime
                except OSError:
                    current_mtime = last_log_mtime
                if current_mtime <= last_log_mtime:
                    stale_duration = time.time() - current_mtime
                    if stale_duration > stale_limit:
                        print(
                            f"[{spec.name}] No log update for {stale_duration:.0f}s "
                            f"(>{stale_limit:.0f}s). Killing stuck process."
                        )
                        process.kill()
                        try:
                            return_code = process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            return_code = -9
                        break
                else:
                    last_log_mtime = current_mtime
            time.sleep(min(max(heartbeat_seconds, 1.0), 5.0))
        elapsed = int(time.monotonic() - started_at)
        print(f"[{spec.name}] Finished with exit code {return_code} after {elapsed}s.")
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def tail_last_nonempty_line(path: Path, *, max_bytes: int = 8192) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        data = f.read().decode("utf-8", errors="replace")
    for line in reversed(data.splitlines()):
        line = line.strip()
        if line:
            return line[-500:]
    return ""


def has_completed_run(variant_output: Path) -> bool:
    try:
        latest_run_dir(variant_output)
    except FileNotFoundError:
        return False
    return True


def record_variant_failure(
    variant_output: Path,
    variant: str,
    return_code: int,
    command: list[str],
) -> None:
    log_path = variant_output / "runner.log"
    failure_path = variant_output / "variant_failure.json"
    log_tail = ""
    if log_path.exists():
        log_tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-120:])
    failure_path.write_text(
        json.dumps(
            {
                "variant": variant,
                "return_code": return_code,
                "command": command,
                "runner_log": str(log_path),
                "log_tail": log_tail,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def summarize_suite(output_dir: Path, *, variants: Iterable[str]) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    variant_rows: list[dict[str, Any]] = []
    for variant in variants:
        variant_output = output_dir / variant
        if (variant_output / "variant_failure.json").exists():
            variant_rows.append(summarize_failed_variant(variant, variant_output))
            continue
        try:
            run_dir = latest_run_dir(variant_output)
        except FileNotFoundError:
            variant_summary = summarize_failed_variant(variant, variant_output)
            variant_rows.append(variant_summary)
            continue
        variant_summary, variant_task_rows = summarize_run(variant=variant, run_dir=run_dir)
        variant_rows.append(variant_summary)
        task_rows.extend(variant_task_rows)

    write_csv(output_dir / "aggregate_metrics.csv", variant_rows)
    write_csv(output_dir / "task_failures.csv", task_rows)
    summary = {
        "output_dir": str(output_dir),
        "variants": variant_rows,
        "task_rows": len(task_rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(summary_markdown(summary, task_rows), encoding="utf-8")
    return summary


def summarize_failed_variant(variant: str, variant_output: Path) -> dict[str, Any]:
    failure_path = variant_output / "variant_failure.json"
    failure_payload: dict[str, Any] = {}
    if failure_path.exists():
        failure_payload = json.loads(failure_path.read_text(encoding="utf-8"))
    return {
        "variant": variant,
        "run_dir": "",
        "epochs": 0,
        "final_total": None,
        "final_pass": None,
        "final_pass_at_1": None,
        "final_failure_counts": json.dumps(
            {"variant_failed": 1, "return_code": failure_payload.get("return_code")},
            sort_keys=True,
        ),
    }


def latest_run_dir(variant_output: Path) -> Path:
    root = variant_output / "bigcodebench_eval" / "instruct_full" / "social_memory"
    runs = sorted(
        path for path in root.glob("*")
        if path.is_dir() and (path / "summary.json").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed run directories found under {root}")
    return runs[-1]


def summarize_run(*, variant: str, run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    task_rows: list[dict[str, Any]] = []
    final_epoch = None
    for epoch_info in summary.get("epochs", []):
        epoch = int(epoch_info["epoch"])
        train = epoch_info.get("train") or {}
        final_epoch = epoch_info
        samples = read_jsonl(run_dir / f"epoch{epoch}" / "train" / "samples.jsonl")
        social_rows = read_jsonl(run_dir / f"epoch{epoch}" / "train" / "social_credit.jsonl")
        social_by_task = {row.get("task_id"): row for row in social_rows}
        for sample in samples:
            social = social_by_task.get(sample.get("task_id"), {})
            task_rows.append(task_failure_row(variant=variant, epoch=epoch, sample=sample, social=social))
        if not samples and train.get("samples_path"):
            for sample in read_jsonl(Path(train["samples_path"])):
                social = social_by_task.get(sample.get("task_id"), {})
                task_rows.append(task_failure_row(variant=variant, epoch=epoch, sample=sample, social=social))

    final_train = (final_epoch or {}).get("train") or {}
    final_rows = [row for row in task_rows if row["epoch"] == str((final_epoch or {}).get("epoch"))]
    failure_counts: dict[str, int] = {}
    for row in final_rows:
        failure_counts[row["failure_category"]] = failure_counts.get(row["failure_category"], 0) + 1
    variant_summary = {
        "variant": variant,
        "run_dir": str(run_dir),
        "epochs": len(summary.get("epochs", [])),
        "final_total": final_train.get("total"),
        "final_pass": final_train.get("pass"),
        "final_pass_at_1": final_train.get("pass@1"),
        "final_failure_counts": json.dumps(failure_counts, sort_keys=True),
    }
    return variant_summary, task_rows


def task_failure_row(
    *,
    variant: str,
    epoch: int,
    sample: dict[str, Any],
    social: dict[str, Any],
) -> dict[str, str]:
    status = str(sample.get("status") or social.get("eval_status") or "")
    error = str(sample.get("error") or social.get("eval_error") or "")
    code = str(sample.get("solution") or "")
    retrieval_trace = social.get("retrieval_trace") or {}
    agents = social.get("agents") or []
    social_scores = [
        float(agent.get("r_social"))
        for agent in agents
        if isinstance(agent, dict) and isinstance(agent.get("r_social"), (int, float))
    ]
    dual_q_updates = social.get("dual_q_updates") or {}
    role_names = [
        str(role.get("agent_id"))
        for role in retrieval_trace.get("roles", [])
        if isinstance(role, dict) and role.get("agent_id")
    ]
    return {
        "variant": variant,
        "epoch": str(epoch),
        "task_id": str(sample.get("task_id") or social.get("task_id") or ""),
        "status": status,
        "failure_category": categorize_failure(status=status, error=error, code=code),
        "error_tail": error[-300:].replace("\n", "\\n"),
        "code_chars": str(len(code)),
        "retrieval_mode": str(retrieval_trace.get("mode") or ""),
        "retrieved_count": str(retrieval_trace.get("retrieved_count") or 0),
        "selected_count": str(len(social.get("selected_memory_ids") or [])),
        "role_retrieval_roles": "|".join(role_names),
        "dual_q_update_count": str(len(dual_q_updates)),
        "avg_social": f"{sum(social_scores) / len(social_scores):.4f}" if social_scores else "",
    }


def categorize_failure(*, status: str, error: str, code: str) -> str:
    normalized_status = status.upper()
    normalized_error = error.lower()
    if normalized_status == "PASS":
        return "pass"
    if not code.strip():
        return "no_code"
    if normalized_status == "TIMEOUT" or "timeout" in normalized_error:
        return "timeout"
    if normalized_status == "SYNTAX_ERROR" or "syntaxerror" in normalized_error:
        return "syntax_error"
    if normalized_status == "RUNTIME_ERROR":
        return "runtime_error"
    if "importerror" in normalized_error or "modulenotfounderror" in normalized_error:
        return "dependency_error"
    if "assertionerror" in normalized_error or normalized_status == "FAIL":
        return "wrong_answer"
    if normalized_status:
        return normalized_status.lower()
    return "unknown"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_markdown(summary: dict[str, Any], task_rows: list[dict[str, str]]) -> str:
    lines = ["# MemRL BCB Ablation Summary", ""]
    lines.append(f"Output: `{summary['output_dir']}`")
    lines.append("")
    lines.append("| Variant | Final pass@1 | Final pass | Failure counts |")
    lines.append("| --- | ---: | ---: | --- |")
    for row in summary["variants"]:
        lines.append(
            "| {variant} | {pass_at_1} | {passed}/{total} | `{counts}` |".format(
                variant=row["variant"],
                pass_at_1=row["final_pass_at_1"],
                passed=row["final_pass"],
                total=row["final_total"],
                counts=row["final_failure_counts"],
            )
        )
    lines.append("")
    lines.append("## Final-Epoch Task Rows")
    lines.append("")
    lines.append("| Variant | Task | Status | Category | Retrieval | Selected | Avg social |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: |")
    max_epoch_by_variant: dict[str, int] = {}
    for row in summary["variants"]:
        epochs = [int(item["epoch"]) for item in task_rows if item["variant"] == row["variant"]]
        if epochs:
            max_epoch_by_variant[row["variant"]] = max(epochs)
    for row in task_rows:
        if int(row["epoch"]) != max_epoch_by_variant.get(row["variant"]):
            continue
        lines.append(
            "| {variant} | {task_id} | {status} | {category} | {retrieval} | {selected} | {avg_social} |".format(
                variant=row["variant"],
                task_id=row["task_id"],
                status=row["status"],
                category=row["failure_category"],
                retrieval=row["retrieval_mode"] or "none",
                selected=row["selected_count"],
                avg_social=row["avg_social"] or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

