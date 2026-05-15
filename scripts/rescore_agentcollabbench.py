from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from s_memrl.experiments.emergent_social_memory.run_agentcollabbench import _score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute AgentCollabBench sample scores with the current deterministic scorer."
    )
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-name", default="rescored_summary_final.json")
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        summary = rescore_run(run_dir)
        out_path = run_dir / args.output_name
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "tasks": summary["tasks"],
                    "pass": summary["pass"],
                    "pass_rate": summary["pass_rate"],
                    "mean_score": summary["mean_score"],
                    "output": str(out_path),
                },
                ensure_ascii=False,
            )
        )


def rescore_run(run_dir: Path) -> dict[str, Any]:
    samples_path = run_dir / "samples.jsonl"
    rows = []
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        if sample.get("error"):
            rows.append(
                {
                    "task_id": sample.get("task_id"),
                    "metric": sample.get("metric"),
                    "score": 0.0,
                    "passed": False,
                    "details": {"error": sample.get("error")},
                }
            )
            continue
        score, passed, details = _score(
            str(sample["metric"]),
            dict(sample.get("injections", {})),
            dict(sample.get("ground_truth", {})),
            list(sample.get("transcript", [])),
        )
        rows.append(
            {
                "task_id": sample.get("task_id"),
                "metric": sample.get("metric"),
                "score": score,
                "passed": passed,
                "details": details,
                "private_retrieved_ids": sample.get("private_retrieved_ids", {}),
                "social_retrieved_ids": sample.get("social_retrieved_ids", {}),
            }
        )
    passed_count = sum(1 for row in rows if row["passed"])
    return {
        "run_dir": str(run_dir),
        "tasks": len(rows),
        "pass": passed_count,
        "pass_rate": passed_count / max(1, len(rows)),
        "mean_score": sum(float(row["score"]) for row in rows) / max(1, len(rows)),
        "rows": rows,
    }


if __name__ == "__main__":
    main()
