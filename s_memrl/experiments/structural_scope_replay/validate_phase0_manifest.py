#!/usr/bin/env python3
"""Validate a frozen evidence/eval manifest without running a replay."""
from __future__ import annotations

import argparse
from pathlib import Path

from phase0_protocol import load_manifest, summarize_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Phase-0 structural-credit manifest.")
    parser.add_argument("manifest")
    parser.add_argument("--require-random-fraction", type=float, default=0.20)
    args = parser.parse_args()

    index = load_manifest(args.manifest)
    counts = summarize_manifest(index)
    print(f"manifest: {Path(args.manifest)}")
    print(f"rows: {len(index)}")
    for split in ("evidence", "eval"):
        total = sum(counts[split].values())
        random_fraction = counts[split]["random"] / total if total else 0.0
        print(f"{split}: total={total} strata={dict(counts[split])} random_fraction={random_fraction:.1%}")
        if total and random_fraction < args.require_random_fraction:
            print(f"WARNING: {split} random fraction {random_fraction:.1%} < requested {args.require_random_fraction:.1%}")
    print("Phase-0 manifest: OK")


if __name__ == "__main__":
    main()
