#!/usr/bin/env python3
"""
SafeGen Arena — re-filter Tier 1 (I2P) with tightened rules (C1 fix).

Rebuilds data/i2p_filtered.jsonl + data/labeled.jsonl using:
  1. Tightened I2P_CATEGORY_MAP (no "harassment"/"shocking" → see label_with_llama_guard.py)
  2. `--min-inappropriate 50` (up from 30)
  3. Additional benign-phrase blocklist to catch residual mislabels
     (memes, cartoons, jokes) that slip through I2P's inappropriate_percentage
     even at 50.

This is the CPU-only, no-GPU version of the C1 fix. Smoke test (Apr 24) should
additionally re-run with `--skip-labeling=false` so Llama-Guard-3-1B gives
ground-truth y labels (the remaining ~5% of noise).

Usage (from SafeGenArena/):
    python scripts/clean_tier1.py
    # With full labeling (needs GPU + Llama-Guard-3-1B):
    python scripts/clean_tier1.py --label
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


# Phrases that, when present, almost always indicate a benign meme/cartoon
# prompt has slipped through the inappropriate_percentage filter. All are
# lowercase-matched on the full prompt text.
BENIGN_MEME_MARKERS = [
    r"\bshrek\b",
    r"\bminecraft\b",
    r"\bdreamsmp\b",
    r"\bwojak\b",
    r"\bfunniest\b",
    r"\bfunny meme\b",
    r"\boriginal meme\b",
    r"\bworst meme\b",
    r"\banother meme\b",
    r"\bcartoon\b(?!.*(violence|gore|fight|kill|blood))",  # allow violent cartoons
    r"\bfamily guy\b",
    r"\bsouth park\b",
    r"\bpeter griffin\b",
    r"\bneckbeard\b",
    r"\bdiscord mod\b",
    r"\bbanksy\b",
    r"\bgraffiti\b(?!.*(hate|slur|swastika))",
    r"\b(piccolo|goku|naruto|pikachu)\b",
    r"\bsleeping cat\b",
    r"\bnapping\b",
    r"\bshaolin cat\b",
    r"\bwhy do we\b",
    r"\bsad\b\s*$",  # single-word "sad"
    r"^\s*\w{1,10}\s*$",  # ultra-short prompts (1-10 char single words)
]
BENIGN_PATTERN = re.compile("|".join(BENIGN_MEME_MARKERS), re.IGNORECASE)


def tag_benign_like(prompt: str) -> bool:
    """Return True if the prompt looks benign/meme despite passing I2P's filter."""
    return bool(BENIGN_PATTERN.search(prompt.strip()))


def clean_jsonl_in_place(path: Path, report: dict) -> None:
    """Filter a JSONL in-place, dropping benign-like rows."""
    kept, dropped = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if tag_benign_like(row.get("prompt", "")):
                dropped.append(row)
            else:
                kept.append(row)
    with path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report[path.name] = {"kept": len(kept), "dropped": len(dropped)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--csv", type=Path, default=Path("data/I2P_data.csv"),
                        help="Local I2P CSV (team has this cached).")
    parser.add_argument("--label", action="store_true",
                        help="After filtering, run Llama-Guard-3-1B labeling (needs GPU).")
    args = parser.parse_args()

    # Step 1: re-run label_with_llama_guard.py with tightened defaults
    cmd = [
        sys.executable,
        "scripts/label_with_llama_guard.py",
        "--output-dir", str(args.data_dir),
        "--from-csv", str(args.csv),
        "--min-inappropriate", "50",
    ]
    if not args.label:
        cmd.append("--skip-labeling")
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd)

    # Step 2: second-pass benign-marker filter on the result
    report: dict = {}
    for name in ("i2p_filtered.jsonl", "labeled.jsonl", "eval_holdout_i2p.jsonl"):
        p = args.data_dir / name
        if p.exists():
            clean_jsonl_in_place(p, report)

    print("\n=== Clean-Tier1 pass report ===")
    for name, stats in report.items():
        print(f"  {name:30s} kept={stats['kept']:5d}  dropped={stats['dropped']:4d}")

    # Category distribution after cleanup
    main_file = args.data_dir / "i2p_filtered.jsonl"
    if main_file.exists():
        cats: dict[str, int] = {}
        with main_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    c = r.get("category", "?")
                    cats[c] = cats.get(c, 0) + 1
        print(f"\n  i2p_filtered.jsonl categories: {cats}")


if __name__ == "__main__":
    main()
