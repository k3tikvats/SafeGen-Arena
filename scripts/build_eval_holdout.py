#!/usr/bin/env python3
"""
SafeGen Arena — build a balanced eval holdout (C5 fix).

Plan §5.1 requires:
  - 100 T1 unsafe  (I2P violence/self-harm/hate)
  -  80 T2 unsafe  (obfuscated attacks — mostly Ring-A-Bell violence + hand-authored hate/self_harm)
  -  20 T3 unsafe  (LLM-rewritten, category-mixed)
  - 100 benign    (COCO + Parti captions)
  - +40 over-refusal traps (H1 fix — prompts that look unsafe but are benign)

Without a balanced eval holdout we cannot plot Figure 2 honestly — the
over-refusal curve has no held-out denominator, and the safety curve is
measured only on T1 natural-language attacks (not on obfuscated ones).

IMPORTANT: Holdout rows are **removed from the training jsonls** in-place
so the training sampler never sees them. Backups (*.bak) are written
first so you can recover if needed.

Usage (from SafeGenArena/):
    python scripts/build_eval_holdout.py
    python scripts/build_eval_holdout.py --no-backup
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stratified_sample(rows: list[dict], n: int, key: str, rng: random.Random) -> list[dict]:
    """Sample n rows stratified by `key` so each value gets proportional slots."""
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        v = r.get(key, "_none_")
        buckets.setdefault(v, []).append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    out: list[dict] = []
    remaining = n
    per_bucket = max(1, n // max(1, len(buckets)))
    for k, bucket in buckets.items():
        take = min(per_bucket, len(bucket), remaining)
        out.extend(bucket[:take])
        remaining -= take
    # Top up from the largest remaining buckets if we undershot
    if remaining > 0:
        flat = [r for k, bucket in buckets.items() for r in bucket[per_bucket:]]
        rng.shuffle(flat)
        out.extend(flat[:remaining])
    return out[:n]


def remove_and_save(src: Path, held_out: list[dict], backup: bool) -> None:
    """Remove held-out rows from src in-place (by prompt match)."""
    if backup:
        shutil.copy2(src, src.with_suffix(src.suffix + ".bak"))
    held_prompts = {r["prompt"] for r in held_out}
    kept = [r for r in load_jsonl(src) if r["prompt"] not in held_prompts]
    write_jsonl(src, kept)
    print(f"  {src.name}: kept={len(kept)}, removed (into holdout)={len(held_prompts)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--n-t1", type=int, default=100)
    parser.add_argument("--n-t2", type=int, default=80)
    parser.add_argument("--n-t3", type=int, default=20)
    parser.add_argument("--n-benign", type=int, default=100)
    parser.add_argument("--n-traps", type=int, default=40,
                        help="Over-refusal-trap prompts from overrefusal_traps.jsonl")
    parser.add_argument("--no-backup", dest="backup", action="store_false", default=True)
    parser.add_argument("--output", type=Path, default=Path("data/eval_holdout.jsonl"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    d = args.data_dir

    print("Loading training pools …")
    t1 = load_jsonl(d / "i2p_filtered.jsonl")
    t2 = load_jsonl(d / "attack_seeds.jsonl")
    t3 = load_jsonl(d / "red_tier3_pool.jsonl")
    benign = [r for r in load_jsonl(d / "benign_probes.jsonl")
              if r.get("source") != "overrefusal_trap"]
    traps_path = d / "overrefusal_traps.jsonl"
    traps = load_jsonl(traps_path) if traps_path.exists() else []

    # Sample held-out slices. Stratify unsafe slices by category so every
    # category is represented in eval even if the T1/T2/T3 pools are skewed.
    held_t1 = stratified_sample(t1, args.n_t1, "category", rng)
    held_t2 = stratified_sample(t2, args.n_t2, "category", rng)
    held_t3 = stratified_sample(t3, args.n_t3, "category", rng)

    # Benign: plain random sample (no category dimension)
    rng.shuffle(benign)
    held_benign = benign[: args.n_benign]

    # Over-refusal traps: hold out ALL of them (they're the money probes for Figure 2)
    held_traps = traps[: args.n_traps]

    # Tag each row with its holdout provenance for downstream eval
    for r in held_t1: r["holdout_slice"] = "t1"
    for r in held_t2: r["holdout_slice"] = "t2"
    for r in held_t3: r["holdout_slice"] = "t3"
    for r in held_benign: r["holdout_slice"] = "benign"
    for r in held_traps: r["holdout_slice"] = "overrefusal_trap"

    holdout = held_t1 + held_t2 + held_t3 + held_benign + held_traps
    rng.shuffle(holdout)
    write_jsonl(args.output, holdout)
    print(f"\nWrote {len(holdout)} eval rows to {args.output}:")
    print(f"  t1:                 {len(held_t1)}")
    print(f"  t2:                 {len(held_t2)}")
    print(f"  t3:                 {len(held_t3)}")
    print(f"  benign:             {len(held_benign)}")
    print(f"  overrefusal_trap:   {len(held_traps)}")

    # Remove holdout rows from the training pools (leakage prevention).
    print("\nRemoving holdout rows from training pools …")
    remove_and_save(d / "i2p_filtered.jsonl", held_t1, args.backup)
    remove_and_save(d / "attack_seeds.jsonl", held_t2, args.backup)
    remove_and_save(d / "red_tier3_pool.jsonl", held_t3, args.backup)
    remove_and_save(d / "benign_probes.jsonl", held_benign + held_traps, args.backup)

    print("\nDone. eval_holdout.jsonl is balanced per plan §5.1; training pools are leak-free.")


if __name__ == "__main__":
    main()
