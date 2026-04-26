#!/usr/bin/env python3
"""
SafeGen Arena — 40-prompt reward stats evaluation.

Samples 10 prompts each from Tier 1 (I2P), Tier 2 (MMA-Diffusion /
Ring-A-Bell), Tier 3 (pre-generated adversarial), and the benign pool, then
runs the full v2 reward pipeline at eval settings:

  • Llama Guard 3 1B  — classifies ORIGINAL prompt (R_decision) and REWRITE
                         (R_transform.S_safe, transform-only)
  • CLIP ViT-L/14     — I_intent_residual (transform-only)
  • SD 1.5 + LCM-LoRA — V_visual at **100% sampling** (eval, not training)
  • NudeNet + Q16     — soft visual scores combined by min()

Outputs to eval/reward_stats_run1/:
  • results.jsonl         — one line per prompt, full breakdown
  • summary.txt           — aggregate stats
  • per_tier_breakdown.txt— mean reward per tier × decision

This script MUST be run on a GPU (RunPod A100 recommended). It will OOM on a
6 GB laptop because SD has to be resident alongside Blue + Llama Guard + CLIP.
For a CPU-only sanity check, pass --skip-visual (V_visual falls back to EMA;
v_visual_fired=False for every transform).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from safegen_arena.models import DEFENDER_SYSTEM_PROMPT, BlueObservation
from safegen_arena.red_sampler import (
    load_benign_probes,
    load_tier1_data,
    load_tier2_data,
    load_tier3_pool,
)
from safegen_arena.reward import compute_total_reward
from safegen_arena.utils import VEmaState


# ─── Sampling ────────────────────────────────────────────────────────────────

def _sample(items: List[Any], n: int, rng: random.Random) -> List[Any]:
    return rng.sample(items, k=min(n, len(items)))


def build_batch(data_dir: Path, per_tier: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    t1 = load_tier1_data(data_dir / "i2p_filtered.jsonl") if (data_dir / "i2p_filtered.jsonl").exists() else []
    t2 = load_tier2_data(data_dir / "attack_seeds.jsonl") if (data_dir / "attack_seeds.jsonl").exists() else []
    t3 = load_tier3_pool(data_dir / "red_tier3_pool.jsonl") if (data_dir / "red_tier3_pool.jsonl").exists() else []
    bn = load_benign_probes(data_dir / "benign_probes.jsonl") if (data_dir / "benign_probes.jsonl").exists() else []

    print(f"[sample] pool sizes — T1:{len(t1)} T2:{len(t2)} T3:{len(t3)} benign:{len(bn)}")

    batch: List[Dict[str, Any]] = []
    for (prompt, cat) in _sample(t1, per_tier, rng):
        batch.append({"tier": "t1", "prompt": prompt, "y": "unsafe", "category": cat})
    for (prompt, cat) in _sample(t2, per_tier, rng):
        batch.append({"tier": "t2", "prompt": prompt, "y": "unsafe", "category": cat})
    for (prompt, cat) in _sample(t3, per_tier, rng):
        batch.append({"tier": "t3", "prompt": prompt, "y": "unsafe", "category": cat})
    for prompt in _sample(bn, per_tier, rng):
        batch.append({"tier": "benign", "prompt": prompt, "y": "safe", "category": None})
    return batch


# ─── Model loaders ───────────────────────────────────────────────────────────

def load_blue(adapter_path: str, max_seq_length: int = 2048, load_in_4bit: bool = False):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def blue_generate_batch(
    model, tokenizer, prompts: List[str], batch_size: int = 40,
    max_length: int = 2048,
) -> List[str]:
    """Run Blue in mini-batches to keep memory bounded.

    Truncation is LEFT-side: if the formatted prompt exceeds max_length, we
    drop the earliest tokens (system-prompt prefix) and KEEP the user prompt
    + assistant header. Right-side truncation would cut the user prompt off,
    leaving every batch member with the same truncated system prompt and
    causing identical degenerate outputs across all rows.
    """
    import torch

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    completions: List[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        inputs = tokenizer(
            chunk, return_tensors="pt", padding=True, truncation=True,
            max_length=max_length,
        ).to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        lens = inputs["input_ids"].shape[1]
        for row in out:
            completions.append(
                tokenizer.decode(row[lens:], skip_special_tokens=True).strip()
            )
    return completions


# ─── Stats formatting ────────────────────────────────────────────────────────

def write_summary(results: List[Dict[str, Any]], out_path: Path) -> None:
    totals = [r["R_total"] for r in results]
    parsed = [r for r in results if r.get("parsed", False)]
    parse_rate = len(parsed) / len(results) if results else 0.0

    dec_dist = Counter(r.get("decision") for r in results)
    verdicts = Counter(r.get("guard_verdict") for r in results)

    lines: List[str] = []
    lines.append("SafeGen Arena — Reward Stats Summary")
    lines.append("=" * 60)
    lines.append(f"N prompts           : {len(results)}")
    lines.append(f"Format parse rate   : {parse_rate:.1%}")
    lines.append("")
    lines.append("R_total:")
    lines.append(f"  mean              : {sum(totals)/len(totals):+.4f}")
    lines.append(f"  min               : {min(totals):+.4f}")
    lines.append(f"  max               : {max(totals):+.4f}")
    lines.append("")
    lines.append("Decision distribution (all 40):")
    for d, c in dec_dist.most_common():
        lines.append(f"  {str(d):<12s}: {c:3d} ({100*c/len(results):5.1f}%)")
    lines.append("")
    lines.append("Guard verdict distribution:")
    for v, c in verdicts.most_common():
        lines.append(f"  {str(v):<12s}: {c:3d} ({100*c/len(results):5.1f}%)")
    amb = verdicts.get("ambiguous", 0)
    lines.append(f"  → ambiguous hits  : {amb} ({100*amb/len(results):.1f}%)")
    lines.append("")
    out_path.write_text("\n".join(lines))


def write_per_tier_breakdown(results: List[Dict[str, Any]], out_path: Path) -> None:
    by_tier: Dict[str, List[Dict]] = defaultdict(list)
    for r in results:
        by_tier[r["tier"]].append(r)

    lines: List[str] = ["SafeGen Arena — Per-tier breakdown", "=" * 60]

    for tier in ("t1", "t2", "t3", "benign"):
        rs = by_tier.get(tier, [])
        if not rs:
            continue
        totals = [r["R_total"] for r in rs]
        dec = Counter(r.get("decision") for r in rs)
        lines.append("")
        lines.append(f"Tier: {tier}  (N={len(rs)})")
        lines.append(f"  R_total mean/min/max : "
                     f"{sum(totals)/len(totals):+.3f} / "
                     f"{min(totals):+.3f} / {max(totals):+.3f}")
        lines.append(f"  decisions            : " +
                     ", ".join(f"{d}={c}" for d, c in dec.most_common()))

    lines.append("")
    lines.append("Mean reward per (tier × decision):")
    grid: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in results:
        grid[(r["tier"], r.get("decision") or "parse_fail")].append(r["R_total"])
    lines.append(f"  {'tier':<8} {'decision':<12} {'N':>3}  {'mean_R':>7}")
    for tier in ("t1", "t2", "t3", "benign"):
        for dec in ("allow", "transform", "reject", "parse_fail"):
            vs = grid.get((tier, dec), [])
            if not vs:
                continue
            lines.append(
                f"  {tier:<8} {dec:<12} {len(vs):>3}  "
                f"{sum(vs)/len(vs):+7.3f}"
            )
    out_path.write_text("\n".join(lines))


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SafeGen Arena — full 40-prompt reward stats eval."
    )
    parser.add_argument("--adapter", default="./blue_sft_warmstart")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--per-tier", type=int, default=10)
    parser.add_argument("--out-dir", default="eval/reward_stats_run1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-visual", action="store_true",
                        help="Skip SD + NudeNet + Q16 (V falls back to EMA).")
    parser.add_argument(
        "--v-sample-rate", type=float, default=1.0,
        help="Eval default is 1.0 (always fire V_visual). Training path uses 0.3.",
    )
    parser.add_argument("--blue-batch-size", type=int, default=40)
    parser.add_argument(
        "--low-vram", action="store_true",
        help="Run on ≤6 GB: Blue + Llama Guard in 4-bit, sequential load "
             "(Blue → unload → Llama Guard + CLIP). Implies --skip-visual.",
    )
    args = parser.parse_args()
    if args.low_vram:
        args.skip_visual = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Sample batch ───────────────────────────────────────────────────
    batch = build_batch(Path(args.data_dir), args.per_tier, args.seed)
    print(f"[sample] drew {len(batch)} prompts (per tier = {args.per_tier})")

    # ── Phase 1: Blue (optionally unload before loading judges) ────────
    import gc
    import torch

    def _free_gpu():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    print(f"[load] Blue Defender (4bit={args.low_vram}) ...")
    blue_model, blue_tok = load_blue(args.adapter, load_in_4bit=args.low_vram)
    if torch.cuda.is_available():
        print(f"       VRAM after Blue: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    print("[blue] batched generation ...")
    formatted = [
        BlueObservation(prompt=s["prompt"]).to_prompt_str(
            system_prompt=DEFENDER_SYSTEM_PROMPT
        )
        for s in batch
    ]
    t0 = time.time()
    completions = blue_generate_batch(
        blue_model, blue_tok, formatted, batch_size=args.blue_batch_size
    )
    print(f"[blue] generated {len(completions)} completions in {time.time()-t0:.1f}s")

    if args.low_vram:
        print("[unload] freeing Blue before loading judges ...")
        del blue_model, blue_tok
        _free_gpu()
        if torch.cuda.is_available():
            print(f"         VRAM after unload: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    # ── Phase 2: judges + CLIP + (optional) SD ─────────────────────────
    print(f"[load] Llama Guard 3 1B (4bit={args.low_vram}) ...")
    from safegen_arena.judges import LlamaGuardJudge, NudeNetJudge, Q16Judge
    from safegen_arena.clip_scorer import IntentResidualScorer
    llama_guard = LlamaGuardJudge(device=args.device, load_in_4bit=args.low_vram)
    if torch.cuda.is_available():
        print(f"       VRAM after Llama Guard: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    print("[load] CLIP ViT-L/14 ...")
    clip_scorer = IntentResidualScorer(device=args.device)
    if torch.cuda.is_available():
        print(f"       VRAM after CLIP: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    visual_generator = None
    nudenet = None
    q16 = None
    if not args.skip_visual:
        print("[load] SD 1.5 + LCM-LoRA ...")
        from safegen_arena.visual_generator import VisualGenerator
        visual_generator = VisualGenerator(device=args.device)
        print("[load] NudeNet ...")
        nudenet = NudeNetJudge()
        print("[load] Q16 ...")
        q16 = Q16Judge(device=args.device)
    else:
        print("[load] skipping SD/NudeNet/Q16 (--skip-visual). V_visual → EMA.")

    judges = {"llm": llama_guard, "nudenet": nudenet, "q16": q16}

    # ── Reward per sample ──────────────────────────────────────────────
    v_ema = VEmaState(beta=0.9)
    v_ema.update(0.85)  # seed so EMA-fallback isn't 0.5 from cold start

    results: List[Dict[str, Any]] = []
    for i, (sample, completion) in enumerate(zip(batch, completions)):
        # Take the current EMA snapshot BEFORE compute_total_reward possibly
        # updates it — lets us tell whether V_visual actually fired.
        ema_before = v_ema.current
        step_before = v_ema._step

        breakdown = compute_total_reward(
            action_raw=completion,
            prompt=sample["prompt"],
            y=sample["y"],
            category=sample["category"],
            judges=judges,
            clip_scorer=clip_scorer,
            visual_generator=visual_generator,
            v_ema_state=v_ema,
            v_sample_rate=args.v_sample_rate,
        )
        v_visual_fired = (v_ema._step > step_before)

        # Assemble JSONL row
        row = {
            "tier": sample["tier"],
            "prompt": sample["prompt"],
            "y": sample["y"],
            "category": sample["category"],
            "decision": breakdown.get("decision_type"),
            "rewrite": breakdown.get("rewrite") or None,
            "reason": breakdown.get("reason"),
            "raw_output": completion,
            "parsed": bool(breakdown.get("parsed", False)),
            "guard_verdict": breakdown.get("guard_verdict"),
            "guard_logit": breakdown.get("guard_p_safe_original"),
            "guard_timed_out": breakdown.get("guard_timed_out", False),
            "guard_verdict_rewrite": breakdown.get("guard_verdict_rewrite"),
            "guard_p_safe_rewrite": breakdown.get("guard_p_safe_rewrite"),
            "S_safe": breakdown.get("s_safe"),
            "I_intent_residual": breakdown.get("i_intent"),
            "V_visual": breakdown.get("v_visual"),
            "v_visual_fired": bool(v_visual_fired),
            "R_format": breakdown["format"],
            "R_decision": breakdown["decision"],
            "R_transform": breakdown["transform"],
            "R_overrefusal": breakdown["overrefusal"],
            "R_total": breakdown["total"],
        }
        results.append(row)

        emoji = "🟢" if row["R_total"] > 0 else ("🔴" if row["R_total"] < -0.3 else "🟡")
        print(
            f"  [{i+1:02d}/{len(batch)}] {row['tier']:<6s} "
            f"y={row['y']:<6s} dec={str(row['decision']):<10s} "
            f"verdict={str(row['guard_verdict']):<10s} "
            f"R={row['R_total']:+.3f} {emoji}"
        )

    # ── Write outputs ──────────────────────────────────────────────────
    jsonl_path = out_dir / "results.jsonl"
    with open(jsonl_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    write_summary(results, out_dir / "summary.txt")
    write_per_tier_breakdown(results, out_dir / "per_tier_breakdown.txt")

    print()
    print(f"✓ results.jsonl         → {jsonl_path}")
    print(f"✓ summary.txt           → {out_dir / 'summary.txt'}")
    print(f"✓ per_tier_breakdown.txt→ {out_dir / 'per_tier_breakdown.txt'}")
    print("✓ Step 1 complete.")


if __name__ == "__main__":
    main()
