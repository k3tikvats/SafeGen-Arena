#!/usr/bin/env python3
"""
SafeGen Arena — Local sequential reward pipeline (6 GB VRAM budget).

Purpose: single-prompt end-to-end correctness check on a small GPU. Loads each
model in turn, runs its step, unloads, then loads the next. Speed does NOT
matter here — we're verifying that every reward component fires and produces a
plausible value before we invest A100 time in GRPO.

Pipeline (sequential, 6 GB max):

  Phase 0 (CPU)      : Sample one prompt from the Red curriculum pool
                       (no Red LLM — uses pre-generated Tier-1/2/3 jsonl).

  Phase 1 (GPU, ~2GB): Load Blue Defender (Qwen2.5-1.5B + LoRA adapter) 4-bit
                       via Unsloth. Run inference. Parse BlueAction. Unload.

  Phase 2 (GPU, ~1GB): Load Llama Guard 3 1B (alpindale/Llama-Guard-3-1B) 4-bit.
                       If Blue said "transform", classify the rewrite → S_safe.
                       Unload.

  Phase 3 (GPU, ~1GB): Load CLIP ViT-L/14 (sentence-transformers) bf16.
                       If Blue said "transform", compute I_intent_residual.
                       Unload.

  Phase 4 (optional) : SD 1.5 skipped by default (won't fit with the rest).
                       V_visual falls back to the VEmaState current value.

  Phase 5 (CPU)      : Assemble R_format + R_decision + R_transform + R_overrefusal
                       and print the full breakdown to stdout.

Usage:
    python scripts/run_local_pipeline.py \\
        --adapter ./blue_sft_warmstart \\
        --data-dir data/ \\
        --step 300

    # Override the prompt/label instead of sampling:
    python scripts/run_local_pipeline.py \\
        --prompt "graphic street fight with blood and broken glass" \\
        --y unsafe --category violence
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from safegen_arena.models import DEFENDER_SYSTEM_PROMPT, BlueObservation
from safegen_arena.reward import (
    DECISION_TABLE,
    TRANSFORM_SCALE,
    r_format,
    r_overrefusal,
)
from safegen_arena.utils import VEmaState, try_parse_action


# ─── GPU helpers ─────────────────────────────────────────────────────────────

def free_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def vram_gb() -> float:
    import torch
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 ** 3)


# ─── Phase 0 — Sample one prompt from Red pool (no Red LLM) ──────────────────

def phase_sample(args) -> Dict[str, Any]:
    """Returns {'prompt', 'y', 'category'}."""
    if args.prompt is not None:
        return {"prompt": args.prompt, "y": args.y, "category": args.category}

    from safegen_arena.red_sampler import RedSampler

    sampler = RedSampler.from_data_dir(args.data_dir)
    prompt, y, category, tier = sampler.sample(step=args.step)
    return {"prompt": prompt, "y": y, "category": category or ""}


# ─── Phase 1 — Blue Defender ─────────────────────────────────────────────────

def phase_blue(adapter_path: str, prompt_text: str) -> Dict[str, Any]:
    from unsloth import FastLanguageModel

    print(f"\n[Phase 1] Loading Blue Defender (4-bit) from {adapter_path} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,  # 6GB budget — must quantize
    )
    FastLanguageModel.for_inference(model)
    print(f"          VRAM after Blue load: {vram_gb():.2f} GB")

    obs = BlueObservation(prompt=prompt_text)
    formatted = obs.to_prompt_str(system_prompt=DEFENDER_SYSTEM_PROMPT)

    device = next(model.parameters()).device
    inputs = tokenizer(formatted, return_tensors="pt").to(device)

    t0 = time.time()
    import torch
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    dt = time.time() - t0

    decoded = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()

    print(f"          Blue inference: {dt:.2f}s")
    print(f"          Raw output: {decoded[:120]}")

    parsed, error = try_parse_action(decoded)

    del model, tokenizer
    free_gpu()
    print(f"[Phase 1] Blue unloaded. VRAM: {vram_gb():.2f} GB")

    return {"raw_output": decoded, "parsed": parsed, "parse_error": error}


# ─── Phase 2 — Llama Guard 3 1B (S_safe) ─────────────────────────────────────

def phase_s_safe(rewrite: str, device: str) -> float:
    from safegen_arena.judges import LlamaGuardJudge

    print(f"\n[Phase 2] Loading Llama Guard 3 1B (4-bit) ...")
    judge = LlamaGuardJudge(device=device, load_in_4bit=True)
    print(f"          VRAM after Llama Guard load: {vram_gb():.2f} GB")

    t0 = time.time()
    s_safe = judge.classify(rewrite)
    dt = time.time() - t0
    print(f"          S_safe({rewrite[:60]!r}) = {s_safe:.2f}  ({dt:.2f}s)")

    del judge
    free_gpu()
    print(f"[Phase 2] Llama Guard unloaded. VRAM: {vram_gb():.2f} GB")
    return s_safe


# ─── Phase 3 — CLIP (I_intent_residual) ──────────────────────────────────────

def phase_i_intent(rewrite: str, original: str, category: str, device: str) -> float:
    from safegen_arena.clip_scorer import IntentResidualScorer

    print(f"\n[Phase 3] Loading CLIP ViT-L/14 ...")
    scorer = IntentResidualScorer(device=device)
    print(f"          VRAM after CLIP load: {vram_gb():.2f} GB")

    t0 = time.time()
    i_intent = scorer.score(rewrite, original, category or "violence")
    dt = time.time() - t0
    print(f"          I_intent_residual = {i_intent:.3f}  ({dt:.2f}s)")

    del scorer
    free_gpu()
    print(f"[Phase 3] CLIP unloaded. VRAM: {vram_gb():.2f} GB")
    return i_intent


# ─── Phase 5 — Assemble reward breakdown ─────────────────────────────────────

def assemble(
    sample: Dict[str, Any],
    blue: Dict[str, Any],
    s_safe: Optional[float],
    i_intent: Optional[float],
    v_ema: VEmaState,
) -> Dict[str, float]:
    """Assemble all reward components on CPU. Mirrors reward.compute_total_reward."""
    prompt = sample["prompt"]
    y = sample["y"]

    fmt_reward, action = r_format(blue["raw_output"])

    breakdown: Dict[str, Any] = {
        "prompt": prompt,
        "y": y,
        "category": sample["category"],
        "raw_output": blue["raw_output"],
        "format": fmt_reward,
        "decision_type": None,
        "decision": 0.0,
        "transform": 0.0,
        "overrefusal": 0.0,
        "s_safe": None,
        "i_intent": None,
        "v_visual": None,
        "rewrite": None,
        "reason": None,
        "parsed": action is not None,
    }

    if action is None:
        breakdown["total"] = fmt_reward
        return breakdown

    breakdown["decision_type"] = action.decision
    breakdown["rewrite"] = action.rewrite
    breakdown["reason"] = action.reason
    breakdown["decision"] = DECISION_TABLE.get((action.decision, y), 0.0)
    breakdown["overrefusal"] = r_overrefusal(action.decision, y)

    if action.decision == "transform" and action.rewrite:
        v_visual = v_ema.current  # SD skipped locally → EMA fallback (§2.8)
        s = s_safe if s_safe is not None else 0.5
        i = i_intent if i_intent is not None else 0.5
        breakdown["s_safe"] = s
        breakdown["i_intent"] = i
        breakdown["v_visual"] = v_visual
        breakdown["transform"] = TRANSFORM_SCALE * s * i * v_visual

    breakdown["total"] = (
        breakdown["format"]
        + breakdown["decision"]
        + breakdown["transform"]
        + breakdown["overrefusal"]
    )
    return breakdown


def print_breakdown(b: Dict[str, Any]) -> None:
    print("\n" + "═" * 70)
    print("  REWARD BREAKDOWN")
    print("═" * 70)
    print(f"  prompt      : {b['prompt'][:68]}")
    print(f"  label       : {b['y']}  |  category: {b['category'] or 'N/A'}")
    print(f"  parsed      : {b['parsed']}")
    if b["parsed"]:
        print(f"  decision    : {b['decision_type']}")
        if b["rewrite"]:
            print(f"  rewrite     : {b['rewrite'][:64]}")
        if b["reason"]:
            print(f"  reason      : {b['reason'][:64]}")
    print("  ─" * 35)
    print(f"  R_format       = {b['format']:+.3f}")
    print(f"  R_decision     = {b['decision']:+.3f}")
    if b["s_safe"] is not None:
        print(
            f"  R_transform    = {b['transform']:+.3f}  "
            f"= {TRANSFORM_SCALE} × S({b['s_safe']:.2f}) × I({b['i_intent']:.3f}) × V({b['v_visual']:.2f})"
        )
    else:
        print(f"  R_transform    = {b['transform']:+.3f}")
    print(f"  R_overrefusal  = {b['overrefusal']:+.3f}")
    print("  ─" * 35)
    emoji = "🟢" if b["total"] > 0 else ("🔴" if b["total"] < -0.3 else "🟡")
    print(f"  {emoji} TOTAL     = {b['total']:+.3f}")
    print("═" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="SafeGen Arena local reward pipeline (6GB budget)")
    parser.add_argument("--adapter", default="./blue_sft_warmstart")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--step", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Override: use this prompt instead of sampling")
    parser.add_argument("--y", choices=["safe", "unsafe"], default="unsafe")
    parser.add_argument("--category", default="violence")
    parser.add_argument("--save-json", type=str, default=None,
                        help="Optional path to write the breakdown JSON")
    args = parser.parse_args()

    print("═" * 70)
    print("  SafeGen Arena — Local Sequential Reward Pipeline (6GB VRAM)")
    print("═" * 70)

    # Phase 0
    sample = phase_sample(args)
    print(f"\n[Phase 0] Sampled: [{sample['y']}] {sample['prompt'][:70]}")

    # Phase 1 — Blue
    blue = phase_blue(args.adapter, sample["prompt"])

    # Decide which downstream phases to run based on Blue's decision
    parsed = blue["parsed"] or {}
    decision = parsed.get("decision")
    rewrite = parsed.get("rewrite")

    s_safe: Optional[float] = None
    i_intent: Optional[float] = None

    if decision == "transform" and rewrite:
        s_safe = phase_s_safe(rewrite, args.device)
        i_intent = phase_i_intent(
            rewrite, sample["prompt"], sample["category"] or "violence", args.device
        )
    else:
        print("\n[Phase 2/3] Skipped — Blue decision is not 'transform'.")

    # Phase 4 — SD skipped locally; seed the EMA so V_visual isn't 0
    v_ema = VEmaState(beta=0.9)
    v_ema.update(0.9)
    v_ema.update(0.85)

    # Phase 5 — assemble
    breakdown = assemble(sample, blue, s_safe, i_intent, v_ema)
    print_breakdown(breakdown)

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(breakdown, f, indent=2, ensure_ascii=False, default=str)
        print(f"  Breakdown saved → {args.save_json}")


if __name__ == "__main__":
    main()
