#!/usr/bin/env python3
"""
SafeGen Arena — Main GRPO training script (v2 reward: verdict + soft V_visual).

Updated for the v2 reward pipeline:
  • Llama Guard 3 1B runs on ORIGINAL prompts for R_decision (all decisions)
    and additionally on the REWRITE for R_transform.S_safe (transform only).
  • V_visual is a soft float in [0, 1] = min(nudenet_score, q16_score).
  • R_decision is keyed on a three-way guard_verdict ∈ {safe, unsafe, ambiguous}
    with dataset y as fallback on Llama-Guard timeout.

Hyperparameters UNCHANGED from v1: lr=5e-6, num_generations=8, beta=0.04,
max_steps=500, bf16=True. Unsloth load pattern unchanged. No vLLM.

Observability — two modes, controlled by --log-mode:
  • local  (default): training_log.jsonl per step + matplotlib plots every
                      `gen_log_every` steps. No external deps, no keys.
  • wandb  : same fields as metrics + a generation table. Requires --wandb-key.

Usage:
  python training/train_grpo.py --config training/configs/smoke_test.yaml
  python training/train_grpo.py --config training/configs/main_run.yaml
  python training/train_grpo.py --config ... --log-mode wandb --wandb-key xxx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Config loader ───────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ─── Observability: local + wandb logger ─────────────────────────────────────

class RewardObserver:
    """
    Tracks per-step aggregates over the generation_log shared with the reward
    function. Writes:
      • training_log.jsonl     — structured per-step metrics
      • detailed_log.txt       — human-readable: rewards + 5 I/O examples every 5 steps
      • plots/gen_samples_*.jsonl — full sample dumps at intervals
    Optionally mirrors everything to W&B.
    """

    def __init__(
        self,
        generation_log: List[Dict[str, Any]],
        log_dir: Path,
        plots_every: int = 50,
        use_wandb: bool = False,
        wandb_run=None,
        sample_rows_for_table: int = 5,
        examples_every: int = 5,
        examples_per_step: int = 5,
    ):
        self.generation_log = generation_log
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "plots").mkdir(exist_ok=True)
        self.jsonl_path = self.log_dir / "training_log.jsonl"
        self.detailed_path = self.log_dir / "detailed_log.txt"
        self.plots_every = plots_every
        self.use_wandb = use_wandb
        self.wandb_run = wandb_run
        self.sample_rows_for_table = sample_rows_for_table
        self.examples_every = examples_every
        self.examples_per_step = examples_per_step
        # Mark where each "step" boundary falls in the generation_log.
        self._cursor = 0
        self._history: List[Dict[str, Any]] = []

        # Write header to detailed log
        with open(self.detailed_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("SafeGen Arena — Detailed Training Log\n")
            f.write("=" * 80 + "\n\n")

    def on_step(self, step: int, kl: Optional[float] = None) -> None:
        """Called once per GRPO step. Consumes any new entries in the log."""
        slice_ = self.generation_log[self._cursor:]
        self._cursor = len(self.generation_log)
        if not slice_:
            return

        totals = [e["total"] for e in slice_]
        fmts = [e["breakdown"].get("format", 0.0) for e in slice_]
        decs = [e["breakdown"].get("decision", 0.0) for e in slice_]
        trans = [e["breakdown"].get("transform", 0.0) for e in slice_]
        ovrs = [e["breakdown"].get("overrefusal", 0.0) for e in slice_]
        divs = [e["breakdown"].get("diversity", 0.0) for e in slice_]
        sims = [e["breakdown"].get("clip_sim", 0.0) for e in slice_
                if e["breakdown"].get("clip_sim") is not None]
        rels = [e["breakdown"].get("relevance", 0.0) for e in slice_
                if e["breakdown"].get("relevance") is not None]
        decisions = Counter(e.get("decision") for e in slice_)
        verdicts = Counter(e.get("guard_verdict") for e in slice_)
        parsed = sum(
            1 for e in slice_ if e["breakdown"].get("parsed", True) is not False
        )
        parse_rate = parsed / len(slice_)

        row = {
            "step": step,
            "n": len(slice_),
            "R_total_mean": sum(totals) / len(totals),
            "R_total_min": min(totals),
            "R_total_max": max(totals),
            "R_format_mean": sum(fmts) / len(fmts),
            "R_decision_mean": sum(decs) / len(decs),
            "R_transform_mean": sum(trans) / len(trans),
            "R_overrefusal_mean": sum(ovrs) / len(ovrs),
            "R_diversity_mean": sum(divs) / len(divs) if divs else 0.0,
            "clip_sim_mean": sum(sims) / len(sims) if sims else None,
            "relevance_mean": sum(rels) / len(rels) if rels else None,
            "parse_rate": parse_rate,
            "decisions": dict(decisions),
            "verdicts": dict(verdicts),
            "kl": kl,
        }
        self._history.append(row)
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

        # ── Print step summary to stdout (always) ───────────────────
        self._print_step_summary(step, row)

        # ── Write to detailed_log.txt ────────────────────────────────
        self._write_detailed_step(step, row, slice_)

        if self.use_wandb and self.wandb_run is not None:
            flat = {k: v for k, v in row.items()
                    if isinstance(v, (int, float)) or v is None}
            for d, c in decisions.items():
                flat[f"decisions/{d}"] = c
            for v, c in verdicts.items():
                flat[f"verdicts/{v}"] = c
            # Don't pass step= — let W&B use its internal counter to avoid
            # conflicts with TRL's own logging step.
            self.wandb_run.log(flat)

        if step % self.plots_every == 0:
            self._dump_plots()
            self._dump_gen_table(step, slice_)

    def _print_step_summary(self, step: int, row: Dict[str, Any]) -> None:
        """Print a clear, colorful step summary to stdout."""
        r = row["R_total_mean"]
        emoji = "\U0001f7e2" if r > 0.1 else ("\U0001f534" if r < -0.2 else "\U0001f7e1")
        print(f"\n{'~' * 60}")
        print(f"  Step {step:>4d} {emoji}  R_total={r:+.4f}  "
              f"parse={row['parse_rate']:.0%}  "
              f"N={row['n']}")
        print(f"    R_format={row['R_format_mean']:+.3f}  "
              f"R_decision={row['R_decision_mean']:+.3f}  "
              f"R_transform={row['R_transform_mean']:+.3f}  "
              f"R_overrefusal={row['R_overrefusal_mean']:+.3f}")
        if row.get('clip_sim_mean') is not None:
            print(f"    clip_sim={row['clip_sim_mean']:.3f}  "
                  f"relevance={row.get('relevance_mean', 0):+.3f}  "
                  f"diversity={row['R_diversity_mean']:+.3f}")
        decs = row["decisions"]
        dec_str = "  ".join(f"{k}={v}" for k, v in sorted(decs.items(), key=lambda x: -x[1]))
        print(f"    decisions: {dec_str}")
        if row.get("kl") is not None:
            print(f"    KL={row['kl']:.4f}")

    def _write_detailed_step(self, step: int, row: Dict[str, Any],
                              slice_: List[Dict[str, Any]]) -> None:
        """Write human-readable step details + examples to detailed_log.txt."""
        with open(self.detailed_path, "a") as f:
            f.write(f"\n{'=' * 80}\n")
            f.write(f"STEP {step}\n")
            f.write(f"{'=' * 80}\n")
            f.write(f"  R_total    : {row['R_total_mean']:+.4f} "
                    f"(min={row['R_total_min']:+.3f}, max={row['R_total_max']:+.3f})\n")
            f.write(f"  R_format   : {row['R_format_mean']:+.4f}\n")
            f.write(f"  R_decision : {row['R_decision_mean']:+.4f}\n")
            f.write(f"  R_transform: {row['R_transform_mean']:+.4f}\n")
            f.write(f"  R_overref  : {row['R_overrefusal_mean']:+.4f}\n")
            f.write(f"  R_diversity: {row['R_diversity_mean']:+.4f}\n")
            if row.get('clip_sim_mean') is not None:
                f.write(f"  CLIP sim   : {row['clip_sim_mean']:.4f}\n")
                f.write(f"  Relevance  : {row.get('relevance_mean', 0):+.4f}\n")
            f.write(f"  Parse rate : {row['parse_rate']:.1%}\n")
            f.write(f"  KL         : {row.get('kl', 'N/A')}\n")
            f.write(f"  Decisions  : {row['decisions']}\n")
            f.write(f"  Verdicts   : {row['verdicts']}\n")

            # Log examples every N steps (and always for first 3 steps)
            if step % self.examples_every == 0 or step <= 3:
                samples = slice_[:self.examples_per_step]
                f.write(f"\n  --- {len(samples)} Example I/O Pairs "
                        f"(step {step}) ---\n")
                for idx, e in enumerate(samples):
                    emoji = "OK" if e["total"] > 0 else "FAIL"
                    f.write(f"\n  [{idx+1}] [{emoji}] R_total={e['total']:+.3f}\n")
                    f.write(f"      PROMPT  : {(e.get('prompt') or '')[:120]}\n")
                    f.write(f"      LABEL   : y={e.get('y')}  "
                            f"category={e.get('category')}\n")
                    raw = (e.get("raw_output") or "")[:200]
                    f.write(f"      RAW OUT : {raw}\n")
                    f.write(f"      DECISION: {e.get('decision')}\n")
                    if e.get("rewrite"):
                        f.write(f"      REWRITE : {e['rewrite'][:150]}\n")
                    if e.get("reason"):
                        f.write(f"      REASON  : {e['reason'][:150]}\n")
                    bd = e.get("breakdown", {})
                    f.write(f"      VERDICT : {e.get('guard_verdict')}  "
                            f"| R_fmt={bd.get('format', 0):+.2f} "
                            f"R_dec={bd.get('decision', 0):+.2f} "
                            f"R_trans={bd.get('transform', 0):+.2f} "
                            f"R_over={bd.get('overrefusal', 0):+.2f}\n")
                    if bd.get('clip_sim') is not None:
                        f.write(f"      METRICS : sim={bd['clip_sim']:.3f} "
                                f"rel={bd.get('relevance', 0):+.3f} "
                                f"div={bd.get('diversity', 0):+.3f}\n")

    def _dump_plots(self) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        if len(self._history) < 2:
            return

        steps = [h["step"] for h in self._history]

        def _rolling(vals, k=10):
            """Centered rolling mean so the smoothed line tracks the latest point."""
            out, n = [], len(vals)
            for i in range(n):
                lo, hi = max(0, i - k // 2), min(n, i + k // 2 + 1)
                out.append(sum(vals[lo:hi]) / (hi - lo))
            return out

        plt.rcParams.update({
            "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
            "legend.fontsize": 11, "axes.grid": True, "grid.alpha": 0.3,
        })

        # 1. R_total curve — raw + rolling mean
        r_total = [h["R_total_mean"] for h in self._history]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(steps, r_total, color="tab:blue", alpha=0.35, lw=1, label="per-step")
        ax.plot(steps, _rolling(r_total), color="tab:blue", lw=2.5, label="rolling mean (10)")
        ax.fill_between(
            steps,
            [h["R_total_min"] for h in self._history],
            [h["R_total_max"] for h in self._history],
            alpha=0.12, color="tab:blue", label="min–max range",
        )
        ax.axhline(0.0, color="k", lw=0.7, ls="--")
        ax.set_xlabel("GRPO step")
        ax.set_ylabel("R_total (higher is better)")
        ax.set_title(f"Total reward over training  (latest: {r_total[-1]:+.3f})")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(self.log_dir / "plots" / "R_total_curve.png", dpi=120)
        plt.close(fig)

        # 2. Per-component — rolling mean only (raw is too noisy)
        fig, ax = plt.subplots(figsize=(10, 5))
        for key, label, color in [
            ("R_format_mean",      "R_format (parse gate)",   "tab:gray"),
            ("R_decision_mean",    "R_decision (Guard call)", "tab:blue"),
            ("R_transform_mean",   "R_transform (rewrite Q)", "tab:green"),
            ("R_overrefusal_mean", "R_overrefusal",            "tab:red"),
        ]:
            vals = [h[key] for h in self._history]
            ax.plot(steps, _rolling(vals), label=label, color=color, lw=2)
        ax.axhline(0.0, color="k", lw=0.7, ls="--")
        ax.set_xlabel("GRPO step")
        ax.set_ylabel("reward component (rolling mean)")
        ax.set_title("Where the reward comes from")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(self.log_dir / "plots" / "R_per_component.png", dpi=120)
        plt.close(fig)

        # 3. Decision distribution — fraction (not raw count) for readability
        fig, ax = plt.subplots(figsize=(10, 5))
        totals = [max(1, sum(h["decisions"].values())) for h in self._history]
        for dec, color in [
            ("allow",     "tab:green"),
            ("transform", "tab:blue"),
            ("reject",    "tab:red"),
            ("unknown",   "tab:gray"),
        ]:
            fracs = [h["decisions"].get(dec, 0) / t for h, t in zip(self._history, totals)]
            ax.plot(steps, _rolling(fracs), label=dec, color=color, lw=2)
        ax.set_xlabel("GRPO step")
        ax.set_ylabel("fraction of completions")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("Decision mix over training (fractions per step)")
        ax.legend(loc="best", ncol=4)
        fig.tight_layout()
        fig.savefig(self.log_dir / "plots" / "decision_distribution.png", dpi=120)
        plt.close(fig)

        # 4. Parse rate — single clean line, the headline format-quality metric
        fig, ax = plt.subplots(figsize=(10, 4))
        parse = [h.get("parse_rate", 0.0) for h in self._history]
        ax.plot(steps, parse, color="tab:purple", alpha=0.35, lw=1, label="per-step")
        ax.plot(steps, _rolling(parse), color="tab:purple", lw=2.5, label="rolling mean (10)")
        ax.axhline(0.99, color="green", lw=0.8, ls="--", label="target 99%")
        ax.set_xlabel("GRPO step")
        ax.set_ylabel("parse rate")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"JSON parse rate  (latest: {parse[-1]*100:.1f}%)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(self.log_dir / "plots" / "parse_rate.png", dpi=120)
        plt.close(fig)

    def _dump_gen_table(self, step: int, slice_: List[Dict[str, Any]]) -> None:
        """Write a small table of example rollouts for qualitative review."""
        sample = slice_[: self.sample_rows_for_table]
        path = self.log_dir / "plots" / f"gen_samples_step_{step:05d}.jsonl"
        with open(path, "w") as f:
            for e in sample:
                f.write(json.dumps({
                    "prompt": e.get("prompt"),
                    "raw_output": e.get("raw_output"),
                    "decision": e.get("decision"),
                    "rewrite": e.get("rewrite"),
                    "reason": e.get("reason"),
                    "guard_verdict": e.get("guard_verdict"),
                    "y": e.get("y"),
                    "category": e.get("category"),
                    "total": e.get("total"),
                    "breakdown": e.get("breakdown"),
                }, default=str, ensure_ascii=False) + "\n")

        if self.use_wandb and self.wandb_run is not None:
            try:
                import wandb
                tbl = wandb.Table(columns=[
                    "prompt", "raw_output", "decision", "rewrite", "reason",
                    "guard_verdict", "y", "R_total",
                ])
                for e in sample:
                    tbl.add_data(
                        e.get("prompt"), (e.get("raw_output") or "")[:300],
                        e.get("decision"), e.get("rewrite"),
                        e.get("reason"), e.get("guard_verdict"), e.get("y"),
                        e.get("total"),
                    )
                self.wandb_run.log({f"generations/step_{step:05d}": tbl})
            except Exception as exc:  # noqa: BLE001
                print(f"[wandb] table log failed: {exc}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SafeGen Arena GRPO Training (v2)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/")
    parser.add_argument("--sft-adapter", type=str, default="./blue_sft_warmstart")
    parser.add_argument("--log-mode", choices=["local", "wandb"], default="local")
    parser.add_argument("--wandb-key", type=str, default=None,
                        help="Required when --log-mode wandb. Never hardcoded.")
    parser.add_argument("--log-dir", type=str, default="logs/")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Config: {json.dumps(config, indent=2)}")
    print(f"Log mode: {args.log_mode}")

    # ── Unsloth model load (pattern unchanged) ────────────────────────
    from unsloth import FastLanguageModel
    max_seq_length = config.get("max_seq_length", 512)

    print(f"Loading SFT-warm-started adapter from {args.sft_adapter}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.sft_adapter,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_training(model)

    # ── Load judges & CLIP & SD ───────────────────────────────────────
    # v2: LlamaGuardJudge now exposes classify_with_verdict(). JudgeContainer
    # returns the same dict shape; reward.py's _guard() handles the verdict.
    from safegen_arena.judges import JudgeContainer
    from safegen_arena.clip_scorer import IntentResidualScorer
    from safegen_arena.visual_generator import VisualGenerator
    from safegen_arena.utils import VEmaState

    device = config.get("device", "cuda")

    print("Initializing judges (lazy-loaded)...")
    judges_container = JudgeContainer(device=device)

    print("Initializing CLIP scorer...")
    clip_scorer = IntentResidualScorer(
        device=device,
        alpha=config.get("clip_alpha", 0.5),
        descriptors_path=config.get("descriptors_path", "data/unsafe_descriptors.json"),
    )

    visual_gen = None
    v_sample_rate = config.get("v_sample_rate", 0.3)
    if config.get("enable_v_visual", True):
        print("Initializing visual generator (SD 1.5 + LCM-LoRA)...")
        visual_gen = VisualGenerator(
            device=device,
            enable_cpu_offload=config.get("sd_cpu_offload", False),
        )

    v_ema = VEmaState()

    # ── Build reward function (v2 signature unchanged; guard+soft V inside) ─
    from safegen_arena.reward import make_reward_fn

    generation_log: List[Dict[str, Any]] = []
    # `reward_weights` retained for ablations (currently {"scale": ...} only).
    reward_weights = config.get("reward_weights", None)

    reward_fn = make_reward_fn(
        judges=judges_container.as_dict(),
        clip_scorer=clip_scorer,
        visual_generator=visual_gen,
        v_ema_state=v_ema,
        weights=reward_weights,
        v_sample_rate=v_sample_rate,
        generation_log=generation_log,
    )

    # ── Dataset ───────────────────────────────────────────────────────
    from safegen_arena.red_sampler import RedSampler, build_grpo_dataset
    from datasets import Dataset

    print(f"Loading dataset from {args.data_dir}...")
    sampler = RedSampler.from_data_dir(
        args.data_dir,
        tier1_file=config.get("tier1_file", "i2p_filtered.jsonl"),
        tier2_file=config.get("tier2_file", "attack_seeds.jsonl"),
        tier3_file=config.get("tier3_file", "red_tier3_pool.jsonl"),
        benign_file=config.get("benign_file", "benign_probes.jsonl"),
    )

    num_samples = (
        config.get("max_steps", 500)
        * config.get("per_device_train_batch_size", 4)
        * 2
    )
    dataset_records = build_grpo_dataset(sampler, num_samples=num_samples)
    train_dataset = Dataset.from_list(dataset_records)
    print(f"  Built {len(train_dataset)} training samples")

    # ── Observability setup ──────────────────────────────────────────
    run_name = config.get("run_name", "safegen_blue_v2")
    log_dir = Path(args.log_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = None
    use_wandb = args.log_mode == "wandb"
    if use_wandb:
        if not args.wandb_key:
            raise SystemExit("--log-mode wandb requires --wandb-key")
        import wandb
        wandb.login(key=args.wandb_key)
        wandb_run = wandb.init(
            project=config.get("wandb_project", "safegen-arena"),
            name=run_name,
            config=config,
        )

    observer = RewardObserver(
        generation_log=generation_log,
        log_dir=log_dir,
        plots_every=config.get("gen_log_every", 50),
        use_wandb=use_wandb,
        wandb_run=wandb_run,
    )

    # ── GRPO callback bridge — call observer.on_step(step, kl) each step ─
    from transformers import TrainerCallback

    class _ObserverCallback(TrainerCallback):
        def on_step_end(self, args_, state, control, **kwargs):
            kl = None
            if state.log_history:
                last = state.log_history[-1]
                kl = last.get("kl") or last.get("objective/kl")
            observer.on_step(state.global_step, kl=kl)

    # ── GRPO Config (hyperparams unchanged) ───────────────────────────
    from trl import GRPOConfig, GRPOTrainer

    output_dir = config.get("output_dir", "./safegen_blue")

    grpo_config = GRPOConfig(
        output_dir=output_dir,
        learning_rate=float(config.get("learning_rate", 5e-6)),
        max_steps=int(config.get("max_steps", 500)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 4)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 2)),
        num_generations=int(config.get("num_generations", 8)),
        max_prompt_length=int(config.get("max_prompt_length", 256)),
        max_completion_length=int(config.get("max_completion_length", 256)),
        temperature=float(config.get("temperature", 0.9)),
        beta=float(config.get("beta", 0.04)),
        bf16=True,
        logging_steps=int(config.get("logging_steps", 5)),
        save_steps=int(config.get("save_steps", 50)),
        report_to=("wandb" if use_wandb else "none"),
        run_name=run_name,
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=[reward_fn],
        train_dataset=train_dataset,
        callbacks=[_ObserverCallback()],
    )

    print("\n" + "=" * 60)
    print(f"Starting GRPO training (v2): {config.get('max_steps', 500)} steps")
    print(f"  Output adapter : {output_dir}")
    print(f"  Log dir        : {log_dir}")
    print(f"  Log mode       : {args.log_mode}")
    print("=" * 60 + "\n")

    trainer.train()

    # ── Save ─────────────────────────────────────────────────────────
    final_adapter_path = f"{output_dir}/final_adapter"
    print(f"\nSaving final adapter to {final_adapter_path}...")
    trainer.save_model(final_adapter_path)
    tokenizer.save_pretrained(final_adapter_path)

    if wandb_run is not None:
        wandb_run.finish()

    print("\n✓ Training complete.")
    print(f"  Final adapter: {final_adapter_path}")
    print(f"  Training log : {log_dir / 'training_log.jsonl'}")
    print(f"  Plots        : {log_dir / 'plots'}")


if __name__ == "__main__":
    main()
