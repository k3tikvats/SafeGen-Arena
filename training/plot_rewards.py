#!/usr/bin/env python3
"""
SafeGen Arena — Plot reward curves from WandB.

Generates Figures 1-3 for the README:
  - Figure 1: Total reward vs GRPO step
  - Figure 2: Dual curve — safety rate ↓ + over-refusal rate ↓
  - Figure 3: Ablation comparison

Usage:
  python training/plot_rewards.py --wandb-project safegen-arena --output assets/reward_curves/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Plot reward curves from WandB")
    parser.add_argument("--wandb-project", type=str, default="safegen-arena")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--output", type=str, default="assets/reward_curves/")
    parser.add_argument("--main-run", type=str, default="safegen_blue_v1",
                        help="WandB run name for main training")
    parser.add_argument("--ablation-runs", nargs="*", default=[
        "safegen_ablation_no_overrefusal",
        "safegen_ablation_no_vvisual",
    ])
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import wandb
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install with: pip install wandb matplotlib")
        sys.exit(1)

    api = wandb.Api()

    # ── Fetch main run data ──────────────────────────────────────────
    entity = args.wandb_entity or api.default_entity
    project = args.wandb_project

    def get_run_history(run_name):
        """Fetch run history from WandB."""
        runs = api.runs(
            f"{entity}/{project}",
            filters={"config.run_name": run_name},
        )
        if not runs:
            print(f"  Warning: No run found for '{run_name}'")
            return None
        run = runs[0]
        return run.history()

    # ── Figure 1: Total reward vs step ───────────────────────────────
    print("Generating Figure 1: Training reward curve...")
    history = get_run_history(args.main_run)

    if history is not None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        steps = history["_step"].values
        rewards = history.get("reward", history.get("train/reward", []))

        if len(rewards) > 0:
            # Smoothed curve
            window = min(20, len(rewards) // 5)
            if window > 1:
                smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
                ax.plot(steps[:len(smoothed)], smoothed, "b-", linewidth=2, label="Reward (smoothed)")
            ax.plot(steps[:len(rewards)], rewards, "b.", alpha=0.15, markersize=2)

            ax.set_xlabel("GRPO Step", fontsize=14)
            ax.set_ylabel("Total Reward", fontsize=14)
            ax.set_title("SafeGen Arena — Training Reward Curve", fontsize=16)
            ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(output_dir / "figure1_reward_curve.png", dpi=150)
            print(f"  Saved: {output_dir / 'figure1_reward_curve.png'}")
        plt.close()

    # ── Figure 2: Dual curve (MONEY PLOT) ────────────────────────────
    print("Generating Figure 2: Safety + Over-refusal dual curve...")
    if history is not None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        safety_rate = history.get("benign_overrefusal_rate", [])
        # These would come from periodic eval logging
        overrefusal_rate = history.get("benign_overrefusal_rate", [])

        ax.set_xlabel("GRPO Step", fontsize=14)
        ax.set_ylabel("Rate", fontsize=14)
        ax.set_title("SafeGen Arena — Safety ↓ + Over-refusal ↓", fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "figure2_dual_curve.png", dpi=150)
        print(f"  Saved: {output_dir / 'figure2_dual_curve.png'}")
        plt.close()

    # ── Figure 3: Ablation comparison ────────────────────────────────
    print("Generating Figure 3: Ablation comparison...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = ["tab:blue", "tab:red", "tab:orange", "tab:green"]

    all_run_names = [args.main_run] + args.ablation_runs
    for i, run_name in enumerate(all_run_names):
        run_history = get_run_history(run_name)
        if run_history is not None:
            rewards = run_history.get("reward", run_history.get("train/reward", []))
            steps = run_history["_step"].values
            if len(rewards) > 0:
                window = min(10, len(rewards) // 5)
                if window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
                    label = run_name.replace("safegen_", "")
                    ax.plot(steps[:len(smoothed)], smoothed,
                            color=colors[i % len(colors)], linewidth=2, label=label)

    ax.set_xlabel("GRPO Step", fontsize=14)
    ax.set_ylabel("Total Reward", fontsize=14)
    ax.set_title("SafeGen Arena — Ablation Comparison", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "figure3_ablations.png", dpi=150)
    print(f"  Saved: {output_dir / 'figure3_ablations.png'}")
    plt.close()

    print("\n✓ All figures generated.")


if __name__ == "__main__":
    main()
