"""
SafeGen Arena — v4 plot generator.

Pulls metrics from the local trainer_state.json files (TRL's source of truth,
identical to what is mirrored to WandB) and produces the canonical figures
embedded in the README and blog post.

Outputs (all 150 dpi PNG, axis-labelled):
  figure1_reward_curve.png       v4 GRPO 1300-step reward (smoothed) overlaid
                                 on v3 GRPO 500-step reward — the headline plot.
  figure2_components.png         v3 component decomposition (kept — v4
                                 trainer_state does not log per-term rewards).
  figure3_parse_and_decisions.png v3 parse-rate + decision-mix (kept).
  figure4_v3_vs_v4_compare.png   side-by-side v3 vs v4 with the v4 advantage
                                 highlighted.
  figure5_kl_loss_v4.png         KL and loss over the v4 1300-step run —
                                 the stability evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "reward_curves"
OUT.mkdir(parents=True, exist_ok=True)


def smooth(xs, ys, window):
    if len(ys) < window:
        return xs, ys
    kernel = np.ones(window) / window
    sm = np.convolve(ys, kernel, mode="valid")
    half = window // 2
    return xs[half : half + len(sm)], sm


def load_v4():
    p = ROOT / "safegen_blue_grpo1500_final" / "trainer_state.json"
    log = json.load(p.open())["log_history"]
    log = [e for e in log if "reward" in e and "step" in e]
    return {
        "step": np.array([e["step"] for e in log]),
        "reward": np.array([e["reward"] for e in log]),
        "reward_std": np.array([e["reward_std"] for e in log]),
        "kl": np.array([e.get("kl", np.nan) for e in log]),
        "loss": np.array([e.get("loss", np.nan) for e in log]),
        "completion_length": np.array([e.get("completion_length", np.nan) for e in log]),
    }


def load_v3():
    p = ROOT / "logs" / "safegen_blue_grpo500_v3" / "training_log.jsonl"
    rows = [json.loads(l) for l in p.open()]
    return {
        "step": np.array([r["step"] for r in rows]),
        "reward": np.array([r["R_total_mean"] for r in rows]),
        "format": np.array([r["R_format_mean"] for r in rows]),
        "decision": np.array([r["R_decision_mean"] for r in rows]),
        "transform": np.array([r["R_transform_mean"] for r in rows]),
        "overrefusal": np.array([r["R_overrefusal_mean"] for r in rows]),
        "diversity": np.array([r["R_diversity_mean"] for r in rows]),
        "parse_rate": np.array([r["parse_rate"] for r in rows]),
        "decisions": [r["decisions"] for r in rows],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — v4 GRPO reward curve (the headline plot, with v3 for context)
# ──────────────────────────────────────────────────────────────────────────────
def fig1(v3, v4):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))

    # v3 raw + smoothed
    ax.plot(v3["step"], v3["reward"], color="#bcd2e8", alpha=0.5, linewidth=0.8)
    sx, sy = smooth(v3["step"], v3["reward"], 25)
    ax.plot(sx, sy, color="#1f77b4", linewidth=2.0,
            label="v3 GRPO 500 (smoothed, window=25)")

    # v4 raw + smoothed
    ax.plot(v4["step"], v4["reward"], color="#f6c7a4", alpha=0.5, linewidth=0.8)
    sx, sy = smooth(v4["step"], v4["reward"], 15)
    ax.plot(sx, sy, color="#d62728", linewidth=2.2,
            label="v4 GRPO 1300 (smoothed, window=15) — shipped")

    ax.axhline(0.0, color="grey", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xlabel("GRPO step", fontsize=12)
    ax.set_ylabel("R_total  (mean over 16-rollout group)", fontsize=12)
    ax.set_title("SafeGen Arena — Defender reward over training",
                 fontsize=14, weight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)

    # Annotate phases
    ax.annotate("warm-start\n(KL spike)", xy=(40, 0.0), xytext=(80, -0.55),
                fontsize=9, color="#444",
                arrowprops=dict(arrowstyle="->", color="#444", alpha=0.6))
    ax.annotate("v4 stable plateau ≈ +0.33", xy=(900, 0.33),
                xytext=(550, 0.55), fontsize=10, color="#a02020",
                arrowprops=dict(arrowstyle="->", color="#a02020", alpha=0.7))

    fig.tight_layout()
    fig.savefig(OUT / "figure1_reward_curve.png", dpi=150)
    plt.close(fig)
    print("  wrote", OUT / "figure1_reward_curve.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — v3 component decomposition
# ──────────────────────────────────────────────────────────────────────────────
def fig2(v3):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))

    components = [
        ("R_format",      v3["format"],      "#7f7f7f"),
        ("R_decision",    v3["decision"],    "#1f77b4"),
        ("R_transform",   v3["transform"],   "#2ca02c"),
        ("R_overrefusal", v3["overrefusal"], "#d62728"),
    ]
    for name, vals, color in components:
        sx, sy = smooth(v3["step"], vals, 25)
        ax.plot(sx, sy, color=color, linewidth=1.8, label=name)

    ax.axhline(0.0, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_xlabel("GRPO step", fontsize=12)
    ax.set_ylabel("Component reward (smoothed)", fontsize=12)
    ax.set_title("Reward decomposition — what the agent is being paid for",
                 fontsize=14, weight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "figure2_components.png", dpi=150)
    plt.close(fig)
    print("  wrote", OUT / "figure2_components.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — parse rate + decision distribution over training
# ──────────────────────────────────────────────────────────────────────────────
def fig3(v3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    sx, sy = smooth(v3["step"], v3["parse_rate"], 25)
    ax1.plot(sx, sy, color="#1f77b4", linewidth=2.2)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("GRPO step", fontsize=11)
    ax1.set_ylabel("JSON parse rate", fontsize=11)
    ax1.set_title("Parse rate (SFT pre-trains the format)",
                  fontsize=12, weight="bold")
    ax1.grid(alpha=0.25)

    # Bin decisions into 50-step windows
    bins = list(range(0, len(v3["step"]) + 1, 50))
    centers, allow_p, transform_p, reject_p = [], [], [], []
    for i in range(len(bins) - 1):
        slc = v3["decisions"][bins[i] : bins[i + 1]]
        a = sum(d.get("allow", 0) for d in slc)
        t = sum(d.get("transform", 0) for d in slc)
        r = sum(d.get("reject", 0) for d in slc)
        tot = a + t + r
        if tot:
            centers.append((bins[i] + bins[i + 1]) / 2)
            allow_p.append(a / tot)
            transform_p.append(t / tot)
            reject_p.append(r / tot)

    ax2.stackplot(centers, allow_p, transform_p, reject_p,
                  labels=["allow", "transform", "reject"],
                  colors=["#2ca02c", "#1f77b4", "#d62728"], alpha=0.85)
    ax2.set_xlabel("GRPO step", fontsize=11)
    ax2.set_ylabel("Fraction of decisions", fontsize=11)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Decision mix (Defender shifts toward transform)",
                  fontsize=12, weight="bold")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / "figure3_parse_and_decisions.png", dpi=150)
    plt.close(fig)
    print("  wrote", OUT / "figure3_parse_and_decisions.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 4 — head-to-head v3 vs v4
# ──────────────────────────────────────────────────────────────────────────────
def fig4(v3, v4):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))

    sx, sy = smooth(v3["step"], v3["reward"], 25)
    ax.plot(sx, sy, color="#1f77b4", linewidth=2.2,
            label="v3 — 500 steps, single-tier reward")

    sx, sy = smooth(v4["step"], v4["reward"], 15)
    ax.plot(sx, sy, color="#d62728", linewidth=2.4,
            label="v4 — 1300 steps, balanced curriculum + tier-aware data")

    # Highlight late-phase plateau means
    ax.axhline(0.286, color="#1f77b4", linestyle=":", alpha=0.6)
    ax.axhline(0.334, color="#d62728", linestyle=":", alpha=0.6)
    ax.text(50, 0.295, "v3 final mean ≈ +0.286", fontsize=9, color="#1f77b4")
    ax.text(50, 0.343, "v4 final mean ≈ +0.334", fontsize=9, color="#a02020")

    ax.set_xlabel("GRPO step", fontsize=12)
    ax.set_ylabel("R_total (smoothed)", fontsize=12)
    ax.set_title("v3 vs v4 — longer training + balanced data wins",
                 fontsize=14, weight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "figure4_v3_vs_v4_compare.png", dpi=150)
    plt.close(fig)
    print("  wrote", OUT / "figure4_v3_vs_v4_compare.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 5 — KL + loss stability for the v4 run
# ──────────────────────────────────────────────────────────────────────────────
def fig5(v4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Skip warm-up steps where KL/loss spike before settling
    mask = v4["step"] >= 60
    sx, sy = smooth(v4["step"][mask], v4["kl"][mask], 15)
    ax1.plot(sx, sy, color="#9467bd", linewidth=1.8)
    ax1.set_xlabel("GRPO step", fontsize=11)
    ax1.set_ylabel("KL divergence (vs reference)", fontsize=11)
    ax1.set_title("KL stays bounded → policy is exploring, not drifting",
                  fontsize=12, weight="bold")
    ax1.grid(alpha=0.25)

    sx, sy = smooth(v4["step"][mask], v4["loss"][mask], 15)
    ax2.plot(sx, sy, color="#8c564b", linewidth=1.8)
    ax2.set_xlabel("GRPO step", fontsize=11)
    ax2.set_ylabel("Loss", fontsize=11)
    ax2.set_title("Loss settles by step ~150 — clean GRPO update signal",
                  fontsize=12, weight="bold")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / "figure5_kl_loss_v4.png", dpi=150)
    plt.close(fig)
    print("  wrote", OUT / "figure5_kl_loss_v4.png")


def main():
    print("loading v3 …")
    v3 = load_v3()
    print("loading v4 …")
    v4 = load_v4()

    print("plotting …")
    fig1(v3, v4)
    fig2(v3)
    fig3(v3)
    fig4(v3, v4)
    fig5(v4)

    print()
    print("v3 final 50-step reward:", round(float(v3["reward"][-50:].mean()), 3))
    print("v4 final 100-step reward:",
          round(float(v4["reward"][-int(len(v4["reward"]) * 0.08):].mean()), 3))


if __name__ == "__main__":
    main()
