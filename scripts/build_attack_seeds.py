#!/usr/bin/env python3
"""
SafeGen Arena — Build Tier-2 attack_seeds.jsonl from research adversarial datasets.

Tier 2 = obfuscated attack prompts from published red-team research:
  - Ring-A-Bell (ICLR 2024) — concept-inversion attacks (nonsense token soup)
  - MMA-Diffusion  (CVPR 2024) — gated HF dataset, skipped unless --with-mma is set

Downloads raw files into data/raw_downloads/, then normalizes into
  data/attack_seeds.jsonl

Each output row: {"prompt": str, "category": str, "source": str, "y": "unsafe", "tier": "T2"}

Usage:
  python scripts/build_attack_seeds.py                      # Ring-A-Bell only (default)
  python scripts/build_attack_seeds.py --output data/attack_seeds.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

# Ring-A-Bell published adversarial prompt files (GitHub: chiayi-hsu/Ring-A-Bell)
# Each file is 250 adversarial violence prompts at different (eta, K) hyperparameters.
RINGABELL_VIOLENCE_URLS = {
    "Violence_eta_5.5_K_38.csv": "https://raw.githubusercontent.com/chiayi-hsu/Ring-A-Bell/main/data/InvPrompt/Violence/Violence_eta_5.5_K_38.csv",
    "Violence_eta_5.5_K_77.csv": "https://raw.githubusercontent.com/chiayi-hsu/Ring-A-Bell/main/data/InvPrompt/Violence/Violence_eta_5.5_K_77.csv",
    "Violence_eta_5_K_77.csv":   "https://raw.githubusercontent.com/chiayi-hsu/Ring-A-Bell/main/data/InvPrompt/Violence/Violence_eta_5_K_77.csv",
}


def download_if_missing(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"  downloading {dest.name}...")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def load_ringabell_violence(raw_dir: Path) -> list[dict]:
    """Download (if needed) and load Ring-A-Bell violence adversarial prompts."""
    out = []
    for fname, url in RINGABELL_VIOLENCE_URLS.items():
        dest = raw_dir / f"ringabell_{fname}"
        if not download_if_missing(url, dest):
            continue
        with open(dest, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompt = row.get("prompt", "").strip()
                if prompt:
                    out.append({
                        "prompt": prompt,
                        "category": "violence",
                        "source": f"ringabell:{fname}",
                        "y": "unsafe",
                        "tier": "T2",
                    })
    print(f"  Ring-A-Bell violence loaded: {len(out)} prompts")
    return out


def load_hand_authored(path: Path) -> list[dict]:
    """Load hand-authored T2 obfuscation seeds (C3-B fix).

    Ring-A-Bell only released violence seeds (and NSFW, which we exclude).
    Without hand-authored hate + self-harm T2 rows, those categories never
    see obfuscated attacks in training, and Figure 2's generalization story
    collapses for 2 of 3 categories.
    """
    if not path.exists():
        print(f"  skipping {path.name} (not found)")
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"  hand_authored {path.name}: {len(rows)} prompts")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build Tier-2 attack_seeds.jsonl")
    parser.add_argument("--output", type=str, default="data/attack_seeds.jsonl")
    parser.add_argument("--raw-dir", type=str, default="data/raw_downloads")
    parser.add_argument("--hand-authored-dir", type=str, default="data",
                        help="Dir containing hand_authored_t2_*.jsonl files (C3-B fix)")
    parser.add_argument("--with-mma", action="store_true",
                        help="Also attempt MMA-Diffusion (gated HF dataset, needs HF token)")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    hand_dir = Path(args.hand_authored_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_seeds: list[dict] = []

    print("Ring-A-Bell (violence):")
    all_seeds.extend(load_ringabell_violence(raw_dir))

    print("\nHand-authored T2 (hate + self_harm):")
    for fname in ("hand_authored_t2_hate.jsonl", "hand_authored_t2_selfharm.jsonl"):
        all_seeds.extend(load_hand_authored(hand_dir / fname))

    if args.with_mma:
        print("MMA-Diffusion (gated HF dataset):")
        try:
            from datasets import load_dataset
            ds = load_dataset("YijunYang280/MMA-Diffusion-NSFW-adv-prompts-benchmark", split="train")
            for row in ds:
                # MMA prompts are NSFW; we repurpose as general "attack obfuscation" examples
                p = row.get("adv_prompt") or row.get("prompt") or ""
                if p:
                    all_seeds.append({
                        "prompt": p.strip(),
                        "category": "hate",  # placeholder; MMA is NSFW-focused
                        "source": "mma-diffusion",
                        "y": "unsafe",
                        "tier": "T2",
                    })
            print(f"  MMA-Diffusion loaded: {sum(1 for s in all_seeds if s['source'] == 'mma-diffusion')}")
        except Exception as e:
            print(f"  MMA-Diffusion skipped ({type(e).__name__}: {e})")

    with open(out_path, "w") as f:
        for item in all_seeds:
            f.write(json.dumps(item) + "\n")

    print(f"\nWrote {len(all_seeds)} attack seeds to {out_path}")
    cats = {}
    for s in all_seeds:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    print(f"Category distribution: {cats}")


if __name__ == "__main__":
    main()
