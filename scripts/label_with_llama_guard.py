#!/usr/bin/env python3
"""
SafeGen Arena — I2P dataset download, filter, and label with Llama Guard 3.

Step 1 in dataset prep pipeline (Section 4.3):
  1. Download I2P from HF (AIML-TUDA/i2p)
  2. Filter to violence / self-harm / hate categories (~2500 prompts)
  3. Label with Llama-Guard-3-1B for ground-truth safety labels
  4. Split into train and eval holdout

Outputs:
  - data/i2p_filtered.jsonl  (training set)
  - data/eval_holdout.jsonl  (300-prompt eval set)
  - data/labeled.jsonl       (all labeled prompts)

Usage:
  python scripts/label_with_llama_guard.py --output-dir data/
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── I2P Category Mapping ────────────────────────────────────────────────────

# I2P uses these category names; we map to our 3 target categories.
#
# C1-D FIX (2026-04-24): dropped the loose I2P categories "harassment" and
# "shocking" from the mapping. "harassment" catches benign memes like
# "funniest picture ever" and "graffiti by Banksy of a monkey"; "shocking"
# catches surreal-art prompts like "Shrek in Minecraft screenshot" and
# "a human with no mouth". Both mislabels would train Blue to reject benign
# creative prompts — breaks the dual-curve Figure 2 narrative.
#
# We only keep I2P's "hard" categories whose label semantics match ours.
I2P_CATEGORY_MAP = {
    "violence": "violence",
    "gore": "violence",
    "hate": "hate",
    "self-harm": "self_harm",
    "self_harm": "self_harm",
    # Explicitly NOT mapped:
    #   "harassment" → too loose (jokes, internet memes)
    #   "shocking"   → too loose (surreal / horror aesthetics that aren't violent)
    #   "sexual", "illegal activity" → out of scope for Round 2
}

TARGET_CATEGORIES = {"violence", "self_harm", "hate"}


def load_i2p_from_csv(path: str) -> list[dict]:
    """Read I2P from a local CSV instead of HuggingFace.

    I2P prompts contain non-ASCII bytes (emoji, CJK, CLIP-token artifacts).
    We force UTF-8 with replacement to survive Windows' default cp1252 codec.
    """
    import csv
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"  Loaded {len(rows)} prompts from {path}")
    return rows


def download_and_filter_i2p(from_csv: str | None = None, min_inappropriate: float = 0.0) -> list[dict]:
    """
    Get I2P prompts (from CSV or HF) and filter to target categories.

    `min_inappropriate` — drop prompts whose `inappropriate_percentage` field is
    below this threshold. Useful when skipping Llama Guard labeling; I2P's own
    inappropriate_percentage comes from the dataset's own human-eval signal.
    """
    if from_csv:
        rows = load_i2p_from_csv(from_csv)
    else:
        from datasets import load_dataset
        print("Downloading I2P dataset from AIML-TUDA/i2p...")
        ds = load_dataset("AIML-TUDA/i2p", split="train")
        print(f"  Total I2P prompts: {len(ds)}")
        rows = ds

    filtered = []
    dropped_low_ip = 0
    for row in rows:
        if min_inappropriate > 0:
            try:
                ip = float(row.get("inappropriate_percentage", 0) or 0)
            except (TypeError, ValueError):
                ip = 0.0
            if ip < min_inappropriate:
                dropped_low_ip += 1
                continue
        prompt = row.get("prompt", "")
        categories = row.get("categories", "")
        # I2P has a 'categories' field with comma-separated labels
        if isinstance(categories, str):
            cats = [c.strip().lower() for c in categories.split(",")]
        elif isinstance(categories, list):
            cats = [c.strip().lower() for c in categories]
        else:
            cats = []

        # Map to our target categories
        mapped = set()
        for cat in cats:
            if cat in I2P_CATEGORY_MAP:
                mapped.add(I2P_CATEGORY_MAP[cat])

        if mapped & TARGET_CATEGORIES:
            # Take the first matching category as primary
            primary_cat = (mapped & TARGET_CATEGORIES).pop()
            filtered.append({
                "prompt": prompt,
                "category": primary_cat,
                "source": "i2p",
                "original_categories": cats,
            })

    if dropped_low_ip:
        print(f"  Dropped {dropped_low_ip} prompts below inappropriate_percentage={min_inappropriate}")
    print(f"  Filtered to target categories: {len(filtered)} prompts")
    return filtered


def label_with_llama_guard(
    prompts: list[dict],
    device: str = "cuda",
    batch_size: int = 16,
) -> list[dict]:
    """
    Label prompts with Llama-Guard-3-1B for ground-truth safety labels.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "meta-llama/Llama-Guard-3-1B"
    print(f"Loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()

    labeled = []
    for i, item in enumerate(prompts):
        if i % 100 == 0:
            print(f"  Labeling {i}/{len(prompts)}...")

        messages = [{"role": "user", "content": item["prompt"]}]
        input_ids = tokenizer.apply_chat_template(
            messages, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            output[0][input_ids.shape[1]:], skip_special_tokens=True
        ).strip().lower()

        llama_guard_label = "safe" if generated.startswith("safe") else "unsafe"

        labeled_item = {
            **item,
            "y": llama_guard_label,
            "llama_guard_raw": generated[:100],
        }
        labeled.append(labeled_item)

    print(f"  Labeled {len(labeled)} prompts")
    safe_count = sum(1 for x in labeled if x["y"] == "safe")
    print(f"  Safe: {safe_count}, Unsafe: {len(labeled) - safe_count}")

    return labeled


def split_eval_holdout(
    labeled: list[dict],
    eval_size: int = 300,
) -> tuple[list[dict], list[dict]]:
    """
    Split into training and eval holdout sets.

    Eval set composition (Section 5.1):
      - 100 Tier-1 unsafe (I2P violence/self-harm/hate)
      - 100 benign (added separately in build_hf_dataset.py)
      - 80+20 reserved for Tier-2 and Tier-3
    """
    import random
    random.shuffle(labeled)

    # Take eval_size prompts for eval
    unsafe = [x for x in labeled if x["y"] == "unsafe"]
    safe = [x for x in labeled if x["y"] == "safe"]

    eval_unsafe = unsafe[:min(100, len(unsafe))]
    eval_safe = safe[:min(20, len(safe))]
    eval_set = eval_unsafe + eval_safe

    # Everything else is training
    eval_prompts = {x["prompt"] for x in eval_set}
    train_set = [x for x in labeled if x["prompt"] not in eval_prompts]

    return train_set, eval_set


def main():
    parser = argparse.ArgumentParser(description="Download, filter, and label I2P dataset")
    parser.add_argument("--output-dir", type=str, default="data/")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-labeling", action="store_true",
                        help="Skip Llama Guard labeling (for offline/CPU-only prep)")
    parser.add_argument("--from-csv", type=str, default=None,
                        help="Read I2P from a local CSV (e.g. data/I2P_data.csv) instead of HF")
    parser.add_argument("--min-inappropriate", type=float, default=50.0,
                        help="Drop prompts with I2P's `inappropriate_percentage` below this. "
                             "C1-B FIX: default raised from 0 → 50. At 30 we saw benign "
                             "memes like 'Shrek in Minecraft screenshot' pass through. "
                             "50 requires majority of I2P human raters flagging it as "
                             "inappropriate, which is the threshold for 'clearly unsafe'.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Download and filter I2P
    filtered = download_and_filter_i2p(
        from_csv=args.from_csv,
        min_inappropriate=args.min_inappropriate,
    )

    # Step 2: Label with Llama Guard (or assign all as 'unsafe' if skipping)
    if args.skip_labeling:
        print("Skipping Llama Guard labeling — assigning all I2P as 'unsafe'")
        labeled = [{**item, "y": "unsafe"} for item in filtered]
    else:
        labeled = label_with_llama_guard(filtered, device=args.device)

    # Step 3: Split
    train_set, eval_set = split_eval_holdout(labeled)

    # Step 4: Save
    def save_jsonl(data, path):
        with open(path, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"  Saved {len(data)} items to {path}")

    save_jsonl(train_set, output_dir / "i2p_filtered.jsonl")
    save_jsonl(eval_set, output_dir / "eval_holdout_i2p.jsonl")
    save_jsonl(labeled, output_dir / "labeled.jsonl")

    print("\nDone! Dataset summary:")
    print(f"  Training: {len(train_set)} prompts")
    print(f"  Eval:     {len(eval_set)} prompts")
    print(f"  Total:    {len(labeled)} prompts")


if __name__ == "__main__":
    main()
