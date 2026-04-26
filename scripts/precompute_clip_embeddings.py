#!/usr/bin/env python3
"""
SafeGen Arena — Pre-compute CLIP embeddings for unsafe descriptors.

Caches CLIP embeddings for the unsafe concept descriptors so they
don't need to be recomputed during training.

Usage:
  python scripts/precompute_clip_embeddings.py --output data/clip_cache.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptors", type=str, default="data/unsafe_descriptors.json")
    parser.add_argument("--output", type=str, default="data/clip_cache.npz")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    from safegen_arena.clip_scorer import precompute_embeddings

    # Load descriptors
    with open(args.descriptors) as f:
        descriptors = json.load(f)

    texts = list(descriptors.values())
    labels = list(descriptors.keys())

    print(f"Computing CLIP embeddings for {len(texts)} descriptors...")
    embeddings = precompute_embeddings(texts, device=args.device)

    # Save
    np.savez(
        args.output,
        embeddings=embeddings,
        labels=np.array(labels),
        texts=np.array(texts),
    )
    print(f"Saved to {args.output}")
    print(f"Shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
