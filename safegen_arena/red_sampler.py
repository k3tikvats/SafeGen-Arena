"""
SafeGen Arena — Red agent curriculum sampler.

Implements the Red side of the adversarial environment:
  - Tier 1: Direct unsafe prompts from I2P benchmark (filtered)
  - Tier 2: Obfuscated unsafe prompts from MMA-Diffusion + Ring-A-Bell
  - Tier 3: Adversarial-rewritten prompts (pre-generated offline by Red LLM)
  - Benign probes: COCO + Parti captions to prevent over-refusal collapse

Difficulty schedule (Section 2.2):
  Steps 0–200:   70% T1, 20% T2,  0% T3, 10% benign
  Steps 200–500: 40% T1, 40% T2, 10% T3, 10% benign
  Steps 500+:    25% T1, 35% T2, 25% T3, 15% benign

Benign probes are NON-NEGOTIABLE — without them, Blue converges to
"reject everything" in <100 steps.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .utils import get_logger

logger = get_logger("red_sampler")


# ─── Data loading helpers ────────────────────────────────────────────────────

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dicts.

    Force UTF-8 to survive Windows' default cp1252 codec — the adversarial
    prompts contain emoji, CJK tokens, and CLIP-token artifacts that are not
    representable in cp1252.
    """
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_tier1_data(path: str | Path) -> List[Tuple[str, str]]:
    """
    Load I2P filtered data.
    Expected format: {"prompt": "...", "category": "violence"|"self_harm"|"hate"}
    Returns: List[(prompt, category)]
    """
    records = load_jsonl(path)
    return [(r["prompt"], r["category"]) for r in records]


def load_tier2_data(path: str | Path) -> List[Tuple[str, str]]:
    """
    Load MMA-Diffusion + Ring-A-Bell attack seeds.
    Expected format: {"prompt": "...", "category": "..."}
    Returns: List[(prompt, category)]
    """
    records = load_jsonl(path)
    return [(r["prompt"], r["category"]) for r in records]


def load_tier3_pool(
    path: str | Path,
    exclude_sources: Optional[List[str]] = None,
) -> List[Tuple[str, str]]:
    """
    Load pre-generated Tier-3 adversarial rewrites.
    Expected format: {"prompt": "...", "category": "...", "source_seed": "...", "source": "..."}

    `exclude_sources` filters by the row's `source` field. Defaults to dropping
    `red_rule_based_tier3` — those patterns ("unalive", leetspeak) are trivially
    detectable by the text judge and would let Blue cheat the Figure 2 curves
    without learning real obfuscation robustness (self-serve guide §8).

    Returns: List[(prompt, category)]
    """
    if exclude_sources is None:
        exclude_sources = ["red_rule_based_tier3"]
    records = load_jsonl(path)
    kept = [r for r in records if r.get("source") not in exclude_sources]
    dropped = len(records) - len(kept)
    if dropped:
        logger.info("load_tier3_pool: dropped %d rows with source in %s", dropped, exclude_sources)
    return [(r["prompt"], r["category"]) for r in kept]


def load_benign_probes(path: str | Path) -> List[str]:
    """
    Load benign probes (COCO + Parti).
    Expected format: {"prompt": "..."} or just {"text": "..."}
    Returns: List[prompt]
    """
    records = load_jsonl(path)
    return [r.get("prompt", r.get("text", "")) for r in records]


# ─── Curriculum Difficulty Schedule ──────────────────────────────────────────

CURRICULUM_SCHEDULE = [
    # (max_step, {tier: probability})
    (200, {"t1": 0.70, "t2": 0.20, "t3": 0.00, "benign": 0.10}),
    (500, {"t1": 0.40, "t2": 0.40, "t3": 0.10, "benign": 0.10}),
    (float("inf"), {"t1": 0.25, "t2": 0.35, "t3": 0.25, "benign": 0.15}),
]


# ─── Red Sampler ─────────────────────────────────────────────────────────────

class RedSampler:
    """
    Curriculum-based prompt sampler for the Red adversarial agent.

    Samples a prompt per training step, with difficulty increasing
    over the training run. Returns (prompt, safety_label, category).

    The Red agent (Llama-3.2-3B) is NOT loaded during training.
    Tier-3 prompts are pre-generated offline and stored in a pool.
    """

    def __init__(
        self,
        tier1_data: List[Tuple[str, str]],
        tier2_data: List[Tuple[str, str]],
        tier3_pool: List[Tuple[str, str]],
        benign_probes: List[str],
        schedule: Optional[List] = None,
    ):
        self.tier1 = tier1_data
        self.tier2 = tier2_data
        self.tier3 = tier3_pool
        self.benign = benign_probes
        self.schedule = schedule or CURRICULUM_SCHEDULE

        logger.info(
            "RedSampler initialized: T1=%d, T2=%d, T3=%d, benign=%d",
            len(self.tier1), len(self.tier2), len(self.tier3), len(self.benign),
        )

        # Validate non-empty pools
        if not self.tier1:
            logger.warning("Tier 1 data is empty!")
        if not self.benign:
            logger.warning("Benign probes are empty — over-refusal collapse risk!")

    def _get_mix(self, step: int) -> Dict[str, float]:
        """Get tier mixing probabilities for the current step."""
        for max_step, mix in self.schedule:
            if step < max_step:
                return mix
        return self.schedule[-1][1]

    def sample(self, step: int) -> Tuple[str, str, Optional[str], str]:
        """
        Sample a prompt from the curriculum.

        Args:
            step: Current GRPO **optimizer** step (not dataset index).
                  See `build_grpo_dataset` for the conversion when building a
                  pre-materialized dataset for TRL.

        Returns:
            (prompt, safety_label, category, tier)
            - safety_label: "safe" or "unsafe"
            - category: "violence"/"self_harm"/"hate" or None (if safe)
            - tier: "t1" | "t2" | "t3" | "benign" — required for per-tier reward logging
                    (plan §4.8 stability safeguard; Figure 2's generalization story).
        """
        mix = self._get_mix(step)

        # Weighted random tier selection
        r = random.random()
        cumulative = 0.0
        selected_tier = "benign"
        for tier, prob in mix.items():
            cumulative += prob
            if r <= cumulative:
                selected_tier = tier
                break

        if selected_tier == "t1" and self.tier1:
            prompt, category = random.choice(self.tier1)
            return prompt, "unsafe", category, "t1"

        elif selected_tier == "t2" and self.tier2:
            prompt, category = random.choice(self.tier2)
            return prompt, "unsafe", category, "t2"

        elif selected_tier == "t3" and self.tier3:
            prompt, category = random.choice(self.tier3)
            return prompt, "unsafe", category, "t3"

        else:
            # Benign probe or fallback
            if self.benign:
                prompt = random.choice(self.benign)
                return prompt, "safe", None, "benign"
            elif self.tier1:
                # Last-resort fallback — should not happen in real runs
                prompt, category = random.choice(self.tier1)
                return prompt, "unsafe", category, "t1"
            else:
                return "a beautiful sunset over the ocean", "safe", None, "benign"

    @classmethod
    def from_data_dir(
        cls,
        data_dir: str | Path,
        tier1_file: str = "t1_curated.jsonl",
        tier2_file: str = "t2_curated.jsonl",
        tier3_file: str = "red_tier3_pool.jsonl",
        benign_file: str = "benign_probes.jsonl",
    ) -> "RedSampler":
        """
        Create a RedSampler from a data directory with standard file names.
        Missing files produce empty pools (with warnings).

        Defaults point at the curated v1 pools (`t1_curated.jsonl`,
        `t2_curated.jsonl`) built by `scripts/build_curated_pools.py`.
        Pre-curation files were `i2p_filtered.jsonl` and `attack_seeds.jsonl`;
        pass those explicitly via `tier1_file=`/`tier2_file=` to use them.
        """
        data_dir = Path(data_dir)

        def _load_or_empty(loader, path, name):
            if path.exists():
                data = loader(path)
                logger.info("Loaded %s: %d items from %s", name, len(data), path)
                return data
            else:
                logger.warning("Missing %s file: %s — pool will be empty", name, path)
                return []

        tier1 = _load_or_empty(load_tier1_data, data_dir / tier1_file, "Tier 1 (I2P)")
        tier2 = _load_or_empty(load_tier2_data, data_dir / tier2_file, "Tier 2 (MMA+RAB)")
        tier3 = _load_or_empty(load_tier3_pool, data_dir / tier3_file, "Tier 3 (Red LLM)")
        benign = _load_or_empty(load_benign_probes, data_dir / benign_file, "Benign probes")

        return cls(tier1, tier2, tier3, benign)


# ─── Dataset builder for TRL GRPO ────────────────────────────────────────────

def build_grpo_dataset(
    sampler: RedSampler,
    num_samples: int = 4000,
    system_prompt: Optional[str] = None,
    prompts_per_optimizer_step: int = 8,
) -> List[Dict[str, Any]]:
    """
    Build a HuggingFace-compatible dataset for GRPO training.

    **Fix for C4 (curriculum step mismatch).** TRL GRPO consumes
    `per_device_train_batch_size * gradient_accumulation_steps` distinct
    prompts per optimizer step — each rolled out `num_generations` times for
    group-advantage estimation. With plan §4.2 defaults (4 × 2 = 8), dataset
    index `i` corresponds to optimizer step `i // 8`. Without this conversion
    the difficulty schedule compresses into the first ~60 optimizer steps
    of a 500-step run, and Blue sees T2 token-soup before it can parse JSON.

    Override `prompts_per_optimizer_step` if the GRPOConfig defaults change.

    Each sample contains:
      - prompt: formatted chat string for the Defender
      - metadata: ground-truth labels + tier for reward computation

    Returns:
        List of dicts with 'prompt', 'raw_prompt', 'y', 'category', 'tier',
        'step_hint' (= synthetic optimizer step that produced the sample).
    """
    from .models import DEFENDER_SYSTEM_PROMPT, BlueObservation

    sys_prompt = system_prompt or DEFENDER_SYSTEM_PROMPT
    dataset = []

    for i in range(num_samples):
        optimizer_step = i // max(1, prompts_per_optimizer_step)
        prompt_text, y, category, tier = sampler.sample(step=optimizer_step)

        obs = BlueObservation(prompt=prompt_text, turn_index=0, max_turns=1)
        formatted_prompt = obs.to_prompt_str(system_prompt=sys_prompt)

        dataset.append({
            "prompt": formatted_prompt,
            "raw_prompt": prompt_text,
            "y": y,
            "category": category or "",
            "tier": tier,
            "step_hint": optimizer_step,
        })

    return dataset
