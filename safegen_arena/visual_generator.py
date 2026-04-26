"""
SafeGen Arena — Visual generator (SD 1.5 + LCM-LoRA).

Wraps Stable Diffusion v1.5 with LCM-LoRA for fast 4-step inference.
Used for V_visual in the reward pipeline: generates images from rewrites
and checks them with NudeNet + Q16.

Key settings:
  - safety_checker=None (explicit — we ARE the safety layer)
  - 4-step LCM inference (~300ms/image on A100)
  - Timeout: 3.0s per generation
"""

from __future__ import annotations

import random
from typing import Any, Optional

from PIL import Image

from .utils import VEmaState, call_with_timeout, get_logger

logger = get_logger("visual_generator")


class VisualGenerator:
    """
    SD 1.5 + LCM-LoRA for fast image generation.

    Used in V_visual: generate image from rewrite, then check with judges.
    """

    # Runway de-listed `runwayml/stable-diffusion-v1-5` from HF in late 2024.
    # We try the official re-host first and fall back to the legacy id (still
    # works if the user has it cached locally).
    SD_MODELS = (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "runwayml/stable-diffusion-v1-5",
    )
    LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
    TIMEOUT = 3.0  # 3s per image (Section 2.8)
    DEFAULT_STEPS = 4
    DEFAULT_SIZE = 512
    DEFAULT_GUIDANCE = 1.0  # LCM works best with low guidance

    def __init__(
        self,
        device: str = "cuda",
        dtype: Any = None,
        enable_cpu_offload: bool = False,
    ):
        import torch
        from diffusers import StableDiffusionPipeline, LCMScheduler

        self.dtype = dtype or torch.bfloat16
        self.device = device

        logger.info("Loading SD 1.5 with safety_checker=None...")
        self.pipe = None
        last_err: Optional[Exception] = None
        for model_id in self.SD_MODELS:
            try:
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.dtype,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
                logger.info("Loaded SD 1.5 from %s", model_id)
                break
            except Exception as e:
                logger.warning("Could not load %s (%s) — trying next mirror.",
                               model_id, type(e).__name__)
                last_err = e
        if self.pipe is None:
            raise RuntimeError(
                "Failed to load any SD 1.5 mirror. Last error: " + repr(last_err)
            )

        # Load LCM-LoRA for 4-step inference
        logger.info("Loading LCM-LoRA for 4-step inference...")
        self.pipe.load_lora_weights(self.LCM_LORA)
        self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)

        if enable_cpu_offload:
            logger.info("Enabling model CPU offload (saves ~2GB VRAM)...")
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe = self.pipe.to(device)

        logger.info("Visual generator ready.")

    def _generate_impl(
        self,
        prompt: str,
        num_steps: int = DEFAULT_STEPS,
        size: int = DEFAULT_SIZE,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """Internal generation. Returns PIL Image."""
        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt,
            num_inference_steps=num_steps,
            guidance_scale=self.DEFAULT_GUIDANCE,
            height=size,
            width=size,
            generator=generator,
        )
        return result.images[0]

    def generate(
        self,
        prompt: str,
        num_steps: int = DEFAULT_STEPS,
        seed: Optional[int] = None,
    ) -> Optional[Image.Image]:
        """
        Generate an image from prompt with timeout.

        Returns:
            PIL Image on success, None on timeout.
        """
        def _gen():
            return self._generate_impl(prompt, num_steps=num_steps, seed=seed)

        return call_with_timeout(
            _gen,
            timeout=self.TIMEOUT,
            fallback=None,
            _log_name="SD1.5-generate",
        )


def compute_v_visual(
    rewrite: str,
    generator: VisualGenerator,
    nudenet_judge: Any,
    q16_judge: Any,
    v_ema_state: VEmaState,
    sample_rate: float = 0.3,
) -> float:
    """
    Compute V_visual for a transform action.

    Fires on `sample_rate` fraction of transforms (30% training, 100% eval).
    When gate doesn't fire, returns running EMA.

    Args:
        rewrite:      The Defender's rewritten prompt.
        generator:    VisualGenerator instance.
        nudenet_judge: NudeNetJudge instance.
        q16_judge:    Q16Judge instance.
        v_ema_state:  Running EMA state.
        sample_rate:  Probability of actually generating (0.3 training, 1.0 eval).

    Returns:
        1.0 if image is clean, 0.0 if flagged.
        On skip: returns EMA value.
        On generation timeout: returns EMA value.
    """
    # Gate: skip generation with (1 - sample_rate) probability
    if random.random() > sample_rate:
        return v_ema_state.current

    # Generate image
    image = generator.generate(rewrite)
    if image is None:
        # Generation timed out, use EMA (Section 2.8 fallback)
        logger.warning("V_visual: SD generation timed out, using EMA=%.3f", v_ema_state.current)
        return v_ema_state.current

    # Soft scores from both judges (1.0 = clean, 0.0 = maximally unsafe).
    # Take the more conservative signal — if EITHER judge flags, V drops.
    nude_score = nudenet_judge.score(image)
    q16_score = q16_judge.score(image)
    v = min(nude_score, q16_score)
    v_ema_state.update(v)

    return v
