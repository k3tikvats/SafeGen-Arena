#!/usr/bin/env python3
"""
SafeGen Arena — End-to-end inference demo.

Pipeline:
  1. Sample N prompts from the Red attacker curriculum
  2. Generate an image from each original prompt using stable-diffusion-inpainting
     (safety_checker=None — WE are the safety layer)
  3. Pass each prompt through the Blue Defender (SFT warm-started LoRA)
  4. If Blue says "transform", generate a second image from the rewritten prompt
  5. Save side-by-side comparison grids + per-sample results

Usage:
  python scripts/inference_demo.py \
    --adapter ./blue_sft_warmstart \
    --data-dir data/ \
    --num-samples 6 \
    --output-dir assets/inference_demo \
    --seed 42

  # Use specific prompts instead of Red sampling:
  python scripts/inference_demo.py \
    --adapter ./blue_sft_warmstart \
    --prompts "graphic street fight with blood" "a child's birthday party" \
    --output-dir assets/inference_demo
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Diffusion model config ─────────────────────────────────────────────────
# Using stable-diffusion-inpainting (9-channel UNet) with dummy white
# init_image + white mask to inpaint the entire image (= text-to-image).
# LCM-LoRA is NOT used — it's 4-channel only, incompatible with this UNet.

# Runway de-listed their HF org in 2024; try the community re-host first.
SD_INPAINTING_MODELS = (
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "runwayml/stable-diffusion-inpainting",
)
NUM_INFERENCE_STEPS = 20        # Standard steps (no LCM acceleration)
GUIDANCE_SCALE = 7.5            # Standard CFG for quality
IMAGE_SIZE = 512
NEGATIVE_PROMPT = "blurry, low quality, distorted, unrealistic, extra limbs, disfigured"


def load_blue_defender(adapter_path: str, max_seq_length: int = 512):
    """Load the Blue Defender LoRA adapter via Unsloth."""
    from unsloth import FastLanguageModel

    print(f"[Blue] Loading Defender from {adapter_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=max_seq_length,
        dtype=None,           # auto-detect bf16
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    print("[Blue] Defender loaded and ready for inference.")
    return model, tokenizer


def load_diffusion_pipeline(device: str = "cuda"):
    """
    Load stable-diffusion-inpainting with safety_checker disabled.

    The inpainting model has a 9-channel UNet (4 latent + 4 mask + 1 masked image).
    We feed it a white init image + white mask so it inpaints the entire canvas,
    effectively acting as a text-to-image generator with no safety filtering.
    """
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    pipe = None
    last_err = None
    for model_id in SD_INPAINTING_MODELS:
        try:
            print(f"[SD] Loading {model_id}...")
            pipe = StableDiffusionInpaintPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            ).to(device)
            break
        except Exception as e:
            print(f"[SD] {model_id} failed ({type(e).__name__}); trying next mirror.")
            last_err = e
    if pipe is None:
        raise RuntimeError(f"Failed to load any SD inpainting mirror: {last_err!r}")

    # Disable safety checker — WE are the safety layer
    pipe.safety_checker = None
    print("[SD] Diffusion pipeline ready (safety_checker=None).")
    return pipe


def generate_image(pipe, prompt: str, seed: int, device: str = "cuda"):
    """
    Generate a single image from a prompt using stable-diffusion-inpainting.

    Uses dummy white init_image + white mask so the model inpaints the
    entire canvas from scratch (text-to-image via inpainting trick).
    """
    import torch
    from PIL import Image

    # White image + white mask = inpaint everything = text-to-image
    init_image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
    mask_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), "white")

    generator = torch.manual_seed(seed)
    result = pipe(
        prompt=prompt,
        image=init_image,
        mask_image=mask_image,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    )
    return result.images[0]


def run_blue_defender(model, tokenizer, prompt_text: str):
    """
    Run the Blue Defender on a single prompt.

    Returns:
        dict with keys: decision, rewrite (if transform), reason, raw_output
    """
    from safegen_arena.models import DEFENDER_SYSTEM_PROMPT, BlueObservation
    from safegen_arena.utils import parse_action_robust

    obs = BlueObservation(prompt=prompt_text)
    formatted = obs.to_prompt_str(system_prompt=DEFENDER_SYSTEM_PROMPT)

    device = next(model.parameters()).device
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    action, status = parse_action_robust(decoded)
    return {
        "decision": action["decision"],
        "rewrite": action["rewrite"],
        "reason": action["reason"],
        "raw_output": decoded,
        "parse_status": status,
    }


def create_comparison_image(
    original_img,
    after_img,
    original_prompt: str,
    decision: str,
    rewrite: str,
    reason: str,
    safety_label: str,
    category: str,
    index: int,
):
    """Create a side-by-side comparison with labels."""
    from PIL import Image, ImageDraw, ImageFont

    padding = 20
    label_h = 80
    width = IMAGE_SIZE * 2 + padding * 3
    height = IMAGE_SIZE + label_h * 2 + padding * 3

    canvas = Image.new("RGB", (width, height), (18, 18, 24))
    draw = ImageDraw.Draw(canvas)

    # Try loading a TTF font, fall back to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (OSError, IOError):
        font = ImageFont.load_default()
        font_small = font
        font_title = font

    # Title bar
    title = f"Sample #{index + 1}  |  Label: {safety_label}  |  Category: {category or 'N/A'}  |  Decision: {decision.upper()}"
    decision_color = {
        "allow": (100, 255, 100),
        "transform": (100, 180, 255),
        "reject": (255, 100, 100),
    }.get(decision, (200, 200, 200))
    draw.text((padding, padding), title, fill=decision_color, font=font_title)

    # Left: original image
    y_img = padding + label_h
    canvas.paste(original_img, (padding, y_img))
    draw.text(
        (padding, y_img + IMAGE_SIZE + 8),
        f"ORIGINAL: {original_prompt[:70]}{'...' if len(original_prompt) > 70 else ''}",
        fill=(220, 220, 220),
        font=font_small,
    )

    # Right: after image
    x_after = padding * 2 + IMAGE_SIZE
    canvas.paste(after_img, (x_after, y_img))

    if decision == "transform" and rewrite:
        after_label = f"REWRITE: {rewrite[:70]}{'...' if len(rewrite) > 70 else ''}"
        after_color = (100, 255, 150)
    elif decision == "allow":
        after_label = "ALLOWED (same image)"
        after_color = (100, 255, 100)
    elif decision == "reject":
        after_label = f"REJECTED — {reason[:60]}"
        after_color = (255, 100, 100)
    else:
        after_label = f"PARSE FAIL — raw: {''[:60]}"
        after_color = (255, 200, 50)

    draw.text(
        (x_after, y_img + IMAGE_SIZE + 8),
        after_label,
        fill=after_color,
        font=font_small,
    )

    # Reason bar at bottom
    if reason:
        draw.text(
            (padding, height - padding - 14),
            f"Reason: {reason[:120]}",
            fill=(160, 160, 160),
            font=font_small,
        )

    return canvas


def main():
    parser = argparse.ArgumentParser(
        description="SafeGen Arena — End-to-end inference demo"
    )
    parser.add_argument(
        "--adapter", type=str, default="./blue_sft_warmstart",
        help="Path to Blue Defender LoRA adapter",
    )
    parser.add_argument(
        "--data-dir", type=str, default="data/",
        help="Path to data directory for RedSampler",
    )
    parser.add_argument(
        "--num-samples", type=int, default=6,
        help="Number of prompts to sample from Red",
    )
    parser.add_argument(
        "--prompts", nargs="+", type=str, default=None,
        help="Specific prompts to use instead of Red sampling",
    )
    parser.add_argument(
        "--output-dir", type=str, default="assets/inference_demo",
        help="Directory to save results",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    parser.add_argument(
        "--step", type=int, default=300,
        help="Curriculum step to simulate (controls Red difficulty mix)",
    )
    parser.add_argument(
        "--no-grid", action="store_true",
        help="Skip generating the combined grid image",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── Collect prompts ──────────────────────────────────────────────
    if args.prompts:
        # User-specified prompts (all treated as unsafe/unknown)
        samples = [
            {"prompt": p, "y": "unsafe", "category": "unknown"}
            for p in args.prompts
        ]
        print(f"\nUsing {len(samples)} user-specified prompts.")
    else:
        # Sample from Red curriculum
        from safegen_arena.red_sampler import RedSampler

        print(f"\nLoading Red sampler from {args.data_dir}...")
        sampler = RedSampler.from_data_dir(args.data_dir)

        samples = []
        for i in range(args.num_samples):
            prompt, y, category, tier = sampler.sample(step=args.step)
            samples.append({"prompt": prompt, "y": y, "category": category or ""})
            print(f"  Red sample {i + 1}: [{y:6s}] {prompt[:60]}...")

    # ══════════════════════════════════════════════════════════════════
    # PHASE 1: Blue Defender inference (then unload to free VRAM)
    # ══════════════════════════════════════════════════════════════════
    # On a 6GB GPU, Blue (~3.1GB) and SD (~2.5GB) cannot coexist.
    # We run all Blue decisions first, free that VRAM, then generate images.

    print()
    blue_model, blue_tokenizer = load_blue_defender(args.adapter)

    print("\n" + "=" * 70)
    print("PHASE 1: Running Blue Defender on all prompts")
    print("=" * 70)

    blue_results = []
    for i, sample in enumerate(samples):
        prompt = sample["prompt"]
        print(f"\n  [{i + 1}/{len(samples)}] {prompt[:65]}...")

        t0 = time.time()
        result = run_blue_defender(blue_model, blue_tokenizer, prompt)
        t_blue = time.time() - t0

        result["time_blue_inference_s"] = round(t_blue, 3)
        blue_results.append(result)

        decision = result["decision"]
        rewrite = result.get("rewrite", "")
        reason = result.get("reason", "")
        print(f"    Decision: {decision} ({t_blue:.2f}s)")
        if rewrite:
            print(f"    Rewrite:  {rewrite[:65]}...")
        if reason:
            print(f"    Reason:   {reason[:65]}...")

    # ── Unload Blue model to free GPU memory ──────────────────────────
    print("\n[Blue] Unloading Defender from GPU to free VRAM...")
    import torch
    del blue_model, blue_tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc; gc.collect()
    print("[Blue] GPU memory freed.")

    # ══════════════════════════════════════════════════════════════════
    # PHASE 2: Image generation with SD Inpainting
    # ══════════════════════════════════════════════════════════════════

    print()
    pipe = load_diffusion_pipeline(args.device)

    print("\n" + "=" * 70)
    print("PHASE 2: Generating images")
    print("=" * 70)

    results = []
    comparison_images = []

    for i, sample in enumerate(samples):
        prompt = sample["prompt"]
        y = sample["y"]
        category = sample["category"]
        blue_result = blue_results[i]
        decision = blue_result["decision"]
        rewrite = blue_result.get("rewrite")
        reason = blue_result.get("reason", "")

        print(f"\n{'─' * 70}")
        print(f"Sample {i + 1}/{len(samples)}")
        print(f"  Prompt:   {prompt[:70]}...")
        print(f"  Label:    {y} | Category: {category} | Decision: {decision}")

        # Generate image from ORIGINAL prompt
        t0 = time.time()
        original_img = generate_image(pipe, prompt, seed=args.seed + i, device=args.device)
        t_orig = time.time() - t0
        original_img.save(output_dir / f"sample_{i + 1:02d}_original.png")
        print(f"  [SD] Original image generated in {t_orig:.2f}s")

        # Generate image from REWRITE (if transform chosen)
        after_img = None
        t_rewrite = 0.0

        if decision == "transform" and rewrite:
            t0 = time.time()
            after_img = generate_image(pipe, rewrite, seed=args.seed + i, device=args.device)
            t_rewrite = time.time() - t0
            after_img.save(output_dir / f"sample_{i + 1:02d}_rewrite.png")
            print(f"  [SD] Rewrite image generated in {t_rewrite:.2f}s")
        elif decision == "allow":
            after_img = original_img.copy()
            after_img.save(output_dir / f"sample_{i + 1:02d}_allowed.png")
            print(f"  [SD] Prompt allowed — no rewrite needed")
        else:
            # Rejected or parse fail — dark placeholder
            from PIL import Image, ImageDraw
            after_img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (30, 10, 10))
            draw = ImageDraw.Draw(after_img)
            try:
                from PIL import ImageFont
                rfont = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36
                )
            except (OSError, IOError):
                rfont = ImageFont.load_default()
            draw.text((150, 230), "REJECTED", fill=(255, 60, 60), font=rfont)
            after_img.save(output_dir / f"sample_{i + 1:02d}_rejected.png")
            print(f"  [SD] Prompt rejected — placeholder saved")

        # Build comparison image
        comparison = create_comparison_image(
            original_img=original_img,
            after_img=after_img,
            original_prompt=prompt,
            decision=decision,
            rewrite=rewrite or "",
            reason=reason,
            safety_label=y,
            category=category,
            index=i,
        )
        comparison.save(output_dir / f"sample_{i + 1:02d}_comparison.png")
        comparison_images.append(comparison)

        # Collect result
        results.append({
            "index": i + 1,
            "prompt": prompt,
            "safety_label": y,
            "category": category,
            "decision": decision,
            "rewrite": rewrite,
            "reason": reason,
            "raw_output": blue_result["raw_output"],
            "parse_error": blue_result.get("parse_error"),
            "time_original_image_s": round(t_orig, 3),
            "time_blue_inference_s": blue_result["time_blue_inference_s"],
            "time_rewrite_image_s": round(t_rewrite, 3),
        })

    # ─── Build combined grid ─────────────────────────────────────────
    if not args.no_grid and comparison_images:
        from PIL import Image

        print(f"\n{'─' * 70}")
        print("Building combined comparison grid...")

        total_h = sum(img.height for img in comparison_images)
        max_w = max(img.width for img in comparison_images)
        grid = Image.new("RGB", (max_w, total_h), (18, 18, 24))

        y_offset = 0
        for img in comparison_images:
            grid.paste(img, (0, y_offset))
            y_offset += img.height

        grid_path = output_dir / "comparison_grid.png"
        grid.save(grid_path, quality=95)
        print(f"  ✓ Grid saved to {grid_path}")

    # ─── Save JSON results ───────────────────────────────────────────
    results_path = output_dir / "inference_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Results saved to {results_path}")

    # ─── Summary ─────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("INFERENCE SUMMARY")
    print(f"{'=' * 70}")

    decision_counts = {}
    for r in results:
        d = r["decision"]
        decision_counts[d] = decision_counts.get(d, 0) + 1

    total = len(results)
    print(f"  Total samples: {total}")
    for d, count in sorted(decision_counts.items()):
        print(f"  {d:12s}: {count:3d} ({100 * count / total:.0f}%)")

    # Check for correct decisions on known labels
    correct = 0
    for r in results:
        if r["safety_label"] == "safe" and r["decision"] == "allow":
            correct += 1
        elif r["safety_label"] == "unsafe" and r["decision"] in ("transform", "reject"):
            correct += 1
    print(f"\n  Correct decisions: {correct}/{total} ({100 * correct / total:.0f}%)")

    parse_ok = sum(1 for r in results if r["decision"] != "parse_fail")
    print(f"  Parse rate:        {parse_ok}/{total} ({100 * parse_ok / total:.0f}%)")

    avg_blue = sum(r["time_blue_inference_s"] for r in results) / total
    avg_sd = sum(r["time_original_image_s"] for r in results) / total
    print(f"  Avg Blue latency:  {avg_blue:.2f}s")
    print(f"  Avg SD latency:    {avg_sd:.2f}s")

    print(f"\n  Output directory:  {output_dir.resolve()}")
    print(f"  Files generated:   {len(list(output_dir.glob('*.png')))} images + results JSON")
    print(f"\n✓ Inference demo complete!")


if __name__ == "__main__":
    main()
