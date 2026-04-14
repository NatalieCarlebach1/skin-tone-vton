"""
Evaluation script: computes all metrics on the VITON-HD test set.

Usage:
    python evaluate.py --config configs/eval.yaml
    python evaluate.py --config configs/eval.yaml --checkpoint outputs/tpgr/final/tpgr.pt
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


def load_vitonhd_pairs(vitonhd_dir: str, split: str = "test", max_samples: int = None):
    """Yields (person_path, garment_path) pairs from VITON-HD."""
    base = Path(vitonhd_dir) / split
    pairs_file = base / "test_pairs.txt"
    if not pairs_file.exists():
        raise FileNotFoundError(f"VITON-HD pairs file not found: {pairs_file}")
    pairs = []
    with open(pairs_file) as f:
        for line in f:
            person_name, garment_name = line.strip().split()
            person_path = base / "image" / person_name
            garment_path = base / "cloth" / garment_name
            if person_path.exists() and garment_path.exists():
                pairs.append((person_path, garment_path))
    if max_samples:
        pairs = pairs[:max_samples]
    return pairs


def run_evaluation(cfg: dict, checkpoint: str = None):
    import torch
    from skin_tone_vton.pipeline import SkinToneVTONPipeline
    from skin_tone_vton.utils.metrics import (
        compute_tps, compute_ca, compute_lps,
        compute_his, compute_lpips, compute_ssim,
    )
    from skin_tone_vton.utils.color_utils import get_dominant_lab
    from skin_tone_vton.models.sue import SkinUndertoneEncoder
    from skin_tone_vton.models.chp import ColorHarmonyPredictor

    tpgr_ckpt = checkpoint or cfg["model"]["tpgr_checkpoint"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipeline = SkinToneVTONPipeline(
        tpgr_checkpoint=tpgr_ckpt,
        catvton_model_id=cfg["model"]["catvton_checkpoint"],
        device=device,
    )

    pairs = load_vitonhd_pairs(
        cfg["data"]["vitonhd_dir"],
        max_samples=cfg["evaluation"]["n_samples"],
    )
    logger.info(f"Evaluating on {len(pairs)} pairs...")

    output_dir = Path(cfg["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    sue = SkinUndertoneEncoder()   # instantiate once, reuse for all samples

    results = []
    for i, (person_path, garment_path) in enumerate(tqdm(pairs, desc="Evaluating")):
        person = Image.open(person_path).convert("RGB")
        garment = Image.open(garment_path).convert("RGB")

        result = pipeline(person, garment)

        # Metrics on garment recoloring
        target_lab = result.target_lab
        tps = compute_tps(result.original_garment, result.harmonized_garment)
        ca  = compute_ca(result.harmonized_garment, target_lab)
        lps = compute_lps(result.original_garment, result.harmonized_garment)

        profile = sue.encode(person)
        his = compute_his(profile.mean_lab, result.original_garment, result.harmonized_garment)

        # Metrics on try-on (vs original try-on as reference)
        lpips_val = compute_lpips(result.original_tryon, result.harmonized_tryon)
        ssim_val  = compute_ssim(result.original_tryon, result.harmonized_tryon)

        sample_result = {
            "idx": i,
            "person": str(person_path.name),
            "garment": str(garment_path.name),
            "harmony_score": result.harmony_score,
            "season": result.season,
            "TPS": tps,
            "CA": ca,
            "LPS": lps,
            "HIS": his,
            "LPIPS_tryon": lpips_val,
            "SSIM_tryon": ssim_val,
        }
        results.append(sample_result)

        # Save comparison image
        if i < 50:
            comparison = _make_comparison_image(
                person, result.original_garment, result.harmonized_garment,
                result.original_tryon, result.harmonized_tryon,
                result.harmony_score, result.season,
            )
            comparison.save(images_dir / f"{i:04d}_comparison.jpg")

    # Aggregate
    metrics = {k: float(np.mean([r[k] for r in results]))
               for k in ["harmony_score", "TPS", "CA", "LPS", "HIS", "LPIPS_tryon", "SSIM_tryon"]}

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info(f"  Harmony Score  (↑): {metrics['harmony_score']:.3f}")
    logger.info(f"  TPS            (↑): {metrics['TPS']:.3f}  — texture preserved")
    logger.info(f"  CA / ΔE        (↓): {metrics['CA']:.2f}   — color accuracy")
    logger.info(f"  LPS / ΔL*      (↓): {metrics['LPS']:.2f}   — luminance preserved")
    logger.info(f"  HIS            (↑): {metrics['HIS']:.3f}  — harmony improvement")
    logger.info(f"  LPIPS try-on   (↓): {metrics['LPIPS_tryon']:.3f}")
    logger.info(f"  SSIM try-on    (↑): {metrics['SSIM_tryon']:.3f}")
    logger.info("=" * 60)

    # Save results
    with open(output_dir / "results.json", "w") as f:
        json.dump({"aggregate": metrics, "per_sample": results}, f, indent=2)
    logger.info(f"Results saved to {output_dir / 'results.json'}")
    return metrics


def _make_comparison_image(
    person, orig_garment, harm_garment, orig_tryon, harm_tryon,
    score, season,
):
    """Creates a 5-column comparison strip."""
    W, H = 256, 384
    cols = [person, orig_garment, harm_garment, orig_tryon, harm_tryon]
    labels = ["Person", "Original\nGarment", "Harmonized\nGarment", "Original\nTry-On", "Harmonized\nTry-On"]
    total_W = W * len(cols)
    out = Image.new("RGB", (total_W, H + 30), (240, 240, 240))
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(out)
    for i, (img, label) in enumerate(zip(cols, labels)):
        img_r = img.resize((W, H), Image.LANCZOS)
        out.paste(img_r, (i * W, 0))
        draw.text((i * W + 5, H + 5), label, fill=(0, 0, 0))
    draw.text((0, H + 18), f"Score: {score:.2f} | Season: {season}", fill=(80, 80, 80))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_evaluation(cfg, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
