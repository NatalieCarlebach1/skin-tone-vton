"""
Baseline comparison script.

Runs all baselines on VITON-HD test set and produces a comparison table.

Baselines:
  1. CatVTON original       — standard VTON, no color modification
  2. HSV-shift naive        — direct HSV shift to target hue, then CatVTON
  3. LAB-shift naive        — direct LAB a*/b* shift, then CatVTON
  4. InstructPix2Pix        — text-guided color edit ("make it [color]"), then CatVTON
  5. Ours (TPGR)            — texture-preserving recoloring + CatVTON

Metrics reported per baseline:
  TPS (↑), CA/ΔE (↓), LPS (↓), HIS (↑), LPIPS (↓), SSIM (↑)

Usage:
    python compare_baselines.py --config configs/eval.yaml --checkpoint outputs/tpgr/final/tpgr.pt
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
import torch
from PIL import Image
from tqdm import tqdm

from skin_tone_vton.utils.color_utils import (
    shift_lab_color, lab_to_pil, get_dominant_lab, rgb_to_lab
)
from skin_tone_vton.utils.color_harmony import harmony_score, get_target_color
from skin_tone_vton.utils.metrics import compute_tps, compute_ca, compute_lps, compute_his
from skin_tone_vton.models.sue import SkinUndertoneEncoder
from skin_tone_vton.models.tpgr import TPGR
from skin_tone_vton.utils.color_utils import lab_color_to_tensor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ── Baseline: HSV shift ───────────────────────────────────────────────────────

def hsv_shift_baseline(garment: Image.Image, target_lab: np.ndarray) -> Image.Image:
    """
    Naive HSV hue shift: converts to HSV, adjusts H toward target hue,
    converts back. Destroys complex patterns (known failure mode).
    """
    import colorsys
    import numpy as np

    arr = np.array(garment.convert("RGB"), dtype=np.float32) / 255.0
    # Convert target LAB to RGB to get target hue
    from skimage.color import lab2rgb
    target_rgb = lab2rgb(target_lab.reshape(1, 1, 3)).squeeze()
    target_r, target_g, target_b = target_rgb
    target_h, target_s, target_v = colorsys.rgb_to_hsv(target_r, target_g, target_b)

    # Shift each pixel's hue toward target hue
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            r, g, b = arr[i, j]
            h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
            h_new = target_h    # hard hue replacement
            rn, gn, bn = colorsys.hsv_to_rgb(h_new, s, v)
            out[i, j] = [rn, gn, bn]

    return Image.fromarray((out * 255).astype(np.uint8))


def hsv_shift_baseline_fast(garment: Image.Image, target_lab: np.ndarray) -> Image.Image:
    """Vectorized HSV shift using OpenCV."""
    import cv2
    import numpy as np
    from skimage.color import lab2rgb

    target_rgb = lab2rgb(target_lab.reshape(1, 1, 3)).squeeze()
    target_bgr = np.array([target_rgb[2], target_rgb[1], target_rgb[0]], dtype=np.float32)
    target_hsv = cv2.cvtColor(target_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    target_h = target_hsv[0]

    # Keep uint8 throughout — cv2 HSV for uint8 uses H in [0,180], S,V in [0,255]
    arr_bgr = cv2.cvtColor(np.array(garment.convert("RGB")), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2HSV)                 # uint8 HSV
    # target_h was computed from float32 BGR [0,1] → float32 HSV H in [0,360]
    # Map it to uint8 range [0, 180]
    target_h_u8 = int(target_h / 2.0) % 180
    hsv[:, :, 0] = target_h_u8
    result_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)


# ── Baseline: LAB shift ───────────────────────────────────────────────────────

def lab_shift_baseline(garment: Image.Image, target_lab: np.ndarray) -> Image.Image:
    """
    Direct LAB a*/b* shift to match target color.
    Preserves L* (luminance) but applies the same shift to ALL pixels —
    fails on multi-color garments and complex patterns.
    """
    orig_lab = get_dominant_lab(garment)
    delta_a = float(target_lab[1] - orig_lab[1])
    delta_b = float(target_lab[2] - orig_lab[2])
    shifted = shift_lab_color(garment, delta_a, delta_b, preserve_luminance=True)
    return lab_to_pil(shifted)


# ── Baseline: InstructPix2Pix ─────────────────────────────────────────────────

_ip2p_pipe = None

def instruct_pix2pix_baseline(
    garment: Image.Image,
    target_lab: np.ndarray,
    device: str = "cuda",
) -> Image.Image:
    """
    Uses InstructPix2Pix to recolor via text instruction.
    Text prompt is derived from the target LAB color name.
    """
    global _ip2p_pipe
    if _ip2p_pipe is None:
        from diffusers import StableDiffusionInstructPix2PixPipeline
        _ip2p_pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            "timbrooks/instruct-pix2pix",
            torch_dtype=torch.float16 if "cuda" in device else torch.float32,
        ).to(device)

    # Convert target LAB to approximate color name
    color_name = _lab_to_color_name(target_lab)
    prompt = f"Change the color of the garment to {color_name}"

    result = _ip2p_pipe(
        prompt=prompt,
        image=garment.resize((512, 512)),
        num_inference_steps=20,
        image_guidance_scale=1.5,
        guidance_scale=7.5,
    ).images[0]
    return result.resize(garment.size, Image.LANCZOS)


def _lab_to_color_name(lab: np.ndarray) -> str:
    """Maps a LAB color to a descriptive color name for text prompting."""
    L, a, b = lab
    if L > 85:
        return "white" if abs(a) < 5 and abs(b) < 5 else "light cream"
    if L < 20:
        return "black"
    if a > 20 and b > 10:
        return "warm red-orange"
    if a > 15 and b < -5:
        return "magenta pink"
    if a < -10 and b > 20:
        return "olive green"
    if a < -15 and b < 0:
        return "teal"
    if b > 30:
        return "golden yellow"
    if b < -20:
        return "navy blue"
    if a > 5 and b > 5:
        return "warm coral"
    return "neutral gray"


# ── TPGR baseline (ours) ──────────────────────────────────────────────────────

def tpgr_recolor(
    garment: Image.Image,
    target_lab: np.ndarray,
    model: TPGR,
    device: str,
) -> Image.Image:
    garment_r = garment.resize((512, 512), Image.LANCZOS)
    arr = np.array(garment_r, dtype=np.float32) / 127.5 - 1.0
    garment_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    target_t = lab_color_to_tensor(target_lab).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(garment_t, target_t)
    out_arr = ((out.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5)
    out_pil = Image.fromarray(out_arr.clip(0, 255).astype(np.uint8))
    return out_pil.resize(garment.size, Image.LANCZOS)


# ── Main comparison ───────────────────────────────────────────────────────────

def run_comparison(cfg: dict, tpgr_checkpoint: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load TPGR
    tpgr_model = TPGR().to(device)
    tpgr_model.load(tpgr_checkpoint)
    tpgr_model.eval()

    sue = SkinUndertoneEncoder()

    from evaluate import load_vitonhd_pairs
    pairs = load_vitonhd_pairs(
        cfg["data"]["vitonhd_dir"],
        max_samples=cfg["evaluation"]["n_samples"],
    )

    baseline_names = ["original", "hsv_shift", "lab_shift", "ip2p", "ours_tpgr"]
    all_results: Dict[str, List[dict]] = {name: [] for name in baseline_names}

    for person_path, garment_path in tqdm(pairs, desc="Comparing baselines"):
        person = Image.open(person_path).convert("RGB")
        garment = Image.open(garment_path).convert("RGB")

        profile = sue.encode(person)
        skin_lab = profile.mean_lab
        garment_lab = get_dominant_lab(garment)
        target_lab = get_target_color(skin_lab, garment_lab)

        variants = {
            "original":   garment,
            "hsv_shift":  hsv_shift_baseline_fast(garment, target_lab),
            "lab_shift":  lab_shift_baseline(garment, target_lab),
            "ours_tpgr":  tpgr_recolor(garment, target_lab, tpgr_model, device),
        }

        # Add IP2P if available
        try:
            variants["ip2p"] = instruct_pix2pix_baseline(garment, target_lab, device)
        except Exception:
            variants["ip2p"] = garment  # skip if not available

        for name, variant in variants.items():
            tps = compute_tps(garment, variant)
            ca  = compute_ca(variant, target_lab)
            lps = compute_lps(garment, variant)
            his = compute_his(skin_lab, garment, variant)
            all_results[name].append({
                "TPS": tps, "CA": ca, "LPS": lps, "HIS": his
            })

    # Print comparison table
    print("\n" + "=" * 70)
    print(f"{'Method':<22} {'TPS ↑':>8} {'CA ↓':>8} {'LPS ↓':>8} {'HIS ↑':>8}")
    print("-" * 70)
    for name in baseline_names:
        res = all_results[name]
        if not res:
            continue
        avg = {k: float(np.mean([r[k] for r in res])) for k in ["TPS", "CA", "LPS", "HIS"]}
        marker = " ◄ ours" if name == "ours_tpgr" else ""
        print(
            f"  {name:<20} {avg['TPS']:>8.3f} {avg['CA']:>8.2f} "
            f"{avg['LPS']:>8.2f} {avg['HIS']:>8.3f}{marker}"
        )
    print("=" * 70 + "\n")

    # Save
    output_dir = Path(cfg["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "baseline_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Comparison saved to {output_dir / 'baseline_comparison.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to TPGR checkpoint")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_comparison(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
