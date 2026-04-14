"""
Evaluation metrics for Skin-Tone-Aware VTON.

Standard VTON metrics:
  - FID  (Fréchet Inception Distance)
  - LPIPS (Learned Perceptual Image Patch Similarity)
  - SSIM (Structural Similarity Index)

TPGR-specific metrics:
  - TPS  (Texture Preservation Score) - LPIPS between output and original on texture channel
  - CA   (Color Accuracy) - Delta E between output dominant color and target color
  - LPS  (Luminance Preservation Score) - L1 on L* channel

Harmony metric:
  - HIS  (Harmony Improvement Score) - harmony_score(output) - harmony_score(input)
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Union

from skin_tone_vton.utils.color_utils import rgb_to_lab, get_dominant_lab, delta_e
from skin_tone_vton.utils.color_harmony import harmony_score


# ── LPIPS ─────────────────────────────────────────────────────────────────────

_lpips_model = None

def _get_lpips():
    global _lpips_model
    if _lpips_model is None:
        import lpips
        _lpips_model = lpips.LPIPS(net="vgg")
        _lpips_model.eval()
    return _lpips_model


def compute_lpips(img1: Image.Image, img2: Image.Image) -> float:
    """LPIPS perceptual distance. Lower = more similar."""
    import torchvision.transforms.functional as TF
    model = _get_lpips()
    t1 = TF.to_tensor(img1.resize((512, 384))).unsqueeze(0) * 2 - 1
    t2 = TF.to_tensor(img2.resize((512, 384))).unsqueeze(0) * 2 - 1
    with torch.no_grad():
        return float(model(t1, t2).item())


# ── SSIM ──────────────────────────────────────────────────────────────────────

def compute_ssim(img1: Image.Image, img2: Image.Image) -> float:
    """Structural Similarity Index. Higher = more similar."""
    from skimage.metrics import structural_similarity as ssim
    a1 = np.array(img1.resize((512, 384)).convert("RGB"))
    a2 = np.array(img2.resize((512, 384)).convert("RGB"))
    return float(ssim(a1, a2, channel_axis=2, data_range=255))


# ── FID ───────────────────────────────────────────────────────────────────────

def compute_fid(real_dir: str, fake_dir: str) -> float:
    """
    Computes FID between two directories of images using clean-fid.
    Lower = better.
    """
    from cleanfid import fid
    return float(fid.compute_fid(real_dir, fake_dir))


# ── TPS: Texture Preservation Score ──────────────────────────────────────────

def compute_tps(original: Image.Image, recolored: Image.Image) -> float:
    """
    Texture Preservation Score: measures how well texture is preserved after recoloring.
    Extracts L* (luminance) channel only — texture lives in luminance, not color.

    Returns SSIM on L* channel. Higher = better texture preservation.
    """
    from skimage.metrics import structural_similarity as ssim

    lab_orig = rgb_to_lab(original)
    lab_rcol = rgb_to_lab(recolored)

    L_orig = lab_orig[..., 0]
    L_rcol = lab_rcol[..., 0]

    # Resize for consistency
    from skimage.transform import resize
    L_orig = resize(L_orig, (384, 512))
    L_rcol = resize(L_rcol, (384, 512))

    return float(ssim(L_orig, L_rcol, data_range=100.0))


# ── CA: Color Accuracy ────────────────────────────────────────────────────────

def compute_ca(recolored: Image.Image, target_lab: np.ndarray) -> float:
    """
    Color Accuracy: Delta E distance between the dominant color of the
    recolored garment and the target LAB color. Lower = more accurate.

    Parameters
    ----------
    recolored   : recolored garment image
    target_lab  : (3,) target LAB color

    Returns
    -------
    delta_e_value : float (lower = better, < 5 is good, < 2 is excellent)
    """
    actual_lab = get_dominant_lab(recolored)
    return delta_e(actual_lab, target_lab)


# ── LPS: Luminance Preservation Score ────────────────────────────────────────

def compute_lps(original: Image.Image, recolored: Image.Image) -> float:
    """
    Luminance Preservation Score: mean absolute difference of L* channels.
    Lower = better luminance preservation.
    """
    lab_orig = rgb_to_lab(original)
    lab_rcol = rgb_to_lab(recolored)
    return float(np.abs(lab_orig[..., 0] - lab_rcol[..., 0]).mean())


# ── HIS: Harmony Improvement Score ───────────────────────────────────────────

def compute_his(
    skin_lab: np.ndarray,
    original_garment: Image.Image,
    recolored_garment: Image.Image,
) -> float:
    """
    Harmony Improvement Score: measures how much the recoloring improves
    color harmony with the wearer's skin tone.

    Returns harmony_after - harmony_before. Positive = improvement.
    """
    orig_lab = get_dominant_lab(original_garment)
    rcol_lab = get_dominant_lab(recolored_garment)

    score_before = harmony_score(skin_lab, orig_lab)
    score_after = harmony_score(skin_lab, rcol_lab)

    return float(score_after - score_before)


# ── Batch evaluation ──────────────────────────────────────────────────────────

def evaluate_batch(
    originals: List[Image.Image],
    recolored: List[Image.Image],
    targets_lab: List[np.ndarray],
    skin_labs: List[np.ndarray],
) -> dict:
    """
    Runs all metrics on a batch and returns a summary dict.
    """
    tps_scores, ca_scores, lps_scores, his_scores = [], [], [], []
    lpips_scores, ssim_scores = [], []

    for orig, rcol, tgt, skin in zip(originals, recolored, targets_lab, skin_labs):
        tps_scores.append(compute_tps(orig, rcol))
        ca_scores.append(compute_ca(rcol, tgt))
        lps_scores.append(compute_lps(orig, rcol))
        his_scores.append(compute_his(skin, orig, rcol))
        lpips_scores.append(compute_lpips(orig, rcol))
        ssim_scores.append(compute_ssim(orig, rcol))

    return {
        "TPS_mean":   float(np.mean(tps_scores)),    # higher better
        "CA_mean":    float(np.mean(ca_scores)),     # lower better (Delta E)
        "LPS_mean":   float(np.mean(lps_scores)),    # lower better
        "HIS_mean":   float(np.mean(his_scores)),    # higher better
        "LPIPS_mean": float(np.mean(lpips_scores)),  # lower better
        "SSIM_mean":  float(np.mean(ssim_scores)),   # higher better
    }
