"""
SUE — Skin Undertone Encoder (rule-based, no training required).

Extracts skin pixels from a person image using face/body parsing,
then classifies undertone and season using LAB color statistics.

No neural network weights — purely deterministic color science.
"""

from __future__ import annotations
import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import Optional

from skin_tone_vton.utils.color_utils import rgb_to_lab, get_dominant_lab
from skin_tone_vton.utils.color_harmony import (
    classify_undertone,
    classify_season,
    get_season_description,
    SEASONS,
)


@dataclass
class SkinProfile:
    """Complete skin color profile for a person."""
    mean_lab: np.ndarray          # (3,) mean skin LAB color
    undertone: str                 # "warm" | "cool" | "neutral"
    season: str                    # one of 12 season keys
    season_name: str               # human-readable season name
    description: str               # recommended colors description
    fitzpatrick: int               # 1-6 Fitzpatrick scale estimate


def _estimate_fitzpatrick(L: float) -> int:
    """
    Estimates Fitzpatrick skin type from LAB luminance (L*).
    Type I (very fair) → Type VI (very dark).
    """
    if L > 75:   return 1
    if L > 65:   return 2
    if L > 55:   return 3
    if L > 45:   return 4
    if L > 35:   return 5
    return 6


def _extract_skin_mask_simple(img_array: np.ndarray) -> np.ndarray:
    """
    Heuristic skin detection in YCrCb color space.
    Works without any neural network.

    Parameters
    ----------
    img_array : (H, W, 3) uint8 RGB array

    Returns
    -------
    mask : (H, W) bool array, True = skin pixel
    """
    import cv2
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    # Standard skin detection range (Gomez & Morales thresholds)
    mask = (
        (Cr >= 133) & (Cr <= 173) &
        (Cb >= 77)  & (Cb <= 127) &
        (Y  >= 30)
    )
    return mask


def _extract_skin_mask_bisenet(
    img: Image.Image,
    device: str = "cpu",
) -> Optional[np.ndarray]:
    """
    Uses BiSeNet face parser to get precise skin mask.
    Falls back to heuristic if BiSeNet is not available.

    BiSeNet label 1 = skin, 2 = left brow, 3 = right brow, etc.
    """
    try:
        import torch
        from torchvision import transforms

        # Try to load BiSeNet (face-parsing.PyTorch)
        # User should run: pip install face-parsing-pytorch
        from model import BiSeNet  # face-parsing.PyTorch package

        n_classes = 19
        net = BiSeNet(n_classes=n_classes)
        net.load_state_dict(torch.load(
            "cache/models/bisenet/79999_iter.pth",
            map_location=device,
        ))
        net.eval().to(device)

        to_tensor = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        with torch.no_grad():
            img_t = to_tensor(img).unsqueeze(0).to(device)
            out = net(img_t)[0]
            parsing = out.squeeze(0).argmax(0).cpu().numpy()

        # Label 1 = skin in BiSeNet face-parsing
        orig_size = img.size  # (W, H)
        from skimage.transform import resize
        mask = resize(
            (parsing == 1).astype(float),
            (orig_size[1], orig_size[0]),
            order=0,
        ).astype(bool)
        return mask

    except Exception:
        return None


class SkinUndertoneEncoder:
    """
    Rule-based skin undertone encoder.

    Extracts skin region from person image and classifies
    undertone + season using LAB color statistics.
    """

    def __init__(self, use_bisenet: bool = False, device: str = "cpu"):
        self.use_bisenet = use_bisenet
        self.device = device

    def encode(self, person_image: Image.Image) -> SkinProfile:
        """
        Extracts skin tone profile from a person image.

        Parameters
        ----------
        person_image : PIL RGB image of the person

        Returns
        -------
        SkinProfile : complete skin color profile
        """
        img_array = np.array(person_image.convert("RGB"))

        # Get skin mask
        mask = None
        if self.use_bisenet:
            mask = _extract_skin_mask_bisenet(person_image, self.device)

        if mask is None:
            mask = _extract_skin_mask_simple(img_array)

        # Fallback: use whole image center strip if no skin found
        if mask.sum() < 100:
            H, W = mask.shape
            mask = np.zeros_like(mask)
            mask[H // 4: 3 * H // 4, W // 4: 3 * W // 4] = True

        # Extract LAB from skin pixels
        lab_img = rgb_to_lab(img_array.astype(np.float32) / 255.0)
        skin_lab = lab_img[mask].mean(axis=0).astype(np.float32)

        undertone = classify_undertone(skin_lab)
        season = classify_season(skin_lab)
        season_obj = SEASONS[season]

        return SkinProfile(
            mean_lab=skin_lab,
            undertone=undertone,
            season=season,
            season_name=season_obj.name,
            description=season_obj.description,
            fitzpatrick=_estimate_fitzpatrick(float(skin_lab[0])),
        )

    def get_skin_lab_tensor(self, person_image: Image.Image):
        """Convenience: returns skin LAB as normalized tensor."""
        from skin_tone_vton.utils.color_utils import lab_color_to_tensor
        profile = self.encode(person_image)
        return lab_color_to_tensor(profile.mean_lab)
