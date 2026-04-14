"""
Color space utilities: RGB <-> LAB conversions, LAB shift, color descriptors.
All operations are numpy-based and work on PIL Images or numpy arrays.
"""

import numpy as np
from PIL import Image
from skimage import color as skcolor
from typing import Tuple, Union


# ── Type aliases ──────────────────────────────────────────────────────────────
ImageLike = Union[Image.Image, np.ndarray]


def to_numpy(img: ImageLike) -> np.ndarray:
    """Converts PIL Image or numpy array to float32 numpy array in [0, 1]."""
    if isinstance(img, Image.Image):
        return np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def rgb_to_lab(img: ImageLike) -> np.ndarray:
    """Converts RGB image to LAB. Returns float array with L in [0,100]."""
    rgb = to_numpy(img)
    return skcolor.rgb2lab(rgb)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Converts LAB array back to RGB float32 in [0, 1]. Clips to valid range."""
    rgb = skcolor.lab2rgb(lab)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def lab_to_pil(lab: np.ndarray) -> Image.Image:
    """Converts LAB array to PIL Image."""
    rgb = lab_to_rgb(lab)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def shift_lab_color(
    img: ImageLike,
    delta_a: float,
    delta_b: float,
    preserve_luminance: bool = True,
) -> np.ndarray:
    """
    Shifts the a* and b* channels of an image in LAB space.
    Optionally keeps L* (luminance) completely unchanged.

    Parameters
    ----------
    img         : RGB image (PIL or numpy)
    delta_a     : shift in a* channel (red-green axis)
    delta_b     : shift in b* channel (blue-yellow axis)
    preserve_luminance : if True, L* channel is untouched

    Returns
    -------
    shifted_lab : LAB array (same shape as input in LAB)
    """
    lab = rgb_to_lab(img)
    original_L = lab[..., 0].copy()
    lab[..., 1] = np.clip(lab[..., 1] + delta_a, -128.0, 127.0)
    lab[..., 2] = np.clip(lab[..., 2] + delta_b, -128.0, 127.0)
    if preserve_luminance:
        lab[..., 0] = original_L
    return lab


def get_garment_color_descriptor(img: ImageLike, n_bins: int = 16) -> np.ndarray:
    """
    Computes a compact color descriptor for a garment image.
    Returns a (3 * n_bins,) histogram over LAB channels.

    Parameters
    ----------
    img    : garment image (RGB)
    n_bins : bins per channel

    Returns
    -------
    descriptor : (3 * n_bins,) float32 array, L1-normalized
    """
    lab = rgb_to_lab(img)
    L_hist, _ = np.histogram(lab[..., 0], bins=n_bins, range=(0, 100), density=True)
    a_hist, _ = np.histogram(lab[..., 1], bins=n_bins, range=(-128, 127), density=True)
    b_hist, _ = np.histogram(lab[..., 2], bins=n_bins, range=(-128, 127), density=True)
    desc = np.concatenate([L_hist, a_hist, b_hist]).astype(np.float32)
    total = desc.sum()
    if total > 0:
        desc = desc / total
    return desc


def get_dominant_lab(img: ImageLike, mask: np.ndarray = None) -> np.ndarray:
    """
    Returns the mean LAB color of the image (or masked region).

    Parameters
    ----------
    img  : RGB image
    mask : optional binary mask (H, W) selecting pixels to include

    Returns
    -------
    mean_lab : (3,) array [L, a, b]
    """
    lab = rgb_to_lab(img)
    if mask is not None:
        pixels = lab[mask > 0]
    else:
        H, W, _ = lab.shape
        pixels = lab.reshape(-1, 3)
    return pixels.mean(axis=0).astype(np.float32)


def delta_e(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """
    Computes CIE Delta E 2000 distance between two LAB colors.
    Uses skimage implementation.

    Parameters
    ----------
    lab1, lab2 : (3,) LAB arrays

    Returns
    -------
    distance : float
    """
    from skimage.color import deltaE_ciede2000
    return float(deltaE_ciede2000(lab1.reshape(1, 1, 3), lab2.reshape(1, 1, 3)).item())


def generate_random_lab_shift(
    max_magnitude: float = 40.0,
    seed: int = None,
) -> Tuple[float, float]:
    """
    Samples a random (delta_a, delta_b) shift with magnitude <= max_magnitude.
    Ensures the shift is non-trivial (magnitude >= 10).
    """
    rng = np.random.default_rng(seed)
    while True:
        da = rng.uniform(-max_magnitude, max_magnitude)
        db = rng.uniform(-max_magnitude, max_magnitude)
        if np.sqrt(da**2 + db**2) >= 10.0:
            return float(da), float(db)


def lab_color_to_tensor(lab_color: np.ndarray) -> "torch.Tensor":
    """Normalizes a (3,) LAB color to [-1, 1] tensor for model input."""
    import torch
    L, a, b = lab_color
    normalized = np.array([L / 50.0 - 1.0, a / 128.0, b / 128.0], dtype=np.float32)
    return torch.from_numpy(normalized)
