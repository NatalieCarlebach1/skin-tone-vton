"""
DressCode Dataset loader for TPGR training.

For each garment in DressCode, we synthetically generate N recolored variants
by shifting the a* and b* channels in LAB space while preserving L* (luminance).

This gives us paired (original, recolored, target_lab) triplets for supervised
training of TPGR — no manual annotation required.

DressCode structure expected:
  dresscode_dir/
    upper_body/
      images/  *.jpg  (person images)
      images/  *_1.jpg (garment flat-lay images — suffix _1)
    lower_body/
      images/  ...
    dresses/
      images/  ...

Download: python scripts/download_dresscode.py
"""

from __future__ import annotations
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from skin_tone_vton.utils.color_utils import (
    shift_lab_color,
    lab_to_pil,
    get_dominant_lab,
    generate_random_lab_shift,
    lab_color_to_tensor,
)


class DressCodeRecolorDataset(Dataset):
    """
    Generates (original_garment, recolored_garment, target_lab) triplets
    on-the-fly from DressCode garment images.

    Each garment is paired with `num_shifts` randomly recolored versions,
    giving total_samples = len(garments) × num_shifts pairs.

    Parameters
    ----------
    dresscode_dir    : path to DressCode root
    categories       : which garment categories to include
    image_size       : resize to (image_size, image_size)
    num_shifts       : number of synthetic recolorings per garment
    lab_shift_range  : maximum LAB a*/b* shift magnitude
    split            : "train" or "val"
    val_fraction     : fraction of data to reserve for val
    seed             : random seed for reproducibility
    """

    CATEGORIES = ["upper_body", "lower_body", "dresses"]

    def __init__(
        self,
        dresscode_dir: str,
        categories: List[str] = None,
        image_size: int = 512,
        num_shifts: int = 8,
        lab_shift_range: float = 40.0,
        split: str = "train",
        val_fraction: float = 0.05,
        seed: int = 42,
    ):
        self.dresscode_dir = Path(dresscode_dir)
        self.categories = categories or self.CATEGORIES
        self.image_size = image_size
        self.num_shifts = num_shifts
        self.lab_shift_range = lab_shift_range
        self.split = split
        self.seed = seed

        self.garment_paths = self._collect_garment_paths()

        # Train / val split
        rng = random.Random(seed)
        rng.shuffle(self.garment_paths)
        n_val = max(1, int(len(self.garment_paths) * val_fraction))
        if split == "val":
            self.garment_paths = self.garment_paths[:n_val]
        else:
            self.garment_paths = self.garment_paths[n_val:]

        # Pre-generate shift parameters for reproducibility
        np_rng = np.random.default_rng(seed)
        self.shifts: List[Tuple[float, float]] = []
        for _ in range(len(self.garment_paths) * num_shifts):
            while True:
                da = np_rng.uniform(-lab_shift_range, lab_shift_range)
                db = np_rng.uniform(-lab_shift_range, lab_shift_range)
                if np.sqrt(da**2 + db**2) >= 10.0:
                    self.shifts.append((float(da), float(db)))
                    break

    def _collect_garment_paths(self) -> List[Path]:
        """Finds all garment flat-lay images in DressCode."""
        paths = []
        for cat in self.categories:
            cat_dir = self.dresscode_dir / cat / "images"
            if not cat_dir.exists():
                continue
            # DressCode garment images have suffix _1 (e.g., 000001_1.jpg)
            garment_imgs = sorted(cat_dir.glob("*_1.jpg")) + sorted(cat_dir.glob("*_1.png"))
            paths.extend(garment_imgs)
        return paths

    def __len__(self) -> int:
        return len(self.garment_paths) * self.num_shifts

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        garment_idx = idx // self.num_shifts
        shift_idx = idx % self.num_shifts
        shift_flat = garment_idx * self.num_shifts + shift_idx

        garment_path = self.garment_paths[garment_idx]
        delta_a, delta_b = self.shifts[shift_flat]

        # Load garment
        garment_pil = Image.open(garment_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.LANCZOS
        )

        # Synthetically recolor: shift a* and b*, keep L* identical
        shifted_lab = shift_lab_color(garment_pil, delta_a, delta_b, preserve_luminance=True)
        recolored_pil = lab_to_pil(shifted_lab)

        # Ground truth target color = dominant LAB of recolored garment
        target_lab = get_dominant_lab(recolored_pil)
        target_lab_tensor = lab_color_to_tensor(target_lab)

        # Convert to tensors in [-1, 1]
        def to_tensor(img: Image.Image) -> torch.Tensor:
            arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1)

        return {
            "garment":      to_tensor(garment_pil),    # (3, H, W) original
            "recolored":    to_tensor(recolored_pil),  # (3, H, W) target
            "target_lab":   target_lab_tensor,          # (3,) normalized LAB
            "delta_a":      torch.tensor(delta_a, dtype=torch.float32),
            "delta_b":      torch.tensor(delta_b, dtype=torch.float32),
        }


def build_dresscode_dataloader(
    dresscode_dir: str,
    batch_size: int = 8,
    image_size: int = 512,
    num_shifts: int = 8,
    lab_shift_range: float = 40.0,
    split: str = "train",
    num_workers: int = 4,
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    """Convenience factory."""
    dataset = DressCodeRecolorDataset(
        dresscode_dir=dresscode_dir,
        image_size=image_size,
        num_shifts=num_shifts,
        lab_shift_range=lab_shift_range,
        split=split,
        seed=seed,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
