"""
Trainer for TPGR (Texture-Preserving Garment Recoloring).

Training objective:
  L = λ_lpips × LPIPS(pred, target)           # perceptual similarity
    + λ_lab   × ΔE_LAB(pred_color, target_lab) # color accuracy
    + λ_lum   × L1(pred_L*, target_L*)         # luminance preservation

All components (LPIPS, LAB converter) are differentiable.
"""

from __future__ import annotations
import os
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from accelerate import Accelerator
from tqdm import tqdm

from skin_tone_vton.models.tpgr import TPGR
from skin_tone_vton.data.dresscode_dataset import build_dresscode_dataloader
from skin_tone_vton.utils.color_utils import rgb_to_lab

logger = logging.getLogger(__name__)


def lab_loss(pred_rgb: torch.Tensor, target_lab_color: torch.Tensor) -> torch.Tensor:
    """
    Differentiable color accuracy loss.
    Computes mean LAB color of pred and compares to target using L2 in LAB.

    pred_rgb         : (B, 3, H, W) in [-1, 1]
    target_lab_color : (B, 3) normalized LAB in [-1, 1]
    """
    # Convert pred from [-1,1] to [0,1] RGB
    pred_01 = (pred_rgb + 1.0) / 2.0

    # Approximate RGB→LAB via sRGB linearization (differentiable)
    # Using simplified D65 illuminant transformation
    def linearize(c):
        return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    def rgb_to_xyz(rgb):
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        r, g, b = linearize(r), linearize(g), linearize(b)
        X = 0.4124 * r + 0.3576 * g + 0.1805 * b
        Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        Z = 0.0193 * r + 0.1192 * g + 0.9505 * b
        return torch.stack([X, Y, Z], dim=1)

    def f(t):
        delta = 6.0 / 29.0
        return torch.where(t > delta**3, t ** (1.0 / 3.0), t / (3 * delta**2) + 4.0 / 29.0)

    # Spatial mean of pred_01: (B, 3)
    pred_mean = pred_01.mean(dim=[2, 3])
    xyz = rgb_to_xyz(pred_mean)

    # D65 white point normalization
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    fx = f(xyz[:, 0] / Xn)
    fy = f(xyz[:, 1] / Yn)
    fz = f(xyz[:, 2] / Zn)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    pred_lab = torch.stack([L, a, b], dim=1)   # (B, 3)

    # Denormalize target_lab_color from [-1,1] back to LAB range
    L_t = (target_lab_color[:, 0] + 1.0) * 50.0
    a_t = target_lab_color[:, 1] * 128.0
    b_t = target_lab_color[:, 2] * 128.0
    target_lab_denorm = torch.stack([L_t, a_t, b_t], dim=1)

    return F.mse_loss(pred_lab, target_lab_denorm)


def luminance_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    L1 loss on the luminance (Y) channel only.
    Ensures shadows and texture structure are preserved.

    pred, target: (B, 3, H, W) in [-1, 1]
    """
    def rgb_luminance(x):
        x_01 = (x + 1.0) / 2.0
        return 0.2126 * x_01[:, 0] + 0.7152 * x_01[:, 1] + 0.0722 * x_01[:, 2]

    return F.l1_loss(rgb_luminance(pred), rgb_luminance(target))


class TPGRTrainer:
    """
    Handles training loop, checkpointing, and logging for TPGR.
    Uses HuggingFace Accelerate for mixed precision + multi-GPU.
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.accelerator = Accelerator(
            mixed_precision=config["training"]["mixed_precision"],
            gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
            log_with="wandb" if config["logging"]["use_wandb"] else None,
        )

        # Model
        self.model = TPGR(
            base_channels=config["model"]["unet_base_channels"],
            channel_mults=tuple(config["model"]["unet_channel_mults"]),
            color_embed_dim=config["model"]["color_embed_dim"],
        )

        # LPIPS loss
        import lpips
        self.lpips_loss = lpips.LPIPS(net="vgg")

        # Optimizer & scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config["training"]["learning_rate"],
            betas=(0.9, 0.999),
            weight_decay=1e-4,
        )
        warmup_steps = config["training"].get("lr_warmup_steps", 500)
        warmup = LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=config["training"]["num_steps"] - warmup_steps,
            eta_min=1e-6,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )

        # Dataloaders
        self.train_loader = build_dresscode_dataloader(
            dresscode_dir=config["data"]["dresscode_dir"],
            batch_size=config["data"]["batch_size"],
            image_size=config["data"]["image_size"],
            num_shifts=config["data"]["num_color_shifts"],
            lab_shift_range=config["data"]["lab_shift_range"],
            split="train",
            num_workers=config["data"]["num_workers"],
        )
        self.val_loader = build_dresscode_dataloader(
            dresscode_dir=config["data"]["dresscode_dir"],
            batch_size=config["data"]["batch_size"],
            image_size=config["data"]["image_size"],
            num_shifts=config["data"]["num_color_shifts"],
            lab_shift_range=config["data"]["lab_shift_range"],
            split="val",
            num_workers=config["data"]["num_workers"],
        )

        # Accelerate prepare
        (
            self.model,
            self.lpips_loss,
            self.optimizer,
            self.train_loader,
            self.val_loader,
        ) = self.accelerator.prepare(
            self.model,
            self.lpips_loss,
            self.optimizer,
            self.train_loader,
            self.val_loader,
        )

        self.output_dir = Path(config["training"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.λ_lpips = config["loss"]["lambda_lpips"]
        self.λ_lab = config["loss"]["lambda_lab"]
        self.λ_lum = config["loss"]["lambda_luminance"]

    def train(self):
        cfg = self.cfg["training"]
        step = 0
        data_iter = iter(self.train_loader)

        pbar = tqdm(
            total=cfg["num_steps"],
            disable=not self.accelerator.is_main_process,
            desc="Training TPGR",
        )

        while step < cfg["num_steps"]:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)

            with self.accelerator.accumulate(self.model):
                pred = self.model(batch["garment"], batch["target_lab"])

                # Losses
                l_lpips = self.lpips_loss(pred, batch["recolored"]).mean()
                l_lab = lab_loss(pred, batch["target_lab"])
                l_lum = luminance_loss(pred, batch["recolored"])

                loss = self.λ_lpips * l_lpips + self.λ_lab * l_lab + self.λ_lum * l_lum

                self.accelerator.backward(loss)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            if step % cfg["log_every"] == 0 and self.accelerator.is_main_process:
                logger.info(
                    f"step={step:06d} loss={loss.item():.4f} "
                    f"lpips={l_lpips.item():.4f} lab={l_lab.item():.4f} lum={l_lum.item():.4f} "
                    f"lr={self.scheduler.get_last_lr()[0]:.2e}"
                )

            if step % cfg["save_every"] == 0 and step > 0 and self.accelerator.is_main_process:
                self._save_checkpoint(step)
                self._validate(step)

            step += 1
            pbar.update(1)

        pbar.close()
        if self.accelerator.is_main_process:
            self._save_checkpoint(step, final=True)
        logger.info("Training complete.")

    def _validate(self, step: int):
        self.model.eval()
        val_losses = []
        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                if i >= 50:
                    break
                pred = self.model(batch["garment"], batch["target_lab"])
                l_lum = luminance_loss(pred, batch["recolored"])
                l_lab = lab_loss(pred, batch["target_lab"])
                val_losses.append((l_lum + l_lab).item())

        avg = sum(val_losses) / len(val_losses) if val_losses else 0.0
        logger.info(f"  val_loss={avg:.4f} @ step {step}")
        self.model.train()

    def _save_checkpoint(self, step: int, final: bool = False):
        name = "final" if final else f"checkpoint_{step:06d}"
        path = self.output_dir / name / "tpgr.pt"
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.save(str(path))
        logger.info(f"Saved checkpoint: {path}")
