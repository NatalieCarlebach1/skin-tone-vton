"""
TPGR — Texture-Preserving Garment Recoloring

A lightweight conditional UNet that recolors a garment image to a target
LAB color while preserving fabric texture, shadows, and patterns.

Architecture:
  - Encoder: 4 downsampling blocks with residual connections
  - Color conditioning: target LAB → embedding → injected via AdaIN at each scale
  - Decoder: 4 upsampling blocks with skip connections
  - Output: recolored garment image (3, H, W)

Key design choice: the color embedding is injected via Adaptive Instance
Normalization (AdaIN) — this scales and shifts feature statistics to match
the target color distribution while leaving spatial structure (texture) intact.

Total trainable parameters: ~8M
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# ── Building blocks ───────────────────────────────────────────────────────────

class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization: normalizes feature map,
    then scales/shifts using color-derived gamma and beta.
    """

    def __init__(self, num_features: int, color_embed_dim: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.gamma_proj = nn.Linear(color_embed_dim, num_features)
        self.beta_proj = nn.Linear(color_embed_dim, num_features)

    def forward(self, x: torch.Tensor, color_embed: torch.Tensor) -> torch.Tensor:
        """
        x           : (B, C, H, W) feature map
        color_embed : (B, color_embed_dim) color embedding
        """
        normed = self.norm(x)
        gamma = self.gamma_proj(color_embed).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_proj(color_embed).unsqueeze(-1).unsqueeze(-1)
        return normed * (1 + gamma) + beta


class ResBlock(nn.Module):
    """Residual block with AdaIN color conditioning."""

    def __init__(self, in_ch: int, out_ch: int, color_embed_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.adain1 = AdaIN(out_ch, color_embed_dim)
        self.adain2 = AdaIN(out_ch, color_embed_dim)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, color_embed: torch.Tensor) -> torch.Tensor:
        h = self.act(self.adain1(self.conv1(x), color_embed))
        h = self.adain2(self.conv2(h), color_embed)
        return self.act(h + self.skip(x))


class DownBlock(nn.Module):
    """Downsampling block: ResBlock + stride-2 conv."""

    def __init__(self, in_ch: int, out_ch: int, color_embed_dim: int):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, color_embed_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, color_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = self.res(x, color_embed)
        out = self.down(skip)
        return out, skip


class UpBlock(nn.Module):
    """Upsampling block: bilinear upsample + ResBlock + skip connection."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, color_embed_dim: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.res = ResBlock(in_ch + skip_ch, out_ch, color_embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        color_embed: torch.Tensor,
    ) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.res(x, color_embed)


# ── Color embedding ───────────────────────────────────────────────────────────

class ColorEmbedding(nn.Module):
    """
    Projects normalized LAB color (3-dim) to a rich embedding.

    Uses sinusoidal positional encoding inspired by NeRF to give
    the model fine-grained color resolution.
    """

    def __init__(self, embed_dim: int = 256, n_frequencies: int = 6):
        super().__init__()
        self.n_frequencies = n_frequencies
        # Sinusoidal features: 3 channels × 2 (sin/cos) × n_frequencies + 3 raw
        sin_dim = 3 * 2 * n_frequencies + 3
        self.mlp = nn.Sequential(
            nn.Linear(sin_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _encode_fourier(self, x: torch.Tensor) -> torch.Tensor:
        """Applies sinusoidal encoding to input tensor (B, 3)."""
        freqs = 2.0 ** torch.arange(self.n_frequencies, device=x.device, dtype=x.dtype)
        # (B, 3, n_freq)
        x_freq = x.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0) * math.pi
        encoded = torch.cat([torch.sin(x_freq), torch.cos(x_freq)], dim=-1)
        encoded = encoded.reshape(x.shape[0], -1)
        return torch.cat([x, encoded], dim=-1)

    def forward(self, lab_normalized: torch.Tensor) -> torch.Tensor:
        """
        lab_normalized : (B, 3) LAB color normalized to [-1, 1]
        Returns        : (B, embed_dim) color embedding
        """
        encoded = self._encode_fourier(lab_normalized)
        return self.mlp(encoded)


# ── Full TPGR model ───────────────────────────────────────────────────────────

class TPGR(nn.Module):
    """
    Texture-Preserving Garment Recoloring network.

    Input:  garment image (B, 3, H, W) in [-1, 1]
            target LAB color (B, 3) normalized to [-1, 1]
    Output: recolored garment (B, 3, H, W) in [-1, 1]

    Parameters
    ----------
    base_channels   : base number of channels (default 64)
    channel_mults   : channel multiplier per scale (default [1, 2, 4, 8])
    color_embed_dim : dimensionality of color embedding (default 256)
    """

    def __init__(
        self,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
        color_embed_dim: int = 256,
    ):
        super().__init__()
        C = base_channels
        ch = [C * m for m in channel_mults]   # [64, 128, 256, 512]

        self.color_embed = ColorEmbedding(embed_dim=color_embed_dim)

        # Input projection
        self.input_proj = nn.Conv2d(3, ch[0], 3, padding=1)

        # Encoder
        self.down1 = DownBlock(ch[0], ch[0], color_embed_dim)
        self.down2 = DownBlock(ch[0], ch[1], color_embed_dim)
        self.down3 = DownBlock(ch[1], ch[2], color_embed_dim)
        self.down4 = DownBlock(ch[2], ch[3], color_embed_dim)

        # Bottleneck
        self.bottleneck = ResBlock(ch[3], ch[3], color_embed_dim)

        # Decoder
        self.up4 = UpBlock(ch[3], ch[3], ch[2], color_embed_dim)
        self.up3 = UpBlock(ch[2], ch[2], ch[1], color_embed_dim)
        self.up2 = UpBlock(ch[1], ch[1], ch[0], color_embed_dim)
        self.up1 = UpBlock(ch[0], ch[0], ch[0], color_embed_dim)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Conv2d(ch[0], ch[0], 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch[0], 3, 1),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        garment: torch.Tensor,
        target_lab: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        garment    : (B, 3, H, W) garment image in [-1, 1]
        target_lab : (B, 3) normalized target LAB color in [-1, 1]

        Returns
        -------
        recolored  : (B, 3, H, W) recolored garment in [-1, 1]
        """
        # Embed target color
        c = self.color_embed(target_lab)        # (B, color_embed_dim)

        # Encode
        x = self.input_proj(garment)            # (B, ch[0], H, W)
        x, s1 = self.down1(x, c)
        x, s2 = self.down2(x, c)
        x, s3 = self.down3(x, c)
        x, s4 = self.down4(x, c)

        # Bottleneck
        x = self.bottleneck(x, c)

        # Decode with skip connections
        x = self.up4(x, s4, c)
        x = self.up3(x, s3, c)
        x = self.up2(x, s2, c)
        x = self.up1(x, s1, c)

        return self.output_proj(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str):
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({"state_dict": self.state_dict()}, path)

    def load(self, path: str, strict: bool = True):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.load_state_dict(ckpt["state_dict"], strict=strict)
