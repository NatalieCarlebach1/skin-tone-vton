"""
Full Skin-Tone-Aware VTON Pipeline.

Given a person image + garment image:
  1. SUE: extract skin undertone → skin_lab
  2. CHP: compute harmony score + target color → target_lab
  3. TPGR: recolor garment to target_lab → harmonized_garment
  4. CatVTON (frozen): try-on with original garment → original_tryon
  5. CatVTON (frozen): try-on with harmonized garment → harmonized_tryon

Output:
  - original_tryon      : PIL Image
  - harmonized_tryon    : PIL Image
  - harmony_score       : float
  - season              : str
  - explanation         : str
"""

from __future__ import annotations
import torch
import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import Optional

from skin_tone_vton.models.sue import SkinUndertoneEncoder
from skin_tone_vton.models.chp import ColorHarmonyPredictor
from skin_tone_vton.models.tpgr import TPGR
from skin_tone_vton.utils.color_utils import lab_color_to_tensor


@dataclass
class VTONResult:
    original_tryon: Image.Image
    harmonized_tryon: Image.Image
    original_garment: Image.Image
    harmonized_garment: Image.Image
    harmony_score: float
    season: str
    season_name: str
    explanation: str
    target_lab: np.ndarray


class SkinToneVTONPipeline:
    """
    End-to-end skin-tone-aware virtual try-on pipeline.

    Parameters
    ----------
    tpgr_checkpoint   : path to trained TPGR .pt file
    catvton_model_id  : HuggingFace model ID or local path for CatVTON
    device            : "cuda" | "cpu"
    harmony_threshold : below this score, garment is recolored
    """

    def __init__(
        self,
        tpgr_checkpoint: str,
        catvton_model_id: str = "zhengchong/CatVTON",
        device: str = "cuda",
        harmony_threshold: float = 0.6,
    ):
        self.device = device

        # SUE and CHP are rule-based — no weights to load
        self.sue = SkinUndertoneEncoder(use_bisenet=False, device=device)
        self.chp = ColorHarmonyPredictor(harmony_threshold=harmony_threshold)

        # TPGR — load trained checkpoint
        self.tpgr = TPGR().to(device)
        self.tpgr.load(tpgr_checkpoint)
        self.tpgr.eval()

        # CatVTON — load from HuggingFace or local
        self.catvton = self._load_catvton(catvton_model_id, device)

    def _load_catvton(self, model_id: str, device: str):
        """
        Loads CatVTON pipeline from HuggingFace.
        CatVTON concatenates person + garment and runs inpainting.
        """
        try:
            from diffusers import StableDiffusionInpaintPipeline
            pipe = StableDiffusionInpaintPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if "cuda" in device else torch.float32,
            ).to(device)
            pipe.set_progress_bar_config(disable=True)
            return pipe
        except Exception as e:
            print(f"Warning: could not load CatVTON ({e}). VTON step will be skipped.")
            return None

    @torch.no_grad()
    def recolor_garment(
        self,
        garment: Image.Image,
        target_lab: np.ndarray,
    ) -> Image.Image:
        """Applies TPGR to recolor a garment to the target LAB color."""
        # Preprocess garment
        garment_resized = garment.resize((512, 512), Image.LANCZOS)
        arr = np.array(garment_resized, dtype=np.float32) / 127.5 - 1.0
        garment_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Target color tensor
        target_t = lab_color_to_tensor(target_lab).unsqueeze(0).to(self.device)

        # Recolor
        recolored_t = self.tpgr(garment_t, target_t)

        # Convert back to PIL
        recolored_arr = ((recolored_t.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5)
        recolored_arr = recolored_arr.clip(0, 255).astype(np.uint8)
        return Image.fromarray(recolored_arr).resize(garment.size, Image.LANCZOS)

    def _run_catvton(
        self,
        person: Image.Image,
        garment: Image.Image,
    ) -> Image.Image:
        """
        Runs CatVTON try-on.
        Falls back to a simple composite overlay if CatVTON not loaded.
        """
        if self.catvton is None:
            # Fallback: simple alpha composite for demo purposes
            person_r = person.resize((768, 1024), Image.LANCZOS)
            garment_r = garment.resize((300, 300), Image.LANCZOS)
            result = person_r.copy()
            result.paste(garment_r, (234, 200), garment_r.convert("RGBA"))
            return result

        # Standard CatVTON call
        person_r = person.resize((768, 1024), Image.LANCZOS)
        garment_r = garment.resize((768, 1024), Image.LANCZOS)

        result = self.catvton(
            prompt="a person wearing the garment",
            image=person_r,
            mask_image=self._get_body_mask(person_r),
            height=1024,
            width=768,
            guidance_scale=2.5,
            num_inference_steps=50,
        ).images[0]
        return result

    def _get_body_mask(self, person: Image.Image) -> Image.Image:
        """Generates a torso mask for inpainting. Simple center-crop heuristic."""
        W, H = person.size
        mask = Image.new("L", (W, H), 0)
        import PIL.ImageDraw as ImageDraw
        draw = ImageDraw.Draw(mask)
        draw.rectangle([W // 6, H // 5, 5 * W // 6, 4 * H // 5], fill=255)
        return mask

    def __call__(
        self,
        person: Image.Image,
        garment: Image.Image,
        force_recolor: bool = False,
    ) -> VTONResult:
        """
        Full pipeline: person + garment → original and harmonized try-on.

        Parameters
        ----------
        person        : PIL RGB image of the person
        garment       : PIL RGB image of the garment (flat-lay or on model)
        force_recolor : recolor even if harmony score is above threshold

        Returns
        -------
        VTONResult
        """
        # Step 1: Extract skin profile
        skin_profile = self.sue.encode(person)

        # Step 2: Compute harmony + target color
        harmony = self.chp.predict(skin_profile.mean_lab, garment)

        # Step 3: Recolor garment if needed
        should_recolor = force_recolor or harmony.needs_recolor
        if should_recolor:
            harmonized_garment = self.recolor_garment(garment, harmony.target_lab)
        else:
            harmonized_garment = garment

        # Step 4 & 5: Try-on with both garments
        original_tryon = self._run_catvton(person, garment)
        if should_recolor:
            harmonized_tryon = self._run_catvton(person, harmonized_garment)
        else:
            harmonized_tryon = original_tryon

        return VTONResult(
            original_tryon=original_tryon,
            harmonized_tryon=harmonized_tryon,
            original_garment=garment,
            harmonized_garment=harmonized_garment,
            harmony_score=harmony.harmony_score,
            season=harmony.season,
            season_name=skin_profile.season_name,
            explanation=harmony.explanation,
            target_lab=harmony.target_lab,
        )
