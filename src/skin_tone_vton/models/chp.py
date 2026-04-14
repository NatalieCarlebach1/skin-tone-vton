"""
CHP — Color Harmony Predictor (rule-based, no training required).

Given skin LAB and garment LAB, computes:
  - harmony_score  : float in [0,1]
  - target_color   : most flattering LAB variant of the garment color
  - delta_ab       : (delta_a, delta_b) shift to apply to garment
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from skin_tone_vton.utils.color_harmony import (
    harmony_score as _harmony_score,
    get_target_color,
    get_season_description,
    classify_season,
)
from skin_tone_vton.utils.color_utils import get_dominant_lab, delta_e


@dataclass
class HarmonyResult:
    """Output of the Color Harmony Predictor."""
    harmony_score: float         # [0, 1], higher = more flattering
    needs_recolor: bool          # True if harmony_score < threshold
    target_lab: np.ndarray       # (3,) most flattering LAB color
    delta_a: float               # a* shift to apply
    delta_b: float               # b* shift to apply
    season: str                  # person's detected season
    explanation: str             # human-readable explanation


class ColorHarmonyPredictor:
    """
    Rule-based color harmony predictor using 12-season color theory.

    No training required — purely encodes colorist knowledge.
    """

    def __init__(self, harmony_threshold: float = 0.6):
        """
        Parameters
        ----------
        harmony_threshold : below this score, recoloring is triggered
        """
        self.harmony_threshold = harmony_threshold

    def predict(
        self,
        skin_lab: np.ndarray,
        garment_image,
    ) -> HarmonyResult:
        """
        Computes harmony score and target color for a garment.

        Parameters
        ----------
        skin_lab       : (3,) mean skin LAB color
        garment_image  : PIL Image of the garment

        Returns
        -------
        HarmonyResult
        """
        garment_lab = get_dominant_lab(garment_image)
        score = _harmony_score(skin_lab, garment_lab)
        target = get_target_color(skin_lab, garment_lab)
        season = classify_season(skin_lab)

        delta_a = float(target[1] - garment_lab[1])
        delta_b = float(target[2] - garment_lab[2])

        needs_recolor = score < self.harmony_threshold

        # Build explanation
        shift_magnitude = np.sqrt(delta_a**2 + delta_b**2)
        if score >= 0.8:
            explanation = f"Great match for your {season.replace('_', ' ').title()} coloring."
        elif score >= 0.6:
            explanation = (
                f"Acceptable for your {season.replace('_', ' ').title()} coloring, "
                f"but a slight hue adjustment ({shift_magnitude:.0f} LAB units) would be more flattering."
            )
        else:
            explanation = (
                f"This color may clash with your {season.replace('_', ' ').title()} undertone. "
                f"A shift of {shift_magnitude:.0f} LAB units toward the target palette is recommended."
            )

        return HarmonyResult(
            harmony_score=score,
            needs_recolor=needs_recolor,
            target_lab=target,
            delta_a=delta_a,
            delta_b=delta_b,
            season=season,
            explanation=explanation,
        )

    def predict_from_labs(
        self,
        skin_lab: np.ndarray,
        garment_lab: np.ndarray,
    ) -> HarmonyResult:
        """Same as predict() but takes garment LAB directly."""
        score = _harmony_score(skin_lab, garment_lab)
        target = get_target_color(skin_lab, garment_lab)
        season = classify_season(skin_lab)
        delta_a = float(target[1] - garment_lab[1])
        delta_b = float(target[2] - garment_lab[2])
        needs_recolor = score < self.harmony_threshold
        return HarmonyResult(
            harmony_score=score,
            needs_recolor=needs_recolor,
            target_lab=target,
            delta_a=delta_a,
            delta_b=delta_b,
            season=season,
            explanation=f"Season: {season}. Score: {score:.2f}",
        )
