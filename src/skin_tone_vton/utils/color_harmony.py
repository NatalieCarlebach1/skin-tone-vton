"""
Rule-based 12-season personal color theory.

Seasons: Spring, Summer, Autumn, Winter (each split into 3 sub-types = 12 total).
Each season is defined by skin undertone + value (light/dark) + chroma (muted/bright).

References:
  - Caygill, S. (1980). Color: The Essence of You.
  - Kentner, B. (2011). The 12 Blueprints.
  - Standard colorist practice (ITA, Fitzpatrick + undertone).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ── Season definitions ────────────────────────────────────────────────────────

@dataclass
class SeasonPalette:
    """Defines one of the 12 seasons with its flattering LAB color ranges."""
    name: str
    undertone: str          # "warm" | "cool" | "neutral"
    value: str              # "light" | "dark" | "medium"
    chroma: str             # "bright" | "muted"
    # Each entry: (L_min, L_max, a_min, a_max, b_min, b_max)
    flattering_ranges: List[Tuple[float, float, float, float, float, float]]
    description: str


# Flattering LAB ranges per season (clothing colors, not skin colors)
# Format: (L_min, L_max, a_min, a_max, b_min, b_max)
SEASONS: Dict[str, SeasonPalette] = {
    # ── SPRING (warm, light/medium, bright) ──────────────────────────────────
    "light_spring": SeasonPalette(
        name="Light Spring", undertone="warm", value="light", chroma="bright",
        flattering_ranges=[
            (75, 95, -5, 15, 5, 40),    # warm whites, ivory, cream
            (60, 80, 5, 25, 20, 50),    # peach, coral
            (50, 75, -10, 5, -30, -5),  # light aqua, periwinkle
            (65, 85, -20, 0, -5, 20),   # mint, light sage
        ],
        description="Warm, light, delicate. Best: ivory, peach, coral, mint, warm pink."
    ),
    "warm_spring": SeasonPalette(
        name="Warm Spring", undertone="warm", value="medium", chroma="bright",
        flattering_ranges=[
            (50, 75, 10, 35, 20, 55),   # warm coral, orange-red
            (55, 75, -5, 10, 30, 60),   # warm yellow, gold
            (40, 65, -25, -5, 5, 30),   # warm olive green
            (60, 80, 5, 20, 5, 35),     # warm salmon, peach
        ],
        description="Warm, rich, golden. Best: coral, orange, golden yellow, warm green."
    ),
    "bright_spring": SeasonPalette(
        name="Bright Spring", undertone="warm", value="medium", chroma="bright",
        flattering_ranges=[
            (40, 65, 25, 55, 10, 40),   # bright coral red
            (55, 80, -30, -10, -30, -5), # bright turquoise
            (50, 75, -10, 15, -40, -15), # bright cobalt blue
            (70, 90, -30, -10, 5, 35),  # bright lime green
        ],
        description="Warm but very bright. Best: coral red, turquoise, cobalt, lime."
    ),

    # ── SUMMER (cool, light/medium, muted) ───────────────────────────────────
    "light_summer": SeasonPalette(
        name="Light Summer", undertone="cool", value="light", chroma="muted",
        flattering_ranges=[
            (75, 92, 0, 15, -20, 5),    # soft lavender, pink
            (70, 90, -10, 5, -15, 10),  # powder blue, soft white
            (60, 80, -15, 0, -5, 15),   # soft sage, dusty rose
            (80, 95, -5, 5, -5, 5),     # soft white, light gray
        ],
        description="Cool, light, delicate. Best: lavender, powder blue, soft pink, light gray."
    ),
    "cool_summer": SeasonPalette(
        name="Cool Summer", undertone="cool", value="medium", chroma="muted",
        flattering_ranges=[
            (35, 60, 5, 25, -30, -5),   # cool raspberry, mauve
            (40, 65, -5, 15, -35, -10), # cool blue-pink, periwinkle
            (30, 55, -20, 0, -20, 5),   # cool blue-gray, slate
            (50, 70, -20, -5, -10, 10), # dusty teal, soft blue-green
        ],
        description="Cool, muted, classic. Best: raspberry, slate blue, mauve, dusty teal."
    ),
    "soft_summer": SeasonPalette(
        name="Soft Summer", undertone="neutral", value="medium", chroma="muted",
        flattering_ranges=[
            (45, 70, -10, 10, -15, 15), # soft neutrals, taupe
            (50, 72, 0, 20, -10, 15),   # soft dusty rose
            (40, 65, -20, -5, -5, 20),  # soft sage
            (35, 60, 0, 15, -25, -5),   # soft mauve-blue
        ],
        description="Neutral-cool, very muted. Best: taupe, dusty rose, soft sage, muted mauve."
    ),

    # ── AUTUMN (warm, medium/dark, muted) ────────────────────────────────────
    "soft_autumn": SeasonPalette(
        name="Soft Autumn", undertone="neutral", value="medium", chroma="muted",
        flattering_ranges=[
            (45, 65, 5, 20, 10, 35),    # warm terracotta, salmon
            (35, 60, -10, 10, 15, 40),  # warm olive, moss
            (50, 70, 5, 25, 20, 50),    # warm camel, tan
            (30, 55, 10, 30, 5, 30),    # warm brick, dusty red
        ],
        description="Warm, muted, earthy. Best: terracotta, camel, moss, soft brick."
    ),
    "warm_autumn": SeasonPalette(
        name="Warm Autumn", undertone="warm", value="medium", chroma="muted",
        flattering_ranges=[
            (30, 55, 15, 40, 20, 50),   # rich rust, burnt orange
            (25, 50, -15, 5, 15, 40),   # warm forest green, olive
            (35, 60, 10, 30, 25, 55),   # warm caramel, gold
            (20, 45, 10, 35, 10, 35),   # deep warm brown, mahogany
        ],
        description="Warm, rich, earthy. Best: rust, burnt orange, olive, forest green, gold."
    ),
    "deep_autumn": SeasonPalette(
        name="Deep Autumn", undertone="warm", value="dark", chroma="muted",
        flattering_ranges=[
            (15, 40, 10, 35, 10, 40),   # deep burgundy, deep brown
            (20, 45, -15, 5, 10, 35),   # dark olive, deep forest green
            (25, 50, 15, 40, 20, 45),   # deep rust, sienna
            (10, 35, 5, 25, -10, 15),   # dark eggplant, deep plum
        ],
        description="Warm, deep, rich. Best: burgundy, deep rust, dark olive, dark brown."
    ),

    # ── WINTER (cool, medium/dark, bright) ───────────────────────────────────
    "deep_winter": SeasonPalette(
        name="Deep Winter", undertone="cool", value="dark", chroma="bright",
        flattering_ranges=[
            (10, 35, 5, 30, -30, -5),   # deep navy, dark blue-purple
            (8, 30, 10, 35, 5, 30),     # deep burgundy, dark cherry
            (5, 25, -5, 5, -5, 5),      # true black, charcoal
            (70, 95, -5, 5, -5, 5),     # pure white, bright white
        ],
        description="Cool, deep, dramatic. Best: black, deep navy, burgundy, pure white."
    ),
    "cool_winter": SeasonPalette(
        name="Cool Winter", undertone="cool", value="medium", chroma="bright",
        flattering_ranges=[
            (20, 50, 5, 30, -40, -15),  # royal blue, cobalt
            (25, 55, 10, 35, -10, 15),  # cool fuchsia, hot pink
            (15, 40, -5, 10, -20, 5),   # cool gray, blue-gray
            (5, 25, -5, 5, -5, 5),      # black
        ],
        description="Cool, bright, high contrast. Best: royal blue, fuchsia, icy colors, black."
    ),
    "bright_winter": SeasonPalette(
        name="Bright Winter", undertone="cool", value="medium", chroma="bright",
        flattering_ranges=[
            (40, 65, -40, -15, -30, -5), # bright electric blue, cyan
            (45, 70, 20, 50, -20, 10),   # bright magenta, hot pink
            (5, 25, -5, 5, -5, 5),       # true black
            (75, 95, -5, 5, -5, 5),      # pure white
        ],
        description="Cool, very bright, high contrast. Best: electric blue, hot pink, black, white."
    ),
}


# ── Undertone classification from skin LAB ───────────────────────────────────

def classify_undertone(skin_lab: np.ndarray) -> str:
    """
    Classifies skin undertone from mean skin LAB color.

    Warm undertones: a* shifted toward red/yellow (higher a*, higher b*)
    Cool undertones: b* shifted toward blue/pink (higher a*, lower b*)
    Neutral: balanced

    Parameters
    ----------
    skin_lab : (3,) array [L, a, b]

    Returns
    -------
    undertone : "warm" | "cool" | "neutral"
    """
    a, b = skin_lab[1], skin_lab[2]
    # Warm: yellowish (high b*) and reddish (moderate a*)
    # Cool: pinkish (high a*, low b*)
    # Neutral: balanced
    if b > 12 and a < 20:
        return "warm"
    elif a > 15 and b < 8:
        return "cool"
    elif b > 8 and a > 8:
        # Both elevated - check ratio
        return "warm" if b > a * 0.7 else "neutral"
    else:
        return "neutral"


def classify_season(skin_lab: np.ndarray) -> str:
    """
    Maps skin LAB to the most likely of the 12 seasons.

    Parameters
    ----------
    skin_lab : (3,) array [L, a, b]

    Returns
    -------
    season_key : one of the 12 keys in SEASONS
    """
    L, a, b = skin_lab

    undertone = classify_undertone(skin_lab)

    # Value: light / medium / dark based on luminance
    if L > 65:
        value = "light"
    elif L > 45:
        value = "medium"
    else:
        value = "dark"

    # Chroma: bright vs muted based on a*+b* saturation
    chroma_magnitude = np.sqrt(a**2 + b**2)
    chroma = "bright" if chroma_magnitude > 22 else "muted"

    # Map to season — one key per (undertone, value, chroma) triple.
    # Ambiguous combos (e.g. warm/medium/bright could be warm_spring OR
    # bright_spring) are resolved by chroma_magnitude below.
    season_map = {
        ("warm", "light",   "bright"): "light_spring",
        ("warm", "medium",  "bright"): "warm_spring",
        ("warm", "medium",  "muted"):  "warm_autumn",
        ("warm", "dark",    "muted"):  "deep_autumn",
        ("warm", "dark",    "bright"): "deep_autumn",    # rare; warm+dark → autumn
        ("warm", "light",   "muted"):  "soft_autumn",
        ("cool", "light",   "muted"):  "light_summer",
        ("cool", "medium",  "muted"):  "cool_summer",
        ("cool", "dark",    "muted"):  "deep_winter",
        ("cool", "dark",    "bright"): "deep_winter",
        ("cool", "medium",  "bright"): "cool_winter",
        ("cool", "light",   "bright"): "bright_spring",  # rare; treated as spring
        ("neutral", "light",  "muted"):  "soft_summer",
        ("neutral", "medium", "muted"):  "soft_autumn",
        ("neutral", "dark",   "muted"):  "deep_autumn",
        ("neutral", "medium", "bright"): "bright_spring",
        ("neutral", "light",  "bright"): "light_spring",
        ("neutral", "dark",   "bright"): "bright_winter",
    }

    # Sub-divide warm_spring vs bright_spring by chroma_magnitude
    if key == ("warm", "medium", "bright"):
        return "bright_spring" if chroma_magnitude > 30 else "warm_spring"

    # Sub-divide cool_winter vs bright_winter
    if key == ("cool", "medium", "bright"):
        return "bright_winter" if chroma_magnitude > 30 else "cool_winter"

    key = (undertone, value, chroma)
    season = season_map.get(key)

    # If already returned above (sub-divided cases), we won't reach here.
    # If no exact match, use nearest heuristic
    if season is None:
        if undertone == "warm" and value == "dark":
            season = "deep_autumn"
        elif undertone == "cool" and value == "light":
            season = "light_summer"
        elif undertone == "warm":
            season = "warm_spring" if chroma == "bright" else "warm_autumn"
        elif undertone == "cool":
            season = "cool_winter" if chroma == "bright" else "cool_summer"
        else:
            season = "soft_autumn"

    return season


# ── Harmony scoring ───────────────────────────────────────────────────────────

def harmony_score(skin_lab: np.ndarray, garment_lab: np.ndarray) -> float:
    """
    Computes a harmony score in [0, 1] indicating how well a garment color
    suits the wearer's skin tone.

    Parameters
    ----------
    skin_lab    : (3,) mean skin LAB color
    garment_lab : (3,) mean garment LAB color

    Returns
    -------
    score : float in [0, 1] (1 = perfectly harmonious)
    """
    season_key = classify_season(skin_lab)
    palette = SEASONS[season_key]

    L_g, a_g, b_g = garment_lab

    best_match = 0.0
    for (L_min, L_max, a_min, a_max, b_min, b_max) in palette.flattering_ranges:
        # Soft membership: how far inside / outside the box
        L_dist = max(0, L_min - L_g, L_g - L_max)
        a_dist = max(0, a_min - a_g, a_g - a_max)
        b_dist = max(0, b_min - b_g, b_g - b_max)
        dist = np.sqrt(L_dist**2 + a_dist**2 + b_dist**2)
        match = np.exp(-dist / 20.0)   # Gaussian falloff, sigma=20 LAB units
        best_match = max(best_match, match)

    return float(best_match)


def get_target_color(skin_lab: np.ndarray, garment_lab: np.ndarray) -> np.ndarray:
    """
    Returns the most flattering LAB color close to the original garment color.

    Strategy: find the center of the best-matching flattering range,
    then interpolate between garment color and palette center.

    Parameters
    ----------
    skin_lab    : (3,) skin LAB
    garment_lab : (3,) garment LAB

    Returns
    -------
    target_lab : (3,) target garment LAB color
    """
    season_key = classify_season(skin_lab)
    palette = SEASONS[season_key]

    best_dist = float("inf")
    best_center = None

    for (L_min, L_max, a_min, a_max, b_min, b_max) in palette.flattering_ranges:
        center = np.array([
            (L_min + L_max) / 2,
            (a_min + a_max) / 2,
            (b_min + b_max) / 2,
        ])
        dist = np.linalg.norm(garment_lab - center)
        if dist < best_dist:
            best_dist = dist
            best_center = center

    # Preserve garment lightness, shift hue/chroma toward palette
    target = garment_lab.copy()
    target[1] = best_center[1]   # shift a*
    target[2] = best_center[2]   # shift b*
    # Keep L* close to original garment (preserve visual weight)
    target[0] = 0.7 * garment_lab[0] + 0.3 * best_center[0]

    return target.astype(np.float32)


def get_season_description(skin_lab: np.ndarray) -> str:
    """Returns a human-readable description of the person's color season."""
    season_key = classify_season(skin_lab)
    return f"{SEASONS[season_key].name}: {SEASONS[season_key].description}"
