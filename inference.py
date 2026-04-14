"""
Single-sample inference.

Usage:
    python inference.py \
        --person path/to/person.jpg \
        --garment path/to/garment.jpg \
        --checkpoint outputs/tpgr/final/tpgr.pt \
        --output result.jpg
"""

import argparse
import torch
from PIL import Image

from skin_tone_vton.pipeline import SkinToneVTONPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True)
    parser.add_argument("--garment", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="result.jpg")
    parser.add_argument("--catvton", default="zhengchong/CatVTON")
    parser.add_argument("--force_recolor", action="store_true")
    parser.add_argument("--harmony_threshold", type=float, default=0.6)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipeline = SkinToneVTONPipeline(
        tpgr_checkpoint=args.checkpoint,
        catvton_model_id=args.catvton,
        device=device,
        harmony_threshold=args.harmony_threshold,
    )

    person = Image.open(args.person).convert("RGB")
    garment = Image.open(args.garment).convert("RGB")

    result = pipeline(person, garment, force_recolor=args.force_recolor)

    print(f"\nSeason:        {result.season_name}")
    print(f"Harmony score: {result.harmony_score:.2f}")
    print(f"Explanation:   {result.explanation}\n")

    # Save 5-panel comparison
    from evaluate import _make_comparison_image
    comparison = _make_comparison_image(
        person, result.original_garment, result.harmonized_garment,
        result.original_tryon, result.harmonized_tryon,
        result.harmony_score, result.season,
    )
    comparison.save(args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
