"""
Downloads DressCode dataset from HuggingFace.

DressCode (ECCV 2022): 53,792 garment-person pairs across three categories.
Official HuggingFace repo: boomb0om/DressCode

Usage:
    python scripts/download_dresscode.py --output_dir data/dresscode
"""

import argparse
import os
from pathlib import Path


def download_dresscode(output_dir: str, token: str = None):
    from huggingface_hub import snapshot_download

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading DressCode to {output_dir} ...")
    print("This may take a while (~15 GB).")

    snapshot_download(
        repo_id="boomb0om/DressCode",
        repo_type="dataset",
        local_dir=str(output_dir),
        token=token,
        ignore_patterns=["*.zip"],   # download extracted images only if available
    )
    print(f"DressCode downloaded to {output_dir}")
    _verify(output_dir)


def _verify(output_dir: Path):
    categories = ["upper_body", "lower_body", "dresses"]
    total = 0
    for cat in categories:
        cat_dir = output_dir / cat / "images"
        if cat_dir.exists():
            n = len(list(cat_dir.glob("*_1.jpg"))) + len(list(cat_dir.glob("*_1.png")))
            print(f"  {cat}: {n} garment images")
            total += n
        else:
            print(f"  WARNING: {cat_dir} not found")
    print(f"  Total garments: {total}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/dresscode")
    parser.add_argument("--token", default=None, help="HuggingFace token (if needed)")
    args = parser.parse_args()
    download_dresscode(args.output_dir, args.token)


if __name__ == "__main__":
    main()
