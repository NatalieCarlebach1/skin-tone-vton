"""
Downloads VITON-HD dataset (used for evaluation only).

VITON-HD (CVPR 2021): 13,679 high-resolution pairs.
HuggingFace: shadow2496/VITON-HD

Usage:
    python scripts/download_vitonhd.py --output_dir data/vitonhd
"""

import argparse
from pathlib import Path


def download_vitonhd(output_dir: str, token: str = None):
    from huggingface_hub import snapshot_download

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading VITON-HD to {output_dir} (~7 GB)...")

    snapshot_download(
        repo_id="shadow2496/VITON-HD",
        repo_type="dataset",
        local_dir=str(output_dir),
        token=token,
    )
    print(f"VITON-HD downloaded to {output_dir}")

    test_pairs = output_dir / "test" / "test_pairs.txt"
    if test_pairs.exists():
        with open(test_pairs) as f:
            n = sum(1 for _ in f)
        print(f"  Test pairs: {n}")
    else:
        print("  WARNING: test_pairs.txt not found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/vitonhd")
    parser.add_argument("--token", default=None)
    args = parser.parse_args()
    download_vitonhd(args.output_dir, args.token)


if __name__ == "__main__":
    main()
