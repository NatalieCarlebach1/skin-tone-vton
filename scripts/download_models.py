"""
Downloads pretrained model checkpoints.

Models downloaded:
  - CatVTON (zhengchong/CatVTON) — VTON backbone (~5 GB)

Usage:
    python scripts/download_models.py --output_dir cache/models
"""

import argparse
from pathlib import Path


def download_catvton(output_dir: str, token: str = None):
    from huggingface_hub import snapshot_download

    dest = Path(output_dir) / "catvton"
    dest.mkdir(parents=True, exist_ok=True)

    print("Downloading CatVTON (~5 GB)...")
    snapshot_download(
        repo_id="zhengchong/CatVTON",
        local_dir=str(dest),
        token=token,
    )
    print(f"CatVTON saved to {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="cache/models")
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    download_catvton(args.output_dir, args.token)
    print("\nAll models downloaded. Update configs/eval.yaml if needed.")


if __name__ == "__main__":
    main()
