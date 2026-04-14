"""
Training entry point for TPGR.

Usage:
    python train.py --config configs/train.yaml
    python train.py --config configs/train.yaml --override training.learning_rate=5e-5
"""

import argparse
import logging
import yaml
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _override_config(cfg: dict, overrides: list) -> dict:
    """Applies dot-notation overrides, e.g. training.learning_rate=5e-5"""
    for override in overrides:
        key, _, value = override.partition("=")
        keys = key.split(".")
        node = cfg
        for k in keys[:-1]:
            node = node[k]
        # Type cast
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False
        node[keys[-1]] = value
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Train TPGR")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.override:
        cfg = _override_config(cfg, args.override)

    logger.info(f"Config: {cfg}")

    # Check data exists
    dresscode_dir = Path(cfg["data"]["dresscode_dir"])
    if not dresscode_dir.exists():
        raise FileNotFoundError(
            f"DressCode not found at {dresscode_dir}. "
            f"Run: python scripts/download_dresscode.py"
        )

    from skin_tone_vton.training.trainer import TPGRTrainer
    trainer = TPGRTrainer(cfg)

    n_params = sum(p.numel() for p in trainer.model.parameters()) / 1e6
    logger.info(f"TPGR parameters: {n_params:.1f}M")
    logger.info(f"Training samples: {len(trainer.train_loader.dataset):,}")
    logger.info(f"Starting training for {cfg['training']['num_steps']:,} steps...")

    trainer.train()


if __name__ == "__main__":
    main()
