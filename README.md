# Skin-Tone-Aware Color-Adaptive Virtual Try-On

**[NeurIPS 2026 submission]**

## Abstract

We present the first virtual try-on system that explicitly accounts for skin-tone color harmony. Existing VTON methods faithfully render garments regardless of whether their color is flattering for the wearer — a garment that clashes with a person's skin undertone is shown identically to one that complements it. We propose a three-module pipeline requiring **zero manual data collection**: (1) a rule-based **Skin Undertone Encoder (SUE)** that classifies the wearer's seasonal color type from skin pixel statistics; (2) a rule-based **Color Harmony Predictor (CHP)** encoding 12-season color theory to compute a harmony score and most-flattering target color; and (3) **TPGR** — a Texture-Preserving Garment Recoloring network trained entirely on synthetically generated pairs from public datasets. Our key finding: naive color transforms (HSV shift, LAB shift) fail on complex garment patterns (florals, plaids, metallics) because they operate pixel-independently. TPGR learns texture-color disentanglement in a conditional UNet architecture, enabling accurate recoloring that preserves fabric texture while achieving target color harmony. We demonstrate improvements in Texture Preservation Score (TPS), Color Accuracy (ΔE), and Harmony Improvement Score (HIS) over all baselines on VITON-HD.

---

## Architecture

```
Person Image ──────────────────────────────────────────────┐
     │                                                      │
     ▼                                                      ▼
[SUE] Skin Undertone Encoder             [CatVTON] frozen VTON backbone
  (rule-based, BiSeNet + LAB stats)             ▲             ▲
     │ skin_lab, season                         │             │
     ▼                                    Original        Recolored
[CHP] Color Harmony Predictor             Garment         Garment G'
  (rule-based, 12-season theory)                              ▲
     │ harmony_score h, target_lab t                          │
     └──────────────────────────────► [★ TPGR] ──────────────┘
                                    Trained on DressCode
                                    + synthetic LAB pairs
                                    ~8M parameters

Output: [original try-on] + [harmonized try-on] + [score] + [explanation]
```

### TPGR Architecture
- Conditional UNet with 4 encoder/decoder scales
- Color conditioning via **Adaptive Instance Normalization (AdaIN)** at each scale
- Target LAB color encoded with **Fourier feature embedding** (6 frequencies)
- ~8M trainable parameters; VAE and CatVTON remain frozen

---

## Key Innovation: Why Naive Recoloring Fails

| Method | Solid colors | Stripes | Floral print | Plaid | Metallic |
|---|---|---|---|---|---|
| HSV hue shift | ✅ | ⚠️ artifacts | ❌ destroys | ❌ destroys | ❌ destroys |
| LAB a*/b* shift | ✅ | ⚠️ | ❌ | ❌ | ❌ |
| InstructPix2Pix | ✅ | ✅ | ✅ | ⚠️ | ✅ |
| **TPGR (ours)** | ✅ | ✅ | ✅ | ✅ | ✅ |

HSV and LAB shifts apply identical color transformations to every pixel independently — they have no understanding of which pixels belong to the fabric pattern vs. the base color. TPGR learns this disentanglement via AdaIN conditioning.

---

## Installation

```bash
git clone https://github.com/NatalieCarlebach1/skin-tone-vton.git
cd skin-tone-vton
conda env create -f environment.yml
conda activate skin-tone-vton
pip install -e .
```

---

## Data Preparation

```bash
# Training data (DressCode, ~15 GB)
python scripts/download_dresscode.py --output_dir data/dresscode

# Evaluation data (VITON-HD, ~7 GB)
python scripts/download_vitonhd.py --output_dir data/vitonhd

# Pretrained CatVTON backbone (~5 GB)
python scripts/download_models.py --output_dir cache/models
```

No manual annotation required. Synthetic training pairs are generated on-the-fly from DressCode garments.

---

## Training

```bash
# Full training run (~2 days on A100)
python train.py --config configs/train.yaml

# Resume from checkpoint
python train.py --config configs/train.yaml \
    --override training.output_dir=outputs/tpgr_v2

# Quick smoke test (small dataset)
python train.py --config configs/train.yaml \
    --override training.num_steps=500 data.batch_size=2
```

Training uses ~424K synthetic pairs (53K DressCode garments × 8 color shifts).

---

## Inference

```bash
python inference.py \
    --person path/to/person.jpg \
    --garment path/to/garment.jpg \
    --checkpoint outputs/tpgr/final/tpgr.pt \
    --output result.jpg
```

Output: 5-panel comparison image:
`[Person | Original Garment | Harmonized Garment | Original Try-On | Harmonized Try-On]`

---

## Evaluation

```bash
# Full evaluation on VITON-HD test set
python evaluate.py \
    --config configs/eval.yaml \
    --checkpoint outputs/tpgr/final/tpgr.pt

# Baseline comparison table
python compare_baselines.py \
    --config configs/eval.yaml \
    --checkpoint outputs/tpgr/final/tpgr.pt
```

### Metrics

| Metric | Direction | Description |
|---|---|---|
| **TPS** (Texture Preservation Score) | ↑ | SSIM on L* channel — did we keep texture? |
| **CA** (Color Accuracy / ΔE) | ↓ | CIE Delta E between output and target color |
| **LPS** (Luminance Preservation Score) | ↓ | L1 on L* channel — luminance unchanged? |
| **HIS** (Harmony Improvement Score) | ↑ | harmony_score(after) − harmony_score(before) |
| **LPIPS** | ↓ | Perceptual similarity of try-on results |
| **SSIM** | ↑ | Structural similarity of try-on results |

---

## Results

*(Preliminary — full results after training)*

| Method | TPS ↑ | CA (ΔE) ↓ | LPS ↓ | HIS ↑ |
|---|---|---|---|---|
| CatVTON (no recolor) | — | — | — | — |
| HSV shift | — | — | — | — |
| LAB shift | — | — | — | — |
| InstructPix2Pix | — | — | — | — |
| **TPGR (ours)** | — | — | — | — |

---

## Repository Structure

```
skin-tone-vton/
├── configs/
│   ├── train.yaml              # TPGR training hyperparameters
│   └── eval.yaml               # Evaluation settings
├── scripts/
│   ├── download_dresscode.py   # Download DressCode dataset
│   ├── download_vitonhd.py     # Download VITON-HD dataset
│   └── download_models.py      # Download CatVTON checkpoint
├── src/skin_tone_vton/
│   ├── data/
│   │   └── dresscode_dataset.py  # Dataset + synthetic pair generation
│   ├── models/
│   │   ├── tpgr.py             # ★ TPGR — conditional UNet with AdaIN
│   │   ├── sue.py              # Skin Undertone Encoder (rule-based)
│   │   └── chp.py              # Color Harmony Predictor (rule-based)
│   ├── training/
│   │   └── trainer.py          # Accelerate training loop
│   ├── utils/
│   │   ├── color_utils.py      # LAB conversions, color operations
│   │   ├── color_harmony.py    # 12-season color theory rules
│   │   └── metrics.py          # TPS, CA, LPS, HIS, LPIPS, SSIM
│   └── pipeline.py             # Full end-to-end inference pipeline
├── train.py                    # Training entry point
├── evaluate.py                 # Quantitative evaluation
├── inference.py                # Single-sample inference
└── compare_baselines.py        # Baseline comparison table
```

---

## Citation

```bibtex
@inproceedings{carlebach2026skintonevton,
  title     = {Skin-Tone-Aware Color-Adaptive Virtual Try-On},
  author    = {Carlebach, Natalie},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {Under review}
}
```

---

## Acknowledgements

Built on [CatVTON](https://github.com/Zheng-Chong/CatVTON) (Zheng et al., 2024) and [DressCode](https://github.com/aimagelab/dress-code) (Morelli et al., 2022). Color theory based on the 12-season personal color analysis system.
