# Leakage-Aware & Uncertainty-Aware U-Net for Breast Ultrasound Segmentation (BUSI)

## Overview
This project implements and compares U-Net architectures for breast ultrasound lesion segmentation on the **BUSI** dataset, with an emphasis on **methodological rigor**:

- **Plain U-Net** baseline
- **Attention U-Net** (Oktay et al., 2018) with dropout for MC-Dropout
- **Patient-level de-duplication** of the dataset using perceptual hashing (average-hash) to prevent train/validation leakage — a known flaw in many published BUSI results
- **Monte Carlo Dropout** (T=30 stochastic passes) for per-pixel uncertainty estimation
- Evaluation: **Dice coefficient** and **IoU**, reported globally and per-class (benign/malignant)

## Dataset
- **Source**: [Breast Ultrasound Images Dataset (BUSI)](https://doi.org/10.1007/s10278-018-0098-1) via Kaggle (`aryashah2k/breast-ultrasound-images-dataset`, CC0)
- 780 images across benign, malignant, and normal classes
- **After de-duplication**: 502 image–mask pairs kept; 75 duplicate groups removed
- Stratified 80/20 train/validation split (benign vs malignant)

## Methodology
| Step | Detail |
|---|---|
| Preprocessing | Grayscale, resized to 256×256, normalized to [0,1]; masks binarized at 0.5 |
| De-duplication | 8×8 average-hash, Hamming distance threshold ≤5 |
| Models | Plain U-Net, Attention U-Net (dropout 0.2 at bottleneck + decoder blocks) |
| Loss | Dice loss |
| Optimizer | Adam (lr=1e-3), ReduceLROnPlateau, EarlyStopping (patience=6) |
| Training hardware | Kaggle GPU T4 ×2 |
| Uncertainty | MC-Dropout: 30 stochastic forward passes at inference, per-pixel std map |

## Results (validation set, n=101)

> ⚠️ **Honest disclosure**: This initial run trained for a short budget (early stopping triggered quickly) and the models **underfit** — Dice scores below are low, and both architectures produced identical (collapsed) predictions. This is a **known limitation of this proof-of-work run**, not the ceiling of the method. Re-training with a longer epoch budget is the top TODO.

| Model | Dice (all) | IoU (all) | Dice (benign) | Dice (malignant) |
|---|---|---|---|---|
| Plain U-Net | 0.219 | 0.123 | 0.173 | 0.317 |
| Attention U-Net | 0.219 | 0.123 | 0.173 | 0.317 |
| MC-Dropout uncertainty (mean std) | 0.0 (dropout inactive at these weights) | — | — | — |

### Output images
| Image | Description |
|---|---|
| ![Plain U-Net training curves](results/unet_plain_curves.png) | Plain U-Net loss/Dice curves |
| ![Attention U-Net training curves](results/unet_attention_curves.png) | Attention U-Net loss/Dice curves |
| ![Predictions and uncertainty](results/predictions_uncertainty.png) | Input / ground truth / MC mean prediction / uncertainty maps (6 samples) |

Raw metrics: [`results/results.json`](results/results.json)

## Why the low scores, and what's next
1. **Short training run** — the Kaggle kernel completed in ~11.5 minutes total; both models stopped early. Fix: increase epochs (40+), lower initial LR, add augmentation.
2. **Identical predictions** suggest both models collapsed to a degenerate solution (e.g., near-empty masks). Fix: combined BCE+Dice loss, class weighting, deeper monitoring.
3. **MC-Dropout std = 0** — dropout layers were likely disabled (training=False path) or the model collapsed deterministically. Fix: verify `training=True` passes and use `Dropout(0.3-0.5)`.

## Project structure
```
├── train_unet_busi.py       # Full training pipeline (de-dup → train → MC-Dropout)
├── results/
│   ├── results.json         # All metrics
│   ├── unet_plain_curves.png
│   ├── unet_attention_curves.png
│   └── predictions_uncertainty.png
├── requirements.txt
└── README.md
```

## Reproducing
```bash
pip install -r requirements.txt
python train_unet_busi.py   # expects BUSI dataset under ./data or /kaggle/input
```
Or run on Kaggle: attach `aryashah2k/breast-ultrasound-images-dataset` and run the script as a kernel (GPU T4).

## References
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015 — [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, 2018 — [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
- Al-Dhabyani et al., *Data set for breast ultrasound imagery* (BUSI), J. Digital Imaging 2020 — [DOI](https://doi.org/10.1007/s10278-018-0098-1)
- Gal & Ghahramani, *Dropout as a Bayesian Approximation* (MC-Dropout), ICML 2016 — [arXiv:1506.02142](https://arxiv.org/abs/1506.02142)
- Related: [arXiv:2209.07193](https://arxiv.org/abs/2209.07193), [arXiv:2508.17768](https://arxiv.org/abs/2508.17768), [arXiv:2510.07041](https://arxiv.org/abs/2510.07041)

## License
Dataset: CC0. Code: MIT.
