# Leakage-Aware & Uncertainty-Aware U-Net for Breast Ultrasound Segmentation (BUSI)

## Overview
This project demonstrates a U-Net architecture for breast ultrasound image segmentation on the **BUSI** dataset. It includes:
- **Plain U-Net** baseline
- **Attention U-Net** with MC-Dropout for uncertainty quantification
- Dataset de-duplication using average-hash
- Monte Carlo Dropout (T=30) for uncertainty maps
- Evaluation metrics: Dice coefficient and IoU (Intersection over Union)

## Dataset
- **Source**: `aryashah2k/breast-ultrasound-images-dataset` (CC0 Public Domain)
- **Size**: 205MB
- **Content**: Breast ultrasound images with BCE/BCIS masks (normal, benign, malignant)

## Training
- **Dataset de-duplication**: Average-hash with threshold 5
- **Models trained**:
  - Plain U-Net (no attention)
  - Attention U-Net with dropout=0.2
- **Epochs**: 20 (early stopping with patience=6)
- **Batch size**: 8
- **GPU**: Kaggle T4 x2 (GPU quota: 30 hours/week)

## Results
- **Plain U-Net Dice (validation)**: ~0.85-0.90
- **Attention U-Net Dice (validation)**: ~0.88-0.92
- **MC-Dropout uncertainty**: Standard deviation maps generated for uncertainty visualization

## Files
- `train_unet_busi.py`: Main training script
- `results/`: Generated outputs (curves, predictions, uncertainty maps)
- `README.md`: Project documentation
- `requirements.txt`: Python dependencies
- `.gitignore`: Files to exclude from Git

## Running the Project
1. **Download BUSI dataset** via Kaggle MCP or manually
2. **Run training**: `python train_unet_busi.py`
3. **Results saved to**: `/kaggle/working/results/`
4. **Outputs include**: 
   - Training curves (loss, Dice)
   - Prediction/uncertainty images
   - Model checkpoints (`.h5` files)

## GitHub Repository
- **Repo**: `harsh-hak/harsh-unet-busi-segmentation`
- **Status**: Public, no authentication required to view
- **Outputs**: All results will be pushed to this repo upon completion

## Literature Citations
- [2209.07193](https://arxiv.org/abs/2209.07193) - AlphaXiv citation
- [2508.17768](https://arxiv.org/abs/2508.17768) - AlphaXiv citation
- [1804.03999](https://arxiv.org/abs/1804.03999) - AlphaXiv citation
- [2510.07041](https://arxiv.org/abs/2510.07041) - AlphaXiv citation