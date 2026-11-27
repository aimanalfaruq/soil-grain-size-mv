# Predicting Soil Grain Size Distributions from Surface Photographs

**Course:** MCTA 4364 Machine Vision · Semester 1, 2026/2027  
**Track:** Track 1 (Kaggle Competition)  
**Competition Link:** https://www.kaggle.com/competitions/soil-grain-size-from-photos  
**Group Members:**
- [Muhammad Aiman Alfaruq Bin Noredan] ([2316963])
- [Muhammad Irsyad Hazim Bin Rozaini] ([2310303])

---

## Environment Setup

```bash
pip install numpy pandas pillow scikit-learn matplotlib torch torchvision
```

## Folder Structure

```text
soil_kaggle/
├── data/
│   ├── Training_labels_updated.csv
│   ├── sample_submission.csv
│   ├── ppm_updated.csv
│   ├── Training-All_Photos_updated/
│   └── Test_All_Photos/
├── dataset.py               # Image-to-sample_id & camera PPM loader
├── train_52_locked.py       # Locked baseline (LOOCV EMD: 38.27, Kaggle Public EMD: 52.00)
├── submission_52_locked.csv # Verified Kaggle submission
├── generate_report_assets.py# Generates figures in report_assets/
└── report_assets/
```

## How to Run the Baseline

1. Place the Kaggle competition dataset inside `data/`.
2. Run the baseline script:
   ```bash
   python train_52_locked.py
   ```
   This runs 24-fold Leave-One-Out Cross-Validation (LOOCV), selects the optimal Ridge regularization (`alpha = 15.0`), and outputs `submission_true_ppm.csv`.
