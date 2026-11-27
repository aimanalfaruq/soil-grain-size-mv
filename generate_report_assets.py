import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dataset import load_train_df, load_test_df, LABEL_COLS
from train_52_locked import (
    DIAMETERS, LOG_D_DIFF, calc_emd, postprocess_iso, extract_sample_features
)

os.makedirs("report_assets", exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

ppm_df = pd.read_csv("data/ppm_updated.csv")
ppm_meta = ppm_df.set_index("phone").to_dict("index")
train_df = load_train_df(ppm_df)
test_df = load_test_df(ppm_df)
labels_df = pd.read_csv("data/Training_labels_updated.csv")
sids = labels_df["sample_id"].tolist()
y_train = labels_df[LABEL_COLS].values.astype(float)

# 1. Extract features using exact train_52_locked pipeline & get per-sample LOOCV predictions
tr_phys = extract_sample_features(train_df, ppm_meta)
X_tr_phys = np.array([tr_phys[s] for s in sids])

loocv_preds = []
sample_emds = []
for i in range(len(sids)):
    X_tr_raw = np.delete(X_tr_phys, i, axis=0)
    y_tr = np.delete(y_train, i, axis=0)
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = np.clip(sc.transform(X_tr_raw), -4.0, 4.0)
    X_va = np.clip(sc.transform(X_tr_phys[i:i+1]), -4.0, 4.0)
    anchor = np.median(y_tr, axis=0)
    reg = Ridge(alpha=15.0).fit(X_tr, y_tr - anchor)
    pred_i = postprocess_iso(anchor + reg.predict(X_va)[0])
    loocv_preds.append(pred_i)
    emd_i = float(np.sum(np.abs(y_train[i, :10] - pred_i[:10]) * LOG_D_DIFF))
    sample_emds.append(emd_i)

loocv_preds = np.array(loocv_preds)
sample_emds = np.array(sample_emds)
print(f"Mean LOOCV EMD (alpha=15.0): {np.mean(sample_emds):.2f}")

order = np.argsort(sample_emds)
print("\nBest 3 LOOCV samples:")
for idx in order[:3]:
    print(f"  {sids[idx]}: EMD = {sample_emds[idx]:.2f}")
print("Worst 3 LOOCV samples:")
for idx in order[-3:][::-1]:
    print(f"  {sids[idx]}: EMD = {sample_emds[idx]:.2f}")

# 2. Figure 1: Sample Images (4 cameras) + Training Distribution Curves
fig = plt.figure(figsize=(11, 4.8))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.8], hspace=0.35, wspace=0.25)

cam_samples = [
    ("Motorola Edge (Train)", train_df[train_df["camera"] == "Motorola Edge"].iloc[0]),
    ("Samsung A52 (Train)", train_df[train_df["camera"] == "Samsung A52"].iloc[0]),
    ("iPhone 14 (Test)", test_df[test_df["camera"] == "iPhone 14"].iloc[0]),
    ("iPhone 16 (Test)", test_df[test_df["camera"] == "iPhone 16"].iloc[0]),
]
positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
for (title, row), (r, c) in zip(cam_samples, positions):
    ax = fig.add_subplot(gs[r, c])
    im = ImageOps.exif_transpose(Image.open(row["image_path"]).convert("RGB"))
    im.thumbnail((400, 400))
    ax.imshow(im)
    ax.set_title(f"{title}\n({row['sample_id']})", fontsize=8.5)
    ax.axis("off")

# Right panel: all 24 training grading curves
ax_curves = fig.add_subplot(gs[:, 2:])
for i in range(len(sids)):
    ax_curves.plot(DIAMETERS, y_train[i], color="steelblue", alpha=0.35, linewidth=1.2)
ax_curves.plot(DIAMETERS, np.median(y_train, axis=0), color="darkred", linewidth=2.5, label="Median Curve")
ax_curves.set_xscale("log")
ax_curves.set_xlabel("Grain Diameter d [mm] (log scale)")
ax_curves.set_ylabel("Cumulative Mass Finer [%]")
ax_curves.set_title("Grain Size Distribution of All 24 Training Soils")
ax_curves.grid(True, which="both", linestyle="--", alpha=0.4)
ax_curves.legend()
plt.savefig("report_assets/fig1_dataset_analysis.png", bbox_inches="tight")
plt.close()

# 3. Figure 2: Best vs Failed LOOCV Examples
fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
selected = [order[0], order[1], order[-2], order[-1]]
titles_prefix = ["Best #1", "Best #2", "Failed #2", "Failed #1"]
for ax, idx, pref in zip(axes, selected, titles_prefix):
    ax.plot(DIAMETERS, y_train[idx], "o-", color="black", linewidth=2, markersize=4, label="Ground Truth")
    ax.plot(DIAMETERS, loocv_preds[idx], "s--", color="tab:blue" if "Best" in pref else "tab:red",
            linewidth=2, markersize=4, label="Predicted")
    ax.set_xscale("log")
    ax.set_title(f"{pref}: {sids[idx]}\nLOOCV EMD = {sample_emds[idx]:.2f}", fontsize=9.5)
    ax.set_xlabel("Diameter [mm]")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
axes[0].set_ylabel("Cumulative Finer [%]")
plt.tight_layout()
plt.savefig("report_assets/fig2_loocv_best_worst.png", bbox_inches="tight")
plt.close()

# 4. Figure 3: Kaggle Public Score Progression
fig, ax = plt.subplots(figsize=(6.5, 3.4))
stages = [
    "EfficientNet-B0\n(Full Resize)",
    "MobileNetV2\n(No-Norm CNN)",
    "ResNet18\n(PCA + Ridge)",
    "ResNet18\n(Ridge Tuned)",
    "True-PPM 50+75mm\n(1-Crop)",
    "True-PPM 50+75mm\n(5-Crop + ResMatch)"
]
scores = [93.75, 83.54, 75.36, 72.11, 55.00, 52.00]
colors = ["#999999", "#999999", "#7799bb", "#5588bb", "#2b8cbe", "#08519c"]
bars = ax.bar(stages, scores, color=colors, width=0.55)
for b, s in zip(bars, scores):
    ax.text(b.get_x() + b.get_width()/2, s + 1.5, f"{s:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylabel("Kaggle Public EMD (Lower is Better)")
ax.set_title("Iterative Score Progression on Kaggle Public Leaderboard")
ax.set_ylim(0, 108)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.xticks(rotation=18, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("report_assets/fig3_progression.png", bbox_inches="tight")
plt.close()

print("Saved all 3 figures to report_assets/!")
