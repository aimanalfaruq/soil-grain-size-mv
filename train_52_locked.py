import warnings
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from dataset import load_train_df, load_test_df, LABEL_COLS

warnings.filterwarnings("ignore")

DIAMETERS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
LOG_D_DIFF = np.log10(DIAMETERS[1:]) - np.log10(DIAMETERS[:-1])
TARGET_PPM = 4.55  # Match Train native resolution (~4.55-4.60 px/mm)


def calc_emd(y_true, y_pred):
    diff = np.abs(y_true[:, :10] - y_pred[:, :10])
    return float(np.mean(np.sum(diff * LOG_D_DIFF, axis=1)))


def postprocess_iso(pred):
    p = np.clip(pred, 0.0, 100.0)
    p = IsotonicRegression(y_min=0.0, y_max=100.0, increasing=True).fit_transform(np.arange(11), p)
    p[-1] = 100.0
    return p


def get_true_ppm(img_path, camera, ppm_meta):
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        w, h = im.size
    meta = ppm_meta[camera]
    scale = max(w, h) / max(meta["width"], meta["height"])
    return meta["ppm"] * scale


def get_5_physical_crops(im, true_ppm, mm_size):
    w, h = im.size
    px = min(int(round(mm_size * true_ppm)), w, h)
    cx, cy = w // 2, h // 2
    crops = [im.crop((cx - px // 2, cy - px // 2, cx - px // 2 + px, cy - px // 2 + px))]
    dx = min(px // 3, (w - px) // 2)
    dy = min(px // 3, (h - px) // 2)
    if dx > 10 or dy > 10:
        for sx, sy in [(-dx, -dy), (dx, -dy), (-dx, dy), (dx, dy)]:
            left = max(0, min(w - px, cx - px // 2 + sx))
            top = max(0, min(h - px, cy - px // 2 + sy))
            crops.append(im.crop((left, top, left + px, top + px)))

    # Normalize every crop to TARGET_PPM resolution before feature extraction
    norm_px = int(round(mm_size * TARGET_PPM))
    return [c.resize((norm_px, norm_px), Image.LANCZOS) for c in crops]


def extract_granulometry(im_crop, size=224):
    im_r = im_crop.resize((size, size), Image.BILINEAR)
    arr = np.asarray(im_r, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    g_std = np.std(gray) + 1e-6
    gray_norm = (gray - np.mean(gray)) / g_std

    feats = []
    # Exposure-invariant chromaticity ratios + channel stds
    r_m, g_m, b_m = np.mean(arr[:, :, 0]), np.mean(arr[:, :, 1]), np.mean(arr[:, :, 2])
    total_m = r_m + g_m + b_m + 1e-6
    feats.extend([r_m / total_m, g_m / total_m, b_m / total_m, (r_m - b_m) / total_m, (g_m - b_m) / total_m])
    feats.extend([np.std(arr[:, :, 0]), np.std(arr[:, :, 1]), np.std(arr[:, :, 2])])

    # Multi-scale Difference-of-Gaussians (bandpass grain-size energy)
    im_gray = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8))
    sigmas = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    blurred = [np.asarray(im_gray.filter(ImageFilter.GaussianBlur(s)), dtype=np.float32) / 255.0 for s in sigmas]
    dog_means = []
    for i in range(len(sigmas) - 1):
        dog = np.abs(blurred[i] - blurred[i + 1])
        dog_n = dog / g_std
        e_mean = np.mean(dog_n)
        dog_means.append(e_mean)
        feats.extend([np.mean(dog), np.std(dog), np.percentile(dog, 90), e_mean])
    dog_sum = sum(dog_means) + 1e-6
    feats.extend([e / dog_sum for e in dog_means])

    # Multi-scale spatial differences on normalized gray
    for step in [1, 2, 4, 8, 16]:
        dx = np.abs(gray_norm[:, step:] - gray_norm[:, :-step])
        dy = np.abs(gray_norm[step:, :] - gray_norm[:-step, :])
        feats.extend([np.mean(dx), np.mean(dy), np.percentile(dx, 90), np.percentile(dy, 90)])

    return np.array(feats, dtype=np.float32)


def extract_sample_features(df, ppm_meta):
    phys_map = {}
    for _, row in df.iterrows():
        im = ImageOps.exif_transpose(Image.open(row["image_path"]).convert("RGB"))
        t_ppm = get_true_ppm(row["image_path"], row["camera"], ppm_meta)
        g50 = np.mean([extract_granulometry(c) for c in get_5_physical_crops(im, t_ppm, 50.0)], axis=0)
        g75 = np.mean([extract_granulometry(c) for c in get_5_physical_crops(im, t_ppm, 75.0)], axis=0)
        phys_map.setdefault(row["sample_id"], []).append(np.hstack([g50, g75]))
    return {k: np.mean(v, axis=0) for k, v in phys_map.items()}


if __name__ == "__main__":
    ppm_df = pd.read_csv("data/ppm_updated.csv")
    ppm_meta = ppm_df.set_index("phone").to_dict("index")
    train_df = load_train_df(ppm_df)
    test_df = load_test_df(ppm_df)

    print("Extracting resolution-matched 5-crop physical features...")
    tr_phys = extract_sample_features(train_df, ppm_meta)
    te_phys = extract_sample_features(test_df, ppm_meta)

    labels_df = pd.read_csv("data/Training_labels_updated.csv")
    sids = labels_df["sample_id"].tolist()
    X_tr_phys = np.array([tr_phys[s] for s in sids])
    y_train = labels_df[LABEL_COLS].values.astype(float)

    sc_phys = StandardScaler().fit(X_tr_phys)
    for s in te_phys:
        z = sc_phys.transform(te_phys[s].reshape(1, -1))[0]
        print(f"Test {s:25s} | phys max|z|: {np.max(np.abs(z)):5.2f} | mean|z|: {np.mean(np.abs(z)):4.2f}")

    print("\n--- LOOCV EMD (Resolution-Matched 5-Crop Physical Stats + Isotonic) ---")
    best_alpha, best_emd = None, float("inf")
    for alpha in [3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
        preds = []
        for i in range(len(sids)):
            X_tr_raw = np.delete(X_tr_phys, i, axis=0)
            y_tr = np.delete(y_train, i, axis=0)
            sc = StandardScaler().fit(X_tr_raw)
            X_tr = np.clip(sc.transform(X_tr_raw), -4.0, 4.0)
            X_va = np.clip(sc.transform(X_tr_phys[i:i+1]), -4.0, 4.0)
            anchor = np.median(y_tr, axis=0)
            reg = Ridge(alpha=alpha).fit(X_tr, y_tr - anchor)
            preds.append(postprocess_iso(anchor + reg.predict(X_va)[0]))
        emd = calc_emd(y_train, np.array(preds))
        print(f"alpha={alpha:5.1f} -> LOOCV EMD: {emd:.2f}")
        if emd < best_emd:
            best_emd, best_alpha = emd, alpha

    print(f"\nBEST CONFIG: alpha={best_alpha} -> LOOCV EMD: {best_emd:.2f}")

    X_train_final = np.clip(sc_phys.transform(X_tr_phys), -4.0, 4.0)
    anchor = np.median(y_train, axis=0)
    final_reg = Ridge(alpha=best_alpha).fit(X_train_final, y_train - anchor)

    sub_tmpl = pd.read_csv("data/sample_submission.csv")
    expected_cols = list(sub_tmpl.columns)
    rows = []
    for sid in sub_tmpl["sample_id"]:
        x_t = np.clip(sc_phys.transform(te_phys[sid].reshape(1, -1)), -4.0, 4.0)
        pred = postprocess_iso(anchor + final_reg.predict(x_t)[0])
        row = {"sample_id": sid}
        for col, val in zip(expected_cols[1:], pred):
            row[col] = round(float(val), 4)
        rows.append(row)

    sub_df = pd.DataFrame(rows)[expected_cols]
    sub_df.to_csv("submission_true_ppm.csv", index=False)
    print("\nSaved submission_true_ppm.csv!")
    print(sub_df.to_string(index=False))
