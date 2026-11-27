import os
import re
import glob
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "Training-All_Photos_updated", "Training-All_Photos_updated")
TEST_IMG_DIR  = os.path.join(DATA_DIR, "Test_All_Photos", "Test_All_Photos")

LABEL_COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]

# ── Camera name normaliser ────────────────────────────────────────────────────
# Maps the prefix found in filename → phone name in ppm_updated.csv
CAMERA_MAP = {
    "Motorola_Edge_60_fusion": "Motorola Edge 60 Fusion",
    "Motorola_Edge":           "Motorola Edge",
    "Samsung_A52":             "Samsung A52",
    "iPhone14":                "iPhone 14",
    "iPhone16":                "iPhone 16",
    "iPhone_16":               "iPhone 16",
}

def get_camera(filename: str) -> str:
    """Return the standardised camera name from an image filename."""
    base = os.path.basename(filename)
    # Try longest prefix first so 'Motorola_Edge_60_fusion' beats 'Motorola_Edge'
    for prefix in sorted(CAMERA_MAP, key=len, reverse=True):
        if base.startswith(prefix):
            return CAMERA_MAP[prefix]
    return "Unknown"


# ── Training image → sample_id mapping ───────────────────────────────────────
def get_train_sample_id(filename: str) -> str:
    """
    Extract sample_id from training image filenames.
    Examples:
      Motorola_Edge_H030_01.jpg          → H030
      Motorola_Edge_60_fusion_H374_01.jpg → H374
      Samsung_A52_G190_01.jpg            → G190
    Strategy: find the first token that looks like a sample ID (letter + digits).
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    tokens = base.split("_")
    for token in tokens:
        if re.fullmatch(r"[A-Z]\d{3,}", token):   # e.g. H030, F827, G190
            return token
    return "Unknown"


# ── Test image → sample_id mapping ───────────────────────────────────────────
def get_test_sample_id(filename: str) -> str:
    """
    Map test image filename to the sample_id used in sample_submission.csv.
    The sample_ids in the CSV are the location strings: e.g. 'HPC_Audorfring'.
    We extract the HPC_... part from the filename.

    Examples:
      iPhone14_HPC_Audorfring (1).JPG           → HPC_Audorfring
      iPhone16_HPC_Airbus BS6-3 (2).JPG         → HPC_Airbus BS6-3
      iPhone14_HPC_Münster_BS6_9,0-10m (1).JPG  → HPC_Muenster_BS6_9_0-10m  (normalised)
      iPhone14_HPC_Testfeld Lidl WHV (1).JPG    → HPC_Testfeld Lidl WHV
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    # Remove trailing "(N)" numbering
    base = re.sub(r"\s*\(\d+\)\s*$", "", base).strip()
    # Remove camera prefix (everything up to and including the first "HPC")
    match = re.search(r"(HPC_.+)$", base)
    if not match:
        return "Unknown"
    location = match.group(1)

    # Normalise Münster → Muenster and special characters to match CSV
    location = location.replace("ü", "ue").replace("Ü", "Ue")
    location = location.replace(",", "_").replace(".", "_")
    # Collapse multiple underscores
    location = re.sub(r"_+", "_", location)
    return location


# ── Build DataFrames ──────────────────────────────────────────────────────────
def load_train_df(ppm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per training image:
      sample_id | image_path | camera | ppm | + 11 label columns
    """
    labels_df = pd.read_csv(os.path.join(DATA_DIR, "Training_labels_updated.csv"))
    ppm_lookup = ppm_df.set_index("phone")["ppm"].to_dict()

    rows = []
    img_files = glob.glob(os.path.join(TRAIN_IMG_DIR, "*.*"))
    for f in sorted(img_files):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        sid    = get_train_sample_id(f)
        cam    = get_camera(f)
        ppm    = ppm_lookup.get(cam, None)
        rows.append({"sample_id": sid, "image_path": f, "camera": cam, "ppm": ppm})

    img_df = pd.DataFrame(rows)
    # Merge with labels
    train_df = img_df.merge(labels_df, on="sample_id", how="left")
    return train_df


def load_test_df(ppm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per test image:
      sample_id | image_path | camera | ppm
    """
    ppm_lookup = ppm_df.set_index("phone")["ppm"].to_dict()

    rows = []
    img_files = glob.glob(os.path.join(TEST_IMG_DIR, "*.*"))
    for f in sorted(img_files):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        sid = get_test_sample_id(f)
        cam = get_camera(f)
        ppm = ppm_lookup.get(cam, None)
        rows.append({"sample_id": sid, "image_path": f, "camera": cam, "ppm": ppm})

    return pd.DataFrame(rows)


# ── Main (quick sanity check) ─────────────────────────────────────────────────
if __name__ == "__main__":
    ppm_df = pd.read_csv(os.path.join(DATA_DIR, "ppm_updated.csv"))

    print("=" * 60)
    print("TRAINING SET")
    print("=" * 60)
    train_df = load_train_df(ppm_df)
    print(train_df[["sample_id", "camera", "ppm", "image_path"]].to_string(index=False))
    print(f"\nTotal train images : {len(train_df)}")
    print(f"Unique sample IDs  : {train_df['sample_id'].nunique()}")
    missing = train_df[train_df[LABEL_COLS[0]].isna()]["sample_id"].unique()
    if len(missing):
        print(f"⚠ No labels found for: {missing}")
    else:
        print("✅ All training images have labels")

    print()
    print("=" * 60)
    print("TEST SET")
    print("=" * 60)
    test_df = load_test_df(ppm_df)
    print(test_df[["sample_id", "camera", "ppm", "image_path"]].to_string(index=False))
    print(f"\nTotal test images  : {len(test_df)}")
    print(f"Unique sample IDs  : {test_df['sample_id'].nunique()}")

    # Cross-check against sample_submission
    sub_df = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub_ids = set(sub_df["sample_id"].tolist())
    found_ids = set(test_df["sample_id"].tolist())
    missing_from_imgs = sub_ids - found_ids
    if missing_from_imgs:
        print(f"⚠ Submission IDs with NO images: {missing_from_imgs}")
    else:
        print("✅ All submission sample_ids have matching images")
