"""
features_visual.py - Load and merge pre-extracted visual features.

Each CSV has no header; col 0 = image_id, remaining cols = feature values.
Columns are prefixed with the file stem (e.g. cedd_0, cedd_1, ...).

Usage (standalone check):
    python src/features_visual.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config


VISUAL_FEATURE_DIR = (
    config.DATA_DIR / "devset_images_features" / "devset_images_features"
)


def load_visual_features(ids: np.ndarray) -> pd.DataFrame:
    """
    Load all .csv files from VISUAL_FEATURE_DIR, merge by image_id,
    and return a DataFrame aligned to `ids` (string image IDs).

    Missing rows are filled with NaN (caller should impute).
    """
    ids_str = np.array(ids, dtype=str)
    base_df = pd.DataFrame({"image_id": ids_str})

    feature_dfs = []
    csv_files = sorted(VISUAL_FEATURE_DIR.glob("*.csv"))
    # Exclude macOS metadata dotfiles like ._cedd.csv
    csv_files = [f for f in csv_files if not f.name.startswith("._")]

    print(f"\n[Visual] Found {len(csv_files)} feature files:")
    for csv_path in csv_files:
        stem = csv_path.stem  # e.g. "cedd"
        df = pd.read_csv(csv_path, header=None)

        # col 0 = image_id, rest = feature values
        n_feat = df.shape[1] - 1
        col_names = ["image_id"] + [f"{stem}_{i}" for i in range(n_feat)]
        df.columns = col_names
        df["image_id"] = df["image_id"].astype(str).str.strip()

        print(f"  {csv_path.name}: {len(df)} rows, {n_feat} features")
        feature_dfs.append(df)

    if not feature_dfs:
        print("[Visual] WARNING: No feature files found!")
        return base_df

    # Merge all feature DFs onto base_df
    merged = base_df.copy()
    for fdf in feature_dfs:
        merged = merged.merge(fdf, on="image_id", how="left")

    n_missing = merged.isnull().any(axis=1).sum()
    print(f"\n[Visual] After merge: {len(merged)} rows, "
          f"{merged.shape[1] - 1} feature cols")
    print(f"[Visual] Rows with ANY missing visual feature: {n_missing}")

    return merged


def get_visual_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature column names (exclude image_id)."""
    return [c for c in df.columns if c != "image_id"]


if __name__ == "__main__":
    train_ids = np.load(config.TRAIN_IDS_NPY, allow_pickle=True)
    test_ids  = np.load(config.TEST_IDS_NPY,  allow_pickle=True)
    print("=== Train visual features ===")
    train_vf = load_visual_features(train_ids)
    print("=== Test visual features ===")
    test_vf  = load_visual_features(test_ids)
    print("\nTest IDs not in any feature file might all be missing — expected.")
