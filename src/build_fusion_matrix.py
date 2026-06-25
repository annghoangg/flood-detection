"""
build_fusion_matrix.py - Assemble full fusion feature matrix for train & test.

Pipeline:
  1. Load CLIP embeddings (image + text) for train and test.
  2. Load pre-extracted visual features → scale with RobustScaler.
  3. Extract metadata features → scale numeric cols with RobustScaler.
  4. Extract keyword features (no scaling needed – already binary/count).
  5. Concatenate everything → X_train_fusion, X_test_fusion.
  6. Save arrays + scaler + imputer to outputs/features/.

Usage:
    python src/build_fusion_matrix.py
"""

import sys
import json
import pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

import config
from features_visual   import load_visual_features, get_visual_feature_columns
from features_metadata import (load_train_metadata, load_test_metadata,
                                apply_frequency_encoding,
                                get_metadata_feature_columns)
from features_keywords_v2 import (extract_keyword_features,
                                get_keyword_feature_columns)

FEATURE_DIR = config.OUTPUT_DIR / "features"


# ─────────────────────────── helper ────────────────────────────────────────

def _build_text_df_from_metadata_json() -> pd.DataFrame:
    """Return DataFrame with image_id, title, description, user_tags (str)."""
    with open(config.TRAIN_META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    images = meta.get("images", [])
    rows = []
    for img in images:
        tags = img.get("user_tags", [])
        tags_str = ", ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags or "")
        rows.append({
            "image_id":    str(img.get("image_id", "")),
            "title":       img.get("title", "") or "",
            "description": img.get("description", "") or "",
            "user_tags":   tags_str,
        })
    return pd.DataFrame(rows)


def _build_text_df_from_test_csv() -> pd.DataFrame:
    tc = pd.read_csv(config.TEST_CSV, dtype={"image_id": str})
    tc["image_id"] = tc["image_id"].astype(str).str.strip()
    tc["title"]       = tc["title"].fillna("")
    tc["description"] = tc["description"].fillna("")
    tc["user_tags"]   = tc["user_tags"].fillna("")
    return tc[["image_id", "title", "description", "user_tags"]]


# ─────────────────────────── main ──────────────────────────────────────────

def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. CLIP embeddings ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Load CLIP embeddings")
    print("="*60)
    train_img_emb  = np.load(config.TRAIN_IMAGE_EMB)          # (N_train, 512)
    train_text_emb = np.load(config.TRAIN_TEXT_EMB)           # (N_train, 512)
    test_img_emb   = np.load(config.TEST_IMAGE_EMB)           # (N_test, 512)
    test_text_emb  = np.load(config.TEST_TEXT_EMB)            # (N_test, 512)
    train_ids      = np.load(config.TRAIN_IDS_NPY, allow_pickle=True).astype(str)
    test_ids       = np.load(config.TEST_IDS_NPY,  allow_pickle=True).astype(str)
    y_train        = np.load(config.TRAIN_LABELS_NPY).astype(int)

    print(f"  Train CLIP: {train_img_emb.shape}  |  Test CLIP: {test_img_emb.shape}")
    print(f"  Train IDs : {len(train_ids)}        |  Test IDs : {len(test_ids)}")
    print(f"  Labels    : {dict(zip(*np.unique(y_train, return_counts=True)))}")

    # ── 2. Visual features ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Load pre-extracted visual features")
    print("="*60)
    train_vf_df = load_visual_features(train_ids)
    test_vf_df  = load_visual_features(test_ids)

    vis_cols = get_visual_feature_columns(train_vf_df)
    print(f"\n  Visual feature columns: {len(vis_cols)}")

    # Impute with median from train
    vis_imputer = SimpleImputer(strategy="median")
    train_vis_arr = vis_imputer.fit_transform(train_vf_df[vis_cols].values.astype(float))
    test_vis_arr  = vis_imputer.transform(test_vf_df[vis_cols].values.astype(float))

    # Scale
    vis_scaler = RobustScaler()
    train_vis_scaled = vis_scaler.fit_transform(train_vis_arr)
    test_vis_scaled  = vis_scaler.transform(test_vis_arr)

    print(f"  Scaled visual features: train {train_vis_scaled.shape}, "
          f"test {test_vis_scaled.shape}")

    # ── 3. Metadata features ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Extract metadata features")
    print("="*60)
    train_meta_df = load_train_metadata()
    test_meta_df  = load_test_metadata()
    train_meta_df, test_meta_df = apply_frequency_encoding(
        train_meta_df, test_meta_df, col="capture_device_raw"
    )

    meta_cols = get_metadata_feature_columns()

    # Align metadata to train_ids order
    train_meta_df["image_id"] = train_meta_df["image_id"].str.strip()
    test_meta_df["image_id"]  = test_meta_df["image_id"].str.strip()

    train_meta_aligned = (
        pd.DataFrame({"image_id": train_ids})
        .merge(train_meta_df, on="image_id", how="left")
    )
    test_meta_aligned = (
        pd.DataFrame({"image_id": test_ids})
        .merge(test_meta_df, on="image_id", how="left")
    )

    missing_train_meta = train_meta_aligned[meta_cols].isnull().any(axis=1).sum()
    missing_test_meta  = test_meta_aligned[meta_cols].isnull().any(axis=1).sum()
    print(f"\n  Train rows missing metadata : {missing_train_meta}")
    print(f"  Test  rows missing metadata : {missing_test_meta}")

    # Impute
    meta_imputer = SimpleImputer(strategy="median")
    train_meta_arr = meta_imputer.fit_transform(
        train_meta_aligned[meta_cols].values.astype(float)
    )
    test_meta_arr = meta_imputer.transform(
        test_meta_aligned[meta_cols].values.astype(float)
    )

    # Scale
    meta_scaler = RobustScaler()
    train_meta_scaled = meta_scaler.fit_transform(train_meta_arr)
    test_meta_scaled  = meta_scaler.transform(test_meta_arr)

    print(f"  Scaled metadata features: train {train_meta_scaled.shape}, "
          f"test {test_meta_scaled.shape}")

    # ── 4. Keyword features ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Extract keyword features")
    print("="*60)
    train_text_df = _build_text_df_from_metadata_json()
    test_text_df  = _build_text_df_from_test_csv()

    train_kw_df = extract_keyword_features(train_text_df)
    test_kw_df  = extract_keyword_features(test_text_df)

    kw_cols = get_keyword_feature_columns()

    train_kw_df["image_id"] = train_kw_df["image_id"].str.strip()
    test_kw_df["image_id"]  = test_kw_df["image_id"].str.strip()

    train_kw_aligned = (
        pd.DataFrame({"image_id": train_ids})
        .merge(train_kw_df, on="image_id", how="left")
        .fillna(0)
    )
    test_kw_aligned = (
        pd.DataFrame({"image_id": test_ids})
        .merge(test_kw_df, on="image_id", how="left")
        .fillna(0)
    )

    train_kw_arr = train_kw_aligned[kw_cols].values.astype(float)
    test_kw_arr  = test_kw_aligned[kw_cols].values.astype(float)

    print(f"  Keyword features: train {train_kw_arr.shape}, test {test_kw_arr.shape}")
    print(f"  Flood hits in train: {int(train_kw_arr[:, 0].sum())}")
    print(f"  Water hits in train: {int(train_kw_arr[:, 3].sum())}")

    # ── 5. Concatenate all ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Build fusion matrix")
    print("="*60)

    X_train = np.concatenate([
        train_img_emb,      # 512
        train_text_emb,     # 512
        train_vis_scaled,   # varies
        train_meta_scaled,  # len(meta_cols)
        train_kw_arr,       # len(kw_cols)
    ], axis=1)

    X_test = np.concatenate([
        test_img_emb,
        test_text_emb,
        test_vis_scaled,
        test_meta_scaled,
        test_kw_arr,
    ], axis=1)

    print(f"\n  X_train_fusion shape: {X_train.shape}")
    print(f"  X_test_fusion  shape: {X_test.shape}")
    print(f"\n  Feature breakdown:")
    print(f"    CLIP image emb : 512")
    print(f"    CLIP text  emb : 512")
    print(f"    Visual features: {train_vis_scaled.shape[1]}")
    print(f"    Metadata feats : {train_meta_scaled.shape[1]}")
    print(f"    Keyword feats  : {train_kw_arr.shape[1]}")
    print(f"    TOTAL          : {X_train.shape[1]}")

    # ── 6. Save outputs ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 6: Save outputs")
    print("="*60)

    np.save(FEATURE_DIR / "X_train_fusion.npy", X_train)
    np.save(FEATURE_DIR / "X_test_fusion.npy",  X_test)
    np.save(FEATURE_DIR / "y_train.npy",         y_train)
    np.save(FEATURE_DIR / "train_ids.npy",        train_ids)
    np.save(FEATURE_DIR / "test_ids.npy",         test_ids)

    # Feature info JSON
    feature_info = {
        "total_dims": int(X_train.shape[1]),
        "clip_image_dims": 512,
        "clip_text_dims": 512,
        "visual_dims": int(train_vis_scaled.shape[1]),
        "metadata_dims": int(train_meta_scaled.shape[1]),
        "keyword_dims": int(train_kw_arr.shape[1]),
        "visual_cols": vis_cols,
        "metadata_cols": meta_cols,
        "keyword_cols": kw_cols,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "label_dist": {str(k): int(v) for k, v in
                       zip(*np.unique(y_train, return_counts=True))},
    }
    with open(FEATURE_DIR / "fusion_feature_info.json", "w") as f:
        json.dump(feature_info, f, indent=2)

    # Scalers / imputers
    artifacts = {
        "vis_imputer":  vis_imputer,
        "vis_scaler":   vis_scaler,
        "meta_imputer": meta_imputer,
        "meta_scaler":  meta_scaler,
    }
    with open(FEATURE_DIR / "fusion_scaler.pkl", "wb") as f:
        pickle.dump({"vis_scaler": vis_scaler, "meta_scaler": meta_scaler}, f)
    with open(FEATURE_DIR / "fusion_imputer.pkl", "wb") as f:
        pickle.dump({"vis_imputer": vis_imputer, "meta_imputer": meta_imputer}, f)

    print(f"  Saved: X_train_fusion.npy  ({X_train.nbytes / 1e6:.1f} MB)")
    print(f"  Saved: X_test_fusion.npy   ({X_test.nbytes / 1e6:.1f} MB)")
    print(f"  Saved: y_train.npy, train_ids.npy, test_ids.npy")
    print(f"  Saved: fusion_feature_info.json")
    print(f"  Saved: fusion_scaler.pkl, fusion_imputer.pkl")
    print("\n[build_fusion_matrix] DONE ✓")


if __name__ == "__main__":
    main()
