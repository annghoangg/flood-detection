"""
Build fusion matrices with keyword feature variants without overwriting originals.

Examples:
    python src/build_fusion_matrix_keyword_variant.py --variant v2
    python src/build_fusion_matrix_keyword_variant.py --variant v3

Outputs:
    outputs/features_keyword_v2/*
    outputs/features_keyword_v3/*
"""

import argparse
import importlib
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

import config
from build_fusion_matrix import _build_text_df_from_metadata_json, _build_text_df_from_test_csv
from features_metadata import (
    apply_frequency_encoding,
    get_metadata_feature_columns,
    load_test_metadata,
    load_train_metadata,
)
from features_visual import get_visual_feature_columns, load_visual_features


def parse_args():
    parser = argparse.ArgumentParser(description="Build fusion matrix with keyword v2/v3")
    parser.add_argument("--variant", choices=["v2", "v3"], required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    keyword_module = importlib.import_module(f"features_keywords_{args.variant}")
    out_dir = config.OUTPUT_DIR / f"features_keyword_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_img_emb = np.load(config.TRAIN_IMAGE_EMB)
    train_text_emb = np.load(config.TRAIN_TEXT_EMB)
    test_img_emb = np.load(config.TEST_IMAGE_EMB)
    test_text_emb = np.load(config.TEST_TEXT_EMB)
    train_ids = np.load(config.TRAIN_IDS_NPY, allow_pickle=True).astype(str)
    test_ids = np.load(config.TEST_IDS_NPY, allow_pickle=True).astype(str)
    y_train = np.load(config.TRAIN_LABELS_NPY).astype(int)

    print(f"\n[variant={args.variant}] CLIP train={train_img_emb.shape} test={test_img_emb.shape}")

    train_vf_df = load_visual_features(train_ids)
    test_vf_df = load_visual_features(test_ids)
    vis_cols = get_visual_feature_columns(train_vf_df)
    vis_imputer = SimpleImputer(strategy="median")
    train_vis_arr = vis_imputer.fit_transform(train_vf_df[vis_cols].values.astype(float))
    test_vis_arr = vis_imputer.transform(test_vf_df[vis_cols].values.astype(float))
    vis_scaler = RobustScaler()
    train_vis_scaled = vis_scaler.fit_transform(train_vis_arr)
    test_vis_scaled = vis_scaler.transform(test_vis_arr)

    train_meta_df = load_train_metadata()
    test_meta_df = load_test_metadata()
    train_meta_df, test_meta_df = apply_frequency_encoding(
        train_meta_df, test_meta_df, col="capture_device_raw"
    )
    meta_cols = get_metadata_feature_columns()
    train_meta_df["image_id"] = train_meta_df["image_id"].str.strip()
    test_meta_df["image_id"] = test_meta_df["image_id"].str.strip()
    train_meta_aligned = pd.DataFrame({"image_id": train_ids}).merge(
        train_meta_df, on="image_id", how="left"
    )
    test_meta_aligned = pd.DataFrame({"image_id": test_ids}).merge(
        test_meta_df, on="image_id", how="left"
    )
    meta_imputer = SimpleImputer(strategy="median")
    train_meta_arr = meta_imputer.fit_transform(train_meta_aligned[meta_cols].values.astype(float))
    test_meta_arr = meta_imputer.transform(test_meta_aligned[meta_cols].values.astype(float))
    meta_scaler = RobustScaler()
    train_meta_scaled = meta_scaler.fit_transform(train_meta_arr)
    test_meta_scaled = meta_scaler.transform(test_meta_arr)

    train_text_df = _build_text_df_from_metadata_json()
    test_text_df = _build_text_df_from_test_csv()
    train_kw_df = keyword_module.extract_keyword_features(train_text_df)
    test_kw_df = keyword_module.extract_keyword_features(test_text_df)
    kw_cols = keyword_module.get_keyword_feature_columns()
    train_kw_df["image_id"] = train_kw_df["image_id"].astype(str).str.strip()
    test_kw_df["image_id"] = test_kw_df["image_id"].astype(str).str.strip()
    train_kw_aligned = pd.DataFrame({"image_id": train_ids}).merge(
        train_kw_df, on="image_id", how="left"
    ).fillna(0)
    test_kw_aligned = pd.DataFrame({"image_id": test_ids}).merge(
        test_kw_df, on="image_id", how="left"
    ).fillna(0)
    train_kw_arr = train_kw_aligned[kw_cols].values.astype(float)
    test_kw_arr = test_kw_aligned[kw_cols].values.astype(float)

    X_train = np.concatenate([
        train_img_emb,
        train_text_emb,
        train_vis_scaled,
        train_meta_scaled,
        train_kw_arr,
    ], axis=1)
    X_test = np.concatenate([
        test_img_emb,
        test_text_emb,
        test_vis_scaled,
        test_meta_scaled,
        test_kw_arr,
    ], axis=1)

    np.save(out_dir / "X_train_fusion.npy", X_train)
    np.save(out_dir / "X_test_fusion.npy", X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "train_ids.npy", train_ids)
    np.save(out_dir / "test_ids.npy", test_ids)

    info = {
        "variant": args.variant,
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
    }
    with open(out_dir / "fusion_feature_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    with open(out_dir / "fusion_scaler.pkl", "wb") as f:
        pickle.dump({"vis_scaler": vis_scaler, "meta_scaler": meta_scaler}, f)
    with open(out_dir / "fusion_imputer.pkl", "wb") as f:
        pickle.dump({"vis_imputer": vis_imputer, "meta_imputer": meta_imputer}, f)

    print(f"\n[build_fusion_matrix_keyword_variant] variant={args.variant}")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  keyword dims: {train_kw_arr.shape[1]}")
    print(f"  saved to: {out_dir}")


if __name__ == "__main__":
    main()
