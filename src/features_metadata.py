"""
features_metadata.py - Extract structured metadata features.

Sources:
  - Train: devset_images_metadata.json  (list of image dicts under key "images")
  - Test:  test.csv  (image_id, title, description, user_tags)

Features produced per image:
  has_title, has_description, has_tags
  text_length, title_length, description_length, tags_length
  num_tags
  has_gps, latitude, longitude
  month, year          (from date_taken or date_uploaded)
  capture_device_enc   (frequency-encoded)

Usage (standalone check):
    python src/features_metadata.py
"""

import sys
import json
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import config


# ─────────────────────────── helpers ───────────────────────────────────────

def _safe_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def _parse_date(date_str):
    """
    Try to parse year/month from:
      - Unix timestamp (string of digits)
      - 'YYYY-MM-DD HH:MM:SS.f' style strings
    Returns (year, month) or (None, None).
    """
    if not date_str:
        return None, None
    s = str(date_str).strip()

    # Unix timestamp
    if re.fullmatch(r"\d{10,13}", s):
        import datetime
        ts = int(s[:10])
        try:
            dt = pd.Timestamp(ts, unit="s")
            return dt.year, dt.month
        except Exception:
            return None, None

    # Datetime string
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = pd.to_datetime(s, format=fmt)
            return dt.year, dt.month
        except Exception:
            continue
    return None, None


def _tags_to_str(tags) -> str:
    """Convert tag list or comma-str to a single space-joined string."""
    if tags is None:
        return ""
    if isinstance(tags, list):
        return " ".join(str(t) for t in tags)
    return str(tags)


def _extract_row(image_id: str, title, description, user_tags,
                 latitude=None, longitude=None,
                 date_taken=None, date_uploaded=None,
                 capture_device=None) -> dict:
    title_s = _safe_str(title)
    desc_s  = _safe_str(description)
    tags_s  = _tags_to_str(user_tags)
    text_s  = f"{title_s} {desc_s} {tags_s}".strip()

    num_tags = len([t for t in tags_s.split(",") if t.strip()]) if tags_s else 0
    # Also count space-separated tags if no commas
    if num_tags <= 1 and tags_s:
        num_tags = len(tags_s.split())

    lat = None
    lon = None
    try:
        if latitude is not None and str(latitude).strip() not in ("", "null", "None"):
            lat = float(latitude)
        if longitude is not None and str(longitude).strip() not in ("", "null", "None"):
            lon = float(longitude)
    except (ValueError, TypeError):
        lat = lon = None

    # Date parsing
    year, month = _parse_date(date_taken)
    if year is None:
        year, month = _parse_date(date_uploaded)

    return {
        "image_id":          str(image_id),
        "has_title":         int(bool(title_s)),
        "has_description":   int(bool(desc_s)),
        "has_tags":          int(bool(tags_s)),
        "text_length":       len(text_s),
        "title_length":      len(title_s),
        "description_length": len(desc_s),
        "tags_length":       len(tags_s),
        "num_tags":          num_tags,
        "has_gps":           int(lat is not None and lon is not None),
        "latitude":          lat if lat is not None else np.nan,
        "longitude":         lon if lon is not None else np.nan,
        "year":              year if year is not None else np.nan,
        "month":             month if month is not None else np.nan,
        "capture_device_raw": _safe_str(capture_device),
    }


# ─────────────────────────── loaders ───────────────────────────────────────

def load_train_metadata() -> pd.DataFrame:
    """Parse devset_images_metadata.json into a feature DataFrame."""
    with open(config.TRAIN_META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    images = meta.get("images", meta) if isinstance(meta, dict) else meta
    if isinstance(meta, dict) and "images" not in meta:
        # Flat dict keyed by image_id
        images = list(meta.values())

    rows = []
    for img in images:
        row = _extract_row(
            image_id       = img.get("image_id", ""),
            title          = img.get("title"),
            description    = img.get("description"),
            user_tags      = img.get("user_tags"),
            latitude       = img.get("latitude"),
            longitude      = img.get("longitude"),
            date_taken     = img.get("date_taken"),
            date_uploaded  = img.get("date_uploaded"),
            capture_device = img.get("capture_device"),
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[MetaTrain] Loaded {len(df)} entries from metadata JSON.")
    return df


def load_test_metadata() -> pd.DataFrame:
    """Parse test.csv into the same feature schema (no GPS / dates available)."""
    tc = pd.read_csv(config.TEST_CSV, dtype={"image_id": str})
    rows = []
    for _, r in tc.iterrows():
        row = _extract_row(
            image_id    = r["image_id"],
            title       = r.get("title"),
            description = r.get("description"),
            user_tags   = r.get("user_tags"),
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[MetaTest]  Loaded {len(df)} entries from test.csv.")
    return df


def apply_frequency_encoding(train_df: pd.DataFrame,
                              test_df: pd.DataFrame,
                              col: str = "capture_device_raw") -> tuple:
    """
    Frequency-encode `col` using train frequency map.
    Returns (train_df, test_df) with new col `{col}_enc` and original col dropped.
    """
    freq = train_df[col].value_counts(normalize=True).to_dict()
    enc_col = col.replace("_raw", "") + "_enc"
    train_df[enc_col] = train_df[col].map(freq).fillna(0.0)
    test_df[enc_col]  = test_df[col].map(freq).fillna(0.0)
    train_df = train_df.drop(columns=[col])
    test_df  = test_df.drop(columns=[col])
    return train_df, test_df


def get_metadata_feature_columns() -> list:
    """Return the list of numeric metadata feature columns (excluding image_id)."""
    return [
        "has_title", "has_description", "has_tags",
        "text_length", "title_length", "description_length",
        "tags_length", "num_tags",
        "has_gps", "latitude", "longitude",
        "year", "month",
        "capture_device_enc",
    ]


if __name__ == "__main__":
    train_meta = load_train_metadata()
    test_meta  = load_test_metadata()
    train_meta, test_meta = apply_frequency_encoding(train_meta, test_meta)
    cols = get_metadata_feature_columns()
    print("\nTrain metadata head:")
    print(train_meta[["image_id"] + cols].head(3).to_string())
    print("\nMissing in train meta:")
    print(train_meta[cols].isnull().sum())
