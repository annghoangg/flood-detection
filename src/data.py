"""
data.py - Data loading and preprocessing utilities.

Responsibilities:
  - Read devset_images_gt.csv   → train labels
  - Read devset_images_metadata.json → train text / metadata
  - Merge labels + metadata for train split
  - Read test.csv               → test metadata / text
  - Resolve image paths (handle id with or without .jpg extension)
  - Build text strings: "Title: … Description: … Tags: …"
  - Filter rows where image file is missing
"""

import json
import logging
from pathlib import Path

import pandas as pd

from config import (
    TRAIN_GT_CSV, TRAIN_META_JSON, TEST_CSV,
    TRAIN_IMAGE_DIR, TEST_IMAGE_DIR,
    IMAGE_EXTENSIONS,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_image_path(image_id: str, image_dir: Path) -> Path | None:
    """
    Given an image_id (with or without extension), find the actual file.
    Tries <id>.jpg first, then any known extension.
    Returns None if no file is found.
    """
    base = str(image_id).strip()
    # Remove extension if already present so we can add it back cleanly
    for ext in IMAGE_EXTENSIONS:
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break

    # Try .jpg first (most common), then the others
    for ext in [".jpg"] + [e for e in IMAGE_EXTENSIONS if e != ".jpg"]:
        candidate = image_dir / f"{base}{ext}"
        if candidate.exists():
            return candidate
    return None


def _build_text(row: pd.Series) -> str:
    """
    Concatenate title + description + user_tags into a single CLIP-ready string.
    Missing fields are treated as empty strings.
    """
    title = str(row.get("title", "") or "").strip()
    desc  = str(row.get("description", "") or "").strip()
    tags  = row.get("user_tags", "") or ""

    # user_tags may be a list (JSON) or a comma-separated string
    if isinstance(tags, list):
        tags = ", ".join(str(t) for t in tags)
    else:
        tags = str(tags).strip()

    parts = []
    if title:
        parts.append(f"Title: {title}")
    if desc:
        parts.append(f"Description: {desc}")
    if tags:
        parts.append(f"Tags: {tags}")

    return ". ".join(parts) if parts else ""


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def load_train_df() -> pd.DataFrame:
    """
    Load and merge train labels + metadata.
    Returns a DataFrame with columns:
      image_id, label, title, description, user_tags, text, image_path
    Only rows where the image file exists are returned.
    """
    # ── Labels ────────────────────────────────────────────────────────────────
    gt = pd.read_csv(TRAIN_GT_CSV, dtype={"id": str})
    gt.rename(columns={"id": "image_id"}, inplace=True)
    gt["image_id"] = gt["image_id"].str.strip()

    # ── Metadata ──────────────────────────────────────────────────────────────
    with open(TRAIN_META_JSON, "r", encoding="utf-8") as f:
        meta_raw = json.load(f)

    images_list = meta_raw.get("images", meta_raw) if isinstance(meta_raw, dict) else meta_raw
    meta = pd.DataFrame(images_list)
    meta["image_id"] = meta["image_id"].astype(str).str.strip()

    # Keep only useful text columns
    keep_cols = ["image_id", "title", "description", "user_tags"]
    meta_cols = [c for c in keep_cols if c in meta.columns]
    meta = meta[meta_cols].copy()

    # ── Merge ─────────────────────────────────────────────────────────────────
    df = gt.merge(meta, on="image_id", how="left")

    # ── Image paths ───────────────────────────────────────────────────────────
    df["image_path"] = df["image_id"].apply(
        lambda iid: _resolve_image_path(iid, TRAIN_IMAGE_DIR)
    )

    before = len(df)
    df = df[df["image_path"].notna()].copy()
    after  = len(df)
    if before != after:
        logger.warning(
            "Dropped %d train rows because image file was not found "
            "(%d remaining).", before - after, after
        )

    # ── Build text ────────────────────────────────────────────────────────────
    df["text"] = df.apply(_build_text, axis=1)

    df.reset_index(drop=True, inplace=True)
    print(f"[data] Train samples loaded: {len(df)}  "
          f"(flood={df['label'].sum()}, no-flood={(df['label']==0).sum()})")
    return df


def load_test_df() -> pd.DataFrame:
    """
    Load test metadata.
    Returns a DataFrame with columns:
      image_id, title, description, user_tags, text, image_path
    Rows with missing image files are logged but kept (embedding will be zeros).
    """
    df = pd.read_csv(TEST_CSV, dtype={"image_id": str})
    df["image_id"] = df["image_id"].str.strip()

    df["image_path"] = df["image_id"].apply(
        lambda iid: _resolve_image_path(iid, TEST_IMAGE_DIR)
    )

    missing = df["image_path"].isna().sum()
    if missing:
        logger.warning("%d test images not found on disk.", missing)

    df["text"] = df.apply(_build_text, axis=1)

    df.reset_index(drop=True, inplace=True)
    print(f"[data] Test samples loaded : {len(df)}  (missing images={missing})")
    return df
