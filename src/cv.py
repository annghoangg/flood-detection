"""
cv.py - Reusable K-Fold split helpers for training and diagnostics.

Inputs:
    Train ids, binary labels, optional group values, and optional saved fold CSV.
Outputs:
    Fold assignment DataFrame or train/validation row indices.
Sample command:
    python src/analyze_cv_strategy.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedShuffleSplit


DEFAULT_GROUP_CANDIDATES = [
    "user_id",
    "author_id",
    "product_id",
    "category_id",
    "source_id",
    "video_id",
    "post_id",
    "session_id",
    "image_id",
    "duplicate_id",
    "user_nsid",
    "user_nickname",
    "capture_device",
    "license_name",
    "image_url",
    "title",
    "description",
    "text_hash",
]


def _as_str_array(values) -> np.ndarray:
    return np.asarray(values).astype(str)


def _get_stratified_group_kfold(n_splits: int, seed: int):
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError:
        return None
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def create_fold_assignments(
    ids,
    labels,
    n_splits: int = 5,
    split_mode: str = "stratified_kfold",
    seed: int = 42,
    groups=None,
    group_column: str | None = None,
) -> pd.DataFrame:
    ids = _as_str_array(ids)
    y = np.asarray(labels).astype(int)
    if len(ids) != len(y):
        raise ValueError(f"ids and labels length mismatch: {len(ids)} != {len(y)}")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    mode = split_mode.lower()
    folds = np.full(len(y), -1, dtype=int)

    if mode == "stratified_kfold":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(np.zeros(len(y)), y)
    elif mode == "group_kfold":
        if groups is None:
            raise ValueError("group_kfold requires groups")
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(np.zeros(len(y)), y, _as_str_array(groups))
    elif mode == "stratified_group_kfold":
        if groups is None:
            raise ValueError("stratified_group_kfold requires groups")
        splitter = _get_stratified_group_kfold(n_splits, seed)
        if splitter is None:
            raise RuntimeError("This sklearn version does not provide StratifiedGroupKFold")
        split_iter = splitter.split(np.zeros(len(y)), y, _as_str_array(groups))
    else:
        raise ValueError(
            "split_mode must be one of: stratified_kfold, group_kfold, stratified_group_kfold"
        )

    for fold, (_, val_idx) in enumerate(split_iter):
        folds[val_idx] = fold

    if (folds < 0).any():
        raise RuntimeError("Some rows were not assigned to a fold")

    out = pd.DataFrame({
        "row_index": np.arange(len(y), dtype=int),
        "image_id": ids,
        "label": y,
        "fold": folds,
        "split_mode": mode,
        "group_column": group_column or "",
    })
    if groups is not None:
        out["group_value"] = _as_str_array(groups)
    return out


def make_holdout_split(labels, test_size: float, seed: int = 42):
    y = np.asarray(labels).astype(int)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(np.zeros(len(y)), y))


def load_fold_assignments(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"image_id": str, "group_value": str})
    required = {"image_id", "label", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if df["image_id"].duplicated().any():
        dupes = df.loc[df["image_id"].duplicated(), "image_id"].head(5).tolist()
        raise ValueError(f"{path} contains duplicate image_id values: {dupes}")
    df["fold"] = df["fold"].astype(int)
    df["label"] = df["label"].astype(int)
    return df


def indices_from_fold_assignments(assignments: pd.DataFrame, ids, fold: int):
    ids = _as_str_array(ids)
    fold_map = assignments.set_index("image_id")["fold"]
    missing = [sample_id for sample_id in ids if sample_id not in fold_map.index]
    if missing:
        raise ValueError(
            "Fold assignments are missing ids from the feature matrix. "
            f"Examples: {missing[:5]}"
        )
    row_folds = fold_map.loc[ids].to_numpy(dtype=int)
    if fold not in set(row_folds.tolist()):
        raise ValueError(f"Fold {fold} is not present in the loaded assignments")
    val_idx = np.flatnonzero(row_folds == fold)
    train_idx = np.flatnonzero(row_folds != fold)
    return train_idx, val_idx


def summarize_folds(assignments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, part in assignments.groupby("fold"):
        positives = int(part["label"].sum())
        total = int(len(part))
        rows.append({
            "fold": int(fold),
            "total": total,
            "positives": positives,
            "negatives": total - positives,
            "positive_ratio": positives / total if total else 0.0,
        })
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def group_leakage_count(assignments: pd.DataFrame) -> int:
    if "group_value" not in assignments.columns:
        return 0
    group_folds = assignments.groupby("group_value")["fold"].nunique()
    return int((group_folds > 1).sum())
