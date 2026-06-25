"""
analyze_cv_strategy.py - Diagnose K-Fold strategy and create fold assignments.

Inputs:
    data/devset_images_gt.csv, data/devset_images_metadata.json, and optionally
    outputs/features/train_ids.npy for alignment checks.
Outputs:
    outputs/folds/cv_diagnostic_report.txt and outputs/folds/fold_assignments.csv.
Sample command:
    python src/analyze_cv_strategy.py
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
from cv import (
    DEFAULT_GROUP_CANDIDATES,
    create_fold_assignments,
    group_leakage_count,
    summarize_folds,
)


def normalize_text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value).strip().lower()


def text_hash(row: pd.Series) -> str:
    parts = [
        normalize_text(row.get("title")),
        normalize_text(row.get("description")),
        normalize_text(row.get("user_tags")),
    ]
    text = " ".join(part for part in parts if part)
    if not text:
        return ""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_train_frame() -> pd.DataFrame:
    gt = pd.read_csv(config.TRAIN_GT_CSV, dtype={"id": str})
    gt = gt.rename(columns={"id": "image_id"})
    gt["image_id"] = gt["image_id"].astype(str).str.strip()
    gt["label"] = gt["label"].astype(int)

    with open(config.TRAIN_META_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    images = raw.get("images", raw) if isinstance(raw, dict) else raw
    meta = pd.DataFrame(images)
    if not meta.empty and "image_id" in meta.columns:
        meta["image_id"] = meta["image_id"].astype(str).str.strip()
        meta = meta.drop_duplicates("image_id", keep="first")

    df = gt.merge(meta, on="image_id", how="left", suffixes=("", "_meta"))
    df["text_hash"] = df.apply(text_hash, axis=1)
    return df


def candidate_columns(df: pd.DataFrame) -> list[str]:
    lowered = {col.lower(): col for col in df.columns}
    found = []
    for name in DEFAULT_GROUP_CANDIDATES:
        if name.lower() in lowered:
            found.append(lowered[name.lower()])
    for col in df.columns:
        low = col.lower()
        if col not in found and any(token in low for token in ["user", "author", "source", "session", "duplicate"]):
            found.append(col)
    return found


def describe_group_candidate(df: pd.DataFrame, column: str) -> dict:
    values = df[column].fillna("<NA>").astype(str)
    sizes = values.value_counts(dropna=False)
    label_by_group = df.assign(_group=values).groupby("_group")["label"]
    pos_counts = label_by_group.sum()
    total_counts = label_by_group.size()
    mixed_groups = int(((pos_counts > 0) & (pos_counts < total_counts)).sum())
    repeated_groups = int((sizes > 1).sum())
    repeated_samples = int(sizes[sizes > 1].sum())
    return {
        "column": column,
        "unique_groups": int(sizes.size),
        "mean_samples_per_group": float(sizes.mean()) if len(sizes) else 0.0,
        "largest_group": int(sizes.max()) if len(sizes) else 0,
        "singleton_groups": int((sizes == 1).sum()),
        "repeated_groups": repeated_groups,
        "repeated_samples": repeated_samples,
        "mixed_label_groups": mixed_groups,
    }


def choose_group_column(stats: list[dict], n_rows: int) -> str | None:
    usable = []
    for item in stats:
        if item["column"] == "image_id":
            continue
        repeated_ratio = item["repeated_samples"] / max(n_rows, 1)
        largest_ratio = item["largest_group"] / max(n_rows, 1)
        if repeated_ratio >= 0.05 and largest_ratio <= 0.25:
            usable.append((item["mixed_label_groups"], item["repeated_samples"], item["column"]))
    if not usable:
        return None
    usable.sort(reverse=True)
    return usable[0][2]


def format_report(df: pd.DataFrame, stats: list[dict], assignments: pd.DataFrame, recommendation: str) -> str:
    lines = []
    total = len(df)
    positives = int(df["label"].sum())
    lines.append("# CV Diagnostic Report")
    lines.append("")
    lines.append("Dataset")
    lines.append(f"- total: {total}")
    lines.append(f"- positives: {positives}")
    lines.append(f"- negatives: {total - positives}")
    lines.append(f"- positive_ratio: {positives / total:.6f}" if total else "- positive_ratio: 0.000000")
    lines.append(f"- duplicate image_id rows: {int(df['image_id'].duplicated().sum())}")
    if "text_hash" in df.columns:
        non_empty = df[df["text_hash"] != ""]
        lines.append(f"- duplicate non-empty text_hash rows: {int(non_empty['text_hash'].duplicated().sum())}")
    if config.FEATURE_DIR.joinpath("train_ids.npy").exists():
        feature_ids = np.load(config.FEATURE_DIR / "train_ids.npy", allow_pickle=True).astype(str)
        train_ids = set(df["image_id"].astype(str))
        missing = [sample_id for sample_id in feature_ids if sample_id not in train_ids]
        lines.append(f"- feature train_ids: {len(feature_ids)}")
        lines.append(f"- feature ids missing from labels: {len(missing)}")
    lines.append("")
    lines.append("Group Candidates")
    if not stats:
        lines.append("- no candidate group columns found")
    else:
        for item in stats:
            lines.append(
                "- {column}: unique={unique_groups}, mean/group={mean_samples_per_group:.2f}, "
                "largest={largest_group}, singletons={singleton_groups}, repeated_groups={repeated_groups}, "
                "repeated_samples={repeated_samples}, mixed_label_groups={mixed_label_groups}".format(**item)
            )
    lines.append("")
    lines.append("Fold Label Distribution")
    for _, row in summarize_folds(assignments).iterrows():
        lines.append(
            f"- fold {int(row['fold'])}: total={int(row['total'])}, positives={int(row['positives'])}, "
            f"negatives={int(row['negatives'])}, positive_ratio={row['positive_ratio']:.6f}"
        )
    lines.append("")
    lines.append("Group Leakage")
    lines.append(f"- groups appearing in multiple folds: {group_leakage_count(assignments)}")
    lines.append("")
    lines.append("Recommendation")
    lines.append(f"- {recommendation}")
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze CV strategy and write fold assignments.")
    parser.add_argument("--n-splits", type=int, default=config.N_FOLDS)
    parser.add_argument(
        "--split-mode",
        choices=["auto", "stratified_kfold", "group_kfold", "stratified_group_kfold"],
        default="auto",
    )
    parser.add_argument("--group-column", default="auto")
    parser.add_argument("--output-dir", type=Path, default=config.FOLD_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_train_frame()
    stats = [describe_group_candidate(df, col) for col in candidate_columns(df)]
    auto_group = choose_group_column(stats, len(df))

    group_column = None if args.group_column in {"", "none", "None"} else args.group_column
    if group_column == "auto":
        group_column = auto_group

    split_mode = args.split_mode
    if split_mode == "auto":
        split_mode = "stratified_group_kfold" if group_column else "stratified_kfold"

    groups = df[group_column].fillna("<NA>").astype(str).to_numpy() if group_column else None
    try:
        assignments = create_fold_assignments(
            ids=df["image_id"].astype(str).to_numpy(),
            labels=df["label"].to_numpy(),
            n_splits=args.n_splits,
            split_mode=split_mode,
            seed=config.SEED,
            groups=groups,
            group_column=group_column,
        )
    except RuntimeError as exc:
        if split_mode != "stratified_group_kfold" or "StratifiedGroupKFold" not in str(exc):
            raise
        split_mode = "group_kfold"
        assignments = create_fold_assignments(
            ids=df["image_id"].astype(str).to_numpy(),
            labels=df["label"].to_numpy(),
            n_splits=args.n_splits,
            split_mode=split_mode,
            seed=config.SEED,
            groups=groups,
            group_column=group_column,
        )

    assignment_path = args.output_dir / "fold_assignments.csv"
    report_path = args.output_dir / "cv_diagnostic_report.txt"
    assignments.to_csv(assignment_path, index=False)

    if group_column:
        recommendation = (
            f"Use {split_mode} with group_column={group_column} for validation. "
            "If leaderboard drops but CV is steadier, trust CV for model selection."
        )
    else:
        recommendation = "Use stratified_kfold; no strong repeated group candidate was detected."
    report = format_report(df, stats, assignments, recommendation)
    report_path.write_text(report, encoding="utf-8")

    print(f"Saved fold assignments -> {assignment_path}")
    print(f"Saved diagnostic report -> {report_path}")
    print(recommendation)


if __name__ == "__main__":
    main()
