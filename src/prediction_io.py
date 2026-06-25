"""
prediction_io.py - Shared prediction file helpers.

Canonical prediction CSV format:
id,label
sample_id,0.734
sample_id_2,0
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_prediction_json(ids, labels, path: Path) -> None:
    ids = np.asarray(ids).astype(str)
    labels = np.asarray(labels)
    rows = [
        {"id": str(sample_id), "label": float(label) if labels.dtype.kind == "f" else int(label)}
        for sample_id, label in zip(ids, labels)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def write_prediction_csv(ids, labels, path: Path) -> None:
    ids = np.asarray(ids).astype(str)
    labels = np.asarray(labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "label": labels}).to_csv(path, index=False)


def write_probability_and_binary_json(ids, probs, threshold: float,
                                      prob_path: Path, binary_path: Path) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    write_prediction_json(ids, probs, prob_path)
    write_prediction_json(ids, preds, binary_path)
    return preds


def write_probability_and_binary_csv(ids, probs, threshold: float,
                                     prob_path: Path, binary_path: Path) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    write_prediction_csv(ids, probs, prob_path)
    write_prediction_csv(ids, preds, binary_path)
    return preds


def read_prediction_file(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported prediction file type: {path}")

    if list(df.columns) != ["id", "label"]:
        raise ValueError(f"{path} must contain exactly columns/fields: id,label")
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(float)
    return df


def align_probability_frames(frames: list[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    if not frames:
        raise ValueError("No prediction frames provided.")

    base_ids = frames[0]["id"].astype(str).to_numpy()
    probs = [frames[0]["label"].astype(float).to_numpy()]

    for idx, frame in enumerate(frames[1:], start=2):
        aligned = frame.set_index("id").reindex(base_ids)
        if aligned["label"].isna().any():
            missing = aligned[aligned["label"].isna()].index[:5].tolist()
            raise ValueError(f"Prediction file #{idx} is missing ids: {missing}")
        probs.append(aligned["label"].astype(float).to_numpy())

    return base_ids, np.vstack(probs)
