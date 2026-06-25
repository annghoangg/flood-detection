"""
Optimize validation weights for Fusion LGBM + fine-tuned CLIP + CNN DenseNet121.

This script does not train models. It reads validation and test probability files,
aligns them by image id, grid-searches ensemble weights on validation, tunes the
binary threshold, reports metrics, and writes test probability/binary CSVs.

Default inputs:
  - Fusion: outputs/predictions/prob_fusion_val.npy, prob_fusion_test.npy
  - CLIP FT: outputs/predictions/prob_clip_finetuned_val.npy, prob_clip_finetuned_test.npy
  - DenseNet121: outputs/submissions/cnn_densenet121_val_prob.csv,
                 outputs/submissions/cnn_densenet121_test_prob.csv

Usage:
    python src/optimize_ensemble_fusion_clipft_densenet.py
    python src/optimize_ensemble_fusion_clipft_densenet.py --step 0.02 --metric map_at_250
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import config


def parse_args():
    parser = argparse.ArgumentParser(description="Optimize 3-model ensemble weights on validation")
    parser.add_argument("--step", type=float, default=0.05,
                        help="Weight grid step. 0.05 gives 231 combinations; 0.02 gives 1326.")
    parser.add_argument("--metric", choices=["map_at_250", "f1"], default="map_at_250",
                        help="Metric used to choose weights and threshold.")
    parser.add_argument("--threshold-min", type=float, default=0.10)
    parser.add_argument("--threshold-max", type=float, default=0.89)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--output-prefix", default="outputs/submissions/ensemble_fusion_clipft_densenet121_opt")
    return parser.parse_args()


def load_train_labels() -> dict[str, int]:
    df = pd.read_csv(config.TRAIN_GT_CSV, dtype={"id": str})
    return dict(zip(df["id"].astype(str), df["label"].astype(int)))


def frame_from_npy(ids_path: Path, probs_path: Path, name: str) -> pd.DataFrame:
    ids = np.load(ids_path, allow_pickle=True).astype(str)
    probs = np.load(probs_path).astype(np.float32).reshape(-1)
    if len(ids) != len(probs):
        raise ValueError(f"{name}: ids length {len(ids)} != probs length {len(probs)}")
    return pd.DataFrame({"id": ids, name: probs})


def frame_from_csv(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    if "id" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must contain id,label columns")
    return df[["id", "label"]].rename(columns={"label": name})


def merge_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    out = frames[0].copy()
    for frame in frames[1:]:
        out = out.merge(frame, on="id", how="inner")
    return out


def map_at_k(y_true, y_score, k: int = 250) -> float:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_score = np.asarray(y_score).astype(float).reshape(-1)
    order = np.argsort(-y_score, kind="mergesort")
    top = y_true[order[: min(k, len(y_true))]]
    positives = int((y_true == 1).sum())
    if positives == 0:
        return 0.0
    hits = 0
    score_sum = 0.0
    for i, label in enumerate(top, start=1):
        if int(label) == 1:
            hits += 1
            score_sum += hits / i
    return score_sum / min(k, positives, len(y_true))


def metric_value(metric: str, y_true, probs, threshold: float) -> float:
    preds = (probs >= threshold).astype(int)
    if metric == "f1":
        return float(f1_score(y_true, preds, zero_division=0))
    if metric == "map_at_250":
        # Match project config: MAP_SCORE_MODE is currently binary.
        return float(map_at_k(y_true, preds, k=250))
    raise ValueError(metric)


def compute_report(y_true, probs, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    try:
        auc = roc_auc_score(y_true, probs)
    except ValueError:
        auc = float("nan")
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "roc_auc": float(auc),
        "map_at_250_binary": float(map_at_k(y_true, preds, k=250)),
        "map_at_250_probability": float(map_at_k(y_true, probs, k=250)),
        "positives": int(preds.sum()),
        "n": int(len(preds)),
    }


def threshold_grid(args) -> np.ndarray:
    n = int(round((args.threshold_max - args.threshold_min) / args.threshold_step)) + 1
    return np.round(args.threshold_min + np.arange(n) * args.threshold_step, 6)


def weight_grid(step: float):
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-8:
        raise ValueError("--step must divide 1.0 exactly, e.g. 0.1, 0.05, 0.02")
    for i in range(units + 1):
        for j in range(units - i + 1):
            k = units - i - j
            yield np.array([i / units, j / units, k / units], dtype=np.float32)


def main():
    args = parse_args()
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    val_frames = [
        frame_from_npy(config.FUSION_VAL_IDS_NPY, config.PROB_FUSION_VAL, "fusion"),
        frame_from_npy(config.CLIP_FT_VAL_IDS_NPY, config.PROB_CLIP_FT_VAL, "clip_ft"),
        frame_from_csv(config.SUBMISSION_DIR / "cnn_densenet121_val_prob.csv", "densenet121"),
    ]
    test_frames = [
        frame_from_npy(config.FUSION_TEST_IDS_NPY, config.PROB_FUSION_TEST, "fusion"),
        frame_from_npy(config.CLIP_FT_TEST_IDS_NPY, config.PROB_CLIP_FT_TEST, "clip_ft"),
        frame_from_csv(config.SUBMISSION_DIR / "cnn_densenet121_test_prob.csv", "densenet121"),
    ]

    val_df = merge_frames(val_frames)
    test_df = merge_frames(test_frames)
    label_map = load_train_labels()
    val_df["label"] = val_df["id"].map(label_map)
    if val_df["label"].isna().any():
        missing = val_df.loc[val_df["label"].isna(), "id"].head().tolist()
        raise ValueError(f"Validation IDs missing labels, examples: {missing}")
    y_val = val_df["label"].astype(int).to_numpy()
    P = val_df[["fusion", "clip_ft", "densenet121"]].to_numpy(dtype=np.float32)
    P_test = test_df[["fusion", "clip_ft", "densenet121"]].to_numpy(dtype=np.float32)

    thresholds = threshold_grid(args)
    best = {"score": -float("inf")}
    tried = 0
    for weights in weight_grid(args.step):
        probs = P @ weights
        for threshold in thresholds:
            score = metric_value(args.metric, y_val, probs, float(threshold))
            tried += 1
            if score > best["score"]:
                best = {
                    "score": score,
                    "weights": weights.copy(),
                    "threshold": float(threshold),
                }

    names = ["fusion", "clip_ft", "densenet121"]
    print("\nIndividual validation metrics:")
    individual = {}
    for idx, name in enumerate(names):
        probs = P[:, idx]
        model_best = {"score": -float("inf")}
        for threshold in thresholds:
            score = metric_value(args.metric, y_val, probs, float(threshold))
            if score > model_best["score"]:
                model_best = {"score": score, "threshold": float(threshold)}
        report = compute_report(y_val, probs, model_best["threshold"])
        individual[name] = report
        print(
            f"  {name:12s} {args.metric}={model_best['score']:.4f} "
            f"F1={report['f1']:.4f} MAP250={report['map_at_250_binary']:.4f} "
            f"thr={model_best['threshold']:.2f}"
        )

    ens_val = P @ best["weights"]
    ens_test = P_test @ best["weights"]
    ens_report = compute_report(y_val, ens_val, best["threshold"])

    print("\nBest ensemble:")
    print(f"  optimized metric : {args.metric}")
    print(f"  searched combos  : {tried}")
    print(f"  weights          : fusion={best['weights'][0]:.3f}, "
          f"clip_ft={best['weights'][1]:.3f}, densenet121={best['weights'][2]:.3f}")
    print(f"  threshold        : {best['threshold']:.2f}")
    print(f"  F1               : {ens_report['f1']:.4f}")
    print(f"  MAP@250 binary   : {ens_report['map_at_250_binary']:.4f}")
    print(f"  MAP@250 prob     : {ens_report['map_at_250_probability']:.4f}")
    print(f"  ROC-AUC          : {ens_report['roc_auc']:.4f}")
    print(f"  positives val    : {ens_report['positives']}/{ens_report['n']}")

    test_pred = (ens_test >= best["threshold"]).astype(int)
    prob_path = out_prefix.with_name(out_prefix.name + "_prob.csv")
    binary_path = out_prefix.with_name(out_prefix.name + "_binary.csv")
    pd.DataFrame({"id": test_df["id"].astype(str), "label": ens_test.astype(np.float32)}).to_csv(
        prob_path, index=False
    )
    pd.DataFrame({"id": test_df["id"].astype(str), "label": test_pred}).to_csv(
        binary_path, index=False
    )

    cfg = {
        "models": names,
        "metric": args.metric,
        "step": args.step,
        "weights": {
            "fusion": float(best["weights"][0]),
            "clip_ft": float(best["weights"][1]),
            "densenet121": float(best["weights"][2]),
        },
        "threshold": float(best["threshold"]),
        "ensemble_validation": ens_report,
        "individual_validation": individual,
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "prob_csv": str(prob_path),
        "binary_csv": str(binary_path),
    }
    cfg_path = config.MODEL_DIR / "ensemble_fusion_clipft_densenet121_opt_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"\nSaved config : {cfg_path}")
    print(f"Saved prob   : {prob_path}")
    print(f"Saved binary : {binary_path}")
    print(f"Test positives: {int(test_pred.sum())}/{len(test_pred)}")


if __name__ == "__main__":
    main()
