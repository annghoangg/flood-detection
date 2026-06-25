"""
Optimize weighted ensemble on validation predictions, then optionally write test
ensemble CSVs if matching test predictions are provided.

Examples:
    python src/optimize_val_ensemble.py \
      --val-inputs outputs/predictions/prob_clip_finetuned_val.npy \
                   outputs/submissions/cnn_densenet121_val_prob.csv \
      --val-id-inputs outputs/predictions/clip_ft_val_ids.npy \
                      outputs/submissions/cnn_densenet121_val_prob.csv \
      --test-inputs outputs/submissions/submission_clip_finetuned_prob.csv \
                    outputs/submissions/cnn_densenet121_test_prob.csv \
      --step 0.05 \
      --output-prefix outputs/submissions/ensemble_clipft_densenet121
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
from data import load_train_df
from prediction_io import read_prediction_file, write_probability_and_binary_csv
from utils import compute_metrics, find_best_threshold, metric_value, primary_metric_name


def parse_args():
    parser = argparse.ArgumentParser(description="Optimize weighted ensemble on validation set")
    parser.add_argument("--val-inputs", nargs="+", required=True,
                        help="Validation probability files. Supports .npy or id,label CSV.")
    parser.add_argument("--val-id-inputs", nargs="+", required=True,
                        help="Validation ID files. Use .npy IDs or same CSV as val input.")
    parser.add_argument("--test-inputs", nargs="*", default=None,
                        help="Optional test probability files, same model order as val-inputs.")
    parser.add_argument("--step", type=float, default=0.05,
                        help="Weight grid step. 0.05 means 5 percent increments.")
    parser.add_argument("--output-prefix", default=None,
                        help="If test-inputs are supplied, writes <prefix>_prob.csv and _binary.csv.")
    return parser.parse_args()


def load_probs(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p).astype(np.float32)
    frame = read_prediction_file(p)
    return frame["label"].to_numpy(dtype=np.float32)


def load_ids(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=True).astype(str)
    frame = read_prediction_file(p)
    return frame["id"].astype(str).to_numpy()


def align_by_ids(ids_list: list[np.ndarray], probs_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ref_ids = ids_list[0].astype(str)
    aligned = []
    for ids, probs in zip(ids_list, probs_list):
        ids = ids.astype(str)
        if len(ids) != len(probs):
            raise ValueError(f"Length mismatch: ids={len(ids)} probs={len(probs)}")
        mapping = dict(zip(ids, probs))
        missing = [sample_id for sample_id in ref_ids if sample_id not in mapping]
        if missing:
            raise ValueError(f"Missing {len(missing)} ids in one input. First: {missing[:5]}")
        aligned.append(np.array([mapping[sample_id] for sample_id in ref_ids], dtype=np.float32))
    return ref_ids, np.vstack(aligned)


def weight_grid(n_models: int, step: float):
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-8:
        raise ValueError("--step must divide 1.0 cleanly, e.g. 0.1, 0.05, 0.02")
    for combo in itertools.product(range(units + 1), repeat=n_models):
        if sum(combo) == units:
            yield np.array(combo, dtype=np.float32) / units


def main():
    args = parse_args()
    if len(args.val_inputs) != len(args.val_id_inputs):
        raise ValueError("--val-inputs and --val-id-inputs must have the same length")
    if args.test_inputs and len(args.test_inputs) != len(args.val_inputs):
        raise ValueError("--test-inputs must have the same length as --val-inputs")

    val_probs_list = [load_probs(path) for path in args.val_inputs]
    val_ids_list = [load_ids(path) for path in args.val_id_inputs]
    val_ids, val_prob_matrix = align_by_ids(val_ids_list, val_probs_list)

    train_df = load_train_df()
    label_map = dict(zip(train_df["image_id"].astype(str), train_df["label"].astype(int)))
    y_val = np.array([label_map[str(sample_id)] for sample_id in val_ids], dtype=np.int32)

    monitor_metric = primary_metric_name()
    rows = []
    best = None
    for weights in weight_grid(len(args.val_inputs), args.step):
        probs = np.average(val_prob_matrix, axis=0, weights=weights)
        threshold, threshold_f1 = find_best_threshold(y_val, probs, config.THRESHOLD_CANDIDATES)
        preds = (probs >= threshold).astype(int)
        monitor = metric_value(
            monitor_metric,
            y_val,
            probs,
            y_pred=preds,
            threshold_f1=threshold_f1,
        )
        row = {
            "weights": weights,
            "threshold": threshold,
            "val_f1": threshold_f1,
            "monitor": monitor,
        }
        rows.append({
            "weights": ",".join(f"{w:.2f}" for w in weights),
            "threshold": threshold,
            "val_f1": threshold_f1,
            monitor_metric: monitor,
        })
        if best is None or monitor > best["monitor"]:
            best = row

    assert best is not None
    best_probs = np.average(val_prob_matrix, axis=0, weights=best["weights"])
    best_preds = (best_probs >= best["threshold"]).astype(int)
    metrics = compute_metrics(y_val, best_preds, best_probs, prefix="Val-Ensemble")

    result_df = pd.DataFrame(rows).sort_values(
        by=[monitor_metric, "val_f1"], ascending=False
    )
    out_eval = config.OUTPUT_DIR / "val_ensemble_weight_search.csv"
    result_df.to_csv(out_eval, index=False)

    print("\n[optimize_val_ensemble]")
    print(f"  models       : {len(args.val_inputs)}")
    print(f"  val samples  : {len(y_val)}")
    print(f"  metric       : {monitor_metric}")
    print(f"  best weights : {[round(float(w), 4) for w in best['weights']]}")
    print(f"  threshold    : {best['threshold']:.2f}")
    print(f"  val_f1       : {best['val_f1']:.4f}")
    print(f"  {monitor_metric:12s}: {best['monitor']:.4f}")
    print(f"  search csv   : {out_eval}")

    if args.test_inputs:
        if not args.output_prefix:
            raise ValueError("--output-prefix is required when --test-inputs is supplied")
        test_frames = [read_prediction_file(Path(path)) for path in args.test_inputs]
        ref_ids = test_frames[0]["id"].astype(str).to_numpy()
        test_prob_list = []
        for frame in test_frames:
            mapping = dict(zip(frame["id"].astype(str), frame["label"].astype(float)))
            test_prob_list.append(np.array([mapping[sample_id] for sample_id in ref_ids], dtype=np.float32))
        test_matrix = np.vstack(test_prob_list)
        test_probs = np.average(test_matrix, axis=0, weights=best["weights"])
        out_prefix = Path(args.output_prefix)
        preds = write_probability_and_binary_csv(
            ref_ids,
            test_probs,
            best["threshold"],
            out_prefix.with_name(out_prefix.name + "_prob.csv"),
            out_prefix.with_name(out_prefix.name + "_binary.csv"),
        )
        print(f"  test positives: {int(preds.sum())}/{len(preds)}")
        print(f"  test prob csv : {out_prefix.with_name(out_prefix.name + '_prob.csv')}")
        print(f"  test bin csv  : {out_prefix.with_name(out_prefix.name + '_binary.csv')}")


if __name__ == "__main__":
    main()
