"""
ensemble_predictions.py - Ensemble probability files by id.

Accepts canonical id,label CSV files, and can also read legacy JSON files.

Examples:
    python src/ensemble_predictions.py \
      --inputs outputs/submissions/submission_clip_only_prob.csv \
               outputs/submissions/submission_fusion_prob.csv \
               outputs/submissions/submission_clip_finetuned_prob.csv \
               outputs/submissions/cnn_resnet50_test_prob.csv \
      --weights 0.20 0.35 0.30 0.15 \
      --output-prefix outputs/submissions/ensemble_clip_cnn
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import config
from prediction_io import (
    align_probability_frames,
    read_prediction_file,
    write_probability_and_binary_csv,
)
from utils import find_best_threshold, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Weighted average ensemble for prediction files")
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="Probability CSV files. Each must contain id,label.")
    parser.add_argument("--weights", nargs="*", type=float, default=None,
                        help="Optional weights, same length as --inputs. Defaults to equal weights.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Default threshold if no validation inputs are supplied.")
    parser.add_argument("--val-inputs", nargs="*", default=None,
                        help="Optional validation probability CSV files for threshold tuning.")
    parser.add_argument("--output-prefix", required=True,
                        help="Output path prefix. Writes <prefix>_prob.csv and <prefix>_binary.csv.")
    return parser.parse_args()


def weighted_average(paths: list[str], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = [read_prediction_file(Path(path)) for path in paths]
    ids, prob_matrix = align_probability_frames(frames)
    return ids, np.average(prob_matrix, axis=0, weights=weights)


def main():
    args = parse_args()
    set_seed(config.SEED)

    if args.weights is None or len(args.weights) == 0:
        weights = np.ones(len(args.inputs), dtype=np.float32)
    else:
        if len(args.weights) != len(args.inputs):
            raise ValueError("--weights length must match --inputs length")
        weights = np.asarray(args.weights, dtype=np.float32)
    weights = weights / weights.sum()

    threshold = float(args.threshold)
    if args.val_inputs:
        if len(args.val_inputs) != len(args.inputs):
            raise ValueError("--val-inputs length must match --inputs length")
        from data import load_train_df

        val_ids, val_probs = weighted_average(args.val_inputs, weights)
        train_df = load_train_df()
        label_map = dict(zip(train_df["image_id"].astype(str), train_df["label"].astype(int)))
        y_val = np.array([label_map[str(sample_id)] for sample_id in val_ids], dtype=np.int32)
        threshold, val_f1 = find_best_threshold(y_val, val_probs, config.THRESHOLD_CANDIDATES)
        logger.info("Tuned threshold %.2f from validation F1 %.4f", threshold, val_f1)

    test_ids, test_probs = weighted_average(args.inputs, weights)
    out_prefix = Path(args.output_prefix)
    preds = write_probability_and_binary_csv(
        test_ids,
        test_probs,
        threshold,
        out_prefix.with_name(out_prefix.name + "_prob.csv"),
        out_prefix.with_name(out_prefix.name + "_binary.csv"),
    )

    print(f"\n[ensemble_predictions] inputs: {len(args.inputs)}")
    print(f"[ensemble_predictions] weights: {weights.tolist()}")
    print(f"[ensemble_predictions] threshold: {threshold:.2f}")
    print(f"[ensemble_predictions] positives: {int(preds.sum())}/{len(preds)}")
    print(f"[ensemble_predictions] prob CSV: {out_prefix.with_name(out_prefix.name + '_prob.csv')}")
    print(f"[ensemble_predictions] binary CSV: {out_prefix.with_name(out_prefix.name + '_binary.csv')}")


if __name__ == "__main__":
    main()
