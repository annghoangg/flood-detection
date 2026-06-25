"""
Train LightGBM on a keyword-variant fusion matrix without overwriting originals.

Examples:
    python src/train_fusion_lgbm_keyword_variant.py --variant v2
    python src/train_fusion_lgbm_keyword_variant.py --variant v3

Inputs:
    outputs/features_keyword_v2/* or outputs/features_keyword_v3/*

Outputs:
    outputs/models/fusion_lgbm_keyword_v2.pkl
    outputs/submissions/submission_fusion_lgbm_keyword_v2_prob.csv
    outputs/submissions/submission_fusion_lgbm_keyword_v2_binary.csv
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

import config
from utils import compute_metrics, find_best_threshold, metric_value, primary_metric_name, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train variant LightGBM fusion model")
    parser.add_argument("--variant", choices=["v2", "v3"], required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(config.SEED)
    feature_dir = config.OUTPUT_DIR / f"features_keyword_{args.variant}"
    model_path = config.MODEL_DIR / f"fusion_lgbm_keyword_{args.variant}.pkl"
    prob_path = config.SUBMISSION_DIR / f"submission_fusion_lgbm_keyword_{args.variant}_prob.csv"
    binary_path = config.SUBMISSION_DIR / f"submission_fusion_lgbm_keyword_{args.variant}_binary.csv"
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import lightgbm as lgb
    except ImportError:
        logger.error("LightGBM not installed. Run: pip install lightgbm")
        sys.exit(1)

    X = np.load(feature_dir / "X_train_fusion.npy")
    y = np.load(feature_dir / "y_train.npy").astype(int)
    X_test = np.load(feature_dir / "X_test_fusion.npy")
    test_ids = np.load(feature_dir / "test_ids.npy", allow_pickle=True).astype(str)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED
    )
    train_idx, val_idx = next(splitter.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos = n_neg / max(n_pos, 1)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos,
        "random_state": config.SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    logger.info("Training keyword %s LightGBM: X=%s y=%s", args.variant, X.shape, np.bincount(y))
    booster = lgb.train(
        params,
        lgb.Dataset(X_train, label=y_train),
        num_boost_round=1000,
        valid_sets=[lgb.Dataset(X_val, label=y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)],
    )

    monitor_metric = primary_metric_name()
    best_iter = booster.best_iteration or booster.current_iteration()
    if monitor_metric in {"map_at_250", "map@250"}:
        best_score = -float("inf")
        for iter_idx in range(1, booster.current_iteration() + 1):
            probs = booster.predict(X_val, num_iteration=iter_idx)
            preds = (probs >= 0.5).astype(int)
            score = metric_value(monitor_metric, y_val, probs, y_pred=preds)
            if score > best_score:
                best_score = score
                best_iter = iter_idx
    else:
        best_score = None

    val_prob = booster.predict(X_val, num_iteration=best_iter)
    best_thr, best_f1 = find_best_threshold(y_val, val_prob, config.THRESHOLD_CANDIDATES)
    val_pred = (val_prob >= best_thr).astype(int)
    metrics = compute_metrics(y_val, val_pred, val_prob, prefix=f"LGBM-{args.variant}")
    if best_score is None:
        best_score = metrics.get(monitor_metric)

    test_prob = booster.predict(X_test, num_iteration=best_iter).astype(np.float32)
    test_pred = (test_prob >= best_thr).astype(int)
    pd.DataFrame({"id": test_ids, "label": test_prob}).to_csv(prob_path, index=False)
    pd.DataFrame({"id": test_ids, "label": test_pred}).to_csv(binary_path, index=False)

    with open(model_path, "wb") as f:
        pickle.dump({
            "variant": args.variant,
            "booster": booster,
            "best_iteration": best_iter,
            "best_threshold": best_thr,
            "val_f1": best_f1,
            "best_monitor": best_score,
            "primary_metric": monitor_metric,
            "metrics": metrics,
            "params": params,
        }, f)

    print(f"\n[train_fusion_lgbm_keyword_variant] variant={args.variant}")
    print(f"  best_iter: {best_iter}")
    print(f"  threshold: {best_thr:.2f}")
    print(f"  val_f1   : {best_f1:.4f}")
    print(f"  model    : {model_path}")
    print(f"  prob csv : {prob_path}")
    print(f"  binary   : {binary_path}")


if __name__ == "__main__":
    main()
