"""
train_fusion_lgbm.py - LightGBM classifier on full fusion feature matrix.

Strategy:
    TODO 1 - log MAP@250 during validation and store the primary metric in the bundle.
Inputs:
    outputs/features/X_train_fusion.npy, y_train.npy, X_test_fusion.npy,
    test_ids.npy, and config validation settings.
Outputs:
    outputs/models/fusion_lgbm.pkl and outputs/submissions/submission_fusion_lgbm.csv.
Sample command:
    python src/train_fusion_lgbm.py

Usage:
    python src/train_fusion_lgbm.py

Outputs:
    outputs/models/fusion_lgbm.pkl
    outputs/submissions/submission_fusion_lgbm.csv
"""

import sys
import pickle
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score

import config
from utils import set_seed, compute_metrics, find_best_threshold, metric_value, primary_metric_name

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIR = config.OUTPUT_DIR / "features"
MODEL_PATH  = config.MODEL_DIR / "fusion_lgbm.pkl"
SUBMIT_PATH = config.SUBMISSION_DIR / "submission_fusion_lgbm.csv"


def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    # ── Import LightGBM ────────────────────────────────────────────────────
    try:
        import lightgbm as lgb
        logger.info("LightGBM version: %s", lgb.__version__)
    except ImportError:
        logger.error("LightGBM not installed. Run: pip install lightgbm")
        sys.exit(1)

    # ── Load fusion matrix ─────────────────────────────────────────────────
    logger.info("Loading fusion feature matrix …")
    X = np.load(FEATURE_DIR / "X_train_fusion.npy")
    y = np.load(FEATURE_DIR / "y_train.npy").astype(int)
    test_ids = np.load(FEATURE_DIR / "test_ids.npy", allow_pickle=True)
    X_test   = np.load(FEATURE_DIR / "X_test_fusion.npy")

    logger.info("X_train: %s  |  y dist: %s",
                X.shape, dict(zip(*np.unique(y, return_counts=True))))

    # ── Stratified split ───────────────────────────────────────────────────
    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT,
                                 random_state=config.SEED)
    train_idx, val_idx = next(sss.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    logger.info("Train: %d  |  Val: %d", len(train_idx), len(val_idx))

    # Class weight: pos_weight = num_neg / num_pos
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos = n_neg / max(n_pos, 1)
    logger.info("scale_pos_weight = %.3f  (neg=%d, pos=%d)", scale_pos, n_neg, n_pos)

    # ── Build LightGBM datasets ────────────────────────────────────────────
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val   = lgb.Dataset(X_val,   label=y_val,   reference=lgb_train)

    params = {
        "objective":         "binary",
        "metric":            "binary_logloss",
        "boosting_type":     "gbdt",
        "num_leaves":        31,
        "max_depth":         -1,
        "learning_rate":     0.03,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "scale_pos_weight":  scale_pos,
        "random_state":      config.SEED,
        "n_jobs":            -1,
        "verbose":           -1,
    }

    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    logger.info("Training LightGBM (max 1000 rounds, early stop 50) …")
    booster = lgb.train(
        params,
        lgb_train,
        num_boost_round=1000,
        valid_sets=[lgb_val],
        callbacks=callbacks,
    )

    best_iter_loss = booster.best_iteration or booster.current_iteration()
    best_iter = best_iter_loss
    best_monitor = None
    if monitor_metric in {"map_at_250", "map@250"}:
        best_monitor = -float("inf")
        max_iter = booster.current_iteration()
        for iter_idx in range(1, max_iter + 1):
            iter_prob = booster.predict(X_val, num_iteration=iter_idx)
            iter_pred = (iter_prob >= 0.5).astype(int)
            iter_score = metric_value(
                monitor_metric, y_val, iter_prob, y_pred=iter_pred
            )
            if iter_score > best_monitor:
                best_monitor = iter_score
                best_iter = iter_idx
        logger.info(
            "Best iteration by %s: %d (score=%.4f); logloss best_iteration=%d",
            monitor_metric, best_iter, best_monitor, best_iter_loss,
        )
    else:
        logger.info("Best iteration by LightGBM validation loss: %d", best_iter)

    # ── Validation ─────────────────────────────────────────────────────────
    y_prob_val = booster.predict(X_val, num_iteration=best_iter)
    best_thr, best_f1 = find_best_threshold(y_val, y_prob_val,
                                            config.THRESHOLD_CANDIDATES)
    y_pred_val = (y_prob_val >= best_thr).astype(int)

    metrics = compute_metrics(y_val, y_pred_val, y_prob_val, prefix="LGBM-Fusion")
    if best_monitor is None:
        best_monitor = metrics.get(monitor_metric)

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_val, y_pred_val)
    print(f"\n  Confusion Matrix:\n{cm}")

    # ── Predict test ───────────────────────────────────────────────────────
    y_test_prob = booster.predict(X_test, num_iteration=best_iter)
    y_test_pred = (y_test_prob >= best_thr).astype(int)

    # ── Save model ─────────────────────────────────────────────────────────
    model_bundle = {
        "booster":        booster,
        "best_iteration": best_iter,
        "best_threshold": best_thr,
        "val_f1":         best_f1,
        "best_monitor":   best_monitor,
        "best_iteration_loss": best_iter_loss,
        "primary_metric": monitor_metric,
        "metrics":        metrics,
        "params":         params,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_bundle, f)
    logger.info("Saved model → %s", MODEL_PATH)

    # Sort by probability descending, then threshold
    sort_order  = np.argsort(y_test_prob)[::-1]
    sorted_ids  = test_ids.astype(str)[sort_order]
    sorted_pred = (y_test_prob[sort_order] >= best_thr).astype(int)

    sub_df = pd.DataFrame({"id": sorted_ids, "label": sorted_pred})
    sub_df.to_csv(SUBMIT_PATH, index=False)
    logger.info("Saved submission → %s  (%d rows)", SUBMIT_PATH, len(sub_df))

    print(f"\n[LGBM-Fusion] Best val F1 = {best_f1:.4f}  @  threshold = {best_thr:.2f}")
    print(f"[LGBM-Fusion] Best iteration = {best_iter}")
    print(f"[LGBM-Fusion] Submission: {SUBMIT_PATH}")


if __name__ == "__main__":
    main()
