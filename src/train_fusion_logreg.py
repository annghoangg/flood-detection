"""
train_fusion_logreg.py - Logistic Regression on full fusion feature matrix.

Strategy:
    TODO 1 - log MAP@250 and select validation hyperparameters by MAP@250.
Inputs:
    outputs/features/X_train_fusion.npy, y_train.npy, train_ids.npy,
    X_test_fusion.npy, test_ids.npy, and config validation settings.
Outputs:
    outputs/models/fusion_logreg.pkl and outputs/submissions/submission_fusion_logreg.csv.
Sample command:
    python src/train_fusion_logreg.py

Usage:
    python src/train_fusion_logreg.py

Outputs:
    outputs/models/fusion_logreg.pkl
    outputs/submissions/submission_fusion_logreg.csv
"""

import sys
import pickle
import json
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

import config
from utils import set_seed, compute_metrics, find_best_threshold, metric_value, primary_metric_name

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIR  = config.OUTPUT_DIR / "features"
MODEL_PATH   = config.MODEL_DIR / "fusion_logreg.pkl"
SUBMIT_PATH  = config.SUBMISSION_DIR / "submission_fusion_logreg.csv"

C_CANDIDATES = [0.1, 0.5, 1.0, 2.0, 5.0]


def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load fusion matrix ─────────────────────────────────────────────────
    logger.info("Loading fusion feature matrix …")
    X = np.load(FEATURE_DIR / "X_train_fusion.npy")
    y = np.load(FEATURE_DIR / "y_train.npy").astype(int)
    train_ids = np.load(FEATURE_DIR / "train_ids.npy", allow_pickle=True)
    test_ids  = np.load(FEATURE_DIR / "test_ids.npy",  allow_pickle=True)
    X_test    = np.load(FEATURE_DIR / "X_test_fusion.npy")

    logger.info("X_train: %s  |  y distribution: %s",
                X.shape, dict(zip(*np.unique(y, return_counts=True))))
    logger.info("X_test : %s", X_test.shape)

    # ── Stratified split ───────────────────────────────────────────────────
    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT,
                                 random_state=config.SEED)
    train_idx, val_idx = next(sss.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    logger.info("Train: %d  |  Val: %d", len(train_idx), len(val_idx))

    # ── Grid search over C ─────────────────────────────────────────────────
    logger.info("Grid-searching C over %s …", C_CANDIDATES)
    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)
    best_monitor, best_f1, best_C, best_clf, best_thr = -float("inf"), 0.0, 1.0, None, 0.5

    for C in C_CANDIDATES:
        clf = LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
            random_state=config.SEED,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_val)[:, 1]
        thr, f1 = find_best_threshold(y_val, y_prob, config.THRESHOLD_CANDIDATES)
        y_pred = (y_prob >= thr).astype(int)
        map250 = metric_value("map_at_250", y_val, y_prob, y_pred=y_pred)
        monitor_value = metric_value(
            monitor_metric, y_val, y_prob, y_pred=y_pred, threshold_f1=f1
        )
        logger.info(
            "  C=%.2f  val F1=%.4f  MAP@250=%.4f  monitor=%.4f  @  thr=%.2f",
            C, f1, map250, monitor_value, thr,
        )
        logger.info("  C=%.2f  →  val F1=%.4f  @  thr=%.2f", C, f1, thr)
        if monitor_value > best_monitor:
            best_monitor = monitor_value
            best_f1, best_C, best_clf, best_thr = f1, C, clf, thr

    logger.info("Best C=%.2f  →  val F1=%.4f", best_C, best_f1)

    # ── Final eval on validation ───────────────────────────────────────────
    y_prob_val = best_clf.predict_proba(X_val)[:, 1]
    y_pred_val = (y_prob_val >= best_thr).astype(int)
    metrics = compute_metrics(y_val, y_pred_val, y_prob_val, prefix="LogReg-Fusion")
    metrics.update({"best_threshold": best_thr, "best_C": best_C})

    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_val, y_pred_val)
    print(f"\n  Confusion Matrix:\n{cm}")

    # ── Retrain on full train ──────────────────────────────────────────────
    logger.info("Retraining on full train set with C=%.2f …", best_C)
    final_clf = LogisticRegression(
        C=best_C,
        class_weight="balanced",
        max_iter=3000,
        solver="lbfgs",
        random_state=config.SEED,
        n_jobs=-1,
    )
    final_clf.fit(X, y)

    # ── Predict test ───────────────────────────────────────────────────────
    y_test_prob = final_clf.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_prob >= best_thr).astype(int)

    # ── Save model ─────────────────────────────────────────────────────────
    model_bundle = {
        "model":          final_clf,
        "val_model":      best_clf,
        "best_threshold": best_thr,
        "best_C":         best_C,
        "val_f1":         best_f1,
        "best_monitor":   best_monitor,
        "primary_metric": monitor_metric,
        "metrics":        metrics,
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

    print(f"\n[LogReg-Fusion] Best val F1 = {best_f1:.4f}  @  threshold = {best_thr:.2f}  C = {best_C}")
    print(f"[LogReg-Fusion] Submission: {SUBMIT_PATH}")


if __name__ == "__main__":
    main()
