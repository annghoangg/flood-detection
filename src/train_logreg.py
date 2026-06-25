"""
train_logreg.py - Logistic Regression baseline on fused CLIP embeddings.

Strategy:
    TODO 1 - log MAP@250 during validation while preserving threshold outputs.
Inputs:
    outputs/embeddings/train_image_emb.npy, train_text_emb.npy,
    train_labels.npy, and config validation settings.
Outputs:
    outputs/models/best_logreg.pkl, scaler.pkl, and logreg_threshold.pkl.
Sample command:
    python src/train_logreg.py

Usage:
    python src/train_logreg.py

Loads pre-extracted embeddings, fuses them, runs a stratified train/val split,
fits a Logistic Regression with StandardScaler, tunes the decision threshold
on the validation set and saves the model + scaler + threshold.

Outputs:
    outputs/models/best_logreg.pkl       – trained LogisticRegression
    outputs/models/scaler.pkl            – fitted StandardScaler
    outputs/models/logreg_threshold.pkl  – best threshold dict
"""

import sys
import pickle
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

import config
from utils import set_seed, compute_metrics, find_best_threshold, primary_metric_name

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """Load and fuse train image + text embeddings."""
    img_emb  = np.load(config.TRAIN_IMAGE_EMB)
    txt_emb  = np.load(config.TRAIN_TEXT_EMB)
    labels   = np.load(config.TRAIN_LABELS_NPY)

    X = np.concatenate([img_emb, txt_emb], axis=1)   # (N, 1024)
    y = labels.astype(int)

    logger.info("Embeddings loaded – X shape: %s, class distribution: %s",
                X.shape, dict(zip(*np.unique(y, return_counts=True))))
    return X, y


def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    X, y = load_embeddings()

    # ── Stratified split ──────────────────────────────────────────────────────
    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT,
                                 random_state=config.SEED)
    train_idx, val_idx = next(sss.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    logger.info("Train: %d  Val: %d", len(train_idx), len(val_idx))

    # ── Scale ─────────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)

    # ── Fit Logistic Regression ───────────────────────────────────────────────
    logger.info("Fitting Logistic Regression …")
    clf = LogisticRegression(
        C=config.LR_C,
        class_weight="balanced",
        max_iter=config.LR_MAX_ITER,
        solver="lbfgs",
        random_state=config.SEED,
        n_jobs=-1,
    )
    clf.fit(X_train_sc, y_train)
    logger.info("Fitting complete.")

    # ── Validation ────────────────────────────────────────────────────────────
    y_prob = clf.predict_proba(X_val_sc)[:, 1]
    best_thr, best_f1 = find_best_threshold(y_val, y_prob,
                                             config.THRESHOLD_CANDIDATES)
    y_pred = (y_prob >= best_thr).astype(int)

    metrics = compute_metrics(y_val, y_pred, y_prob, prefix="LogReg")
    metrics["best_threshold"] = best_thr

    # ── Save artefacts ────────────────────────────────────────────────────────
    with open(config.LOGREG_MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    logger.info("Saved LogReg model → %s", config.LOGREG_MODEL_PATH)

    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Saved scaler       → %s", config.SCALER_PATH)

    threshold_info = {"best_threshold": best_thr, "best_val_f1": best_f1,
                      "best_monitor": metrics.get(primary_metric_name()),
                      "primary_metric": primary_metric_name(),
                      "model": "logreg"}
    with open(config.LOGREG_THRESHOLD_PATH, "wb") as f:
        pickle.dump(threshold_info, f)
    logger.info("Saved threshold    → %s", config.LOGREG_THRESHOLD_PATH)

    print(f"\n[LogReg] Best val F1 = {best_f1:.4f}  @  threshold = {best_thr:.2f}")


if __name__ == "__main__":
    main()
