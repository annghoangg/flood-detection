"""
ensemble_fusion.py - Weighted ensemble of LogReg + LGBM + MLP fusion models.

Strategy:
    final_prob = 0.3 * prob_logreg + 0.4 * prob_lgbm + 0.3 * prob_mlp
    threshold tuned on validation set for best F1.

Weights are auto-adjusted if any model has significantly lower val F1
(threshold: < 0.85 * max_f1 among models).

Usage:
    python src/ensemble_fusion.py

Outputs:
    outputs/models/fusion_ensemble_config.json
    outputs/submissions/submission_fusion_ensemble.csv
"""

import sys
import json
import pickle
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedShuffleSplit

import config
from utils import set_seed, compute_metrics, find_best_threshold
from train_fusion_mlp import FusionMLP, predict_proba

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIR = config.OUTPUT_DIR / "features"
ENSEMBLE_CONFIG_PATH = config.MODEL_DIR / "fusion_ensemble_config.json"
SUBMIT_PATH = config.SUBMISSION_DIR / "submission_fusion_ensemble.csv"

DEFAULT_WEIGHTS = {"logreg": 0.3, "lgbm": 0.4, "mlp": 0.3}
LOW_F1_RATIO    = 0.85   # if model_f1 < ratio * max_f1, drop its weight


def _adjust_weights(val_f1s: dict) -> dict:
    """
    If any model's val F1 is significantly below the best, zero it out
    and re-normalize remaining weights.
    """
    max_f1 = max(val_f1s.values())
    weights = dict(DEFAULT_WEIGHTS)
    dropped = []
    for name, f1 in val_f1s.items():
        if f1 < LOW_F1_RATIO * max_f1:
            logger.warning("Model '%s' val F1=%.4f << max %.4f → dropped from ensemble",
                           name, f1, max_f1)
            weights[name] = 0.0
            dropped.append(name)

    total = sum(weights.values())
    if total == 0:
        # Fallback: use all equally
        weights = {k: 1/3 for k in weights}
    else:
        weights = {k: v / total for k, v in weights.items()}
    return weights, dropped


def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")

    # ── Load data ──────────────────────────────────────────────────────────
    logger.info("Loading fusion feature matrix …")
    X = np.load(FEATURE_DIR / "X_train_fusion.npy").astype(np.float32)
    y = np.load(FEATURE_DIR / "y_train.npy").astype(int)
    test_ids = np.load(FEATURE_DIR / "test_ids.npy", allow_pickle=True)
    X_test   = np.load(FEATURE_DIR / "X_test_fusion.npy").astype(np.float32)

    # ── Same split as individual trainers ─────────────────────────────────
    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT,
                                 random_state=config.SEED)
    train_idx, val_idx = next(sss.split(X, y))
    X_val = X[val_idx]
    y_val = y[val_idx]
    logger.info("Val size: %d", len(val_idx))

    # ── Load LogReg ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Loading LogReg-Fusion model …")
    with open(config.MODEL_DIR / "fusion_logreg.pkl", "rb") as f:
        lr_bundle = pickle.load(f)
    lr_model   = lr_bundle["val_model"]   # trained on train subset
    lr_f1      = lr_bundle["val_f1"]
    lr_thr     = lr_bundle["best_threshold"]

    prob_val_lr = lr_model.predict_proba(X_val)[:, 1]
    prob_test_lr = lr_bundle["model"].predict_proba(X_test)[:, 1]
    logger.info("LogReg val F1 (from bundle): %.4f", lr_f1)

    # ── Load LGBM ──────────────────────────────────────────────────────────
    print("Loading LGBM-Fusion model …")
    with open(config.MODEL_DIR / "fusion_lgbm.pkl", "rb") as f:
        lgbm_bundle = pickle.load(f)
    lgbm_booster = lgbm_bundle["booster"]
    lgbm_iter    = lgbm_bundle["best_iteration"]
    lgbm_f1      = lgbm_bundle["val_f1"]
    lgbm_thr     = lgbm_bundle["best_threshold"]

    prob_val_lgbm  = lgbm_booster.predict(X_val, num_iteration=lgbm_iter)
    prob_test_lgbm = lgbm_booster.predict(X_test, num_iteration=lgbm_iter)
    logger.info("LGBM  val F1 (from bundle): %.4f", lgbm_f1)

    # ── Load MLP ───────────────────────────────────────────────────────────
    print("Loading MLP-Fusion model …")
    mlp_ckpt   = torch.load(config.MODEL_DIR / "fusion_mlp.pt", map_location=device)
    mlp_f1     = mlp_ckpt["val_f1"]
    mlp_thr    = mlp_ckpt["best_threshold"]
    input_dim  = mlp_ckpt["input_dim"]

    mlp_model = FusionMLP(input_dim).to(device)
    mlp_model.load_state_dict(mlp_ckpt["model_state_dict"])
    mlp_model.eval()

    val_loader  = DataLoader(TensorDataset(torch.from_numpy(X_val)),
                             batch_size=256, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test)),
                             batch_size=256, shuffle=False)

    prob_val_mlp  = predict_proba(mlp_model, val_loader, device)
    prob_test_mlp = predict_proba(mlp_model, test_loader, device)
    logger.info("MLP   val F1 (from bundle): %.4f", mlp_f1)

    # ── Individual model report ────────────────────────────────────────────
    print("\n" + "="*60)
    print("  INDIVIDUAL MODEL COMPARISON (on validation set)")
    print("="*60)
    val_f1s = {"logreg": lr_f1, "lgbm": lgbm_f1, "mlp": mlp_f1}
    for name, f1 in val_f1s.items():
        print(f"  {name:10s}  val F1 = {f1:.4f}")

    # ── Determine ensemble weights ─────────────────────────────────────────
    weights, dropped = _adjust_weights(val_f1s)
    logger.info("Ensemble weights: %s", weights)
    if dropped:
        print(f"\n  ⚠  Models dropped from ensemble: {dropped}")

    # ── Ensemble on validation ─────────────────────────────────────────────
    prob_val_ens = (
        weights["logreg"] * prob_val_lr +
        weights["lgbm"]   * prob_val_lgbm +
        weights["mlp"]    * prob_val_mlp
    )
    ens_thr, ens_f1 = find_best_threshold(y_val, prob_val_ens,
                                          config.THRESHOLD_CANDIDATES)
    y_pred_ens = (prob_val_ens >= ens_thr).astype(int)
    ens_metrics = compute_metrics(y_val, y_pred_ens, prob_val_ens,
                                  prefix="Ensemble-Fusion")

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_val, y_pred_ens)
    print(f"\n  Ensemble Confusion Matrix:\n{cm}")

    # ── Predict test ───────────────────────────────────────────────────────
    prob_test_ens = (
        weights["logreg"] * prob_test_lr +
        weights["lgbm"]   * prob_test_lgbm +
        weights["mlp"]    * prob_test_mlp
    )
    y_test_pred = (prob_test_ens >= ens_thr).astype(int)

    # ── Summary comparison ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL COMPARISON")
    print("="*60)
    print(f"  LogReg Fusion : val F1 = {lr_f1:.4f}  @  thr = {lr_thr:.2f}")
    print(f"  LGBM   Fusion : val F1 = {lgbm_f1:.4f}  @  thr = {lgbm_thr:.2f}")
    print(f"  MLP    Fusion : val F1 = {mlp_f1:.4f}  @  thr = {mlp_thr:.2f}")
    print(f"  Ensemble      : val F1 = {ens_f1:.4f}  @  thr = {ens_thr:.2f}")
    best_model = max({"logreg": lr_f1, "lgbm": lgbm_f1,
                      "mlp": mlp_f1, "ensemble": ens_f1},
                     key=lambda k: {"logreg": lr_f1, "lgbm": lgbm_f1,
                                    "mlp": mlp_f1, "ensemble": ens_f1}[k])
    print(f"\n  ★ Best model: {best_model}")

    # ── Save ensemble config ───────────────────────────────────────────────
    ensemble_cfg = {
        "weights": weights,
        "best_threshold": ens_thr,
        "val_f1": ens_f1,
        "individual_val_f1s": val_f1s,
        "individual_thresholds": {"logreg": lr_thr, "lgbm": lgbm_thr, "mlp": mlp_thr},
        "dropped_models": dropped,
        "best_overall_model": best_model,
    }
    with open(ENSEMBLE_CONFIG_PATH, "w") as f:
        json.dump(ensemble_cfg, f, indent=2)
    logger.info("Saved ensemble config → %s", ENSEMBLE_CONFIG_PATH)

    # Sort by probability descending, then threshold
    sort_order  = np.argsort(prob_test_ens)[::-1]
    sorted_ids  = test_ids.astype(str)[sort_order]
    sorted_pred = (prob_test_ens[sort_order] >= ens_thr).astype(int)

    sub_df = pd.DataFrame({"id": sorted_ids, "label": sorted_pred})
    sub_df.to_csv(SUBMIT_PATH, index=False)
    logger.info("Saved ensemble submission → %s  (%d rows)", SUBMIT_PATH, len(sub_df))

    print(f"\n[Ensemble-Fusion] Best val F1 = {ens_f1:.4f}  @  threshold = {ens_thr:.2f}")
    print(f"[Ensemble-Fusion] Submission: {SUBMIT_PATH}")


if __name__ == "__main__":
    main()
