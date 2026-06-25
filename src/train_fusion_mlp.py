"""
train_fusion_mlp.py - PyTorch MLP classifier on full fusion feature matrix.

Strategy:
    TODO 1 - log MAP@250 and select best checkpoint by config.PRIMARY_METRIC.
Inputs:
    outputs/features/X_train_fusion.npy, y_train.npy, X_test_fusion.npy,
    test_ids.npy, and config validation settings.
Outputs:
    outputs/models/fusion_mlp.pt and outputs/submissions/submission_fusion_mlp.csv.
Sample command:
    python src/train_fusion_mlp.py

Architecture:
    Linear(D, 1024) → BN → ReLU → Dropout(0.4)
    Linear(1024, 256) → BN → ReLU → Dropout(0.3)
    Linear(256, 64) → ReLU → Dropout(0.2)
    Linear(64, 1)   ← raw logits, no Sigmoid

Loss: BCEWithLogitsLoss with pos_weight for class imbalance.
Optimizer: AdamW
Early stopping: patience on config.PRIMARY_METRIC (default MAP@250).

Usage:
    python src/train_fusion_mlp.py

Outputs:
    outputs/models/fusion_mlp.pt
    outputs/submissions/submission_fusion_mlp.csv
"""

import sys
import pickle
import logging
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

import config
from cv import indices_from_fold_assignments, load_fold_assignments, make_holdout_split
from utils import (
    set_seed, compute_metrics, find_best_threshold,
    metric_value, primary_metric_name, ranking_metrics_at_k,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIR = config.OUTPUT_DIR / "features"
MODEL_PATH  = config.MODEL_DIR / "fusion_mlp.pt"
SUBMIT_PATH = config.SUBMISSION_DIR / "submission_fusion_mlp.csv"

# Hyperparameters
BATCH_SIZE  = 128
LR          = 3e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS  = 100
PATIENCE    = 15   # epochs without val-F1 improvement


def parse_args():
    parser = argparse.ArgumentParser(description="Train fusion MLP with optional K-Fold validation.")
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional validation fold id. If omitted, uses the legacy stratified holdout split.",
    )
    parser.add_argument(
        "--fold-assignments",
        type=Path,
        default=config.FOLD_ASSIGNMENTS_CSV,
        help="CSV created by analyze_cv_strategy.py.",
    )
    return parser.parse_args()


def output_paths_for_fold(fold: int | None):
    if fold is None:
        return MODEL_PATH, SUBMIT_PATH
    model_dir = config.CHECKPOINT_DIR / f"fold_{fold}"
    model_dir.mkdir(parents=True, exist_ok=True)
    submit_path = config.SUBMISSION_DIR / f"submission_fusion_mlp_fold_{fold}.csv"
    return model_dir / "fusion_mlp.pt", submit_path


# ─────────────────────────── Model ─────────────────────────────────────────

class FusionMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # (B,)


# ─────────────────────────── Training ──────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(xb)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    probs = []
    for xb, *_ in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


# ─────────────────────────── Main ──────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    model_path, submit_path = output_paths_for_fold(args.fold)

    device = torch.device("cuda")
    logger.info("Device: %s", device)

    # ── Load fusion matrix ─────────────────────────────────────────────────
    logger.info("Loading fusion feature matrix …")
    X = np.load(FEATURE_DIR / "X_train_fusion.npy").astype(np.float32)
    y = np.load(FEATURE_DIR / "y_train.npy").astype(np.float32)
    train_ids = np.load(FEATURE_DIR / "train_ids.npy", allow_pickle=True).astype(str)
    test_ids = np.load(FEATURE_DIR / "test_ids.npy", allow_pickle=True)
    X_test   = np.load(FEATURE_DIR / "X_test_fusion.npy").astype(np.float32)

    logger.info("X_train: %s  |  y dist: %s",
                X.shape, dict(zip(*np.unique(y.astype(int), return_counts=True))))

    # ── Stratified split ───────────────────────────────────────────────────
    if args.fold is None:
        train_idx, val_idx = make_holdout_split(y, test_size=config.VAL_SPLIT, seed=config.SEED)
        split_meta = {"split_mode": "legacy_stratified_holdout", "fold": None}
        logger.info("Using legacy stratified holdout split.")
    else:
        assignments = load_fold_assignments(args.fold_assignments)
        train_idx, val_idx = indices_from_fold_assignments(assignments, train_ids, args.fold)
        split_mode = str(assignments.get("split_mode", pd.Series(["unknown"])).iloc[0])
        group_column = str(assignments.get("group_column", pd.Series([""])).iloc[0])
        split_meta = {
            "split_mode": split_mode,
            "fold": int(args.fold),
            "fold_assignments": str(args.fold_assignments),
            "group_column": group_column,
        }
        logger.info(
            "Using fold %d from %s (split_mode=%s, group_column=%s).",
            args.fold, args.fold_assignments, split_mode, group_column or "none",
        )
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    logger.info("Train: %d  |  Val: %d", len(train_idx), len(val_idx))

    # ── Data loaders ───────────────────────────────────────────────────────
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
    test_ds  = TensorDataset(torch.from_numpy(X_test))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              pin_memory=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              pin_memory=True, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              pin_memory=True, num_workers=0)

    # ── Model + loss + optimizer ───────────────────────────────────────────
    input_dim = X.shape[1]
    model = FusionMLP(input_dim).to(device)
    logger.info("Model input dim: %d  |  total params: %d",
                input_dim, sum(p.numel() for p in model.parameters()))

    n_neg = float((y_train == 0).sum())
    n_pos = float((y_train == 1).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    logger.info("pos_weight = %.3f", pos_weight.item())

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
    )

    # ── Training loop ──────────────────────────────────────────────────────
    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)
    best_monitor  = -float("inf")
    best_val_f1  = 0.0
    best_thr     = 0.5
    patience_cnt = 0
    best_state   = None

    logger.info("Starting training (max %d epochs, patience %d) …",
                MAX_EPOCHS, PATIENCE)

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        y_prob_val = predict_proba(model, val_loader, device)
        thr, val_f1 = find_best_threshold(y_val.astype(int), y_prob_val,
                                          config.THRESHOLD_CANDIDATES)
        y_pred_val = (y_prob_val >= thr).astype(int)
        rank_metrics = ranking_metrics_at_k(
            y_val.astype(int), y_prob_val, config.MAP_K, y_pred=y_pred_val
        )
        monitor_value = metric_value(
            monitor_metric, y_val.astype(int), y_prob_val,
            y_pred=y_pred_val, threshold_f1=val_f1,
        )

        improved = monitor_value > best_monitor
        marker   = " ← best" if improved else ""
        logger.info(
            "Epoch %3d/%d  loss=%.4f  val_F1=%.4f  thr=%.2f  MAP@250=%.4f  "
            "pos_val=%d  pos@250=%d  P@250=%.4f  monitor=%.4f%s",
            epoch, MAX_EPOCHS, train_loss, val_f1, thr,
            rank_metrics["map_at_250"], rank_metrics["positive_count"],
            rank_metrics["positives_at_250"], rank_metrics["precision@250"],
            monitor_value, marker,
        )

        if improved:
            best_monitor = monitor_value
            best_val_f1 = val_f1
            best_thr    = thr
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                logger.info("Early stopping at epoch %d.", epoch)
                break

    # ── Load best weights ──────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()

    # ── Final validation metrics ───────────────────────────────────────────
    y_prob_val = predict_proba(model, val_loader, device)
    y_pred_val = (y_prob_val >= best_thr).astype(int)
    metrics = compute_metrics(y_val.astype(int), y_pred_val, y_prob_val,
                               prefix="MLP-Fusion")

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_val.astype(int), y_pred_val)
    print(f"\n  Confusion Matrix:\n{cm}")

    # ── Predict test ───────────────────────────────────────────────────────
    y_test_prob = predict_proba(model, test_loader, device)
    y_test_pred = (y_test_prob >= best_thr).astype(int)

    # ── Save model checkpoint ──────────────────────────────────────────────
    torch.save({
        "model_state_dict": best_state,
        "input_dim":        input_dim,
        "best_threshold":   best_thr,
        "val_f1":           best_val_f1,
        "best_monitor":     best_monitor,
        "primary_metric":   monitor_metric,
        "metrics":          metrics,
        "split":            split_meta,
        "val_ids":          train_ids[val_idx].tolist(),
        "hyperparams": {
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
        },
    }, model_path)
    logger.info("Saved model -> %s", model_path)

    # Sort by probability descending, then threshold
    sort_order  = np.argsort(y_test_prob)[::-1]
    sorted_ids  = test_ids.astype(str)[sort_order]
    sorted_pred = (y_test_prob[sort_order] >= best_thr).astype(int)

    sub_df = pd.DataFrame({"id": sorted_ids, "label": sorted_pred})
    sub_df.to_csv(submit_path, index=False)
    logger.info("Saved submission -> %s  (%d rows)", submit_path, len(sub_df))

    print(f"\n[MLP-Fusion] Best val F1 = {best_val_f1:.4f}  @  threshold = {best_thr:.2f}")
    print(f"[MLP-Fusion] Best {monitor_metric} = {metrics.get(monitor_metric, best_monitor):.4f}")
    print(f"[MLP-Fusion] Submission: {submit_path}")


if __name__ == "__main__":
    main()
