"""
train_mlp.py - PyTorch MLP classifier on fused CLIP embeddings.

Strategy:
    TODO 1 - log MAP@250 and allow checkpoint selection by MAP@250.
Inputs:
    outputs/embeddings/train_image_emb.npy, train_text_emb.npy,
    train_labels.npy, and config validation settings.
Outputs:
    outputs/models/best_mlp.pt and outputs/models/mlp_threshold.pkl.
Sample command:
    python src/train_mlp.py

Architecture:
    Linear(1024→512) → ReLU → Dropout(0.3)
    Linear(512→128)  → ReLU → Dropout(0.2)
    Linear(128→1)

Loss:     BCEWithLogitsLoss  (with pos_weight for class imbalance)
Optimiser: AdamW
Training:  Early stopping on config.PRIMARY_METRIC (default MAP@250).

Outputs:
    outputs/models/best_mlp.pt          – best MLP checkpoint (state_dict)
    outputs/models/mlp_threshold.pkl    – best threshold dict
"""

import sys
import pickle
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedShuffleSplit

import config
from utils import (
    set_seed, compute_metrics, find_best_threshold,
    metric_value, primary_metric_name, ranking_metrics_at_k,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Model Definition
# ──────────────────────────────────────────────────────────────────────────────

class MLPClassifier(nn.Module):
    """
    Simple MLP for binary classification.
    No final Sigmoid – use with BCEWithLogitsLoss.
    """
    def __init__(self,
                 input_dim: int  = config.FUSION_DIM,
                 hidden1:   int  = config.MLP_HIDDEN_1,
                 hidden2:   int  = config.MLP_HIDDEN_2,
                 dropout1:  float = config.MLP_DROPOUT_1,
                 dropout2:  float = config.MLP_DROPOUT_2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(hidden2, 1),   # logit – no sigmoid
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (batch,)


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_fused_embeddings() -> tuple[np.ndarray, np.ndarray]:
    img_emb = np.load(config.TRAIN_IMAGE_EMB)
    txt_emb = np.load(config.TRAIN_TEXT_EMB)
    labels  = np.load(config.TRAIN_LABELS_NPY)
    X = np.concatenate([img_emb, txt_emb], axis=1)  # (N, 1024)
    y = labels.astype(np.float32)
    logger.info("Embeddings loaded – X: %s  classes: %s",
                X.shape, dict(zip(*np.unique(labels, return_counts=True))))
    return X, y


def make_dataloaders(X_train, y_train, X_val, y_val,
                     device: torch.device, batch_size: int):
    def to_tensor_dataset(X, y):
        return TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )

    train_ds = to_tensor_dataset(X_train, y_train)
    val_ds   = to_tensor_dataset(X_val,   y_val)

    train_dl = DataLoader(train_ds, batch_size=batch_size,
                          shuffle=True,  pin_memory=True, num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size,
                          shuffle=False, pin_memory=True, num_workers=0)
    return train_dl, val_dl


# ──────────────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimiser, device, scaler):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimiser.zero_grad()
        with torch.autocast(device_type="cuda"):
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)

        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()

        running_loss += loss.item() * len(y_batch)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def predict_probs(model, loader, device) -> np.ndarray:
    model.eval()
    all_probs = []
    for X_batch, _ in loader:
        X_batch = X_batch.to(device)
        with torch.autocast(device_type="cuda"):
            logits = model(X_batch)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")

    # ── Data ──────────────────────────────────────────────────────────────────
    X, y = load_fused_embeddings()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT,
                                 random_state=config.SEED)
    train_idx, val_idx = next(sss.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    logger.info("Train: %d  Val: %d", len(train_idx), len(val_idx))

    train_dl, val_dl = make_dataloaders(X_train, y_train, X_val, y_val,
                                        device, config.MLP_BATCH_SIZE)

    # ── Model + Loss ──────────────────────────────────────────────────────────
    model = MLPClassifier().to(device)

    # pos_weight to handle class imbalance
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)],
                              dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    logger.info("pos_weight = %.3f  (neg=%d, pos=%d)", pos_weight.item(), n_neg, n_pos)

    optimiser = torch.optim.AdamW(model.parameters(),
                                  lr=config.MLP_LR,
                                  weight_decay=config.MLP_WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler()

    # ── Training loop ─────────────────────────────────────────────────────────
    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)
    best_monitor   = -float("inf")
    best_val_f1   = 0.0
    best_thr_info = {"best_threshold": 0.5, "best_val_f1": 0.0, "model": "mlp"}
    patience_ctr  = 0

    for epoch in range(1, config.MLP_EPOCHS + 1):
        train_loss = train_epoch(model, train_dl, criterion,
                                 optimiser, device, scaler)

        val_probs = predict_probs(model, val_dl, device)
        thr, val_f1 = find_best_threshold(
            y_val.astype(int), val_probs, config.THRESHOLD_CANDIDATES
        )
        val_preds = (val_probs >= thr).astype(int)
        rank_metrics = ranking_metrics_at_k(
            y_val.astype(int), val_probs, config.MAP_K, y_pred=val_preds
        )
        monitor_value = metric_value(
            monitor_metric, y_val.astype(int), val_probs,
            y_pred=val_preds, threshold_f1=val_f1,
        )

        logger.info(
            "Epoch %3d/%d  train_loss=%.4f  val_F1=%.4f  MAP@250=%.4f  "
            "pos_val=%d  pos@250=%d  P@250=%.4f  monitor=%.4f",
            epoch, config.MLP_EPOCHS, train_loss, val_f1,
            rank_metrics["map_at_250"], rank_metrics["positive_count"],
            rank_metrics["positives_at_250"], rank_metrics["precision@250"],
            monitor_value,
        )

        if monitor_value > best_monitor:
            best_monitor = monitor_value
            best_val_f1 = val_f1
            patience_ctr = 0
            logger.info(
                "  New best %s = %.4f (val F1=%.4f) - checkpoint saved.",
                monitor_metric, best_monitor, best_val_f1,
            )
            torch.save(model.state_dict(), config.MLP_MODEL_PATH)
            logger.info("  ✓ New best val F1 = %.4f  – checkpoint saved.", best_val_f1)
        else:
            patience_ctr += 1
            if patience_ctr >= config.MLP_PATIENCE:
                logger.info("Early stopping after %d epochs without improvement.",
                            config.MLP_PATIENCE)
                break

    # ── Final evaluation with best checkpoint ─────────────────────────────────
    logger.info("\nLoading best checkpoint for final evaluation …")
    model.load_state_dict(torch.load(config.MLP_MODEL_PATH, map_location=device))
    val_probs = predict_probs(model, val_dl, device)

    best_thr, best_f1 = find_best_threshold(y_val.astype(int), val_probs,
                                             config.THRESHOLD_CANDIDATES)
    y_pred_final = (val_probs >= best_thr).astype(int)

    metrics = compute_metrics(y_val.astype(int), y_pred_final, val_probs,
                              prefix="MLP")

    # ── Save threshold ────────────────────────────────────────────────────────
    best_thr_info = {"best_threshold": best_thr, "best_val_f1": best_f1,
                     "best_monitor": best_monitor,
                     "primary_metric": monitor_metric, "model": "mlp"}
    with open(config.MLP_THRESHOLD_PATH, "wb") as f:
        pickle.dump(best_thr_info, f)
    logger.info("Saved threshold → %s", config.MLP_THRESHOLD_PATH)

    print(f"\n[MLP] Best val F1 = {best_f1:.4f}  @  threshold = {best_thr:.2f}")
    print(f"[MLP] Best {monitor_metric} = {metrics.get(monitor_metric, best_monitor):.4f}")


if __name__ == "__main__":
    main()
