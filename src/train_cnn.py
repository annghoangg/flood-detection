"""
train_cnn.py - Train an image-only CNN classifier.

Strategy:
    TODO 1 - log MAP@250 and select best checkpoint by MAP@250.
Inputs:
    data/devset_images_gt.csv, data/devset_images_metadata.json, train images,
    and CLI/config validation settings.
Outputs:
    outputs/models/cnn_<backbone>.pt, cnn_<backbone>_config.json, and
    validation probability/binary CSVs.
Sample command:
    python src/train_cnn.py --backbone resnet50

Examples:
    python src/train_cnn.py --backbone resnet50
    python src/train_cnn.py --backbone efficientnet_b0 --epochs 12 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from torchvision import models, transforms

import config
from data import load_train_df
from dataset_cnn import CNNImageDataset
from prediction_io import write_probability_and_binary_csv
from utils import (
    compute_metrics, find_best_threshold, set_seed,
    metric_value, primary_metric_name, ranking_metrics_at_k,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_BACKBONES = {
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "convnext_tiny",
    "mobilenet_v3_large",
}


def build_model(backbone: str, pretrained: bool = True) -> nn.Module:
    if backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 1)
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
    elif backbone == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, 1)
    elif backbone == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
    elif backbone == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model


def build_transforms(image_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def make_loader(df, transform, batch_size: int, shuffle: bool, num_workers: int):
    ds = CNNImageDataset(df, transform=transform, has_labels=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


def train_epoch(model, loader, criterion, optimizer, device, scaler, max_norm: float):
    model.train()
    total_loss = 0.0
    n_samples = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images).squeeze(-1)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images).squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

        total_loss += loss.item() * len(labels)
        n_samples += len(labels)
    return total_loss / max(n_samples, 1)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    probs, labels, ids = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images).squeeze(-1)
        else:
            logits = model(images).squeeze(-1)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(batch["label"].numpy())
        ids.extend(batch["id"])
    return np.concatenate(probs), np.concatenate(labels).astype(int), np.asarray(ids).astype(str)


def main():
    parser = argparse.ArgumentParser(description="Train image-only CNN flood classifier")
    parser.add_argument("--backbone", choices=sorted(SUPPORTED_BACKBONES), required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Optional fixed threshold. If omitted, tune on validation F1.")
    args = parser.parse_args()

    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_train_df()
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED
    )
    train_idx, val_idx = next(splitter.split(df, df["label"]))
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    train_tf, eval_tf = build_transforms(args.image_size)
    train_loader = make_loader(df_train, train_tf, args.batch_size, True, args.num_workers)
    val_loader = make_loader(df_val, eval_tf, args.batch_size, False, args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.backbone, pretrained=not args.no_pretrained).to(device)

    n_pos = int(df_train["label"].sum())
    n_neg = len(df_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)
    best_monitor = -float("inf")
    best_f1 = -1.0
    best_state = None
    best_threshold = args.threshold if args.threshold is not None else 0.5
    patience_count = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler, 1.0)
        val_probs, val_labels, _ = predict_loader(model, val_loader, device)
        if args.threshold is None:
            threshold, val_f1 = find_best_threshold(val_labels, val_probs, config.THRESHOLD_CANDIDATES)
        else:
            threshold = args.threshold
            from sklearn.metrics import f1_score
            val_f1 = f1_score(val_labels, val_probs >= threshold, zero_division=0)
        val_preds = (val_probs >= threshold).astype(int)
        rank_metrics = ranking_metrics_at_k(
            val_labels, val_probs, config.MAP_K, y_pred=val_preds
        )
        monitor_value = metric_value(
            monitor_metric, val_labels, val_probs,
            y_pred=val_preds, threshold_f1=val_f1,
        )
        scheduler.step()

        logger.info(
            "Epoch %d/%d loss=%.4f val_F1=%.4f threshold=%.2f MAP@250=%.4f "
            "pos_val=%d pos@250=%d P@250=%.4f monitor=%.4f",
            epoch, args.epochs, train_loss, val_f1, threshold,
            rank_metrics["map_at_250"], rank_metrics["positive_count"],
            rank_metrics["positives_at_250"], rank_metrics["precision@250"],
            monitor_value,
        )

        if monitor_value > best_monitor:
            best_monitor = monitor_value
            best_f1 = val_f1
            best_threshold = threshold
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs, val_labels, val_ids = predict_loader(model, val_loader, device)
    if args.threshold is None:
        best_threshold, best_f1 = find_best_threshold(
            val_labels, val_probs, config.THRESHOLD_CANDIDATES
        )
    val_preds = (val_probs >= best_threshold).astype(int)
    metrics = compute_metrics(val_labels, val_preds, val_probs, prefix=f"CNN-{args.backbone}")

    model_path = config.MODEL_DIR / f"cnn_{args.backbone}.pt"
    torch.save({
        "model_state_dict": best_state,
        "backbone": args.backbone,
        "image_size": args.image_size,
        "best_threshold": float(best_threshold),
        "best_val_f1": float(best_f1),
        "best_monitor": float(best_monitor),
        "primary_metric": monitor_metric,
        "metrics": metrics,
        "config": vars(args),
        "val_ids": val_ids.tolist(),
    }, model_path)

    config_path = config.MODEL_DIR / f"cnn_{args.backbone}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "backbone": args.backbone,
            "image_size": args.image_size,
            "best_threshold": float(best_threshold),
            "best_val_f1": float(best_f1),
            "best_monitor": float(best_monitor),
            "primary_metric": monitor_metric,
            "model_path": str(model_path),
        }, f, indent=2)

    write_probability_and_binary_csv(
        val_ids,
        val_probs,
        best_threshold,
        config.SUBMISSION_DIR / f"cnn_{args.backbone}_val_prob.csv",
        config.SUBMISSION_DIR / f"cnn_{args.backbone}_val_binary.csv",
    )

    logger.info("Saved model: %s", model_path)
    logger.info("Saved config: %s", config_path)


if __name__ == "__main__":
    main()
