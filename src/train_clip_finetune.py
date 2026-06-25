"""
train_clip_finetune.py – Two-stage fine-tuning of CLIP for flood detection.

Strategy:
    TODO 1 - log MAP@250 and select the best CLIP checkpoint by MAP@250.
Inputs:
    data/devset_images_gt.csv, data/devset_images_metadata.json, train images,
    and config validation/model settings.
Outputs:
    outputs/models/clip_finetuned_best.pt, clip_finetuned_config.json, and
    validation probability arrays for ensemble.
Sample command:
    python src/train_clip_finetune.py

Stage 1 (warm-up)   : CLIP frozen, only train the MLP head.
Stage 2 (fine-tune) : Unfreeze projections + last N encoder blocks; joint training.

Usage
-----
    python src/train_clip_finetune.py

Outputs
-------
    outputs/models/clip_finetuned_best.pt       – best checkpoint (state_dict + meta)
    outputs/models/clip_finetuned_config.json   – training configuration
    outputs/predictions/prob_clip_finetuned_val.npy
    outputs/predictions/prob_clip_finetuned_test.npy   (if test data exists)
    outputs/predictions/clip_ft_val_ids.npy
"""

import sys
import json
import logging
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, confusion_matrix
from transformers import CLIPModel, CLIPProcessor, get_cosine_schedule_with_warmup

from tqdm import tqdm

import config
from data import load_train_df
from dataset_clip_finetune import CLIPFineTuneDataset
from model_clip_finetune import (
    CLIPFineTuneModel,
    freeze_clip,
    unfreeze_clip_last_blocks,
    print_trainable_parameters,
    get_clip_unfrozen_params,
)
from utils import (
    set_seed, compute_metrics, find_best_threshold,
    metric_value, primary_metric_name, ranking_metrics_at_k,
)

# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: build DataLoader from a DataFrame subset
# ──────────────────────────────────────────────────────────────────────────────

def make_loader(df, processor, augment, batch_size, shuffle, num_workers=2):
    labels = df["label"].tolist() if "label" in df.columns else None
    ds = CLIPFineTuneDataset(
        image_paths=[Path(p) if p is not None else None for p in df["image_path"]],
        texts       = df["text"].tolist(),
        labels      = labels,
        image_ids   = df["image_id"].tolist(),
        processor   = processor,
        augment     = augment,
    )
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = False,
    )


# ──────────────────────────────────────────────────────────────────────────────
# One training epoch with gradient accumulation + mixed precision
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, scheduler,
                scaler, device, grad_accum, max_norm):
    model.train()
    total_loss  = 0.0
    n_samples   = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="  Train", leave=False, unit="batch")
    for step, batch in enumerate(pbar):
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(pixel_values, input_ids, attention_mask)
            loss   = criterion(logits, labels) / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        batch_loss = loss.item() * grad_accum * len(labels)
        total_loss += batch_loss
        n_samples  += len(labels)
        pbar.set_postfix(loss=f"{batch_loss / len(labels):.4f}")

    return total_loss / max(n_samples, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    all_probs   = []
    all_labels  = []
    total_loss  = 0.0
    n_samples   = 0

    pbar = tqdm(loader, desc="  Val  ", leave=False, unit="batch")
    for batch in pbar:
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(pixel_values, input_ids, attention_mask)
            loss   = criterion(logits, labels)

        probs = torch.sigmoid(logits.float()).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        total_loss += loss.item() * len(labels)
        n_samples  += len(labels)

    all_probs  = np.array(all_probs,  dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int32)
    avg_loss   = total_loss / max(n_samples, 1)
    return all_probs, all_labels, avg_loss


# ──────────────────────────────────────────────────────────────────────────────
# Build optimizer with parameter groups
# ──────────────────────────────────────────────────────────────────────────────

def build_optimizer(model, lr_head, lr_clip, weight_decay):
    head_params  = list(model.head.parameters())
    clip_params  = get_clip_unfrozen_params(model)

    param_groups = [{"params": head_params, "lr": lr_head}]
    if clip_params:
        param_groups.append({"params": clip_params, "lr": lr_clip})

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ──────────────────────────────────────────────────────────────────────────────
# Single training phase (warm-up OR fine-tune)
# ──────────────────────────────────────────────────────────────────────────────

def run_phase(
    phase_name,
    model, train_dl, val_dl,
    criterion, device,
    n_epochs, patience,
    lr_head, lr_clip, weight_decay,
    grad_accum, max_norm,
    monitor_metric,
    best_monitor_so_far,
    best_val_f1_so_far,
    best_thr_so_far,
    best_state_so_far,
):
    """
    Run one training phase and return updated (best_val_f1, best_thr, best_state,
    val_probs, val_labels).
    """
    optimizer  = build_optimizer(model, lr_head, lr_clip, weight_decay)
    total_steps = n_epochs * len(train_dl) // max(grad_accum, 1)
    warmup_steps = max(1, int(config.CLIP_FT_WARMUP_RATIO * total_steps))
    scheduler  = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler     = torch.amp.GradScaler("cuda")

    best_monitor  = best_monitor_so_far
    best_val_f1   = best_val_f1_so_far
    best_thr      = best_thr_so_far
    best_state    = best_state_so_far
    patience_ctr  = 0
    best_probs    = None
    best_labels   = None

    logger.info("\n" + "=" * 60)
    logger.info("  Phase: %s  |  epochs=%d  |  patience=%d",
                phase_name, n_epochs, patience)
    logger.info("=" * 60)
    print_trainable_parameters(model)

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(
            model, train_dl, criterion, optimizer, scheduler,
            scaler, device, grad_accum, max_norm,
        )
        val_probs, val_labels, val_loss = evaluate(model, val_dl, criterion, device)

        # Quick F1 at 0.5 for progress display
        quick_preds = (val_probs >= 0.5).astype(int)
        quick_f1    = f1_score(val_labels, quick_preds, zero_division=0)

        elapsed = time.time() - t0
        logger.info(
            "[%s] Ep %d/%d  train=%.4f  val=%.4f  F1@0.5=%.4f  (%.0fs)",
            phase_name, epoch, n_epochs,
            train_loss, val_loss, quick_f1, elapsed,
        )

        # Threshold-tuned F1 for model selection
        thr, thr_f1 = find_best_threshold(
            val_labels, val_probs, config.THRESHOLD_CANDIDATES
        )
        thr_preds = (val_probs >= thr).astype(int)
        rank_metrics = ranking_metrics_at_k(
            val_labels, val_probs, config.MAP_K, y_pred=thr_preds
        )
        monitor_value = metric_value(
            monitor_metric, val_labels, val_probs,
            y_pred=thr_preds, threshold_f1=thr_f1,
        )
        logger.info(
            "           best_thr=%.2f  thr_f1=%.4f  MAP@250=%.4f  "
            "pos_val=%d  pos@250=%d  P@250=%.4f  monitor=%.4f",
            thr, thr_f1, rank_metrics["map_at_250"],
            rank_metrics["positive_count"], rank_metrics["positives_at_250"],
            rank_metrics["precision@250"], monitor_value,
        )

        if monitor_value > best_monitor:
            best_monitor = monitor_value
            best_val_f1  = thr_f1
            best_thr     = thr
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_probs   = val_probs.copy()
            best_labels  = val_labels.copy()
            patience_ctr = 0
            logger.info(
                "  New best %s=%.4f  F1=%.4f  thr=%.2f - checkpoint updated.",
                monitor_metric, best_monitor, best_val_f1, best_thr,
            )
            logger.info("  ✓ New best  F1=%.4f  thr=%.2f  — checkpoint updated.",
                        best_val_f1, best_thr)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                logger.info("  Early stopping triggered after %d epochs.", patience)
                break

    return best_monitor, best_val_f1, best_thr, best_state, best_probs, best_labels


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading training data …")
    train_df = load_train_df()

    # ── Train / Val split (same seed as Approach 1 & 2 for fair comparison) ──
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED
    )
    train_idx, val_idx = next(sss.split(train_df, train_df["label"]))
    df_train = train_df.iloc[train_idx].reset_index(drop=True)
    df_val   = train_df.iloc[val_idx].reset_index(drop=True)
    logger.info("Split → train: %d  val: %d", len(df_train), len(df_val))

    # ── Load CLIP ─────────────────────────────────────────────────────────────
    logger.info("Loading CLIP model: %s", config.CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)

    model = CLIPFineTuneModel(clip_model).to(device)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_dl = make_loader(df_train, processor, augment=True,
                           batch_size=config.CLIP_FT_BATCH_SIZE, shuffle=True)
    val_dl   = make_loader(df_val,   processor, augment=False,
                           batch_size=config.CLIP_FT_BATCH_SIZE, shuffle=False)

    # ── Class-weighted loss ───────────────────────────────────────────────────
    n_pos = int(df_train["label"].sum())
    n_neg = len(df_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    logger.info("pos_weight=%.3f  (neg=%d  pos=%d)", pos_weight.item(), n_neg, n_pos)
    monitor_metric = primary_metric_name()
    logger.info("Primary validation metric: %s", monitor_metric)

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 1 – Warm-up: freeze CLIP, train only the head
    # ──────────────────────────────────────────────────────────────────────────
    freeze_clip(model)
    print("\n[Stage 1] Warm-up – CLIP frozen")

    best_monitor, best_f1, best_thr, best_state, best_probs, best_labels = run_phase(
        phase_name  = "WARMUP",
        model       = model,
        train_dl    = train_dl,
        val_dl      = val_dl,
        criterion   = criterion,
        device      = device,
        n_epochs    = config.CLIP_FT_WARMUP_EPOCHS,
        patience    = config.CLIP_FT_PATIENCE,
        lr_head     = config.CLIP_FT_LR_HEAD,
        lr_clip     = 0.0,               # unused (CLIP frozen)
        weight_decay= config.CLIP_FT_WEIGHT_DECAY,
        grad_accum  = config.CLIP_FT_GRAD_ACCUM,
        max_norm    = config.CLIP_FT_MAX_NORM,
        monitor_metric = monitor_metric,
        best_monitor_so_far = -float("inf"),
        best_val_f1_so_far = 0.0,
        best_thr_so_far    = 0.5,
        best_state_so_far  = None,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2 – Fine-tune: unfreeze last blocks
    # ──────────────────────────────────────────────────────────────────────────
    unfreeze_clip_last_blocks(
        model,
        n_vision_blocks = config.CLIP_FT_N_VISION_BLOCKS,
        n_text_blocks   = config.CLIP_FT_N_TEXT_BLOCKS,
    )
    print("\n[Stage 2] Fine-tune – last encoder blocks unfrozen")

    best_monitor, best_f1, best_thr, best_state, best_probs, best_labels = run_phase(
        phase_name  = "FINETUNE",
        model       = model,
        train_dl    = train_dl,
        val_dl      = val_dl,
        criterion   = criterion,
        device      = device,
        n_epochs    = config.CLIP_FT_FINETUNE_EPOCHS,
        patience    = config.CLIP_FT_PATIENCE,
        lr_head     = config.CLIP_FT_LR_HEAD,
        lr_clip     = config.CLIP_FT_LR_CLIP,
        weight_decay= config.CLIP_FT_WEIGHT_DECAY,
        grad_accum  = config.CLIP_FT_GRAD_ACCUM,
        max_norm    = config.CLIP_FT_MAX_NORM,
        monitor_metric = monitor_metric,
        best_monitor_so_far = best_monitor,
        best_val_f1_so_far = best_f1,
        best_thr_so_far    = best_thr,
        best_state_so_far  = best_state,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # Final evaluation with best checkpoint
    # ──────────────────────────────────────────────────────────────────────────
    logger.info("\nLoading best checkpoint for final evaluation …")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs, val_labels, _ = evaluate(model, val_dl, criterion, device)

    # Re-find threshold on the best checkpoint
    best_thr, best_f1 = find_best_threshold(
        val_labels, val_probs, config.THRESHOLD_CANDIDATES
    )
    y_pred = (val_probs >= best_thr).astype(int)
    metrics = compute_metrics(val_labels, y_pred, val_probs, prefix="CLIP-FT")

    # Confusion matrix
    cm = confusion_matrix(val_labels, y_pred)
    print(f"\n  Confusion Matrix:\n{cm}")

    # ──────────────────────────────────────────────────────────────────────────
    # Compare with previous approaches (if metrics files exist)
    # ──────────────────────────────────────────────────────────────────────────
    prev_files = {
        "Approach 1 (CLIP frozen)": config.PROB_CLIP_ONLY_VAL,
        "Approach 2 (Fusion)"     : config.PROB_FUSION_VAL,
    }
    print("\n" + "=" * 55)
    print("  Comparison with previous approaches")
    print("=" * 55)
    for name, path in prev_files.items():
        if path.exists():
            prev_probs = np.load(path)
            # Load matching labels if available; reuse val_labels if aligned
            # (assumes same val split ordering stored by those pipelines)
            prev_preds = (prev_probs >= 0.5).astype(int)
            prev_f1    = f1_score(val_labels[:len(prev_preds)],
                                  prev_preds[:len(val_labels)], zero_division=0)
            print(f"  {name:30s}  F1@0.5 = {prev_f1:.4f}")
        else:
            print(f"  {name:30s}  (not found – skipping)")
    print(f"  {'Approach 3 (CLIP fine-tuned)':30s}  F1@{best_thr:.2f} = {best_f1:.4f}")
    if best_f1 < metrics.get("f1", 0.0):
        logger.warning("Fine-tune did NOT improve over previous approaches. "
                       "Results saved regardless.")
    print("=" * 55)

    # ──────────────────────────────────────────────────────────────────────────
    # Save checkpoint
    # ──────────────────────────────────────────────────────────────────────────
    val_image_ids = df_val["image_id"].tolist()

    checkpoint = {
        "model_state_dict":  best_state,
        "processor_name":    config.CLIP_MODEL_NAME,
        "best_threshold":    best_thr,
        "best_monitor":      best_monitor,
        "primary_metric":    monitor_metric,
        "val_metrics":       metrics,
        "train_ids":         df_train["image_id"].tolist(),
        "val_ids":           val_image_ids,
        "config": {
            "clip_model":       config.CLIP_MODEL_NAME,
            "warmup_epochs":    config.CLIP_FT_WARMUP_EPOCHS,
            "finetune_epochs":  config.CLIP_FT_FINETUNE_EPOCHS,
            "batch_size":       config.CLIP_FT_BATCH_SIZE,
            "grad_accum":       config.CLIP_FT_GRAD_ACCUM,
            "lr_head":          config.CLIP_FT_LR_HEAD,
            "lr_clip":          config.CLIP_FT_LR_CLIP,
            "n_vision_blocks":  config.CLIP_FT_N_VISION_BLOCKS,
            "n_text_blocks":    config.CLIP_FT_N_TEXT_BLOCKS,
            "seed":             config.SEED,
            "primary_metric":   monitor_metric,
        },
    }
    torch.save(checkpoint, config.CLIP_FT_MODEL_PATH)
    logger.info("Checkpoint saved → %s", config.CLIP_FT_MODEL_PATH)

    # JSON config (human-readable subset)
    json_cfg = checkpoint["config"].copy()
    json_cfg["best_threshold"] = best_thr
    json_cfg["best_val_f1"]    = best_f1
    json_cfg["best_monitor"]   = best_monitor
    json_cfg["primary_metric"] = monitor_metric
    with open(config.CLIP_FT_CONFIG_PATH, "w") as f:
        json.dump(json_cfg, f, indent=2)
    logger.info("Config saved → %s", config.CLIP_FT_CONFIG_PATH)

    # ── Save val probabilities for ensemble ──────────────────────────────────
    np.save(config.PROB_CLIP_FT_VAL, val_probs)
    np.save(config.CLIP_FT_VAL_IDS_NPY, np.array(val_image_ids))
    logger.info("Val probs saved → %s", config.PROB_CLIP_FT_VAL)

    logger.info(
        "\nDone. Best val F1 = %.4f  @  threshold = %.2f  |  best %s = %.4f",
        best_f1, best_thr, monitor_metric, metrics.get(monitor_metric, best_monitor),
    )


if __name__ == "__main__":
    main()
