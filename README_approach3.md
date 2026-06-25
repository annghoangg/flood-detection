# Approach 3: Fine-tuning CLIP for Flood Detection

## Overview

This approach fine-tunes **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) as a dual encoder with a custom MLP classifier head for binary flood classification.

```
Image  →  CLIP Vision Encoder  →  image_emb (512-d)  ─┐
Text   →  CLIP Text  Encoder  →  text_emb  (512-d)  ─┤ concat → 1024-d → MLP head → logit
```

## Architecture

### Classifier Head (MLP)
```
Linear(1024 → 512) → ReLU → Dropout(0.3)
Linear(512  → 128) → ReLU → Dropout(0.2)
Linear(128  → 1)   # raw logit – BCEWithLogitsLoss used externally
```

### Training Strategy

| Stage | What is trained | Epochs | LR Head | LR CLIP |
|-------|----------------|--------|---------|---------|
| Warm-up | Head only (CLIP frozen) | 2 | 2e-4 | — |
| Fine-tune | Head + projections + last 2 encoder blocks | 6 | 2e-4 | 2e-6 |

Key safeguards against overfitting (dataset is small, ~few thousand samples):
- Only **projections + last 2 transformer blocks** are unfrozen — never the full backbone.
- CLIP layers use LR **100× smaller** than the classifier head.
- Early stopping (patience = 4) in both stages.
- Mixed precision (fp16) + gradient clipping (max_norm = 1.0).
- Gradient accumulation (effective batch = 32).

## File Structure

```
src/
├── config.py                  # All hyperparameters and paths (Approach 3 block at bottom)
├── data.py                    # Shared data loading (unchanged)
├── dataset_clip_finetune.py   # PyTorch Dataset with CLIP preprocessing
├── model_clip_finetune.py     # CLIPFineTuneModel + freeze/unfreeze helpers
├── train_clip_finetune.py     # Two-stage training loop
├── predict_clip_finetune.py   # Inference on test set
└── ensemble_with_finetuned.py # Weighted ensemble of all 3 approaches
```

## Usage

### 1. Train

```bash
python src/train_clip_finetune.py
```

Outputs:
- `outputs/models/clip_finetuned_best.pt`   — best checkpoint
- `outputs/models/clip_finetuned_config.json`
- `outputs/predictions/prob_clip_finetuned_val.npy`

### 2. Predict test set

```bash
python src/predict_clip_finetune.py
```

Outputs:
- `outputs/submissions/submission_clip_finetuned.csv`
- `outputs/predictions/prob_clip_finetuned_test.npy`

### 3. Ensemble with Approaches 1 & 2 (optional)

```bash
python src/ensemble_with_finetuned.py
```

Requires all six `.npy` files in `outputs/predictions/`. Outputs:
- `outputs/submissions/submission_final_ensemble.csv`

Ensemble weights:
```
final_prob = 0.25 * prob_clip_only
           + 0.45 * prob_fusion
           + 0.30 * prob_clip_finetuned
```

## Key Design Decisions

- **No sigmoid in model** — BCEWithLogitsLoss is numerically stable.
- **pos_weight** — automatically computed from class distribution to handle imbalance.
- **Threshold tuning** — best threshold is searched over [0.10, 0.89] on validation to maximise F1, and stored in the checkpoint.
- **Same val split** — StratifiedShuffleSplit with `random_state=42` matches Approaches 1 & 2 for fair comparison.
- **Augmentation** — lightweight only (RandomHorizontalFlip + mild ColorJitter); no manual resize to avoid corrupting CLIP's preprocessing.
- **Error handling** — broken/missing images are replaced with a blank white PIL image and logged.

## Tunable Hyperparameters (all in `config.py`)

| Parameter | Default | Config key |
|-----------|---------|------------|
| Warm-up epochs | 2 | `CLIP_FT_WARMUP_EPOCHS` |
| Fine-tune epochs | 6 | `CLIP_FT_FINETUNE_EPOCHS` |
| Batch size | 16 | `CLIP_FT_BATCH_SIZE` |
| Gradient accumulation | 2 | `CLIP_FT_GRAD_ACCUM` |
| LR (head) | 2e-4 | `CLIP_FT_LR_HEAD` |
| LR (CLIP layers) | 2e-6 | `CLIP_FT_LR_CLIP` |
| Vision blocks unfrozen | 2 | `CLIP_FT_N_VISION_BLOCKS` |
| Text blocks unfrozen | 2 | `CLIP_FT_N_TEXT_BLOCKS` |
| Early stopping patience | 4 | `CLIP_FT_PATIENCE` |
