"""
config.py - Central configuration for paths, hyperparameters, and validation.

Strategy:
    TODO 1 - make MAP@250 the default validation monitor.
Inputs:
    Project paths, training hyperparameters, and metric names used by train,
    validation, inference, and submission scripts.
Outputs:
    Shared constants imported by pipeline scripts; no files are written here.
Sample command:
    python src/train_fusion_mlp.py
"""

import os
from pathlib import Path

# ─────────────────────────── Root Paths ────────────────────────────────────
# Resolve project root relative to this file (src/config.py → project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR   = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ─────────────────────────── Data Paths ────────────────────────────────────
TRAIN_IMAGE_DIR  = DATA_DIR / "devset_images"  / "devset_images"
TEST_IMAGE_DIR   = DATA_DIR / "testset_images" / "testset_images"
TRAIN_GT_CSV     = DATA_DIR / "devset_images_gt.csv"
TRAIN_META_JSON  = DATA_DIR / "devset_images_metadata.json"
TEST_CSV         = DATA_DIR / "test.csv"

# ─────────────────────────── Output Paths ──────────────────────────────────
EMBED_DIR      = OUTPUT_DIR / "embeddings"
FEATURE_DIR    = OUTPUT_DIR / "features"
MODEL_DIR      = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
FOLD_DIR       = OUTPUT_DIR / "folds"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

TRAIN_IMAGE_EMB  = EMBED_DIR / "train_image_emb.npy"
TRAIN_TEXT_EMB   = EMBED_DIR / "train_text_emb.npy"
TEST_IMAGE_EMB   = EMBED_DIR / "test_image_emb.npy"
TEST_TEXT_EMB    = EMBED_DIR / "test_text_emb.npy"
TRAIN_IDS_NPY    = EMBED_DIR / "train_ids.npy"
TEST_IDS_NPY     = EMBED_DIR / "test_ids.npy"
TRAIN_LABELS_NPY = EMBED_DIR / "train_labels.npy"

LOGREG_MODEL_PATH    = MODEL_DIR / "best_logreg.pkl"
MLP_MODEL_PATH       = MODEL_DIR / "best_mlp.pt"
SCALER_PATH          = MODEL_DIR / "scaler.pkl"
LOGREG_THRESHOLD_PATH = MODEL_DIR / "logreg_threshold.pkl"
MLP_THRESHOLD_PATH   = MODEL_DIR / "mlp_threshold.pkl"

SUBMISSION_PATH = SUBMISSION_DIR / "submission.csv"

# ─────────────────────────── Fusion Pipeline ───────────────────────────────
VISUAL_FEATURE_DIR = DATA_DIR / "devset_images_features" / "devset_images_features"

# Fusion feature matrix
X_TRAIN_FUSION   = FEATURE_DIR / "X_train_fusion.npy"
X_TEST_FUSION    = FEATURE_DIR / "X_test_fusion.npy"
Y_TRAIN_FUSION   = FEATURE_DIR / "y_train.npy"

# Fusion scalers / imputers
FUSION_SCALER_PATH  = FEATURE_DIR / "fusion_scaler.pkl"
FUSION_IMPUTER_PATH = FEATURE_DIR / "fusion_imputer.pkl"
FUSION_INFO_PATH    = FEATURE_DIR / "fusion_feature_info.json"

# Fusion model outputs
FUSION_LOGREG_PATH   = MODEL_DIR / "fusion_logreg.pkl"
FUSION_LGBM_PATH     = MODEL_DIR / "fusion_lgbm.pkl"
FUSION_MLP_PATH      = MODEL_DIR / "fusion_mlp.pt"
FUSION_ENSEMBLE_PATH = MODEL_DIR / "fusion_ensemble_config.json"

# Fusion submissions
SUBMIT_FUSION_LOGREG    = SUBMISSION_DIR / "submission_fusion_logreg.csv"
SUBMIT_FUSION_LGBM      = SUBMISSION_DIR / "submission_fusion_lgbm.csv"
SUBMIT_FUSION_MLP       = SUBMISSION_DIR / "submission_fusion_mlp.csv"
SUBMIT_FUSION_ENSEMBLE  = SUBMISSION_DIR / "submission_fusion_ensemble.csv"
SUBMIT_FUSION_BEST      = SUBMISSION_DIR / "submission_fusion_best.csv"

# ─────────────────────────── CLIP Model ────────────────────────────────────
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM   = 512   # CLIP ViT-B/32 output dim
FUSION_DIM      = EMBEDDING_DIM * 2  # 1024 after concat

# ─────────────────────────── Extraction ────────────────────────────────────
EXTRACT_BATCH_SIZE = 64

# ─────────────────────────── Training ──────────────────────────────────────
SEED         = 42
VAL_SPLIT    = 0.1      # 20% for validation
N_FOLDS      = 5
CV_SPLIT_MODE = "stratified_kfold"
CV_GROUP_COLUMN = None
FOLD_ASSIGNMENTS_CSV = FOLD_DIR / "fold_assignments.csv"
CV_DIAGNOSTIC_REPORT = FOLD_DIR / "cv_diagnostic_report.txt"

# Logistic Regression
LR_MAX_ITER  = 2000
LR_C         = 1.0      # Inverse regularisation strength

# MLP
MLP_HIDDEN_1     = 512
MLP_HIDDEN_2     = 256
MLP_DROPOUT_1    = 0.3
MLP_DROPOUT_2    = 0.2
MLP_LR           = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_BATCH_SIZE   = 128
MLP_EPOCHS       = 100
MLP_PATIENCE     = 10   # early stopping patience (epochs without val-F1 improvement)

# ─────────────────────────── Threshold search ──────────────────────────────
THRESHOLD_CANDIDATES = [i / 100 for i in range(10, 90)]  # 0.10 … 0.89

# Primary validation metric for checkpoint/model selection.
# Supported values in current training scripts: "map_at_250", "f1", "accuracy".
PRIMARY_METRIC = "map_at_250"
MONITOR_METRIC = PRIMARY_METRIC
MAP_K = 250
# Kaggle submission uses binary labels, so the primary MAP@250 should evaluate
# the submitted 0/1 predictions rather than raw probabilities. Set to "score"
# only for diagnostic probability-ranking MAP.
MAP_SCORE_MODE = "binary"

# ─────────────────────────── Misc ──────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

# ──────────────────────── Approach 3: Fine-tuned CLIP ───────────────────────
# Paths
CLIP_FT_MODEL_PATH  = MODEL_DIR / "clip_finetuned_best.pt"
CLIP_FT_CONFIG_PATH = MODEL_DIR / "clip_finetuned_config.json"
SUBMIT_CLIP_FT      = SUBMISSION_DIR / "submission_clip_finetuned.csv"
SUBMIT_FINAL_ENS    = SUBMISSION_DIR / "submission_final_ensemble.csv"
SUBMIT_CLIP_ONLY_PROB = SUBMISSION_DIR / "submission_clip_only_prob.csv"
SUBMIT_CLIP_ONLY_BIN  = SUBMISSION_DIR / "submission_clip_only_binary.csv"
SUBMIT_FUSION_PROB    = SUBMISSION_DIR / "submission_fusion_prob.csv"
SUBMIT_FUSION_BIN     = SUBMISSION_DIR / "submission_fusion_binary.csv"
SUBMIT_CLIP_FT_PROB   = SUBMISSION_DIR / "submission_clip_finetuned_prob.csv"
SUBMIT_CLIP_FT_BIN    = SUBMISSION_DIR / "submission_clip_finetuned_binary.csv"
SUBMIT_FINAL_ENS_PROB = SUBMISSION_DIR / "submission_final_ensemble_prob.csv"
SUBMIT_FINAL_ENS_BIN  = SUBMISSION_DIR / "submission_final_ensemble_binary.csv"

# Prediction probability files (shared across approaches for ensemble)
PRED_DIR                    = OUTPUT_DIR / "predictions"
PROB_CLIP_ONLY_VAL          = PRED_DIR / "prob_clip_only_val.npy"
PROB_FUSION_VAL             = PRED_DIR / "prob_fusion_val.npy"
PROB_CLIP_FT_VAL            = PRED_DIR / "prob_clip_finetuned_val.npy"
PROB_CLIP_ONLY_TEST         = PRED_DIR / "prob_clip_only_test.npy"
PROB_FUSION_TEST            = PRED_DIR / "prob_fusion_test.npy"
PROB_CLIP_FT_TEST           = PRED_DIR / "prob_clip_finetuned_test.npy"

# IDs for val/test alignment
CLIP_ONLY_VAL_IDS_NPY = PRED_DIR / "clip_only_val_ids.npy"
CLIP_ONLY_TEST_IDS_NPY = PRED_DIR / "clip_only_test_ids.npy"
FUSION_VAL_IDS_NPY = PRED_DIR / "fusion_val_ids.npy"
FUSION_TEST_IDS_NPY = PRED_DIR / "fusion_test_ids.npy"
CLIP_FT_VAL_IDS_NPY  = PRED_DIR / "clip_ft_val_ids.npy"
CLIP_FT_TEST_IDS_NPY = PRED_DIR / "clip_ft_test_ids.npy"

# Architecture
CLIP_FT_IMAGE_DIM   = 512
CLIP_FT_TEXT_DIM    = 512
CLIP_FT_CONCAT_DIM  = 1024
CLIP_FT_HEAD_H1     = 512
CLIP_FT_HEAD_H2     = 128
CLIP_FT_DROP1       = 0.3
CLIP_FT_DROP2       = 0.2

# Training schedule
CLIP_FT_WARMUP_EPOCHS  = 2         # freeze CLIP, train head only
CLIP_FT_FINETUNE_EPOCHS = 6        # unfreeze last blocks + head
CLIP_FT_PATIENCE        = 4        # early stopping patience
CLIP_FT_BATCH_SIZE      = 16
CLIP_FT_GRAD_ACCUM      = 2        # effective batch = 32
CLIP_FT_MAX_NORM        = 1.0      # gradient clipping

# Learning rates
CLIP_FT_LR_HEAD  = 2e-4           # classifier head
CLIP_FT_LR_CLIP  = 2e-6           # unfrozen CLIP layers

# Optimizer
CLIP_FT_WEIGHT_DECAY = 0.01

# Scheduler
CLIP_FT_WARMUP_RATIO = 0.1        # fraction of steps for LR warmup

# Unfreezing
CLIP_FT_N_VISION_BLOCKS = 2       # last N vision transformer blocks
CLIP_FT_N_TEXT_BLOCKS   = 2       # last N text transformer blocks

# Ensemble weights (Approach 1 + 2 + 3)
ENS_W_CLIP_ONLY  = 0.25
ENS_W_FUSION     = 0.45
ENS_W_CLIP_FT    = 0.30
