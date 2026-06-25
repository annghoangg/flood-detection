"""
predict_clip_finetune.py – Generate test predictions from the fine-tuned CLIP model.

Usage
-----
    python src/predict_clip_finetune.py

Outputs
-------
    outputs/submissions/submission_clip_finetuned.csv
    outputs/predictions/prob_clip_finetuned_test.npy
    outputs/predictions/clip_ft_test_ids.npy
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

import config
from data import load_test_df
from dataset_clip_finetune import CLIPFineTuneDataset
from model_clip_finetune import CLIPFineTuneModel
from utils import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Inference helper
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_probs(model, loader, device) -> np.ndarray:
    model.eval()
    all_probs = []
    pbar = tqdm(loader, desc="  Predict", leave=False, unit="batch")
    for batch in pbar:
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(pixel_values, input_ids, attention_mask)
        else:
            logits = model(pixel_values, input_ids, attention_mask)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        all_probs.extend(probs.tolist())

    return np.array(all_probs, dtype=np.float32)


def write_prediction_csvs(ids, probs, threshold, prob_path: Path, binary_path: Path):
    ids = np.asarray(ids).astype(str)
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    pd.DataFrame({"id": ids, "label": probs}).to_csv(prob_path, index=False)
    pd.DataFrame({"id": ids, "label": preds}).to_csv(binary_path, index=False)
    return preds


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(config.SEED)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ───────────────────────────────────────────────────────
    if not config.CLIP_FT_MODEL_PATH.exists():
        logger.error("Checkpoint not found: %s", config.CLIP_FT_MODEL_PATH)
        logger.error("Run train_clip_finetune.py first.")
        sys.exit(1)

    logger.info("Loading checkpoint from %s …", config.CLIP_FT_MODEL_PATH)
    ckpt = torch.load(config.CLIP_FT_MODEL_PATH, map_location="cpu")

    best_threshold  = ckpt.get("best_threshold", 0.5)
    processor_name  = ckpt.get("processor_name", config.CLIP_MODEL_NAME)
    logger.info("best_threshold = %.4f", best_threshold)

    # ── Load model ────────────────────────────────────────────────────────────
    processor  = CLIPProcessor.from_pretrained(processor_name)
    clip_model = CLIPModel.from_pretrained(processor_name)
    model      = CLIPFineTuneModel(clip_model)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    logger.info("Model loaded and set to eval mode.")

    # ── Load test data ────────────────────────────────────────────────────────
    logger.info("Loading test data …")
    test_df = load_test_df()
    test_ids = test_df["image_id"].tolist()

    test_ds = CLIPFineTuneDataset(
        image_paths=[Path(p) if p is not None else None for p in test_df["image_path"]],
        texts       = test_df["text"].tolist(),
        labels      = None,                  # inference: no labels
        image_ids   = test_ids,
        processor   = processor,
        augment     = False,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size  = config.CLIP_FT_BATCH_SIZE,
        shuffle     = False,
        num_workers = 2,
        pin_memory  = True,
    )

    # ── Predict ───────────────────────────────────────────────────────────────
    logger.info("Running inference on %d test samples …", len(test_df))
    test_probs = predict_probs(model, test_dl, device)

    # Align to original test.csv order (already preserved in test_df)
    test_labels = (test_probs >= best_threshold).astype(int)

    # ── Save probability arrays ───────────────────────────────────────────────
    np.save(config.PROB_CLIP_FT_TEST, test_probs)
    np.save(config.CLIP_FT_TEST_IDS_NPY, np.array(test_ids))
    logger.info("Test probs saved → %s", config.PROB_CLIP_FT_TEST)

    # ── Build submission ──────────────────────────────────────────────────────
    write_prediction_csvs(
        test_ids,
        test_probs,
        best_threshold,
        config.SUBMIT_CLIP_FT_PROB,
        config.SUBMIT_CLIP_FT_BIN,
    )
    submission = pd.DataFrame({
        "id": test_ids,
        "label":    test_labels,
    })
    submission.to_csv(config.SUBMIT_CLIP_FT, index=False)
    logger.info("Submission saved → %s", config.SUBMIT_CLIP_FT)

    # Brief report
    n_flood    = test_labels.sum()
    n_no_flood = len(test_labels) - n_flood
    print(f"\n  Predicted flood    : {n_flood}")
    print(f"  Predicted no-flood : {n_no_flood}")
    print(f"  Threshold used     : {best_threshold:.4f}")
    print(f"  Submission saved   : {config.SUBMIT_CLIP_FT}")


if __name__ == "__main__":
    main()
