"""
extract_clip_embeddings.py

Run this script first to extract and cache CLIP embeddings for all
train and test images + texts.

Usage:
    python src/extract_clip_embeddings.py

Outputs (in outputs/embeddings/):
    train_image_emb.npy   (N_train × 512)
    train_text_emb.npy    (N_train × 512)
    train_ids.npy         (N_train,)  – image_id strings
    train_labels.npy      (N_train,)  – integer labels
    test_image_emb.npy    (N_test  × 512)
    test_text_emb.npy     (N_test  × 512)
    test_ids.npy          (N_test,)   – image_id strings
"""

import sys
import logging
from pathlib import Path

# Allow importing sibling modules when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

import config
from data import load_train_df, load_test_df
from utils import set_seed, l2_normalize

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# CLIP Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_clip(device: torch.device):
    """Load CLIPModel + CLIPProcessor, freeze all parameters."""
    logger.info("Loading CLIP model: %s", config.CLIP_MODEL_NAME)
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    model = model.to(device)
    logger.info("CLIP loaded and frozen. Device: %s", device)
    return model, processor


# ──────────────────────────────────────────────────────────────────────────────
# Embedding Extraction
# ──────────────────────────────────────────────────────────────────────────────

def _safe_open_image(path) -> Image.Image | None:
    """Open an image safely; return None on any error."""
    try:
        img = Image.open(path).convert("RGB")
        return img
    except (UnidentifiedImageError, OSError, Exception) as e:
        logger.warning("Skipping image %s – %s", path, e)
        return None


def extract_embeddings(df, model: CLIPModel, processor: CLIPProcessor,
                       device: torch.device, batch_size: int,
                       split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract image and text embeddings for every row in df.

    If an image cannot be opened, its image_embedding is set to zeros.
    Returns:
        image_embs  (N × 512)
        text_embs   (N × 512)
    """
    n = len(df)
    img_embs  = np.zeros((n, config.EMBEDDING_DIM), dtype=np.float32)
    text_embs = np.zeros((n, config.EMBEDDING_DIM), dtype=np.float32)

    # ── Image embeddings ──────────────────────────────────────────────────────
    logger.info("[%s] Extracting IMAGE embeddings …", split_name)
    for start in tqdm(range(0, n, batch_size),
                      desc=f"{split_name} images", unit="batch"):
        end   = min(start + batch_size, n)
        batch = df.iloc[start:end]

        images, valid_idx = [], []
        for local_i, (_, row) in enumerate(batch.iterrows()):
            img = _safe_open_image(row["image_path"]) if row["image_path"] else None
            if img is not None:
                images.append(img)
                valid_idx.append(local_i)

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            # Call vision submodel directly → guaranteed to return tensor
            vision_out = model.vision_model(pixel_values=pixel_values)
            feats = model.visual_projection(vision_out.pooler_output)  # (B × 512)

        feats_np = feats.float().cpu().numpy()
        for local_i, feat in zip(valid_idx, feats_np):
            img_embs[start + local_i] = feat

    # ── Text embeddings ───────────────────────────────────────────────────────
    logger.info("[%s] Extracting TEXT embeddings …", split_name)
    for start in tqdm(range(0, n, batch_size),
                      desc=f"{split_name} texts ", unit="batch"):
        end   = min(start + batch_size, n)
        texts = df["text"].iloc[start:end].fillna("").tolist()

        # CLIP tokenizer has a max context of 77 tokens – truncation is handled
        inputs = processor(text=texts, return_tensors="pt",
                           padding=True, truncation=True, max_length=77)
        input_ids      = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad():
            # Call text submodel directly → guaranteed to return tensor
            text_out = model.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            feats = model.text_projection(text_out.pooler_output)  # (B × 512)

        text_embs[start:end] = feats.float().cpu().numpy()

    # ── L2 normalise ──────────────────────────────────────────────────────────
    img_embs  = l2_normalize(img_embs)
    text_embs = l2_normalize(text_embs)

    return img_embs, text_embs


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(config.SEED)

    # Create output directories
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model, processor = load_clip(device)

    # ── Train ─────────────────────────────────────────────────────────────────
    train_df = load_train_df()

    img_emb, txt_emb = extract_embeddings(
        train_df, model, processor, device,
        config.EXTRACT_BATCH_SIZE, "TRAIN"
    )

    np.save(config.TRAIN_IMAGE_EMB,  img_emb)
    np.save(config.TRAIN_TEXT_EMB,   txt_emb)
    np.save(config.TRAIN_IDS_NPY,    train_df["image_id"].values)
    np.save(config.TRAIN_LABELS_NPY, train_df["label"].values.astype(np.int32))

    logger.info("Saved train embeddings → %s", config.EMBED_DIR)

    # ── Test ──────────────────────────────────────────────────────────────────
    test_df = load_test_df()

    img_emb, txt_emb = extract_embeddings(
        test_df, model, processor, device,
        config.EXTRACT_BATCH_SIZE, "TEST"
    )

    np.save(config.TEST_IMAGE_EMB, img_emb)
    np.save(config.TEST_TEXT_EMB,  txt_emb)
    np.save(config.TEST_IDS_NPY,   test_df["image_id"].values)

    logger.info("Saved test embeddings  → %s", config.EMBED_DIR)
    logger.info("Embedding extraction complete.")


if __name__ == "__main__":
    main()
