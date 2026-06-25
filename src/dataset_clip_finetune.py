"""
dataset_clip_finetune.py – PyTorch Dataset for fine-tuning CLIP.

Each sample:
  - Reads the image from disk with PIL (convert RGB).
  - On error: logs the image_id and returns a blank white image.
  - Applies optional lightweight augmentation (RandomHorizontalFlip + ColorJitter).
  - Tokenises text with CLIPProcessor.

Returned dict keys (matching HuggingFace CLIP convention):
  pixel_values  – (3, H, W)  float tensor
  input_ids     – (seq_len,) long tensor
  attention_mask – (seq_len,) long tensor
  label         – scalar float tensor  (train/val only; omitted for test)
  image_id      – str
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import CLIPProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True          # handle partial / truncated files

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Lightweight augmentation (applied to PIL image BEFORE CLIPProcessor)
# ──────────────────────────────────────────────────────────────────────────────

_TRAIN_AUG = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.15, contrast=0.15,
                           saturation=0.1,  hue=0.05),
])


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class CLIPFineTuneDataset(Dataset):
    """
    Parameters
    ----------
    image_paths : list[Path | None]
        Absolute paths to images.  None means the file was missing.
    texts       : list[str]
        Pre-built text strings (Title: … Description: … Tags: …).
    labels      : list[int] | None
        Binary labels.  Pass None for test inference.
    image_ids   : list[str]
        Used for logging and output alignment.
    processor   : CLIPProcessor
        Loaded once outside and shared across DataLoaders.
    augment     : bool
        Apply train-time augmentation.
    max_text_len : int
        CLIP max token length (default 77).
    """

    def __init__(
        self,
        image_paths: list,
        texts:       list,
        labels:      Optional[list],
        image_ids:   list,
        processor:   CLIPProcessor,
        augment:     bool = False,
        max_text_len: int = 77,
    ):
        assert len(image_paths) == len(texts) == len(image_ids), \
            "image_paths, texts, image_ids must have equal length"
        if labels is not None:
            assert len(labels) == len(image_paths), \
                "labels length mismatch"

        self.image_paths  = image_paths
        self.texts        = texts
        self.labels       = labels
        self.image_ids    = image_ids
        self.processor    = processor
        self.augment      = augment
        self.max_text_len = max_text_len

        # Blank fallback image (white RGB 224×224)
        self._blank = Image.new("RGB", (224, 224), color=(255, 255, 255))

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_paths)

    # ------------------------------------------------------------------
    def _load_image(self, idx: int) -> Image.Image:
        path = self.image_paths[idx]
        if path is None:
            logger.warning("[Dataset] image_id=%s – path is None, using blank.",
                           self.image_ids[idx])
            return self._blank.copy()
        try:
            img = Image.open(path).convert("RGB")
            return img
        except Exception as exc:
            logger.warning("[Dataset] image_id=%s – failed to open (%s), using blank.",
                           self.image_ids[idx], exc)
            return self._blank.copy()

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> dict:
        image = self._load_image(idx)

        if self.augment:
            image = _TRAIN_AUG(image)

        text = self.texts[idx] or ""

        # CLIPProcessor handles both image resize/normalise AND text tokenisation
        encoding = self.processor(
            images=image,
            text=text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
        )

        # Squeeze the batch dimension added by processor
        pixel_values  = encoding["pixel_values"].squeeze(0)     # (3, H, W)
        input_ids     = encoding["input_ids"].squeeze(0)        # (L,)
        attention_mask = encoding["attention_mask"].squeeze(0)  # (L,)

        item = {
            "pixel_values":   pixel_values,
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "image_id":       self.image_ids[idx],
        }

        if self.labels is not None:
            item["label"] = torch.tensor(float(self.labels[idx]), dtype=torch.float32)

        return item
