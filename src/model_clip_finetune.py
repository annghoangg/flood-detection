"""
model_clip_finetune.py – CLIP dual-encoder + MLP classifier head.

Architecture
------------
  CLIP vision encoder  →  image_embedding (512-d)
  CLIP text  encoder   →  text_embedding  (512-d)
  concat(image, text)  →  1024-d
  MLP head:
    Linear(1024 → 512) → ReLU → Dropout(0.3)
    Linear(512  → 128) → ReLU → Dropout(0.2)
    Linear(128  → 1)                           # raw logit – no Sigmoid

Loss: BCEWithLogitsLoss (applied outside the model).

Freezing helpers
----------------
  freeze_clip(model)                              – freeze all CLIP params
  unfreeze_clip_last_blocks(model, n_v, n_t)      – unfreeze projections +
                                                     last N encoder blocks
  print_trainable_parameters(model)               – report counts
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
from transformers import CLIPModel

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Classifier Head
# ──────────────────────────────────────────────────────────────────────────────

class CLIPClassifierHead(nn.Module):
    """MLP head that takes the concatenated CLIP embeddings and outputs a logit."""

    def __init__(
        self,
        concat_dim: int   = config.CLIP_FT_CONCAT_DIM,
        hidden1:    int   = config.CLIP_FT_HEAD_H1,
        hidden2:    int   = config.CLIP_FT_HEAD_H2,
        dropout1:   float = config.CLIP_FT_DROP1,
        dropout2:   float = config.CLIP_FT_DROP2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(concat_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(hidden2, 1),   # raw logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (batch,)


# ──────────────────────────────────────────────────────────────────────────────
# Full Model
# ──────────────────────────────────────────────────────────────────────────────

class CLIPFineTuneModel(nn.Module):
    """
    Wrapper around CLIPModel that adds a binary classification head.

    Forward pass
    ------------
    Inputs  : pixel_values, input_ids, attention_mask  (from CLIPProcessor)
    Output  : raw logit  (batch,)
    """

    def __init__(self, clip_model: CLIPModel):
        super().__init__()
        self.clip = clip_model
        self.head = CLIPClassifierHead()

    def forward(
        self,
        pixel_values:   torch.Tensor,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # ── Vision branch ────────────────────────────────────────────────────
        # Call vision_model explicitly to avoid API version issues
        vision_out = self.clip.vision_model(pixel_values=pixel_values)
        # pooler_output is the [CLS] token after layer norm
        img_emb = self.clip.visual_projection(vision_out.pooler_output)  # (B, 512)

        # ── Text branch ──────────────────────────────────────────────────────
        text_out = self.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # pooler_output = last hidden state at EOS position
        txt_emb = self.clip.text_projection(text_out.pooler_output)      # (B, 512)

        fused = torch.cat([img_emb, txt_emb], dim=1)   # (B, 1024)
        return self.head(fused)                         # (B,)


# ──────────────────────────────────────────────────────────────────────────────
# Freeze / Unfreeze helpers
# ──────────────────────────────────────────────────────────────────────────────

def freeze_clip(model: CLIPFineTuneModel) -> None:
    """Freeze ALL parameters inside the CLIP backbone (head stays trainable)."""
    for param in model.clip.parameters():
        param.requires_grad = False
    logger.info("[freeze] All CLIP parameters frozen.")


def unfreeze_clip_last_blocks(
    model: CLIPFineTuneModel,
    n_vision_blocks: int = config.CLIP_FT_N_VISION_BLOCKS,
    n_text_blocks:   int = config.CLIP_FT_N_TEXT_BLOCKS,
) -> None:
    """
    Unfreeze:
      - visual_projection
      - text_projection
      - last n_vision_blocks of vision_model.encoder.layers
      - last n_text_blocks  of text_model.encoder.layers
    Everything else in CLIP stays frozen.
    """
    clip = model.clip

    # 1. Projection heads
    for param in clip.visual_projection.parameters():
        param.requires_grad = True
    for param in clip.text_projection.parameters():
        param.requires_grad = True
    logger.info("[unfreeze] visual_projection + text_projection unfrozen.")

    # 2. Last N vision transformer blocks
    vision_layers = clip.vision_model.encoder.layers
    n_total_v     = len(vision_layers)
    start_v       = max(0, n_total_v - n_vision_blocks)
    for layer in vision_layers[start_v:]:
        for param in layer.parameters():
            param.requires_grad = True
    logger.info("[unfreeze] Vision encoder blocks %d–%d (of %d) unfrozen.",
                start_v, n_total_v - 1, n_total_v)

    # 3. Last N text transformer blocks
    text_layers = clip.text_model.encoder.layers
    n_total_t   = len(text_layers)
    start_t     = max(0, n_total_t - n_text_blocks)
    for layer in text_layers[start_t:]:
        for param in layer.parameters():
            param.requires_grad = True
    logger.info("[unfreeze] Text encoder blocks %d–%d (of %d) unfrozen.",
                start_t, n_total_t - 1, n_total_t)


def print_trainable_parameters(model: nn.Module) -> None:
    """Print number of trainable vs total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable parameters : {trainable:,}")
    print(f"  Total parameters     : {total:,}")
    print(f"  Trainable fraction   : {100 * trainable / total:.2f}%\n")


# ──────────────────────────────────────────────────────────────────────────────
# Unfrozen-parameter collector (for optimizer parameter groups)
# ──────────────────────────────────────────────────────────────────────────────

def get_clip_unfrozen_params(model: CLIPFineTuneModel) -> list:
    """Return all CLIP parameters that have requires_grad=True."""
    return [p for p in model.clip.parameters() if p.requires_grad]
