"""
predict_cnn.py - Inference for a trained image-only CNN model.

Example:
    python src/predict_cnn.py --backbone resnet50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from data import load_test_df
from dataset_cnn import CNNImageDataset
from prediction_io import write_probability_and_binary_csv
from train_cnn import SUPPORTED_BACKBONES, build_model, build_transforms
from utils import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ids = [], []
    for batch in loader:
        images = batch["image"].to(device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images).squeeze(-1)
        else:
            logits = model(images).squeeze(-1)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ids.extend(batch["id"])
    return np.concatenate(probs), np.asarray(ids).astype(str)


def main():
    parser = argparse.ArgumentParser(description="Predict test set with trained CNN")
    parser.add_argument("--backbone", choices=sorted(SUPPORTED_BACKBONES), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override checkpoint threshold. Defaults to tuned threshold or 0.5.")
    args = parser.parse_args()

    set_seed(config.SEED)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = config.MODEL_DIR / f"cnn_{args.backbone}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    image_size = int(ckpt.get("image_size", 224))
    threshold = float(args.threshold if args.threshold is not None else ckpt.get("best_threshold", 0.5))

    _, eval_tf = build_transforms(image_size)
    test_df = load_test_df()
    test_ds = CNNImageDataset(test_df, transform=eval_tf, has_labels=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.backbone, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    probs, ids = predict_probs(model, test_loader, device)
    preds = write_probability_and_binary_csv(
        ids,
        probs,
        threshold,
        config.SUBMISSION_DIR / f"cnn_{args.backbone}_test_prob.csv",
        config.SUBMISSION_DIR / f"cnn_{args.backbone}_test_binary.csv",
    )

    print(f"\n[CNN-{args.backbone}] threshold: {threshold:.2f}")
    print(f"[CNN-{args.backbone}] positives: {int(preds.sum())}/{len(preds)}")
    print(f"[CNN-{args.backbone}] prob CSV: outputs/submissions/cnn_{args.backbone}_test_prob.csv")
    print(f"[CNN-{args.backbone}] binary CSV: outputs/submissions/cnn_{args.backbone}_test_binary.csv")


if __name__ == "__main__":
    main()
