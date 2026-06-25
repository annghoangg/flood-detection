"""
dataset_cnn.py - Image-only Dataset for CNN backbones.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class CNNImageDataset(Dataset):
    def __init__(self, df, transform=None, has_labels: bool = True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def _load_image(self, path):
        try:
            if path is None or str(path) in ("", "nan", "None"):
                raise FileNotFoundError
            return Image.open(Path(path)).convert("RGB")
        except Exception:
            return Image.new("RGB", (224, 224), color="white")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load_image(row.get("image_path"))
        if self.transform is not None:
            image = self.transform(image)

        item = {
            "image": image,
            "id": str(row["image_id"]),
        }
        if self.has_labels:
            item["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return item
