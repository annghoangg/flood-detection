"""
Compare validation metrics from three LightGBM fusion variants.

Variants:
  - original: outputs/models/fusion_lgbm.pkl
  - keyword_v2: outputs/models/fusion_lgbm_keyword_v2.pkl
  - keyword_v3: outputs/models/fusion_lgbm_keyword_v3.pkl

Usage:
    python src/evaluate_fusion_lgbm_variants.py
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config


VARIANTS = [
    ("original", config.MODEL_DIR / "fusion_lgbm.pkl"),
    ("keyword_v2", config.MODEL_DIR / "fusion_lgbm_keyword_v2.pkl"),
    ("keyword_v3", config.MODEL_DIR / "fusion_lgbm_keyword_v3.pkl"),
]


def _load_bundle(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    rows = []
    for name, path in VARIANTS:
        bundle = _load_bundle(path)
        if bundle is None:
            rows.append({
                "variant": name,
                "status": "missing",
                "primary_metric": None,
                "best_monitor": None,
                "val_f1": None,
                "threshold": None,
                "best_iteration": None,
                "model_path": str(path),
            })
            continue

        metrics = bundle.get("metrics", {}) or {}
        rows.append({
            "variant": name,
            "status": "ok",
            "primary_metric": bundle.get("primary_metric"),
            "best_monitor": bundle.get("best_monitor"),
            "val_f1": bundle.get("val_f1"),
            "threshold": bundle.get("best_threshold"),
            "best_iteration": bundle.get("best_iteration"),
            "accuracy": metrics.get("accuracy") or metrics.get("LGBM-Fusion_accuracy"),
            "precision": metrics.get("precision") or metrics.get("LGBM-Fusion_precision"),
            "recall": metrics.get("recall") or metrics.get("LGBM-Fusion_recall"),
            "f1": metrics.get("f1") or metrics.get("LGBM-Fusion_f1"),
            "map_at_250": metrics.get("map_at_250") or metrics.get("LGBM-Fusion_map_at_250"),
            "model_path": str(path),
        })

    df = pd.DataFrame(rows)
    display_cols = [
        "variant", "status", "primary_metric", "best_monitor", "val_f1",
        "threshold", "best_iteration", "accuracy", "precision", "recall",
        "f1", "map_at_250",
    ]
    print(df[display_cols].to_string(index=False))

    out_path = config.OUTPUT_DIR / "fusion_lgbm_variant_eval.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved comparison CSV: {out_path}")


if __name__ == "__main__":
    main()
