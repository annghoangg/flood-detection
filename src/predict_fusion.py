"""
predict_fusion.py - Generate Fusion approach predictions.

Strategy:
    TODO 1 - prefer checkpoints selected by MAP@250 when choosing a fusion model.
Inputs:
    outputs/models/fusion_logreg.pkl, fusion_lgbm.pkl, fusion_mlp.pt,
    fusion feature arrays, and optional fusion ensemble config.
Outputs:
    outputs/predictions/prob_fusion_val.npy, prob_fusion_test.npy, id arrays,
    and fusion probability/binary submission CSVs.
Sample command:
    python src/predict_fusion.py

Writes validation/test probability arrays for the final ensemble and two CSVs
with exactly the columns id,label:
  - probability CSV: label is the predicted probability
  - binary CSV: label is 0 or 1 after thresholding
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

import config
from train_fusion_mlp import FusionMLP, predict_proba
from utils import primary_metric_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def load_ensemble_config() -> dict:
    if config.FUSION_ENSEMBLE_PATH.exists():
        with open(config.FUSION_ENSEMBLE_PATH) as f:
            return json.load(f)
    return {}


def load_data():
    X = np.load(config.X_TRAIN_FUSION)
    y = np.load(config.Y_TRAIN_FUSION).astype(int)
    train_ids = np.load(config.FEATURE_DIR / "train_ids.npy", allow_pickle=True).astype(str)
    X_test = np.load(config.X_TEST_FUSION)
    test_ids = np.load(config.FEATURE_DIR / "test_ids.npy", allow_pickle=True).astype(str)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED
    )
    _, val_idx = next(splitter.split(X, y))
    return X[val_idx], train_ids[val_idx], X_test, test_ids


def predict_logreg(X: np.ndarray, use_val_model: bool = False) -> np.ndarray:
    with open(config.FUSION_LOGREG_PATH, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["val_model"] if use_val_model else bundle["model"]
    return model.predict_proba(X)[:, 1]


def predict_lgbm(X: np.ndarray) -> np.ndarray:
    with open(config.FUSION_LGBM_PATH, "rb") as f:
        bundle = pickle.load(f)
    return bundle["booster"].predict(X, num_iteration=bundle["best_iteration"])


@torch.no_grad()
def predict_mlp(X: np.ndarray, device) -> np.ndarray:
    ckpt = torch.load(config.FUSION_MLP_PATH, map_location=device)
    model = FusionMLP(ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X.astype(np.float32))),
        batch_size=256,
        shuffle=False,
    )
    return predict_proba(model, loader, device)


def predict_ensemble(X: np.ndarray, cfg: dict, device, use_val_models: bool = False) -> np.ndarray:
    weights = cfg["weights"]
    prob_lr = predict_logreg(X, use_val_model=use_val_models)
    prob_lgbm = predict_lgbm(X)
    prob_mlp = predict_mlp(X, device)
    return (
        weights["logreg"] * prob_lr
        + weights["lgbm"] * prob_lgbm
        + weights["mlp"] * prob_mlp
    )


def get_threshold(chosen: str, cfg: dict) -> float:
    if chosen == "logreg":
        with open(config.FUSION_LOGREG_PATH, "rb") as f:
            return float(pickle.load(f)["best_threshold"])
    if chosen == "lgbm":
        with open(config.FUSION_LGBM_PATH, "rb") as f:
            return float(pickle.load(f)["best_threshold"])
    if chosen == "mlp":
        ckpt = torch.load(config.FUSION_MLP_PATH, map_location="cpu")
        return float(ckpt["best_threshold"])
    if chosen == "ensemble":
        return float(cfg["best_threshold"])
    raise ValueError(f"Unknown fusion model: {chosen}")


def choose_model(forced: str | None, cfg: dict) -> str:
    if forced:
        return forced
    if cfg:
        return cfg.get("best_overall_model", "ensemble")

    monitor_metric = primary_metric_name()
    scores = {}
    for name, path in [("logreg", config.FUSION_LOGREG_PATH), ("lgbm", config.FUSION_LGBM_PATH)]:
        if path.exists():
            with open(path, "rb") as f:
                bundle = pickle.load(f)
                scores[name] = bundle.get("best_monitor", bundle.get("val_f1", 0.0))
    if config.FUSION_MLP_PATH.exists():
        ckpt = torch.load(config.FUSION_MLP_PATH, map_location="cpu")
        scores["mlp"] = ckpt.get("best_monitor", ckpt.get("val_f1", 0.0))
    if scores:
        logger.info("Choosing fusion model by %s-compatible stored score: %s",
                    monitor_metric, scores)
    return max(scores, key=scores.get) if scores else "logreg"


def predict_selected(chosen: str, X: np.ndarray, cfg: dict, device, use_val_models: bool = False):
    if chosen == "logreg":
        return predict_logreg(X, use_val_model=use_val_models)
    if chosen == "lgbm":
        return predict_lgbm(X)
    if chosen == "mlp":
        return predict_mlp(X, device)
    if chosen == "ensemble":
        if not cfg:
            raise RuntimeError("Fusion ensemble config not found.")
        return predict_ensemble(X, cfg, device, use_val_models=use_val_models)
    raise ValueError(f"Unknown fusion model: {chosen}")


def write_prediction_csvs(ids, probs, threshold, prob_path: Path, binary_path: Path):
    ids = np.asarray(ids).astype(str)
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    pd.DataFrame({"id": ids, "label": probs}).to_csv(prob_path, index=False)
    pd.DataFrame({"id": ids, "label": preds}).to_csv(binary_path, index=False)
    return preds


def main():
    parser = argparse.ArgumentParser(description="Predict test with a fusion model")
    parser.add_argument("--model", choices=["logreg", "lgbm", "mlp", "ensemble"], default=None)
    args = parser.parse_args()

    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_val, val_ids, X_test, test_ids = load_data()
    cfg = load_ensemble_config()
    chosen = choose_model(args.model, cfg)
    threshold = get_threshold(chosen, cfg)
    logger.info("Using fusion model=%s threshold=%.2f", chosen, threshold)

    val_probs = predict_selected(chosen, X_val, cfg, device, use_val_models=True)
    test_probs = predict_selected(chosen, X_test, cfg, device, use_val_models=False)

    np.save(config.PROB_FUSION_VAL, val_probs.astype(np.float32))
    np.save(config.PROB_FUSION_TEST, test_probs.astype(np.float32))
    np.save(config.FUSION_VAL_IDS_NPY, val_ids)
    np.save(config.FUSION_TEST_IDS_NPY, test_ids)

    preds = write_prediction_csvs(
        test_ids,
        test_probs,
        threshold,
        config.SUBMIT_FUSION_PROB,
        config.SUBMIT_FUSION_BIN,
    )
    pd.DataFrame({"id": test_ids, "label": preds}).to_csv(config.SUBMIT_FUSION_BEST, index=False)

    print(f"\n[predict_fusion] Model used  : {chosen}")
    print(f"[predict_fusion] Threshold   : {threshold:.2f}")
    print(f"[predict_fusion] Predictions : {int(preds.sum())} positives / {len(preds)} total")
    print(f"[predict_fusion] Saved binary: {config.SUBMIT_FUSION_BIN}")
    print(f"[predict_fusion] Saved prob  : {config.SUBMIT_FUSION_PROB}")


if __name__ == "__main__":
    main()
