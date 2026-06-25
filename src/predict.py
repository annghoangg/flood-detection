"""
predict.py - Generate CLIP-frozen predictions.

Strategy:
    TODO 1 - prefer saved MAP@250 monitor values when picking CLIP-only model.
Inputs:
    outputs/models/best_logreg.pkl, best_mlp.pt, scaler.pkl, threshold metadata,
    and CLIP embedding arrays.
Outputs:
    outputs/predictions/prob_clip_only_val.npy, prob_clip_only_test.npy,
    id arrays, and CLIP-only probability/binary submission CSVs.
Sample command:
    python src/predict.py

This script picks the better CLIP-only classifier from the saved validation
metadata, writes validation/test probability arrays for the final ensemble, and
writes two CSV files with exactly the columns id,label:
  - probability CSV: label is the predicted probability
  - binary CSV: label is 0 or 1 after thresholding
"""

import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

import config
from train_mlp import MLPClassifier
from utils import primary_metric_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def load_test_embeddings() -> tuple[np.ndarray, np.ndarray]:
    img_emb = np.load(config.TEST_IMAGE_EMB)
    txt_emb = np.load(config.TEST_TEXT_EMB)
    test_ids = np.load(config.TEST_IDS_NPY, allow_pickle=True).astype(str)
    return np.concatenate([img_emb, txt_emb], axis=1), test_ids


def load_val_embeddings() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_emb = np.load(config.TRAIN_IMAGE_EMB)
    txt_emb = np.load(config.TRAIN_TEXT_EMB)
    labels = np.load(config.TRAIN_LABELS_NPY).astype(int)
    train_ids = np.load(config.TRAIN_IDS_NPY, allow_pickle=True).astype(str)
    X = np.concatenate([img_emb, txt_emb], axis=1)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED
    )
    _, val_idx = next(splitter.split(X, labels))
    return X[val_idx], labels[val_idx], train_ids[val_idx]


def predict_logreg(X: np.ndarray) -> np.ndarray:
    with open(config.LOGREG_MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(config.SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return clf.predict_proba(scaler.transform(X))[:, 1]


@torch.no_grad()
def predict_mlp(X: np.ndarray) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(config.MLP_MODEL_PATH, map_location=device)
    hidden1 = int(state_dict["net.0.weight"].shape[0])
    hidden2 = int(state_dict["net.3.weight"].shape[0])
    model = MLPClassifier(input_dim=X.shape[1], hidden1=hidden1, hidden2=hidden2).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    probs = []
    for start in range(0, len(X), 512):
        batch = X_tensor[start : start + 512]
        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                logits = model(batch)
        else:
            logits = model(batch)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs)


def pick_best_model() -> str:
    monitor_metric = primary_metric_name()
    results = {}
    for name, path in [
        ("logreg", config.LOGREG_THRESHOLD_PATH),
        ("mlp", config.MLP_THRESHOLD_PATH),
    ]:
        if not path.exists():
            logger.warning("Threshold file not found for %s: %s", name, path)
            continue
        with open(path, "rb") as f:
            info = pickle.load(f)
            results[name] = info.get("best_monitor", info.get("best_val_f1", 0.0))

    if not results:
        raise RuntimeError("No trained CLIP-only model metadata found.")

    best_model = max(results, key=results.get)
    for name, score in results.items():
        logger.info(
            "%s %s-compatible score = %.4f%s",
            name, monitor_metric, score, " <- best" if name == best_model else "",
        )
    return best_model


def load_threshold(model_name: str) -> float:
    path = config.LOGREG_THRESHOLD_PATH if model_name == "logreg" else config.MLP_THRESHOLD_PATH
    with open(path, "rb") as f:
        return float(pickle.load(f)["best_threshold"])


def write_prediction_csvs(ids, probs, threshold, prob_path: Path, binary_path: Path):
    ids = np.asarray(ids).astype(str)
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    pd.DataFrame({"id": ids, "label": probs}).to_csv(prob_path, index=False)
    pd.DataFrame({"id": ids, "label": preds}).to_csv(binary_path, index=False)
    return preds


def main():
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)

    X_test, test_ids = load_test_embeddings()
    X_val, _, val_ids = load_val_embeddings()

    best_model = pick_best_model()
    threshold = load_threshold(best_model)
    logger.info("Using CLIP-only model=%s threshold=%.2f", best_model, threshold)

    if best_model == "logreg":
        test_probs = predict_logreg(X_test)
        val_probs = predict_logreg(X_val)
    else:
        test_probs = predict_mlp(X_test)
        val_probs = predict_mlp(X_val)

    np.save(config.PROB_CLIP_ONLY_VAL, val_probs.astype(np.float32))
    np.save(config.PROB_CLIP_ONLY_TEST, test_probs.astype(np.float32))
    np.save(config.CLIP_ONLY_VAL_IDS_NPY, val_ids)
    np.save(config.CLIP_ONLY_TEST_IDS_NPY, test_ids)

    preds = write_prediction_csvs(
        test_ids,
        test_probs,
        threshold,
        config.SUBMIT_CLIP_ONLY_PROB,
        config.SUBMIT_CLIP_ONLY_BIN,
    )
    pd.DataFrame({"id": test_ids, "label": preds}).to_csv(config.SUBMISSION_PATH, index=False)

    logger.info("Saved val probs: %s", config.PROB_CLIP_ONLY_VAL)
    logger.info("Saved test probs: %s", config.PROB_CLIP_ONLY_TEST)
    logger.info("Saved probability CSV: %s", config.SUBMIT_CLIP_ONLY_PROB)
    logger.info("Saved binary CSV: %s", config.SUBMIT_CLIP_ONLY_BIN)
    print(f"\n[CLIP-only] Model: {best_model}")
    print(f"[CLIP-only] Threshold: {threshold:.2f}")
    print(f"[CLIP-only] Positives: {int(preds.sum())}/{len(preds)}")


if __name__ == "__main__":
    main()
