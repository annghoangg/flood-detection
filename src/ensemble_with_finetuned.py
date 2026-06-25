"""
ensemble_with_finetuned.py - Weighted ensemble of three CLIP-related approaches.

Requires validation/test probabilities and matching ID arrays from:
  1. CLIP frozen embedding model
  2. Fusion model
  3. Fine-tuned CLIP model

Writes two CSVs with exactly the columns id,label:
  - probability CSV: label is the ensembled probability
  - binary CSV: label is 0 or 1 after thresholding
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
from data import load_train_df
from utils import compute_metrics, find_best_threshold, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_required_array(path: Path, allow_pickle: bool = False) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path, allow_pickle=allow_pickle)
    logger.info("Loaded %s shape=%s", path.name, arr.shape)
    return arr


def assert_same_ids(name: str, reference: np.ndarray, candidate: np.ndarray):
    reference = np.asarray(reference).astype(str)
    candidate = np.asarray(candidate).astype(str)
    if len(reference) != len(candidate):
        raise ValueError(f"{name} length mismatch: {len(candidate)} != {len(reference)}")
    if not np.array_equal(reference, candidate):
        bad = np.where(reference != candidate)[0][:5].tolist()
        raise ValueError(f"{name} ID order mismatch at positions {bad}")


def write_prediction_csvs(ids, probs, threshold, prob_path: Path, binary_path: Path):
    ids = np.asarray(ids).astype(str)
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(int)
    pd.DataFrame({"id": ids, "label": probs}).to_csv(prob_path, index=False)
    pd.DataFrame({"id": ids, "label": preds}).to_csv(binary_path, index=False)
    return preds


def main():
    set_seed(config.SEED)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    missing = [
        path for path in [
            config.PROB_CLIP_ONLY_VAL,
            config.PROB_FUSION_VAL,
            config.PROB_CLIP_FT_VAL,
            config.PROB_CLIP_ONLY_TEST,
            config.PROB_FUSION_TEST,
            config.PROB_CLIP_FT_TEST,
            config.CLIP_ONLY_VAL_IDS_NPY,
            config.FUSION_VAL_IDS_NPY,
            config.CLIP_FT_VAL_IDS_NPY,
            config.CLIP_ONLY_TEST_IDS_NPY,
            config.FUSION_TEST_IDS_NPY,
            config.CLIP_FT_TEST_IDS_NPY,
        ]
        if not path.exists()
    ]
    if missing:
        print("\nMissing files for final ensemble:")
        for path in missing:
            print(f"  - {path}")
        print("\nRun these first:")
        print("  python src/predict.py")
        print("  python src/predict_fusion.py")
        print("  python src/predict_clip_finetune.py")
        sys.exit(1)

    p_clip_val = load_required_array(config.PROB_CLIP_ONLY_VAL).astype(np.float32)
    p_fusion_val = load_required_array(config.PROB_FUSION_VAL).astype(np.float32)
    p_ft_val = load_required_array(config.PROB_CLIP_FT_VAL).astype(np.float32)
    p_clip_test = load_required_array(config.PROB_CLIP_ONLY_TEST).astype(np.float32)
    p_fusion_test = load_required_array(config.PROB_FUSION_TEST).astype(np.float32)
    p_ft_test = load_required_array(config.PROB_CLIP_FT_TEST).astype(np.float32)

    clip_val_ids = load_required_array(config.CLIP_ONLY_VAL_IDS_NPY, allow_pickle=True).astype(str)
    fusion_val_ids = load_required_array(config.FUSION_VAL_IDS_NPY, allow_pickle=True).astype(str)
    ft_val_ids = load_required_array(config.CLIP_FT_VAL_IDS_NPY, allow_pickle=True).astype(str)
    clip_test_ids = load_required_array(config.CLIP_ONLY_TEST_IDS_NPY, allow_pickle=True).astype(str)
    fusion_test_ids = load_required_array(config.FUSION_TEST_IDS_NPY, allow_pickle=True).astype(str)
    ft_test_ids = load_required_array(config.CLIP_FT_TEST_IDS_NPY, allow_pickle=True).astype(str)

    assert_same_ids("fusion_val_ids", clip_val_ids, fusion_val_ids)
    assert_same_ids("clip_ft_val_ids", clip_val_ids, ft_val_ids)
    assert_same_ids("fusion_test_ids", clip_test_ids, fusion_test_ids)
    assert_same_ids("clip_ft_test_ids", clip_test_ids, ft_test_ids)

    for name, probs, ids in [
        ("prob_clip_only_val", p_clip_val, clip_val_ids),
        ("prob_fusion_val", p_fusion_val, clip_val_ids),
        ("prob_clip_finetuned_val", p_ft_val, clip_val_ids),
        ("prob_clip_only_test", p_clip_test, clip_test_ids),
        ("prob_fusion_test", p_fusion_test, clip_test_ids),
        ("prob_clip_finetuned_test", p_ft_test, clip_test_ids),
    ]:
        if len(probs) != len(ids):
            raise ValueError(f"{name} length {len(probs)} does not match ids {len(ids)}")

    w_clip = config.ENS_W_CLIP_ONLY
    w_fusion = config.ENS_W_FUSION
    w_ft = config.ENS_W_CLIP_FT
    total_w = w_clip + w_fusion + w_ft

    ens_val = (w_clip * p_clip_val + w_fusion * p_fusion_val + w_ft * p_ft_val) / total_w
    ens_test = (w_clip * p_clip_test + w_fusion * p_fusion_test + w_ft * p_ft_test) / total_w

    train_df = load_train_df()
    label_map = dict(zip(train_df["image_id"].astype(str), train_df["label"].astype(int)))
    val_labels = np.array([label_map[str(i)] for i in clip_val_ids], dtype=np.int32)

    best_thr, best_f1 = find_best_threshold(val_labels, ens_val, config.THRESHOLD_CANDIDATES)
    val_preds = (ens_val >= best_thr).astype(int)
    compute_metrics(val_labels, val_preds, ens_val, prefix="Final-Ensemble")

    print("\nIndividual validation F1 at threshold 0.5:")
    for name, probs in [
        ("CLIP frozen", p_clip_val),
        ("Fusion", p_fusion_val),
        ("CLIP fine-tuned", p_ft_val),
    ]:
        print(f"  {name:16s}: {f1_score(val_labels, probs >= 0.5, zero_division=0):.4f}")
    print(f"  {'Final ensemble':16s}: {best_f1:.4f} @ threshold {best_thr:.2f}")

    test_preds = write_prediction_csvs(
        clip_test_ids,
        ens_test,
        best_thr,
        config.SUBMIT_FINAL_ENS_PROB,
        config.SUBMIT_FINAL_ENS_BIN,
    )
    pd.DataFrame({"id": clip_test_ids, "label": test_preds}).to_csv(
        config.SUBMIT_FINAL_ENS, index=False
    )

    print(f"\nFinal ensemble probability CSV: {config.SUBMIT_FINAL_ENS_PROB}")
    print(f"Final ensemble binary CSV     : {config.SUBMIT_FINAL_ENS_BIN}")
    print(f"Predicted positives           : {int(test_preds.sum())}/{len(test_preds)}")


if __name__ == "__main__":
    main()
