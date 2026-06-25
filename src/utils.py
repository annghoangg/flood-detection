"""
utils.py - Shared utilities for seeding, metrics, and threshold tuning.

Strategy:
    TODO 1 - optimize validation and checkpoint selection for MAP@250.
Inputs:
    Ground-truth labels, predicted scores/probabilities, optional predictions,
    and metric names from training or validation scripts.
Outputs:
    Metric dictionaries containing MAP@250/top-250 diagnostics and helper
    values used by checkpoint selection.
Sample command:
    python src/train_fusion_mlp.py
"""

import random
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report,
)


def _as_1d_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr.astype(float, copy=False)).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def map_at_k(y_true, y_score, k: int = 250) -> float:
    """
    Mean Average Precision @ K (MAP@K) for binary classification.

    Interpretation:
      - Rank all samples by predicted probability (descending).
      - Walk through the top-K ranked items.
      - Each time a true positive is encountered at position i (1-indexed),
        add Precision@i = (positives seen so far) / i.
      - Divide the sum by min(K, total_positives) to normalise.

    Args:
        y_true: ground-truth binary labels (0/1).
        y_score: predicted scores/probabilities for class 1.
        k:      cutoff (default 250).

    Returns:
        MAP@K score in [0, 1].  Returns 0.0 if there are no positives.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    y_true = _as_1d_array(y_true, "y_true").astype(int, copy=False)
    y_score = _as_1d_array(y_score, "y_score").astype(float, copy=False)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(
            f"y_true and y_score must have the same length "
            f"({len(y_true)} != {len(y_score)})"
        )
    if len(y_true) == 0:
        return 0.0

    # Stable descending sort gives deterministic ordering for tied scores.
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]

    effective_k = min(int(k), len(y_sorted))
    top_k = y_sorted[:effective_k]
    n_relevant = int((y_true == 1).sum())          # total positives in full set
    if n_relevant == 0:
        return 0.0

    hits        = 0
    score_sum   = 0.0
    for i, label in enumerate(top_k, start=1):
        if int(label) == 1:
            hits      += 1
            score_sum += hits / i           # Precision@i

    return score_sum / min(effective_k, n_relevant)


def map_score_mode(default: str = "binary") -> str:
    """Read whether MAP@K should use binary predictions or raw scores."""
    try:
        import config
        return str(getattr(config, "MAP_SCORE_MODE", default)).lower()
    except Exception:
        return default


def _map_rank_values(y_score, y_pred=None, score_mode: str | None = None) -> np.ndarray:
    mode = (score_mode or map_score_mode()).lower()
    if mode in {"binary", "label", "prediction", "pred"}:
        if y_pred is None:
            y_pred = (np.asarray(y_score) >= 0.5).astype(int)
        return _as_1d_array(y_pred, "y_pred").astype(int, copy=False)
    if mode in {"score", "prob", "probability", "raw"}:
        return _as_1d_array(y_score, "y_score").astype(float, copy=False)
    raise ValueError("MAP_SCORE_MODE must be 'binary' or 'score'")


def ranking_metrics_at_k(y_true, y_score, k: int = 250,
                         y_pred=None, score_mode: str | None = None) -> dict:
    """
    Compute MAP@K and top-K diagnostics for binary ranking validation.
    """
    y_true_arr = _as_1d_array(y_true, "y_true").astype(int, copy=False)
    rank_values = _map_rank_values(y_score, y_pred=y_pred, score_mode=score_mode)
    y_score_arr = _as_1d_array(y_score, "y_score").astype(float, copy=False)
    if y_true_arr.shape[0] != rank_values.shape[0]:
        raise ValueError(
            f"y_true and ranking values must have the same length "
            f"({len(y_true_arr)} != {len(rank_values)})"
        )
    if k <= 0:
        raise ValueError("k must be positive")

    n_samples = len(y_true_arr)
    effective_k = min(int(k), n_samples)
    n_pos = int((y_true_arr == 1).sum())
    if n_samples == 0:
        positives_at_k = 0
    else:
        order = np.argsort(-rank_values, kind="mergesort")
        positives_at_k = int((y_true_arr[order[:effective_k]] == 1).sum())
    precision_at_k = positives_at_k / effective_k if effective_k > 0 else 0.0
    mapk = map_at_k(y_true_arr, rank_values, k=k)
    prob_mapk = map_at_k(y_true_arr, y_score_arr, k=k)

    return {
        f"map@{k}": mapk,
        "map_score_mode": (score_mode or map_score_mode()).lower(),
        "map_at_250": mapk if int(k) == 250 else map_at_k(y_true_arr, rank_values, k=250),
        f"map@{k}_probability": prob_mapk,
        "map_at_250_probability": (
            prob_mapk if int(k) == 250 else map_at_k(y_true_arr, y_score_arr, k=250)
        ),
        f"positives_at_{k}": positives_at_k,
        "positive_count": n_pos,
        f"precision@{k}": precision_at_k,
        "effective_k": effective_k,
    }


def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray, prefix: str = "",
                    map_k: int = 250) -> dict:
    """
    Compute and print a full metric report.

    Args:
        y_true: ground-truth labels (0/1).
        y_pred: predicted labels (0/1).
        y_prob: predicted probabilities for class 1.
        prefix: string prefix for display (e.g. "LogReg" or "MLP").
        map_k:  K for MAP@K metric (default 250).

    Returns:
        Dictionary of metric values.
    """
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    ranking = ranking_metrics_at_k(y_true, y_prob, k=map_k, y_pred=y_pred)
    mapk = ranking[f"map@{map_k}"]

    tag = f"[{prefix}] " if prefix else ""
    print(f"\n{'='*55}")
    print(f"  {tag}Validation Metrics")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  MAP@{map_k:<6}: {mapk:.4f} ({ranking['map_score_mode']})")
    if ranking["map_score_mode"] != "score":
        print(f"  MAP@{map_k:<6} prob-rank: {ranking[f'map@{map_k}_probability']:.4f}")
    print(f"  Val Pos   : {ranking['positive_count']}")
    print(f"  Pos@{map_k:<5}: {ranking[f'positives_at_{map_k}']}")
    print(f"  P@{map_k:<7}: {ranking[f'precision@{map_k}']:.4f}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, target_names=["no-flood", "flood"],
                                zero_division=0))

    metrics = {"accuracy": acc, "f1": f1, "precision": prec,
               "recall": rec, "roc_auc": auc}
    metrics.update(ranking)
    return metrics


def primary_metric_name(default: str = "map_at_250") -> str:
    """Read the configured checkpoint monitor while avoiding import cycles."""
    try:
        import config
        return str(getattr(config, "PRIMARY_METRIC", default)).lower()
    except Exception:
        return default


def metric_value(metric_name: str, y_true, y_prob, y_pred=None,
                 threshold_f1: float | None = None) -> float:
    """Return a scalar metric value for checkpoint selection."""
    metric_name = str(metric_name).lower()
    if metric_name in {"map_at_250", "map@250"}:
        rank_values = _map_rank_values(y_prob, y_pred=y_pred)
        return map_at_k(y_true, rank_values, k=250)
    if metric_name in {"f1", "val_f1", "threshold_f1"}:
        if threshold_f1 is not None:
            return float(threshold_f1)
        if y_pred is None:
            y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric_name in {"accuracy", "acc"}:
        if y_pred is None:
            y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
        return float(accuracy_score(y_true, y_pred))
    raise ValueError(
        f"Unsupported primary metric '{metric_name}'. "
        "Use 'map_at_250', 'f1', or 'accuracy'."
    )


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                        candidates: list) -> tuple[float, float]:
    """
    Search over candidate thresholds and return the one maximising F1.

    Returns:
        (best_threshold, best_f1)
    """
    best_thr, best_f1 = 0.5, 0.0
    for thr in candidates:
        preds = (y_prob >= thr).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    print(f"\n  Best threshold: {best_thr:.2f}  (val F1 = {best_f1:.4f})")
    return best_thr, best_f1


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)   # avoid division by zero
    return embeddings / norms
