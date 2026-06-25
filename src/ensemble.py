"""
Flexible weighted-average ensemble for probability prediction CSV files.

Strategy:
    Utility for ensembling submission/probability CSV files after TODO 1
    validation changes.
Inputs:
    Two or more CSV files with id,label columns. Optional manual weights via
    --weights, or optional validation labels via --true_file for weight search.
Outputs:
    A probability CSV and a binary CSV with id,label columns.
Sample command:
    python src/ensemble.py --input_files path/a.csv path/b.csv --weights 2 4 --threshold 0.5 --output_prob outputs/submissions/ensemble_prob.csv --output_binary outputs/submissions/ensemble_binary.csv

This script ensembles any number of CSV prediction files using weighted average:

    ensemble_prob = sum(weight_i * prob_i) / sum(weight_i)

Input prediction files must contain at least these columns:

    id,label

The `id` column is the sample id. The `label` column must contain class-1
probabilities in [0, 1]. Files are aligned by `id`, so row order does not need
to match across input files.

Outputs:
  - probability CSV with exactly two columns: id,label
  - binary CSV with exactly two columns: id,label

When `--true_file` is provided, it must also contain `id,label`, where label is
the true binary target 0/1. The script searches model weights from 0.1 to 3.0
with step 0.1 and searches thresholds from 0.01 to 0.99 with step 0.01, then
selects the combination with the best validation F1-score.

Run with validation labels to grid search weights and threshold:

    python src/ensemble.py --input_files path/model1_prob.csv path/model2_prob.csv path/model3_prob.csv --true_file path/valid_labels.csv --output_prob outputs/submissions/ensemble_prob.csv --output_binary outputs/submissions/ensemble_binary.csv

Run without validation labels:

    python src/ensemble.py --input_files path/model1_prob.csv path/model2_prob.csv path/model3_prob.csv --threshold 0.5 --output_prob outputs/submissions/ensemble_prob.csv --output_binary outputs/submissions/ensemble_binary.csv

Run with manual weights:

    python src/ensemble.py --input_files path/model1_prob.csv path/model2_prob.csv path/model3_prob.csv --weights 2 4 4 --threshold 0.5 --output_prob outputs/submissions/ensemble_prob.csv --output_binary outputs/submissions/ensemble_binary.csv
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


WEIGHT_MIN_UNITS = 1
WEIGHT_MAX_UNITS = 1000
WEIGHT_STEP = 0.1


def format_id_examples(ids, limit: int = 5) -> str:
    examples = [str(sample_id) for sample_id in list(ids)[:limit]]
    suffix = " ..." if len(ids) > limit else ""
    return ", ".join(examples) + suffix


def require_columns(df: pd.DataFrame, path: Path) -> None:
    missing = [column for column in ("id", "label") if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s): {missing}")


def read_id_label_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"{path} must be a CSV file")

    df = pd.read_csv(path, dtype={"id": str})
    require_columns(df, path)
    if df["id"].isna().any():
        raise ValueError(f"{path} contains missing id values")

    df = df[["id", "label"]].copy()
    df["id"] = df["id"].astype(str)

    duplicate_ids = df.loc[df["id"].duplicated(), "id"].tolist()
    if duplicate_ids:
        raise ValueError(
            f"{path} contains duplicate id values: "
            f"{format_id_examples(duplicate_ids)}"
        )

    return df


def validate_probability_file(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any():
        bad_rows = labels[labels.isna()].index[:5].tolist()
        raise ValueError(f"{path} contains non-numeric probability labels at rows: {bad_rows}")

    values = labels.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite probability values")
    if ((values < 0.0) | (values > 1.0)).any():
        bad_values = values[(values < 0.0) | (values > 1.0)][:5]
        raise ValueError(
            f"{path} contains probability values outside [0, 1]: "
            f"{bad_values.tolist()}"
        )

    out = df.copy()
    out["label"] = values
    return out


def validate_true_file(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any():
        bad_rows = labels[labels.isna()].index[:5].tolist()
        raise ValueError(f"{path} contains non-numeric true labels at rows: {bad_rows}")

    values = labels.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite true label values")
    if not np.isin(values, [0.0, 1.0]).all():
        bad_values = values[~np.isin(values, [0.0, 1.0])][:5]
        raise ValueError(
            f"{path} true labels must contain only 0/1 values. "
            f"Invalid examples: {bad_values.tolist()}"
        )

    out = df.copy()
    out["label"] = values.astype(int)
    return out


def validate_same_ids(base_ids: np.ndarray, other_ids: np.ndarray, path: Path) -> None:
    base_set = set(base_ids)
    other_set = set(other_ids)
    missing_ids = sorted(base_set - other_set)
    extra_ids = sorted(other_set - base_set)
    if missing_ids or extra_ids:
        details = []
        if missing_ids:
            details.append(f"missing ids: {format_id_examples(missing_ids)}")
        if extra_ids:
            details.append(f"extra ids: {format_id_examples(extra_ids)}")
        raise ValueError(f"{path} does not have the same id set ({'; '.join(details)})")


def validate_true_ids_available(prediction_ids: np.ndarray, true_ids: np.ndarray, path: Path) -> None:
    missing_ids = sorted(set(prediction_ids) - set(true_ids))
    if missing_ids:
        raise ValueError(
            f"{path} is missing true labels for prediction ids: "
            f"{format_id_examples(missing_ids)}"
        )


def load_prediction_files(input_files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    if not input_files:
        raise ValueError("At least one --input_files path is required")

    frames = []
    for path in input_files:
        df = read_id_label_csv(path)
        frames.append(validate_probability_file(df, path))

    base_ids = frames[0]["id"].to_numpy(dtype=str)
    probabilities = []

    for path, frame in zip(input_files, frames):
        current_ids = frame["id"].to_numpy(dtype=str)
        validate_same_ids(base_ids, current_ids, path)
        aligned = frame.set_index("id").loc[base_ids]
        probabilities.append(aligned["label"].to_numpy(dtype=np.float32))

    return base_ids, np.vstack(probabilities).astype(np.float32)


def load_true_labels(true_file: Path, ids: np.ndarray) -> np.ndarray:
    df = read_id_label_csv(true_file)
    df = validate_true_file(df, true_file)
    true_ids = df["id"].to_numpy(dtype=str)
    validate_true_ids_available(ids, true_ids, true_file)
    aligned = df.set_index("id").loc[ids]
    return aligned["label"].to_numpy(dtype=np.int8)


def weighted_average(probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    if weights.ndim != 1:
        raise ValueError("weights must be a 1D array")
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape (n_models, n_samples)")
    if len(weights) != probabilities.shape[0]:
        raise ValueError(
            f"weights length ({len(weights)}) must match number of models "
            f"({probabilities.shape[0]})"
        )
    if (weights <= 0).any():
        raise ValueError("weights must be positive")

    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError("sum of weights must be positive")

    return (weights @ probabilities) / weight_sum


def make_threshold_grid(min_threshold: float, max_threshold: float, step: float) -> np.ndarray:
    if not (0.0 <= min_threshold <= max_threshold <= 1.0):
        raise ValueError("threshold grid must satisfy 0 <= min <= max <= 1")
    if step <= 0:
        raise ValueError("threshold step must be positive")

    values = np.arange(min_threshold, max_threshold + step / 2.0, step)
    values = values[(values >= min_threshold - 1e-12) & (values <= max_threshold + 1e-12)]
    return np.round(values, 10).astype(np.float32)


def total_weight_combinations(n_models: int) -> int:
    return (WEIGHT_MAX_UNITS - WEIGHT_MIN_UNITS + 1) ** n_models


def seed_weight_unit_combinations(n_models: int) -> list[tuple[int, ...]]:
    equal = tuple([10] * n_models)
    seeds = [equal]

    for idx in range(n_models):
        boosted = [10] * n_models
        boosted[idx] = WEIGHT_MAX_UNITS
        seeds.append(tuple(boosted))

    for idx in range(n_models):
        focused = [WEIGHT_MIN_UNITS] * n_models
        focused[idx] = 10
        seeds.append(tuple(focused))

    unique = []
    seen = set()
    for combo in seeds:
        if combo not in seen:
            seen.add(combo)
            unique.append(combo)
    return unique


def iter_weight_unit_batches(
    n_models: int,
    max_combinations: int,
    batch_size: int,
    seed: int,
):
    total = total_weight_combinations(n_models)
    exhaustive = max_combinations <= 0 or total <= max_combinations
    target = total if exhaustive else max_combinations

    if exhaustive:
        batch = []
        for combo in product(range(WEIGHT_MIN_UNITS, WEIGHT_MAX_UNITS + 1), repeat=n_models):
            batch.append(combo)
            if len(batch) >= batch_size:
                yield np.asarray(batch, dtype=np.int16)
                batch = []
        if batch:
            yield np.asarray(batch, dtype=np.int16)
        return

    rng = np.random.default_rng(seed)
    seen = set()
    batch = []
    emitted = 0

    def add_combo(combo: tuple[int, ...]) -> bool:
        nonlocal emitted
        if combo in seen or emitted >= target:
            return False
        seen.add(combo)
        batch.append(combo)
        emitted += 1
        return True

    for combo in seed_weight_unit_combinations(n_models):
        add_combo(combo)
        if len(batch) >= batch_size:
            yield np.asarray(batch, dtype=np.int16)
            batch = []

    while emitted < target:
        draw_size = max(batch_size * 2, 1024)
        draws = rng.integers(
            WEIGHT_MIN_UNITS,
            WEIGHT_MAX_UNITS + 1,
            size=(draw_size, n_models),
            dtype=np.int16,
        )
        for row in draws:
            add_combo(tuple(int(value) for value in row))
            if len(batch) >= batch_size:
                yield np.asarray(batch, dtype=np.int16)
                batch = []
            if emitted >= target:
                break

    if batch:
        yield np.asarray(batch, dtype=np.int16)


def f1_scores_for_threshold(y_true: np.ndarray, probs_batch: np.ndarray, threshold: float) -> np.ndarray:
    predicted_positive = probs_batch >= threshold
    true_positive = predicted_positive @ y_true
    predicted_count = predicted_positive.sum(axis=1)
    positive_count = int(y_true.sum())
    denominator = predicted_count + positive_count
    return np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=denominator != 0,
    )


def search_best_weights_and_threshold(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    thresholds: np.ndarray,
    max_combinations: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    n_models = probabilities.shape[0]
    total = total_weight_combinations(n_models)
    exhaustive = max_combinations <= 0 or total <= max_combinations
    target = total if exhaustive else max_combinations

    print(f"Weight grid: 0.1..3.0 step 0.1 for {n_models} model(s)")
    print(f"Total possible weight combinations: {total}")
    if exhaustive:
        print(f"Evaluating all {target} weight combinations")
    else:
        print(
            f"Evaluating {target} sampled weight combinations "
            f"(use --max_combinations 0 for exhaustive search)"
        )
    print(f"Threshold candidates: {len(thresholds)}")

    probabilities = probabilities.astype(np.float32, copy=False)
    y_true = y_true.astype(np.int32, copy=False)

    best_f1 = -1.0
    best_threshold = float(thresholds[0])
    best_weights = np.ones(n_models, dtype=np.float32)
    evaluated = 0
    report_every = max(target // 10, batch_size)
    next_report = report_every

    for units_batch in iter_weight_unit_batches(n_models, max_combinations, batch_size, seed):
        weights_batch = units_batch.astype(np.float32) * WEIGHT_STEP
        probs_batch = weights_batch @ probabilities
        probs_batch /= weights_batch.sum(axis=1, keepdims=True)

        for threshold in thresholds:
            f1_values = f1_scores_for_threshold(y_true, probs_batch, float(threshold))
            local_idx = int(np.argmax(f1_values))
            local_f1 = float(f1_values[local_idx])
            if local_f1 > best_f1:
                best_f1 = local_f1
                best_threshold = float(threshold)
                best_weights = weights_batch[local_idx].copy()

        evaluated += len(units_batch)
        if evaluated >= next_report:
            print(
                f"Evaluated {evaluated}/{target} combinations; "
                f"current best F1={best_f1:.6f}"
            )
            next_report += report_every

    print(f"Best weights: {[round(float(value), 1) for value in best_weights]}")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best F1: {best_f1:.6f}")
    return best_weights, best_threshold, best_f1


def save_outputs(
    ids: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_prob: Path,
    output_binary: Path,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("ensemble probabilities must be in [0, 1]")

    predictions = (probabilities >= threshold).astype(int)
    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("binary predictions must contain only 0 and 1")

    output_prob.parent.mkdir(parents=True, exist_ok=True)
    output_binary.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"id": ids, "label": probabilities}).to_csv(output_prob, index=False)
    pd.DataFrame({"id": ids, "label": predictions}).to_csv(output_binary, index=False)
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flexible weighted-average ensemble for probability CSV predictions."
    )
    parser.add_argument(
        "--input_files",
        nargs="+",
        required=True,
        type=Path,
        help="Probability CSV files to ensemble. Each must contain id,label.",
    )
    parser.add_argument(
        "--true_file",
        type=Path,
        default=None,
        help="Optional validation labels CSV with id,label where label is 0/1.",
    )
    parser.add_argument(
        "--output_prob",
        required=True,
        type=Path,
        help="Output CSV path for ensemble probabilities.",
    )
    parser.add_argument(
        "--output_binary",
        required=True,
        type=Path,
        help="Output CSV path for binary labels.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fallback threshold used when --true_file is not provided.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Manual positive weights aligned with --input_files. "
            "When provided without --true_file, these weights are used directly. "
            "When --true_file is provided, validation search still takes priority."
        ),
    )
    parser.add_argument(
        "--threshold_min",
        type=float,
        default=0.01,
        help="Minimum threshold for F1 search when --true_file is provided.",
    )
    parser.add_argument(
        "--threshold_max",
        type=float,
        default=0.99,
        help="Maximum threshold for F1 search when --true_file is provided.",
    )
    parser.add_argument(
        "--threshold_step",
        type=float,
        default=0.01,
        help="Threshold step for F1 search when --true_file is provided.",
    )
    parser.add_argument(
        "--max_combinations",
        type=int,
        default=100000,
        help=(
            "Maximum weight combinations to evaluate. Use 0 for exhaustive search. "
            "Default limits large grids by deterministic sampling."
        ),
    )
    parser.add_argument(
        "--search_batch_size",
        type=int,
        default=4096,
        help="Number of weight combinations evaluated per vectorized batch.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when sampling weight combinations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.threshold <= 1.0):
        raise ValueError("--threshold must be in [0, 1]")
    if args.search_batch_size <= 0:
        raise ValueError("--search_batch_size must be positive")
    if args.max_combinations < 0:
        raise ValueError("--max_combinations must be >= 0")
    if args.weights is not None:
        if len(args.weights) != len(args.input_files):
            raise ValueError("--weights length must match --input_files length")
        if any(weight <= 0 for weight in args.weights):
            raise ValueError("--weights values must be positive")

    ids, probabilities = load_prediction_files(args.input_files)
    n_models, n_samples = probabilities.shape
    print(f"Loaded {n_models} model prediction file(s), {n_samples} sample(s)")

    if args.true_file is None:
        weights = (
            np.asarray(args.weights, dtype=np.float32)
            if args.weights is not None
            else np.ones(n_models, dtype=np.float32)
        )
        threshold = float(args.threshold)
        if args.weights is None:
            print(
                "WARNING: --true_file was not provided and --weights was not set. "
                "Equal weights and the provided/default threshold are used."
            )
        else:
            print(
                "WARNING: --true_file was not provided. Using manual weights "
                "and the provided/default threshold."
            )
        print(f"Weights: {[float(value) for value in weights]}")
        print(f"Threshold: {threshold:.2f}")
    else:
        y_true = load_true_labels(args.true_file, ids)
        thresholds = make_threshold_grid(
            args.threshold_min,
            args.threshold_max,
            args.threshold_step,
        )
        weights, threshold, _ = search_best_weights_and_threshold(
            probabilities,
            y_true,
            thresholds,
            args.max_combinations,
            args.search_batch_size,
            args.seed,
        )

    ensemble_prob = weighted_average(probabilities, weights)
    predictions = save_outputs(
        ids,
        ensemble_prob,
        threshold,
        args.output_prob,
        args.output_binary,
    )

    print(f"Saved probability CSV: {args.output_prob}")
    print(f"Saved binary CSV: {args.output_binary}")
    print(f"Positive predictions: {int(predictions.sum())}/{len(predictions)}")


if __name__ == "__main__":
    main()
