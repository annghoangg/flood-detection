"""
evaluate_all.py - Sequential runner for retraining/evaluating all methods.

This script intentionally runs methods one by one. It does not run any ensemble
step by default. The validation split is forced to 0.1 inside every child script,
so the effective train/validation ratio is 0.9/0.1 even if config.py still has a
different default.

Default sequence:
  1. Extract CLIP embeddings
  2. Train CLIP-only LogReg
  3. Train CLIP-only MLP
  4. Predict CLIP-only
  5. Build fusion matrix
  6. Train fusion LogReg
  7. Train fusion LightGBM
  8. Train fusion MLP
  9. Predict selected fusion model
 10. Train fine-tuned CLIP
 11. Predict fine-tuned CLIP
 12. Train and predict every supported CNN backbone

Usage:
    python src/evaluate_all.py

Common options:
    python src/evaluate_all.py --skip-clip-embeddings
    python src/evaluate_all.py --skip-clip-finetune
    python src/evaluate_all.py --skip-cnn
    python src/evaluate_all.py --cnn-epochs 12 --cnn-batch-size 32
    python src/evaluate_all.py --fold 0 --skip-clip-embeddings
    python src/evaluate_all.py --run-all-folds --skip-clip-embeddings

Ensembles are deliberately excluded. Run ensemble scripts manually after
inspecting individual results.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
PYTHON = sys.executable
VAL_SPLIT = 0.1
KFOLD_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "submission_kfold_v2"

CNN_BACKBONES = [
    "densenet121",
]


@dataclass(frozen=True)
class Step:
    name: str
    script: str
    args: tuple[str, ...] = ()
    supports_fold: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all non-ensemble methods sequentially with val split 0.1."
    )
    parser.add_argument(
        "--skip-clip-embeddings",
        action="store_true",
        help="Skip src/extract_clip_embeddings.py if embeddings already exist.",
    )
    parser.add_argument(
        "--skip-clip-only",
        action="store_true",
        help="Skip CLIP frozen LogReg/MLP train and predict.",
    )
    parser.add_argument(
        "--skip-fusion",
        action="store_true",
        help="Skip fusion matrix, fusion models, and fusion prediction.",
    )
    parser.add_argument(
        "--skip-clip-finetune",
        action="store_true",
        help="Skip fine-tuned CLIP train and predict.",
    )
    parser.add_argument(
        "--skip-cnn",
        action="store_true",
        help="Skip all CNN backbones.",
    )
    parser.add_argument(
        "--cnn-backbones",
        nargs="+",
        choices=CNN_BACKBONES,
        default=CNN_BACKBONES,
        help="CNN backbones to run sequentially.",
    )
    parser.add_argument(
        "--cnn-epochs",
        type=int,
        default=12,
        help="Epochs passed to train_cnn.py.",
    )
    parser.add_argument(
        "--cnn-batch-size",
        type=int,
        default=32,
        help="Batch size passed to train_cnn.py.",
    )
    parser.add_argument(
        "--cnn-num-workers",
        type=int,
        default=2,
        help="num_workers passed to train_cnn.py and predict_cnn.py.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional fold id to run. Outputs are redirected to outputs/submission_kfold/fold_k.",
    )
    parser.add_argument(
        "--run-all-folds",
        action="store_true",
        help="Run folds 0..4 sequentially. Outputs are redirected per fold.",
    )
    parser.add_argument(
        "--fold-assignments",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "folds" / "fold_assignments.csv",
        help="Fold assignment CSV created by analyze_cv_strategy.py.",
    )
    parser.add_argument(
        "--kfold-output-dir",
        type=Path,
        default=KFOLD_OUTPUT_DIR,
        help="Root directory for per-fold outputs.",
    )
    parsed = parser.parse_args()
    if parsed.fold is not None and parsed.run_all_folds:
        parser.error("Use either --fold or --run-all-folds, not both.")
    if parsed.fold is not None and not 0 <= parsed.fold <= 4:
        parser.error("--fold must be between 0 and 4 for the current 5-fold setup.")
    return parsed


def fold_output_paths(output_root: Path, fold: int) -> dict[str, Path]:
    base = output_root / f"fold_{fold}"
    return {
        "base": base,
        "models": base / "models",
        "submissions": base / "submissions",
        "predictions": base / "predictions",
        "checkpoints": base / "checkpoints",
    }


def patched_python_command(
    script: str,
    extra_args: tuple[str, ...],
    fold: int | None = None,
    output_root: Path | None = None,
) -> list[str]:
    """
    Run a project script after patching config.VAL_SPLIT in-process.

    The child process imports config once, mutates VAL_SPLIT to 0.1, then executes
    the target script as __main__. Existing scripts import the same config module,
    so they all use the 0.9/0.1 train/validation split without editing config.py.
    """
    target = str((SRC_DIR / script).resolve())
    config_patch = f"config.VAL_SPLIT = {VAL_SPLIT!r}; "
    if fold is not None:
        paths = fold_output_paths(output_root or KFOLD_OUTPUT_DIR, fold)
        config_patch += (
            f"config.MODEL_DIR = Path({str(paths['models'])!r}); "
            f"config.SUBMISSION_DIR = Path({str(paths['submissions'])!r}); "
            f"config.PRED_DIR = Path({str(paths['predictions'])!r}); "
            f"config.CHECKPOINT_DIR = Path({str(paths['checkpoints'])!r}); "
            "config.MODEL_DIR.mkdir(parents=True, exist_ok=True); "
            "config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True); "
            "config.PRED_DIR.mkdir(parents=True, exist_ok=True); "
            "config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True); "
            'config.LOGREG_MODEL_PATH = config.MODEL_DIR / "best_logreg.pkl"; '
            'config.MLP_MODEL_PATH = config.MODEL_DIR / "best_mlp.pt"; '
            'config.SCALER_PATH = config.MODEL_DIR / "scaler.pkl"; '
            'config.LOGREG_THRESHOLD_PATH = config.MODEL_DIR / "logreg_threshold.pkl"; '
            'config.MLP_THRESHOLD_PATH = config.MODEL_DIR / "mlp_threshold.pkl"; '
            'config.SUBMISSION_PATH = config.SUBMISSION_DIR / "submission.csv"; '
            'config.FUSION_LOGREG_PATH = config.MODEL_DIR / "fusion_logreg.pkl"; '
            'config.FUSION_LGBM_PATH = config.MODEL_DIR / "fusion_lgbm.pkl"; '
            'config.FUSION_MLP_PATH = config.MODEL_DIR / "fusion_mlp.pt"; '
            'config.FUSION_ENSEMBLE_PATH = config.MODEL_DIR / "fusion_ensemble_config.json"; '
            'config.SUBMIT_FUSION_LOGREG = config.SUBMISSION_DIR / "submission_fusion_logreg.csv"; '
            'config.SUBMIT_FUSION_LGBM = config.SUBMISSION_DIR / "submission_fusion_lgbm.csv"; '
            'config.SUBMIT_FUSION_MLP = config.SUBMISSION_DIR / "submission_fusion_mlp.csv"; '
            'config.SUBMIT_FUSION_ENSEMBLE = config.SUBMISSION_DIR / "submission_fusion_ensemble.csv"; '
            'config.SUBMIT_FUSION_BEST = config.SUBMISSION_DIR / "submission_fusion_best.csv"; '
            'config.CLIP_FT_MODEL_PATH = config.MODEL_DIR / "clip_finetuned_best.pt"; '
            'config.CLIP_FT_CONFIG_PATH = config.MODEL_DIR / "clip_finetuned_config.json"; '
            'config.SUBMIT_CLIP_FT = config.SUBMISSION_DIR / "submission_clip_finetuned.csv"; '
            'config.SUBMIT_FINAL_ENS = config.SUBMISSION_DIR / "submission_final_ensemble.csv"; '
            'config.SUBMIT_CLIP_ONLY_PROB = config.SUBMISSION_DIR / "submission_clip_only_prob.csv"; '
            'config.SUBMIT_CLIP_ONLY_BIN = config.SUBMISSION_DIR / "submission_clip_only_binary.csv"; '
            'config.SUBMIT_FUSION_PROB = config.SUBMISSION_DIR / "submission_fusion_prob.csv"; '
            'config.SUBMIT_FUSION_BIN = config.SUBMISSION_DIR / "submission_fusion_binary.csv"; '
            'config.SUBMIT_CLIP_FT_PROB = config.SUBMISSION_DIR / "submission_clip_finetuned_prob.csv"; '
            'config.SUBMIT_CLIP_FT_BIN = config.SUBMISSION_DIR / "submission_clip_finetuned_binary.csv"; '
            'config.SUBMIT_FINAL_ENS_PROB = config.SUBMISSION_DIR / "submission_final_ensemble_prob.csv"; '
            'config.SUBMIT_FINAL_ENS_BIN = config.SUBMISSION_DIR / "submission_final_ensemble_binary.csv"; '
            'config.PROB_CLIP_ONLY_VAL = config.PRED_DIR / "prob_clip_only_val.npy"; '
            'config.PROB_FUSION_VAL = config.PRED_DIR / "prob_fusion_val.npy"; '
            'config.PROB_CLIP_FT_VAL = config.PRED_DIR / "prob_clip_finetuned_val.npy"; '
            'config.PROB_CLIP_ONLY_TEST = config.PRED_DIR / "prob_clip_only_test.npy"; '
            'config.PROB_FUSION_TEST = config.PRED_DIR / "prob_fusion_test.npy"; '
            'config.PROB_CLIP_FT_TEST = config.PRED_DIR / "prob_clip_finetuned_test.npy"; '
            'config.CLIP_ONLY_VAL_IDS_NPY = config.PRED_DIR / "clip_only_val_ids.npy"; '
            'config.CLIP_ONLY_TEST_IDS_NPY = config.PRED_DIR / "clip_only_test_ids.npy"; '
            'config.FUSION_VAL_IDS_NPY = config.PRED_DIR / "fusion_val_ids.npy"; '
            'config.FUSION_TEST_IDS_NPY = config.PRED_DIR / "fusion_test_ids.npy"; '
            'config.CLIP_FT_VAL_IDS_NPY = config.PRED_DIR / "clip_ft_val_ids.npy"; '
            'config.CLIP_FT_TEST_IDS_NPY = config.PRED_DIR / "clip_ft_test_ids.npy"; '
        )
    code = (
        "import runpy, sys; "
        "from pathlib import Path; "
        f"sys.path.insert(0, {str(SRC_DIR)!r}); "
        "import config; "
        f"{config_patch}"
        f"sys.argv = [{target!r}] + sys.argv[1:]; "
        f"runpy.run_path({target!r}, run_name='__main__')"
    )
    return [PYTHON, "-c", code, *extra_args]


def run_step(
    step: Step,
    fold: int | None = None,
    fold_assignments: Path | None = None,
    output_root: Path | None = None,
) -> None:
    print("\n" + "=" * 90, flush=True)
    print(f"RUNNING: {step.name}", flush=True)
    print("=" * 90, flush=True)
    print(f"script={step.script} args={' '.join(step.args) if step.args else '(none)'}", flush=True)
    print(f"forced validation split={VAL_SPLIT:.1f} (train=0.9, val=0.1)", flush=True)
    if fold is not None:
        paths = fold_output_paths(output_root or KFOLD_OUTPUT_DIR, fold)
        print(f"fold={fold} output_dir={paths['base']}", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    step_args = step.args
    if fold is not None and step.supports_fold:
        step_args = (
            *step_args,
            "--fold",
            str(fold),
            "--fold-assignments",
            str(fold_assignments),
        )
    subprocess.run(
        patched_python_command(step.script, step_args, fold=fold, output_root=output_root),
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )


def build_steps(args: argparse.Namespace) -> list[Step]:
    steps: list[Step] = []

    if not args.skip_clip_embeddings:
        steps.append(Step("Extract CLIP embeddings", "extract_clip_embeddings.py"))

    if not args.skip_clip_only:
        steps.extend(
            [
                Step("Train CLIP-only Logistic Regression", "train_logreg.py"),
                Step("Train CLIP-only MLP", "train_mlp.py"),
                Step("Predict CLIP-only best model", "predict.py"),
            ]
        )

    if not args.skip_fusion:
        steps.extend(
            [
                Step("Build fusion feature matrix", "build_fusion_matrix.py"),
                Step("Train fusion Logistic Regression", "train_fusion_logreg.py"),
                Step("Train fusion LightGBM", "train_fusion_lgbm.py"),
                Step("Train fusion MLP", "train_fusion_mlp.py", supports_fold=True),
                Step("Predict selected fusion model", "predict_fusion.py"),
            ]
        )

    if not args.skip_clip_finetune:
        steps.extend(
            [
                Step("Train fine-tuned CLIP", "train_clip_finetune.py"),
                Step("Predict fine-tuned CLIP", "predict_clip_finetune.py"),
            ]
        )

    if not args.skip_cnn:
        for backbone in args.cnn_backbones:
            steps.extend(
                [
                    Step(
                        f"Train CNN {backbone}",
                        "train_cnn.py",
                        (
                            "--backbone",
                            backbone,
                            "--epochs",
                            str(args.cnn_epochs),
                            "--batch-size",
                            str(args.cnn_batch_size),
                            "--num-workers",
                            str(args.cnn_num_workers),
                        ),
                    ),
                    Step(
                        f"Predict CNN {backbone}",
                        "predict_cnn.py",
                        (
                            "--backbone",
                            backbone,
                            "--num-workers",
                            str(args.cnn_num_workers),
                        ),
                    ),
                ]
            )

    return steps


def run_plan(args: argparse.Namespace, fold: int | None) -> None:
    steps = build_steps(args)

    if not steps:
        print("No steps selected.")
        return

    print("Sequential non-ensemble run plan:", flush=True)
    if fold is not None:
        print(f"K-Fold mode: fold={fold}", flush=True)
    for idx, step in enumerate(steps, start=1):
        step_args = step.args
        if fold is not None and step.supports_fold:
            step_args = (
                *step_args,
                "--fold",
                str(fold),
                "--fold-assignments",
                str(args.fold_assignments),
            )
        arg_text = " ".join(step_args) if step_args else ""
        print(f"{idx:02d}. {step.name}: python src/{step.script} {arg_text}".rstrip(), flush=True)
    print("\nNo ensemble scripts will be run by this file.", flush=True)

    for step in steps:
        run_step(
            step,
            fold=fold,
            fold_assignments=args.fold_assignments,
            output_root=args.kfold_output_dir,
        )

    print("\nAll selected non-ensemble methods completed.", flush=True)
    print("Review individual outputs before running ensemble scripts manually.", flush=True)


def main() -> None:
    args = parse_args()
    if args.fold is not None and not args.fold_assignments.exists():
        raise FileNotFoundError(f"Fold assignment file not found: {args.fold_assignments}")
    if args.run_all_folds and not args.fold_assignments.exists():
        raise FileNotFoundError(f"Fold assignment file not found: {args.fold_assignments}")

    if args.run_all_folds:
        for fold in range(5):
            print("\n" + "#" * 90, flush=True)
            print(f"START FOLD {fold}", flush=True)
            print("#" * 90, flush=True)
            run_plan(args, fold=fold)
        return

    run_plan(args, fold=args.fold)


if __name__ == "__main__":
    main()
