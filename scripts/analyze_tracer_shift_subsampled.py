#!/usr/bin/env python
"""Exploratory E6 follow-up: score all 597 PSMA studies with FDG lesion-detection models trained
on subsampled patient fractions (0.1, 0.25, 0.5, and 1.0 from E4) to test whether sample size
alone explains the FDG-to-PSMA transfer gap.

Reuses trained `best.pt` checkpoints under `RUNS_ROOT/study/lesion_fdg/` (inference only, no
retraining), caches per-fold external predictions under `--preds-dir`
(default: `RUNS_ROOT/study/fdg_to_psma_subsampled/`), and writes
`external_psma_subsampled_summary.csv`, `external_psma_subsampled_single.csv`, and
`external_psma_subsampled_paired.csv` to `--out-dir` (default: `results/tables/`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from petslice.evaluation.metrics import bootstrap_summary, paired_auroc_difference
from petslice.experiments import FOLDS, GROUP, selected_input
from petslice.paths import MANIFEST_PATH, RESULTS_DIR, RUNS_ROOT
from petslice.tasks import TASKS
from petslice.training.config import RunConfig
from petslice.training.runner import build_model, predict, prediction_frame

TABLES = RESULTS_DIR / "tables"
DEFAULT_PREDS_DIR = RUNS_ROOT / GROUP / "fdg_to_psma_subsampled"
COLUMNS = ["study_id", "label", "patient_id", "score_0"]


def default_input_mode() -> str:
    try:
        return selected_input("lesion_fdg")
    except FileNotFoundError:
        return "mip"


def prediction_path(preds_dir: Path, fraction: float, fold: int) -> Path:
    return preds_dir / f"frac{fraction:g}_fold{fold}.parquet"


def existing_full_prediction(method: str, fold: int) -> Path:
    return RUNS_ROOT / GROUP / "fdg_to_psma" / method / f"fold{fold}" / "predictions.parquet"


def score_fraction(
    fraction: float,
    mode: str,
    cohort: pd.DataFrame,
    preds_dir: Path,
    num_workers: int,
    device: str,
) -> list[pd.DataFrame]:
    source = TASKS["lesion_fdg"]
    preds_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for fold in FOLDS:
        config = RunConfig(
            group=GROUP,
            task="lesion_fdg",
            input_mode=mode,
            fold=fold,
            train_fraction=fraction,
        )
        out_path = prediction_path(preds_dir, fraction, fold)
        if not out_path.exists():
            # For frac=1.0, reuse predictions saved by scripts/score_external.py when available.
            full_path = existing_full_prediction(config.method, fold)
            if fraction >= 1.0 and full_path.exists():
                frame = pd.read_parquet(full_path)
                frame.to_parquet(out_path)
                print(
                    f"frac={fraction:g} fold={fold}: reused existing fdg_to_psma predictions",
                    flush=True,
                )
            else:
                ckpt = config.run_dir / "best.pt"
                metrics_path = config.run_dir / "metrics.json"
                if not ckpt.exists() or not metrics_path.exists():
                    raise FileNotFoundError(
                        f"Missing trained E4 checkpoint for frac={fraction:g}, fold={fold}: {ckpt}"
                    )
                model = build_model(config, source).to(device)
                model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
                threshold = json.loads(metrics_path.read_text())["threshold"]
                result = predict(model, cohort, replace(config, num_workers=num_workers), device)
                frame = prediction_frame(result, "external", threshold)
                frame.to_parquet(out_path)
                print(
                    f"frac={fraction:g} fold={fold}: scored {len(frame)} PSMA studies",
                    flush=True,
                )
        frames.append(pd.read_parquet(out_path))
    return frames


def mean_n_train(fraction: float, mode: str) -> float | None:
    counts = []
    for fold in FOLDS:
        config = RunConfig(
            group=GROUP,
            task="lesion_fdg",
            input_mode=mode,
            fold=fold,
            train_fraction=fraction,
        )
        metrics_path = config.run_dir / "metrics.json"
        if metrics_path.exists():
            data = json.loads(metrics_path.read_text())
            if "n_train" in data:
                counts.append(data["n_train"])
    return float(np.mean(counts)) if counts else None


def load_reference_psma(method: str) -> pd.DataFrame:
    path = RESULTS_DIR / "predictions" / f"lesion_psma__{method}.parquet"
    frame = pd.read_parquet(path)
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"]
    return frame[COLUMNS].sort_values("study_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.1, 0.25, 0.5, 1.0],
        help="FDG training fractions to evaluate on PSMA (default: 0.1 0.25 0.5 1.0).",
    )
    parser.add_argument(
        "--input-mode",
        default=None,
        help="Override lesion_fdg input mode (default: validated input or mip).",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip GPU inference and compute CSV tables from cached predictions in --preds-dir.",
    )
    parser.add_argument(
        "--preds-dir",
        type=Path,
        default=DEFAULT_PREDS_DIR,
        help="Directory for cached per-fold PSMA prediction parquets.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=TABLES,
        help="Directory for output CSV tables (default: results/tables).",
    )
    args = parser.parse_args()

    mode = args.input_mode or default_input_mode()
    manifest = pd.read_csv(MANIFEST_PATH)
    cohort = TASKS["lesion_psma"].select(manifest)
    patient_map = manifest[["study_id", "patient_id"]]

    within_psma = load_reference_psma("dinov3__mip__lora")
    ref_uptake = load_reference_psma("reference_uptake")

    ensembles: dict[float, pd.DataFrame] = {}
    summary_rows = []
    single_rows = []
    paired_rows = []

    for frac in args.fractions:
        print(f"\n=== Evaluating FDG fraction {frac:g} -> PSMA ===", flush=True)
        if args.eval_only:
            raw_frames = [
                pd.read_parquet(prediction_path(args.preds_dir, frac, fold)) for fold in FOLDS
            ]
        else:
            raw_frames = score_fraction(
                frac, mode, cohort, args.preds_dir, args.num_workers, args.device
            )

        singles = [
            f.merge(patient_map, on="study_id", validate="one_to_one")
            .sort_values("study_id")
            .reset_index(drop=True)
            for f in raw_frames
        ]
        scores = np.mean([f["score_0"].to_numpy() for f in singles], axis=0)
        votes = np.mean([f["prediction"].to_numpy() for f in singles], axis=0)
        ensemble = singles[0].copy()
        ensemble["score_0"] = scores
        ensemble["prediction"] = (votes >= 0.5).astype(int)
        ensembles[frac] = ensemble

        print(
            f"  computing bootstrap for ensemble and 5 single folds (frac={frac:g})...",
            flush=True,
        )
        ens_summary = bootstrap_summary(ensemble)
        fold_aurocs = []
        n_sig_above_within = 0
        for fold, frame in zip(FOLDS, singles, strict=True):
            summary = bootstrap_summary(frame[[*COLUMNS, "prediction"]])
            diff_within = paired_auroc_difference(frame[COLUMNS], within_psma)
            fold_aurocs.append(summary["auroc"])
            if diff_within["low"] > 0:
                n_sig_above_within += 1
            single_rows.append(
                {
                    "fraction": frac,
                    "fold": fold,
                    "auroc": summary["auroc"],
                    "auroc_low": summary["auroc_low"],
                    "auroc_high": summary["auroc_high"],
                    "balanced_accuracy": summary["balanced_accuracy"],
                    "diff_vs_within_psma": diff_within["difference"],
                    "diff_low": diff_within["low"],
                    "diff_high": diff_within["high"],
                    "p_value": diff_within["p_value"],
                }
            )

        summary_rows.append(
            {
                "fraction": frac,
                "source_method": (
                    f"dinov3__{mode}__lora"
                    if frac >= 1.0
                    else f"dinov3__{mode}__lora__frac{frac:g}"
                ),
                "mean_n_train_fdg": mean_n_train(frac, mode),
                "ensemble_auroc": ens_summary["auroc"],
                "auroc_low": ens_summary["auroc_low"],
                "auroc_high": ens_summary["auroc_high"],
                "balanced_accuracy": ens_summary["balanced_accuracy"],
                "single_fold_mean_auroc": float(np.mean(fold_aurocs)),
                "single_fold_sd": float(np.std(fold_aurocs, ddof=1)),
                "single_fold_min": float(np.min(fold_aurocs)),
                "single_fold_max": float(np.max(fold_aurocs)),
                "folds_ci_above_within_psma": n_sig_above_within,
            }
        )

        for ref_name, ref_frame in (("within_psma", within_psma), ("reference_uptake", ref_uptake)):
            res = paired_auroc_difference(ensemble[COLUMNS], ref_frame)
            paired_rows.append(
                {
                    "comparison": f"fdg_frac{frac:g} - {ref_name}",
                    "fraction": frac,
                    "reference": ref_name,
                    **res,
                }
            )

    if 1.0 in ensembles:
        for frac in args.fractions:
            if frac >= 1.0:
                continue
            res = paired_auroc_difference(ensembles[frac][COLUMNS], ensembles[1.0][COLUMNS])
            paired_rows.append(
                {
                    "comparison": f"fdg_frac{frac:g} - fdg_frac1",
                    "fraction": frac,
                    "reference": "fdg_frac1",
                    **res,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    single_df = pd.DataFrame(single_rows)
    paired_df = pd.DataFrame(paired_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "external_psma_subsampled_summary.csv"
    single_path = args.out_dir / "external_psma_subsampled_single.csv"
    paired_path = args.out_dir / "external_psma_subsampled_paired.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.4f")
    single_df.to_csv(single_path, index=False, float_format="%.4f")
    paired_df.to_csv(paired_path, index=False, float_format="%.4f")

    print(summary_df.to_string(index=False))
    print()
    print(paired_df.to_string(index=False))
    print(f"\nwrote {summary_path}\nwrote {single_path}\nwrote {paired_path}", flush=True)


if __name__ == "__main__":
    main()
