#!/usr/bin/env python
"""Exploratory 3D FM adaptation: pool five folds of nnFoundationViT + LoRA and compare against
the pre-specified 2D recipe, frozen nnFoundationViT, and 3D ResNet-18.

Reads finished folds under `--runs-root` (default: `RUNS_ROOT/study_extra/nnfoundation_lora/`),
saves pooled out-of-fold test predictions under `--preds-out-dir`
(default: `results/predictions/`), and writes `nnfoundation_lora_summary.csv` and
`nnfoundation_lora_paired.csv` to `--out-dir` (default: `results/tables/`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from petslice.evaluation.decisions import transfer_holds
from petslice.evaluation.metrics import bootstrap_summary, paired_auroc_difference
from petslice.experiments import FOLDS, TASK_NAMES
from petslice.paths import MANIFEST_PATH, RESULTS_DIR, RUNS_ROOT

TABLES = RESULTS_DIR / "tables"
PUBLISHED_PREDS = RESULTS_DIR / "predictions"

RECIPE_BY_TASK = {
    "diagnosis": "dinov3__late__lora",
    "lesion_fdg": "dinov3__mip__lora",
    "lesion_psma": "dinov3__mip__lora",
}


def score_cols(frame: pd.DataFrame) -> list[str]:
    return sorted(c for c in frame.columns if c.startswith("score_"))


def load_pooled_lora(task: str, runs_root: Path, manifest: pd.DataFrame) -> pd.DataFrame | None:
    frames = []
    for fold in FOLDS:
        path = runs_root / task / f"fold{fold}" / "predictions.parquet"
        if not path.exists():
            return None
        frame = pd.read_parquet(path)
        frames.append(frame[frame["split"] == "test"].assign(fold=fold))
    pooled = pd.concat(frames, ignore_index=True)
    return pooled.merge(manifest[["study_id", "patient_id"]], on="study_id", validate="many_to_one")


def load_cost(task: str, runs_root: Path) -> dict:
    rows = []
    for fold in FOLDS:
        path = runs_root / task / f"fold{fold}" / "metrics.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    if not rows:
        return {}
    return {
        "trainable_parameters": rows[0].get("trainable_parameters"),
        "gpu_hours_per_fold": float(np.mean([r.get("train_seconds", 0) for r in rows]) / 3600),
        "peak_gpu_gb": float(np.mean([r.get("peak_gpu_bytes", 0) for r in rows]) / 1e9),
        "val_auroc": float(np.mean([r["val_auroc"] for r in rows])),
        "mean_epochs": float(np.mean([r.get("epochs_run", 0) for r in rows])),
    }


def load_published(task: str, method: str) -> pd.DataFrame:
    path = PUBLISHED_PREDS / f"{task}__{method}.parquet"
    frame = pd.read_parquet(path)
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=RUNS_ROOT / "study_extra" / "nnfoundation_lora",
        help="Root directory of finished nnFoundationViT + LoRA fold runs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=TABLES,
        help="Directory for output CSV tables (default: results/tables).",
    )
    parser.add_argument(
        "--preds-out-dir",
        type=Path,
        default=PUBLISHED_PREDS,
        help="Directory for pooled out-of-fold prediction parquets (default: results/predictions).",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preds_out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    summary_rows = []
    paired_rows = []

    for task in TASK_NAMES:
        pooled = load_pooled_lora(task, args.runs_root, manifest)
        if pooled is None:
            print(f"[{task}] incomplete folds under {args.runs_root / task}; skipping.")
            continue

        pooled.to_parquet(args.preds_out_dir / f"{task}__nnfoundation__crops__lora.parquet")
        cost = load_cost(task, args.runs_root)
        summary = bootstrap_summary(pooled)
        summary_rows.append(
            {
                "task": task,
                "method": "nnfoundation__crops__lora",
                "n_studies": len(pooled),
                **summary,
                **cost,
            }
        )

        cols = ["study_id", "label", "patient_id", *score_cols(pooled)]
        recipe_name = RECIPE_BY_TASK[task]
        recipe_df = load_published(task, recipe_name)
        frozen_df = load_published(task, "nnfoundation__tokens__frozen")
        resnet_df = load_published(task, "resnet3d__volume__none")

        # 1) 2D recipe - nnFoundationViT + LoRA (transfer rule L95 >= -0.02).
        res_recipe = paired_auroc_difference(recipe_df[cols], pooled[cols])
        paired_rows.append(
            {
                "task": task,
                "comparison": f"{recipe_name} - nnfoundation__crops__lora",
                "first": recipe_name,
                "second": "nnfoundation__crops__lora",
                **res_recipe,
                "eq8_transfer_holds": transfer_holds(res_recipe["low"]),
            }
        )

        # 2) nnFoundationViT + LoRA - frozen nnFoundationViT.
        res_gain = paired_auroc_difference(pooled[cols], frozen_df[cols])
        paired_rows.append(
            {
                "task": task,
                "comparison": "nnfoundation__crops__lora - nnfoundation__tokens__frozen",
                "first": "nnfoundation__crops__lora",
                "second": "nnfoundation__tokens__frozen",
                **res_gain,
                "eq8_transfer_holds": None,
            }
        )

        # 3) nnFoundationViT + LoRA - 3D ResNet-18.
        res_resnet = paired_auroc_difference(pooled[cols], resnet_df[cols])
        paired_rows.append(
            {
                "task": task,
                "comparison": "nnfoundation__crops__lora - resnet3d__volume__none",
                "first": "nnfoundation__crops__lora",
                "second": "resnet3d__volume__none",
                **res_resnet,
                "eq8_transfer_holds": None,
            }
        )

    if not summary_rows:
        raise SystemExit(f"No completed 5-fold tasks found under {args.runs_root}")

    summary_df = pd.DataFrame(summary_rows)
    paired_df = pd.DataFrame(paired_rows)
    summary_path = args.out_dir / "nnfoundation_lora_summary.csv"
    paired_path = args.out_dir / "nnfoundation_lora_paired.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.4f")
    paired_df.to_csv(paired_path, index=False, float_format="%.4f")

    print(summary_df.to_string(index=False))
    print()
    print(paired_df.to_string(index=False))
    print(f"\nwrote {summary_path}\nwrote {paired_path}")


if __name__ == "__main__":
    main()
