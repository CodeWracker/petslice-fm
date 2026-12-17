#!/usr/bin/env python
"""Exploratory PSMA follow-up: paired patient-level bootstrap comparing LoRA-adapted 2D encoders
against image-blind controls, 3D references, and the pre-specified DINOv3 recipe.

Reads pooled out-of-fold predictions from `results/predictions/lesion_psma__*.parquet` and writes
`psma_summary.csv` and `psma_paired.csv` to `--out-dir` (default: `results/tables/`). Uses the
exact patient-level bootstrap draws (2000 resamples, seed 2027) and Holm correction from
`petslice.evaluation.metrics`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from petslice.evaluation.metrics import BOOTSTRAP_SEED, bootstrap_indices, holm
from petslice.paths import RESULTS_DIR

TABLES = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"

ENCODERS_2D = (
    "dinov3__mip__lora",
    "dinov2__mip__lora",
    "rad_dino__mip__lora",
    "medsiglip__mip__lora",
    "medimageinsight__mip__lora",
)
REFERENCES = (
    "reference_uptake",
    "reference_metadata",
    "reference_scan_length",
    "nnfoundation__tokens__frozen",
    "resnet3d__volume__none",
)


def load_psma(method: str) -> pd.DataFrame:
    path = PRED_DIR / f"lesion_psma__{method}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing PSMA prediction file: {path}")
    frame = pd.read_parquet(path)
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"]
    return frame.sort_values("study_id").reset_index(drop=True)


def fast_binary_bal_acc_f1(labels: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    tp = int(((labels == 1) & (pred == 1)).sum())
    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    fn = int(((labels == 1) & (pred == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    f1_pos = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2 * tn) / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return bal_acc, 0.5 * (f1_pos + f1_neg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=TABLES,
        help="Directory for output CSV tables (default: results/tables).",
    )
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_methods = (*ENCODERS_2D, *REFERENCES)
    print(f"Loading {len(all_methods)} PSMA prediction files from {PRED_DIR}...", flush=True)
    frames = {m: load_psma(m) for m in all_methods}

    ref_frame = frames[all_methods[0]]
    study_ids = ref_frame["study_id"].to_numpy()
    labels = ref_frame["label"].to_numpy()
    patients = ref_frame["patient_id"]
    for method, frame in frames.items():
        if not np.array_equal(frame["study_id"].to_numpy(), study_ids):
            raise ValueError(f"study_id mismatch for {method}")
        if not np.array_equal(frame["label"].to_numpy(), labels):
            raise ValueError(f"label mismatch for {method}")

    # Precompute the exact 2000 patient-level bootstrap draws (same RNG stream as metrics.py).
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [idx for idx in bootstrap_indices(patients, rng) if len(np.unique(labels[idx])) == 2]
    print(f"Precomputed {len(draws)} valid patient-level bootstrap draws.", flush=True)

    boot_aurocs: dict[str, np.ndarray] = {}
    point_aurocs: dict[str, float] = {}
    summary_rows = []

    for method in all_methods:
        scores = frames[method]["score_0"].to_numpy()
        preds = frames[method]["prediction"].to_numpy()

        pt_auc = float(roc_auc_score(labels, scores))
        pt_ba = float(balanced_accuracy_score(labels, preds))
        pt_f1 = float(f1_score(labels, preds, average="macro"))

        aucs = np.empty(len(draws), dtype=np.float64)
        bas = np.empty(len(draws), dtype=np.float64)
        f1s = np.empty(len(draws), dtype=np.float64)
        for i, idx in enumerate(draws):
            y_b = labels[idx]
            aucs[i] = float(roc_auc_score(y_b, scores[idx]))
            bas[i], f1s[i] = fast_binary_bal_acc_f1(y_b, preds[idx])

        boot_aurocs[method] = aucs
        point_aurocs[method] = pt_auc
        auc_lo, auc_hi = np.percentile(aucs, [2.5, 97.5])
        ba_lo, ba_hi = np.percentile(bas, [2.5, 97.5])
        f1_lo, f1_hi = np.percentile(f1s, [2.5, 97.5])
        summary_rows.append(
            {
                "method": method,
                "n_studies": len(labels),
                "auroc": pt_auc,
                "balanced_accuracy": pt_ba,
                "macro_f1": pt_f1,
                "auroc_low": float(auc_lo),
                "auroc_high": float(auc_hi),
                "balanced_accuracy_low": float(ba_lo),
                "balanced_accuracy_high": float(ba_hi),
                "macro_f1_low": float(f1_lo),
                "macro_f1_high": float(f1_hi),
            }
        )
        print(f"  {method:30s}: AUROC={pt_auc:.4f} [{auc_lo:.4f}, {auc_hi:.4f}]", flush=True)

    summary_df = pd.DataFrame(summary_rows)

    def paired(first: str, second: str) -> dict[str, float]:
        diff_pt = point_aurocs[first] - point_aurocs[second]
        diff_draws = boot_aurocs[first] - boot_aurocs[second]
        lo, hi = np.percentile(diff_draws, [2.5, 97.5])
        p_val = min(
            1.0,
            2.0 * min(float(np.mean(diff_draws <= 0)), float(np.mean(diff_draws >= 0))),
        )
        return {"difference": float(diff_pt), "low": float(lo), "high": float(hi), "p_value": p_val}

    paired_rows = []
    for ref in REFERENCES:
        group_rows = [
            {"family": f"encoders_vs_{ref}", "first": enc, "second": ref, **paired(enc, ref)}
            for enc in ENCODERS_2D
        ]
        for row, p_adj in zip(group_rows, holm([x["p_value"] for x in group_rows]), strict=True):
            paired_rows.append({**row, "p_holm": p_adj})

    enc_vs_recipe = [
        {
            "family": "encoders_vs_dinov3",
            "first": enc,
            "second": "dinov3__mip__lora",
            **paired(enc, "dinov3__mip__lora"),
        }
        for enc in ENCODERS_2D
        if enc != "dinov3__mip__lora"
    ]
    for row, p_adj in zip(enc_vs_recipe, holm([x["p_value"] for x in enc_vs_recipe]), strict=True):
        paired_rows.append({**row, "p_holm": p_adj})

    paired_df = pd.DataFrame(paired_rows)
    summary_path = args.out_dir / "psma_summary.csv"
    paired_path = args.out_dir / "psma_paired.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.4f")
    paired_df.to_csv(paired_path, index=False, float_format="%.4f")

    print(f"\nDone in {time.time() - t0:.2f}s", flush=True)
    print(paired_df.to_string(index=False))
    print(f"wrote {summary_path}\nwrote {paired_path}", flush=True)


if __name__ == "__main__":
    main()
