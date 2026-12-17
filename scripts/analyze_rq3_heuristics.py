#!/usr/bin/env python
"""Exploratory RQ3 follow-up: compare learned slice attention weights against trivial PET intensity
heuristics (maximum slice SUV and summed voxels with SUV > 2.5) on the 501 lesion-positive FDG
test studies.

Uses the exact hypergeometric chance and patient-level bootstrap (2000 resamples, seed 2027) from
`petslice.evaluation.attention`. Reads published attention parquets and `attention_hits.csv` as
inputs, verifies exact reproduction of published diagnosis hit@1 and hit@10 before writing tables,
and writes `rq3_heuristic_hits.csv` and `rq3_heuristic_paired_hit1.csv` to `--out-dir`
(default: `results/tables/`).
"""

from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from petslice.data.manifest import study_key
from petslice.paths import MANIFEST_PATH, PROCESSED_DIR, RESULTS_DIR

TABLES = RESULTS_DIR / "tables"
HITS_CSV = TABLES / "attention_hits.csv"
ATTENTION = {
    "diagnosis": RESULTS_DIR / "attention" / "diagnosis__dinov3__late__lora.parquet",
    "lesion_fdg": RESULTS_DIR / "attention" / "lesion_fdg__dinov3__early__lora.parquet",
}
TOP_K = (1, 3, 5, 10)
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 2027
SUV_THRESHOLD = 2.5
# Published diagnosis point estimates, 4 d.p. as stored in attention_hits.csv.
GATE = {1: 0.8383, 10: 0.9341}


def chance_hit(n_slices: int, n_lesion: int, k: int) -> float:
    """attention.py: 1 - C(n - n_lesion, k) / C(n, k)."""
    k = min(k, n_slices)
    return 1.0 - comb(n_slices - n_lesion, k) / comb(n_slices, k)


def rank_hits(scores: np.ndarray, lesion_ml: np.ndarray) -> dict[str, float]:
    """hit@k on one study. Stable argsort: it reproduces attention_hits.csv.

    attention.py calls np.argsort(-weights) with no kind. On numpy 2.5.5 that
    default is quicksort and moves diagnosis hit@5 by one study. mergesort,
    after the slices are ordered by position, matches the published table at
    every k, including the bootstrap intervals.
    """
    has_lesion = lesion_ml > 0
    order = np.argsort(-scores, kind="mergesort")
    n_lesion = int(has_lesion.sum())
    row = {"n_slices": len(scores), "n_lesion_slices": n_lesion}
    for k in TOP_K:
        row[f"hit@{k}"] = float(has_lesion[order[:k]].any())
        row[f"chance@{k}"] = chance_hit(len(scores), n_lesion, k)
    return row


def per_study(frame: pd.DataFrame, score: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for study_id, group in frame.groupby("study_id", sort=False):
        group = group.sort_values("position")
        values = group["weight"].to_numpy() if score is None else score.loc[group.index].to_numpy()
        row = {"study_id": study_id, **rank_hits(values, group["lesion_ml"].to_numpy())}
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(studies: pd.DataFrame) -> pd.DataFrame:
    """Mean hit@k and chance. Same bootstrap as attention.summarize."""
    frame = studies.reset_index(drop=True)
    groups = {
        patient: np.asarray(index) for patient, index in frame.groupby("patient_id").indices.items()
    }
    keys = list(groups)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [
        np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        for _ in range(N_BOOTSTRAP)
    ]
    rows = []
    for k in TOP_K:
        hit = frame[f"hit@{k}"].to_numpy()
        chance = frame[f"chance@{k}"].to_numpy()
        hit_means = np.array([hit[draw].mean() for draw in draws])
        chance_means = np.array([chance[draw].mean() for draw in draws])
        rows.append(
            {
                "k": k,
                "hit": float(hit.mean()),
                "hit_low": float(np.percentile(hit_means, 2.5)),
                "hit_high": float(np.percentile(hit_means, 97.5)),
                "chance": float(chance.mean()),
                "chance_low": float(np.percentile(chance_means, 2.5)),
                "chance_high": float(np.percentile(chance_means, 97.5)),
                "n_studies": len(frame),
            }
        )
    return pd.DataFrame(rows)


def paired_hit1(attention: pd.DataFrame, heuristic: pd.DataFrame) -> dict[str, float]:
    """Mean of (attention hit@1 - heuristic hit@1), same patient bootstrap."""
    merged = attention[["study_id", "patient_id", "hit@1"]].merge(
        heuristic[["study_id", "hit@1"]], on="study_id", suffixes=("_attention", "_heuristic")
    )
    if len(merged) != len(attention):
        raise SystemExit("attention and heuristic studies differ")
    merged = merged.reset_index(drop=True)
    diff = merged["hit@1_attention"].to_numpy() - merged["hit@1_heuristic"].to_numpy()
    groups = {
        patient: np.asarray(index)
        for patient, index in merged.groupby("patient_id").indices.items()
    }
    keys = list(groups)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [
        np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        for _ in range(N_BOOTSTRAP)
    ]
    means = np.array([diff[draw].mean() for draw in draws])
    return {
        "difference": float(diff.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "n_studies": len(merged),
    }


def load_attention(path: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(path)
    studies = per_study(frame).merge(
        manifest[["study_id", "patient_id", "n_slices", "tracer", "lesion_positive"]],
        on="study_id",
        validate="one_to_one",
    )
    return frame, studies


def gate(diagnosis: pd.DataFrame) -> None:
    summary = summarize(diagnosis)
    published = pd.read_csv(HITS_CSV)
    published = published[
        (published["task"] == "diagnosis") & (published["method"] == "dinov3__late__lora")
    ]
    print("reproduced diagnosis attention (mergesort, seed 2027, 2000 resamples)")
    for row, ref in zip(
        summary.itertuples(index=False), published.itertuples(index=False), strict=True
    ):
        print(
            f"  k={row.k} hit={row.hit:.4f} csv={ref.hit:.4f} "
            f"chance={row.chance:.4f} csv={ref.chance:.4f} "
            f"hit_ci=[{row.hit_low:.4f}, {row.hit_high:.4f}] "
            f"csv=[{ref.hit_low:.4f}, {ref.hit_high:.4f}]"
        )
        if row.k in GATE and abs(row.hit - GATE[row.k]) >= 5e-5:
            raise SystemExit(f"diagnosis hit@{row.k} did not reproduce {GATE[row.k]}")
    if len(diagnosis) != 501:
        raise SystemExit(f"expected 501 studies, found {len(diagnosis)}")


def slice_scores(frame: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """SUV max and sum of SUV > 2.5 on pet.npy at each stored evaluation position."""
    scores = frame[["study_id", "position"]].copy()
    suv_max = np.empty(len(frame), dtype=np.float64)
    suv_above = np.empty(len(frame), dtype=np.float64)
    n_slices = manifest.set_index("study_id")["n_slices"]
    missing = []
    for study_id, index in frame.groupby("study_id", sort=False).groups.items():
        path = PROCESSED_DIR / study_key(study_id) / "pet.npy"
        if not path.exists():
            missing.append(study_id)
            continue
        pet = np.load(path, mmap_mode="r")
        if pet.shape[0] != int(n_slices.loc[study_id]):
            raise SystemExit(
                f"{study_id}: pet.npy axis 0 is {pet.shape[0]}, "
                f"manifest n_slices is {int(n_slices.loc[study_id])}"
            )
        positions = frame.loc[index, "position"].to_numpy()
        expected = np.arange(1, pet.shape[0], 2)
        if not np.array_equal(np.sort(positions), expected):
            raise SystemExit(f"{study_id}: parquet positions are not arange(1, n_slices, 2)")
        for row_index, position in zip(index, positions, strict=True):
            slab = np.asarray(pet[int(position)], dtype=np.float64)
            suv_max[frame.index.get_loc(row_index)] = slab.max()
            suv_above[frame.index.get_loc(row_index)] = slab[slab > SUV_THRESHOLD].sum()
    if missing:
        raise SystemExit(
            f"pet.npy missing for {len(missing)} of {frame['study_id'].nunique()} studies "
            f"under {PROCESSED_DIR} (first key {study_key(missing[0])})"
        )
    scores["suv_max"] = suv_max
    scores["suv_above_2_5"] = suv_above
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=TABLES,
        help="Directory for output CSV tables (default: results/tables).",
    )
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST_PATH)
    frames = {}
    studies = {}
    for name, path in ATTENTION.items():
        frames[name], studies[name] = load_attention(path, manifest)
        print(
            f"{name}: rows={len(frames[name])} "
            f"studies={studies[name]['study_id'].nunique()} path={path}"
        )
    gate(studies["diagnosis"])

    probe = PROCESSED_DIR / study_key(frames["diagnosis"]["study_id"].iloc[0]) / "pet.npy"
    print(f"cache probe: {probe} exists={probe.exists()}")
    if not probe.exists():
        print(f"no pet.npy under {PROCESSED_DIR}; heuristic table not written")
        raise SystemExit(2)

    reference = frames["diagnosis"].sort_values(["study_id", "position"])
    scores = slice_scores(reference, manifest)
    score_table = reference[["study_id", "position", "lesion_ml"]].merge(
        scores, on=["study_id", "position"], validate="one_to_one"
    )
    tables = []
    paired_rows = []
    for name in ATTENTION:
        summary = summarize(studies[name]).assign(ranking=f"attention_{name}")
        tables.append(summary)
    for column, label in (("suv_max", "suv_max"), ("suv_above_2_5", "suv_above_2.5")):
        ranked = per_study(score_table, score_table[column]).merge(
            studies["diagnosis"][["study_id", "patient_id"]], on="study_id", validate="one_to_one"
        )
        tables.append(summarize(ranked).assign(ranking=label))
        for name in ATTENTION:
            paired_rows.append(
                {"attention": name, "heuristic": label, **paired_hit1(studies[name], ranked)}
            )
    hits = pd.concat(tables, ignore_index=True)
    paired = pd.DataFrame(paired_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hits_path = args.out_dir / "rq3_heuristic_hits.csv"
    paired_path = args.out_dir / "rq3_heuristic_paired_hit1.csv"
    hits.to_csv(hits_path, index=False, float_format="%.4f")
    paired.to_csv(paired_path, index=False, float_format="%.4f")

    print(hits.to_string(index=False))
    print(paired.to_string(index=False))
    print(f"wrote {hits_path}")
    print(f"wrote {paired_path}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as error:
        print(f"failed: {error}", file=sys.stderr)
        raise
