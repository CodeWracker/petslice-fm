# Analysis plan

Written before any model was trained on the full cohorts. Changes made after that point are logged
in the amendments section at the end, with their reason.

## Cohorts and tasks

| Task | Cohort | Target |
| --- | --- | --- |
| `diagnosis` | autoPET FDG, 1014 studies, 900 patients | negative, melanoma, lymphoma, lung cancer |
| `lesion_fdg` | autoPET FDG | any annotated lesion in the mask |
| `lesion_psma` | autoPET PSMA, 597 studies, 378 patients | any annotated lesion in the mask |

## Splits

Five outer folds per tracer, grouped by patient and committed in `manifests/studies.csv`. The FDG
tasks share folds. For test fold `k`, validation is `fold != k and val_bucket == k`. The test fold
is used only once, after the best epoch is selected on validation AUROC. The autoPET
`splits_final.json` is not used: nothing in its documentation guarantees patient-level grouping.

## Metrics

AUROC (macro one-vs-rest for `diagnosis`) is primary. Balanced accuracy and macro F1 are secondary.
Binary decisions use the Youden threshold of the validation split; `diagnosis` uses argmax.
Out-of-fold test predictions are pooled, and 95% intervals come from 2000 patient-level bootstrap
resamples, so repeated studies of a patient stay together. Method differences use the same bootstrap,
paired by study.

## Hypotheses and decision rules

**H1, transfer.** The recipe transfers if the lower bound of the 95% paired interval for
ΔAUROC(recipe - best 3D baseline) is at or above -0.02 on a task. The margin was fixed in advance as
a difference too small to change a clinical or modelling decision at these sample sizes. The recipe
is DINOv3 ViT-L + LoRA with the input chosen by mean validation AUROC, never by test AUROC. The best
baseline is also chosen on validation.

**H2, input.** Early fusion, late fusion and MIP are compared pairwise per task with paired
intervals; p-values from the bootstrap are Holm-corrected over the three pairs in each task.

**H3, attention.** Evaluated on lesion-positive test studies for slice inputs, on the dense
evaluation grid. `hit@k` is the fraction of studies in which any of the k slices with the highest
weight contains lesion, for k in {1, 3, 5, 10}. Chance is the exact hypergeometric expectation for
k slices drawn uniformly from each study's grid. The second measure is the within-study Spearman
correlation between weight and lesion volume per slice, summarized by its median and tested against
zero with a Wilcoxon signed-rank test over studies. H3 holds if hit@k exceeds chance with non-
overlapping 95% intervals for every k, and the median correlation is positive with p < 0.05.

## Experiments

- **E1**, main comparison: recipe vs 3D ResNet from scratch, nnU-Net-style encoder, SPECTRE and the
  open PET/CT foundation model.
- **E2**, input: early vs late vs MIP. PET-only and CT-only slices are controls that explain the
  result; they are not part of the H2 comparison.
- **E3**, backbone: DINOv3, DINOv2, MedSigLIP, MedImageInsight, RAD-DINO.
- **E4**, data efficiency: 10, 25, 50 and 100% of training patients, nested and stratified.
- **E5**, attention: H3 above, using stored weights without further training.
- **E6**, tracer shift: `lesion_fdg` models scored on all PSMA studies with their FDG thresholds,
  compared with `lesion_psma` cross-validation as the within-domain reference.

## Controls against confounding

The FDG cohort is single-scanner and melanoma studies may extend further down the body, so scan
extent or contrast use could predict the labels without any imaging signal. A logistic regression
on metadata alone (scan length, age, sex, contrast) and another on global uptake statistics are
evaluated with the same folds. They are reported next to the deep models, because a recipe AUROC
that only matches these references would not be evidence of transfer.

Pretraining leakage: the open PET/CT foundation model (arXiv 2605.21835) pretrained on 814 autoPET
FDG scans and excluded PSMA. Its FDG results are optimistic and are flagged as such; only PSMA is a
clean comparison.

## Deviations from AnyMC3D

| Item | AnyMC3D | Here | Reason |
| --- | --- | --- | --- |
| Epochs | up to 100 | up to 50, patience 10 | compute budget across the grid |
| Slices | fixed per task, e.g. 70 | 64 in training, every 2nd slice in evaluation | whole-body scans have about 300 slices |
| Optimizer | not stated | AdamW with cosine decay | common default |
| Auxiliary segmentation | optional | not used | the proposal evaluates attention without pixel supervision |
| Augmentation | nnU-Net 3D | per-study 2D affine and intensity | applied to sampled slices on GPU |

The paper's limits on the DINOv3 result also apply here: arXiv 2509.06467 reports poor DINOv3
performance on PET for segmentation with a frozen encoder, not for classification.

## Amendments

- 2026-12-23, EXPLORATORY: post-hoc adaptation of `nnFoundationViT` (`Primus-X`) on FDG (`diagnosis` and `lesion_fdg`) is added to test whether the E1 margin over frozen 3D foundation models reflects one-sided adaptation, and whether full 3D fine-tuning outperforms 3D LoRA. Both variants use the same five patient-grouped folds, focal loss, batch size 2, gradient checkpointing (`use_reentrant=False`), and early-stopping patience 5: (i) LoRA (`r=8`, `alpha=16` on all 160 EVA attention linear layers, LR `1e-4`, weight decay `1e-5`, max 50 epochs; `scripts/train_nnfoundation_lora.py`, `scripts/analyze_nnfoundation_lora.py`); and (ii) full fine-tuning of the active encoder (`down_projection` and 40 EVA blocks, ~551M parameters; unused MAE decoder `up_projection` and `mask_token` kept frozen; LR `1e-5`, weight decay `1e-4` with no decay on biases/norms, 1-epoch linear warmup + cosine decay, gradient clip `1.0`, fused AdamW, max 30 epochs; `scripts/train_nnfoundation_ft.py`, `scripts/analyze_nnfoundation_ft.py`). Neither variant was run on PSMA or under E4 subsampling. Outputs are stored under `results/tables/nnfoundation_{lora,ft}_{summary,paired}.csv` and `results/predictions/{task}__nnfoundation__crops__{lora,ft}.parquet`, without modifying pre-specified tables.
- 2026-12-16, EXPLORATORY: two follow-ups on PSMA are added after the main results. First, paired patient-level bootstrap comparisons (2000 resamples, seed 2027, Holm-corrected over the five LoRA-adapted 2D encoders per reference family) are run on the pooled `lesion_psma` predictions against the three image-blind controls, `nnfoundation__tokens__frozen`, `resnet3d__volume__none`, and `dinov3__mip__lora` (`scripts/analyze_psma_paired.py`; outputs `results/tables/psma_{summary,paired}.csv`). Second, the E4 `lesion_fdg` checkpoints trained on 10%, 25%, 50%, and 100% of patients (~71, ~172, ~352, and ~710 studies/fold) are evaluated without retraining on all 597 PSMA studies and compared pairwise against within-PSMA training (~418 studies/fold) and `reference_uptake` (`scripts/analyze_tracer_shift_subsampled.py`; outputs `results/tables/external_psma_subsampled_{summary,single,paired}.csv`).
- 2026-12-11, EXPLORATORY: a trivial slice baseline for the attention question (H3 / RQ3) is specified and is not part of the pre-specified decision rule. On the 501 lesion-positive FDG test studies stored in `results/attention/` (the evaluation grid, one slice out of two), slices are ranked by maximum SUV (`pet.npy` at the stored `position`) and by the sum of voxels with SUV > 2.5. `hit@k` for k in {1, 3, 5, 10}, the hypergeometric chance, and 95% patient-bootstrap intervals use the same 2000 resamples and seed 2027 as `attention.py`, after verifying exact reproduction of the published diagnosis `hit@1` and `hit@10`. The paired contrast is attention `hit@1` minus heuristic `hit@1`. Implemented in `scripts/analyze_rq3_heuristics.py`; outputs `results/tables/rq3_heuristic_{hits,paired_hit1}.csv`.
- 2026-11-02: nnFoundationViT (arXiv 2609.26924, released September 2026) is added as a fifth 3D reference in E1, as a frozen encoder with the same pooling and head as the other frozen references. It was added after the results of the other methods were known, at the authors' request, because it is the contemporaneous 3D foundation model closest to this setting. Its tokens come from 192^3 crops on the shared 2.5 x 2.5 x 3 mm grid with per-volume z-scoring, as in its pretraining ("noresample"), with CT and PET as separate streams. It enters the validation-based choice of $b^\star$ like the other references. The E6 ensemble is also compared with the within-PSMA recipe by the paired bootstrap, and each FDG fold model is scored on PSMA alone, to separate the ensemble effect from the tracer transfer.
- 2026-11-01: the HPV task on HECKTOR is dropped. Access requires a signed institutional agreement with no known approval time, and the submission deadline is close. The decision was made before any HECKTOR data was seen, and it does not depend on results of other tasks.
