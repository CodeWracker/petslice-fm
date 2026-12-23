#!/usr/bin/env python
"""Exploratory 3D FM adaptation: fine-tune nnFoundationViT (Primus-X) with LoRA on FDG tasks.

Injects LoRA (r=8, alpha=16) into attention linear projections across all 40 EVA blocks (~2.7M
trainable parameters) plus TokenHead (LayerNorm + AttentionPool + Linear) on the same five
patient-grouped folds and AnyMC3D optimization settings (focal loss, AdamW, cosine decay,
gradient accumulation batch_size=2). Post-hoc FDG runs in the paper used `--patience 5`.

Writes checkpoints, histories, metrics, and per-fold predictions under
`--out-root` (default: `RUNS_ROOT/study_extra/nnfoundation_lora/<task>/fold<k>/`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

from petslice.data.manifest import study_key
from petslice.evaluation.metrics import auroc, classification_metrics, youden_threshold
from petslice.models.lora import inject_lora
from petslice.models.nnfoundation_tokens import PATCH, build_model, crops
from petslice.paths import MANIFEST_PATH, PROCESSED_DIR, RUNS_ROOT
from petslice.tasks import TASKS, split_cohort
from petslice.training.losses import focal_loss
from petslice.training.runner import (
    prediction_frame,
    restore_history,
    save_checkpoint,
    seed_everything,
    squeeze,
    to_scores,
)
from petslice.training.tokens import TokenHead


class RawVolumeDataset(Dataset):
    """Loads cached int16 CT and float16 PET volumes asynchronously in DataLoader workers."""

    def __init__(self, frame: pd.DataFrame):
        self.study_ids = frame["study_id"].tolist()
        self.labels = frame["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.study_ids)

    def __getitem__(self, index: int) -> dict:
        study_id = self.study_ids[index]
        folder = PROCESSED_DIR / study_key(study_id)
        ct = np.load(folder / "ct.npy")
        pet = np.load(folder / "pet.npy")
        return {
            "study_id": study_id,
            "label": self.labels[index],
            "ct": torch.from_numpy(ct),
            "pet": torch.from_numpy(pet),
        }


def find_eva_attn_linears(backbone: nn.Module) -> set[str]:
    targets = {
        name
        for name, mod in backbone.named_modules()
        if name.startswith("eva.")
        and (".attn." in name or ".self_attn." in name)
        and isinstance(mod, nn.Linear)
    }
    if not targets:
        raise RuntimeError(
            "No attention nn.Linear modules found under `eva.` in nnFoundationViT. "
            "Inspect `backbone.named_modules()` to update target matching."
        )
    return targets


def enable_eva_checkpointing(backbone: nn.Module) -> str:
    eva = getattr(backbone, "eva", None)
    if eva is None:
        return "none (no .eva attribute)"
    import dynamic_network_architectures.building_blocks.eva as dna_eva
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    def _ckpt_non_reentrant(fn, *a, **kw):
        return _torch_checkpoint(fn, *a, use_reentrant=False, **kw)

    dna_eva.checkpoint = _ckpt_non_reentrant

    if hasattr(eva, "set_grad_checkpointing"):
        eva.set_grad_checkpointing(True)
        return "eva.set_grad_checkpointing(True) [use_reentrant=False]"
    if hasattr(eva, "grad_checkpointing"):
        eva.grad_checkpointing = True
        return "eva.grad_checkpointing = True [use_reentrant=False]"
    return "unavailable (check dynamic_network_architectures version)"


def set_eva_grad_mode(backbone: nn.Module, enable: bool) -> None:
    """Keep norms/dropouts in eval mode and enable checkpointing only during grad passes."""
    backbone.eval()
    if hasattr(backbone, "eva"):
        if hasattr(backbone.eva, "set_grad_checkpointing"):
            backbone.eva.set_grad_checkpointing(enable)
        elif hasattr(backbone.eva, "grad_checkpointing"):
            backbone.eva.grad_checkpointing = enable
        if enable:
            backbone.eva.training = True
            for mod in backbone.eva.modules():
                cls_name = mod.__class__.__name__.lower()
                if (
                    isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
                    or "droppath" in cls_name
                ):
                    mod.eval()
                if isinstance(
                    mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm3d)
                ):
                    mod.eval()


def zscore_gpu(volume: torch.Tensor) -> torch.Tensor:
    v = volume.float()
    return (v - v.mean()) / v.std().clamp_min(1e-6)


def prepare_study_crops_gpu(
    ct_raw: torch.Tensor,
    pet_raw: torch.Tensor,
    device: str,
    training: bool,
    augment: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    ct = zscore_gpu(ct_raw.to(device, non_blocking=True))
    pet = zscore_gpu(pet_raw.to(device, non_blocking=True))
    if training and augment:
        if torch.rand(1, device=device).item() < 0.5:
            ct = torch.flip(ct, dims=[2])
            pet = torch.flip(pet, dims=[2])
        if torch.rand(1, device=device).item() < 0.5:
            ct = torch.flip(ct, dims=[1])
            pet = torch.flip(pet, dims=[1])
        if torch.rand(1, device=device).item() < 0.25:
            sigma = float(torch.empty(1, device=device).uniform_(0.0, 0.05).item())
            ct = ct + sigma * torch.randn_like(ct)
            pet = pet + sigma * torch.randn_like(pet)
    return crops(ct), crops(pet)


@torch.no_grad()
def encode_batch_nograd(backbone: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = backbone.down_projection(batch)
        tokens = rearrange(tokens, "b c w h d -> b (w h d) c")
        tokens, _ = backbone.eva(tokens)
    return tokens.float().mean(dim=1)


def encode_batch_with_grad(backbone: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            tokens = backbone.down_projection(batch)
            tokens = rearrange(tokens, "b c w h d -> b (w h d) c")
        # Require grad on EVA input so gradient checkpointing always propagates into LoRA weights.
        tokens = tokens.detach().requires_grad_(True)
        tokens, _ = backbone.eva(tokens)
    return tokens.float().mean(dim=1)


def forward_backward_study_singlepass(
    backbone: nn.Module,
    head: TokenHead,
    ct_crops: torch.Tensor,
    pet_crops: torch.Tensor,
    label: int,
    accum_steps: int,
    crop_batch_size: int,
    focal_gamma: float,
    focal_alpha: float,
    device: str,
) -> float:
    """Single-pass batched forward+backward with gradient checkpointing."""
    n_crops = len(ct_crops)
    assert n_crops == len(pet_crops), (len(ct_crops), len(pet_crops))

    set_eva_grad_mode(backbone, enable=True)
    head.train()
    all_crops = torch.cat([ct_crops, pet_crops], dim=0)
    feats = [
        encode_batch_with_grad(backbone, chunk)
        for chunk in all_crops.split(crop_batch_size, dim=0)
    ]
    all_feats = torch.cat(feats, dim=0)
    ct_feats, pet_feats = all_feats[:n_crops], all_feats[n_crops:]
    study_tokens = torch.cat([ct_feats, pet_feats], dim=-1).unsqueeze(0)
    mask = torch.ones((1, n_crops), dtype=torch.bool, device=device)
    target = torch.tensor([label], dtype=torch.long, device=device)
    logits = head(study_tokens, mask)
    loss = focal_loss(logits.float(), target, gamma=focal_gamma, alpha=focal_alpha)
    (loss / accum_steps).backward()
    return float(loss.item())


@torch.inference_mode()
def evaluate_cohort(
    backbone: nn.Module,
    head: TokenHead,
    frame: pd.DataFrame,
    crop_batch_size: int,
    num_workers: int,
    device: str,
) -> dict:
    set_eva_grad_mode(backbone, enable=False)
    head.eval()
    loader = DataLoader(
        RawVolumeDataset(frame),
        batch_size=1,
        shuffle=False,
        num_workers=min(num_workers, 2),
        pin_memory=True,
        prefetch_factor=1 if num_workers > 0 else None,
    )
    scores, labels, studies = [], [], []
    for batch in loader:
        ct_c, pet_c = prepare_study_crops_gpu(
            batch["ct"][0], batch["pet"][0], device, training=False, augment=False
        )
        n_crops = len(ct_c)
        all_crops = torch.cat([ct_c, pet_c], dim=0)
        feats = [
            encode_batch_nograd(backbone, chunk)
            for chunk in all_crops.split(crop_batch_size, dim=0)
        ]
        all_feats = torch.cat(feats, dim=0)
        study_tokens = torch.cat([all_feats[:n_crops], all_feats[n_crops:]], dim=-1).unsqueeze(0)
        mask = torch.ones((1, n_crops), dtype=torch.bool, device=device)
        logits = head(study_tokens, mask)
        scores.append(to_scores(logits.float())[0].cpu().numpy())
        labels.append(int(batch["label"][0]))
        studies.append(batch["study_id"][0])
    return {
        "study_id": studies,
        "label": np.asarray(labels),
        "scores": np.stack(scores),
    }


def trainable_state(backbone: nn.Module, head: TokenHead) -> dict:
    lora_names = {n for n, p in backbone.named_parameters() if p.requires_grad}
    return {
        "backbone_lora": {k: v.cpu() for k, v in backbone.state_dict().items() if k in lora_names},
        "head": {k: v.cpu() for k, v in head.state_dict().items()},
    }


def load_trainable_state(backbone: nn.Module, head: TokenHead, state: dict) -> None:
    backbone.load_state_dict(state["backbone_lora"], strict=False)
    head.load_state_dict(state["head"], strict=True)


def run_smoke_test(args: argparse.Namespace) -> None:
    device = args.device
    print("=== nnFoundationViT + LoRA smoke test (single-pass) ===", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    backbone = build_model(device=device)
    targets = find_eva_attn_linears(backbone)
    wrapped = inject_lora(backbone, lambda name: name in targets, args.lora_rank, args.lora_alpha)
    backbone.to(device)
    ckpt_mode = enable_eva_checkpointing(backbone)

    embed_dim = 1056
    head = TokenHead(embed_dim * 2, n_outputs=TASKS[args.task].n_outputs).to(device)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    print(f"Wrapped {len(wrapped)} LoRA layers (sample: {wrapped[:4]})", flush=True)
    print(f"Gradient checkpointing: {ckpt_mode}", flush=True)
    print(
        f"Trainable params: total={sum(p.numel() for p in lora_params + head_params):,} "
        f"(LoRA={sum(p.numel() for p in lora_params):,}, "
        f"Head={sum(p.numel() for p in head_params):,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head, "weight_decay": args.wd_head},
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.wd_lora},
        ]
    )
    step_sec = 0.0
    for step_i in range(2):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        t_step = time.time()
        ct_dummy = torch.randn((2, 1, PATCH, PATCH, PATCH), device=device)
        pet_dummy = torch.randn((2, 1, PATCH, PATCH, PATCH), device=device)
        loss_val = forward_backward_study_singlepass(
            backbone,
            head,
            ct_dummy,
            pet_dummy,
            label=0,
            accum_steps=1,
            crop_batch_size=args.crop_batch_size,
            focal_gamma=args.focal_gamma,
            focal_alpha=args.focal_alpha,
            device=device,
        )
        lora_grad_norm = sum(
            float(p.grad.detach().abs().sum().item()) for p in lora_params if p.grad is not None
        )
        head_grad_norm = sum(
            float(p.grad.detach().abs().sum().item()) for p in head_params if p.grad is not None
        )
        assert lora_grad_norm > 0, "LoRA gradients are zero!"
        assert head_grad_norm > 0, "Head gradients are zero!"
        optimizer.step()
        torch.cuda.synchronize(device)
        step_sec = time.time() - t_step
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        tag = "warmup" if step_i == 0 else "timed "
        print(
            f"[{tag}] 1 study (2 crops x 2 streams, crop_bs={args.crop_batch_size}): "
            f"{step_sec:.2f}s | loss={loss_val:.4f} | lora_grad_L1={lora_grad_norm:.4f} | "
            f"peak_VRAM={peak_gb:.2f} GB",
            flush=True,
        )
    print(
        f"Smoke test PASSED in {time.time() - t0:.1f}s "
        f"(est. 710 studies/epoch ~ {710 * step_sec / 60:.1f} min)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--batch-size", type=int, default=2, help="Studies per optimizer step.")
    parser.add_argument(
        "--crop-batch-size",
        type=int,
        default=4,
        help="Crops encoded in parallel per forward pass (lower to 2 if VRAM is tight).",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--wd-lora", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--wd-head", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=RUNS_ROOT / "study_extra" / "nnfoundation_lora",
        help="Root directory for checkpoints and per-fold predictions.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic forward+backward step to verify VRAM, speed and LoRA gradients.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    run_dir = args.out_root / args.task / f"fold{args.fold}"
    if (run_dir / "metrics.json").exists():
        print(f"Already finished: {run_dir / 'metrics.json'}", flush=True)
        print((run_dir / "metrics.json").read_text(), flush=True)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed + args.fold)
    torch.cuda.reset_peak_memory_stats(args.device)

    task = TASKS[args.task]
    cohort = task.select(pd.read_csv(MANIFEST_PATH))
    train_df, val_df, test_df = split_cohort(cohort, args.fold)
    train_df = train_df.reset_index(drop=True)

    backbone = build_model(device=args.device)
    targets = find_eva_attn_linears(backbone)
    wrapped = inject_lora(backbone, lambda name: name in targets, args.lora_rank, args.lora_alpha)
    backbone.to(args.device)
    ckpt_mode = enable_eva_checkpointing(backbone)

    embed_dim = 1056
    head = TokenHead(embed_dim * 2, n_outputs=task.n_outputs).to(args.device)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    n_trainable = sum(p.numel() for p in lora_params + head_params)

    config_record = {
        "task": args.task,
        "fold": args.fold,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "batch_size": args.batch_size,
        "crop_batch_size": args.crop_batch_size,
        "num_workers": args.num_workers,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "lr_lora": args.lr_lora,
        "wd_lora": args.wd_lora,
        "lr_head": args.lr_head,
        "wd_head": args.wd_head,
        "focal_gamma": args.focal_gamma,
        "focal_alpha": args.focal_alpha,
        "seed": args.seed,
        "augment": not args.no_augment,
        "wrapped_layers": len(wrapped),
        "checkpointing": ckpt_mode,
        "trainable_parameters": n_trainable,
    }
    (run_dir / "config.json").write_text(json.dumps(config_record, indent=2))
    print(json.dumps(config_record, indent=2), flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head, "weight_decay": args.wd_head},
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.wd_lora},
        ]
    )
    steps_per_epoch = len(train_df) // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.max_epochs * steps_per_epoch)
    )

    train_loader = DataLoader(
        RawVolumeDataset(train_df),
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=1 if args.num_workers > 0 else None,
        generator=torch.Generator().manual_seed(args.seed + args.fold),
    )

    best_auroc, best_epoch, best_state = -1.0, -1, None
    elapsed, first_epoch = 0.0, 0
    checkpoint_path = run_dir / "last.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=args.device)
        load_trainable_state(backbone, head, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng"].cpu())
        best_auroc, best_epoch = checkpoint["best_auroc"], checkpoint["best_epoch"]
        best_state = torch.load(run_dir / "best.pt", map_location="cpu")
        elapsed, first_epoch = checkpoint["elapsed"], checkpoint["epoch"] + 1
        print(
            f"Resuming from epoch {first_epoch} "
            f"(best_auroc={best_auroc:.4f} at epoch {best_epoch})",
            flush=True,
        )

    previous = restore_history(run_dir / "history.jsonl", first_epoch)
    started = time.time() - elapsed
    history = (run_dir / "history.jsonl").open("w")
    history.writelines(previous)
    history.flush()

    usable = (len(train_df) // args.batch_size) * args.batch_size
    epochs_run = first_epoch
    for epoch in range(first_epoch, args.max_epochs):
        if best_epoch >= 0 and epoch - 1 - best_epoch >= args.patience:
            break
        losses = []
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            if step_idx > usable:
                break
            ct_c, pet_c = prepare_study_crops_gpu(
                batch["ct"][0],
                batch["pet"][0],
                args.device,
                training=True,
                augment=not args.no_augment,
            )
            loss_val = forward_backward_study_singlepass(
                backbone,
                head,
                ct_c,
                pet_c,
                label=int(batch["label"][0]),
                accum_steps=args.batch_size,
                crop_batch_size=args.crop_batch_size,
                focal_gamma=args.focal_gamma,
                focal_alpha=args.focal_alpha,
                device=args.device,
            )
            losses.append(loss_val)
            if step_idx % args.batch_size == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step_idx % 25 == 0 or step_idx == usable:
                ep_elapsed = time.time() - ep_t0
                sec_per = ep_elapsed / step_idx
                eta_min = (usable - step_idx) * sec_per / 60.0
                vram_gb = torch.cuda.max_memory_allocated(args.device) / 1e9
                print(
                    f"  [ep {epoch} | {step_idx:3d}/{usable} | {sec_per:.2f}s/study | "
                    f"ETA {eta_min:.1f}m | loss={np.mean(losses[-25:]):.4f} | "
                    f"VRAM={vram_gb:.1f}GB]",
                    flush=True,
                )

        torch.cuda.empty_cache()
        val_result = evaluate_cohort(
            backbone, head, val_df, args.crop_batch_size, args.num_workers, args.device
        )
        val_auroc = auroc(val_result["label"], squeeze(val_result["scores"]))
        if not np.isfinite(val_auroc):
            raise ValueError("Validation AUROC is undefined")
        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_auroc": float(val_auroc),
            "seconds": time.time() - started,
            "peak_gpu_gb": torch.cuda.max_memory_allocated(args.device) / 1e9,
        }
        history.write(json.dumps(record) + "\n")
        history.flush()
        print(record, flush=True)

        if val_auroc > best_auroc:
            best_auroc, best_epoch = float(val_auroc), epoch
            best_state = trainable_state(backbone, head)
            save_checkpoint(run_dir / "best.pt", best_state)

        epochs_run = epoch + 1
        save_checkpoint(
            checkpoint_path,
            {
                "model": trainable_state(backbone, head),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(),
                "epoch": epoch,
                "best_auroc": best_auroc,
                "best_epoch": best_epoch,
                "elapsed": time.time() - started,
            },
        )
    history.close()
    train_seconds = time.time() - started

    load_trainable_state(backbone, head, best_state)
    val_result = evaluate_cohort(
        backbone, head, val_df, args.crop_batch_size, args.num_workers, args.device
    )
    val_labels, val_scores = val_result["label"], squeeze(val_result["scores"])
    threshold = youden_threshold(val_labels, val_scores) if val_scores.ndim == 1 else None
    test_result = evaluate_cohort(
        backbone, head, test_df, args.crop_batch_size, args.num_workers, args.device
    )

    frames = [
        prediction_frame(val_result, "val", threshold),
        prediction_frame(test_result, "test", threshold),
    ]
    pd.concat(frames).to_parquet(run_dir / "predictions.parquet")

    metrics = {
        "test": classification_metrics(
            test_result["label"], squeeze(test_result["scores"]), threshold
        ),
        "val_auroc": best_auroc,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "threshold": threshold,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "trainable_parameters": n_trainable,
        "train_seconds": train_seconds,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(args.device),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    checkpoint_path.unlink(missing_ok=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
