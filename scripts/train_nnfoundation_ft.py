#!/usr/bin/env python
"""Exploratory 3D FM adaptation: full fine-tuning of nnFoundationViT (Primus-X) on FDG tasks.

Unfreezes the full active 3D encoder (`down_projection` + all 40 EVA blocks, ~551M parameters;
unused MAE decoder `up_projection` / `mask_token` stays frozen) plus TokenHead on the same five
patient-grouped folds and focal loss, using discriminative learning rates (`lr_backbone=1e-5`,
`lr_head=1e-3`), 1-epoch linear warmup + cosine decay, gradient clipping (1.0), fused AdamW,
gradient checkpointing (`use_reentrant=False`), max 30 epochs, and patience 5.

Writes checkpoints, histories, metrics, and per-fold predictions under
`--out-root` (default: `RUNS_ROOT/study_extra/nnfoundation_ft/<task>/fold<k>/`).
"""

from __future__ import annotations

import argparse
import json
import math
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


def configure_full_ft_encoder(backbone: nn.Module) -> tuple[int, int]:
    """Unfreeze active encoder (`down_projection.` and `eva.`) and freeze unused MAE decoder."""
    active_count = 0
    frozen_count = 0
    for name, param in backbone.named_parameters():
        if name.startswith(("down_projection.", "eva.")):
            param.requires_grad = True
            active_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()
    if active_count == 0:
        raise RuntimeError(
            "No active encoder parameters found under `down_projection.` / `eva.` in "
            "nnFoundationViT."
        )
    return active_count, frozen_count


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


def build_optimizer_and_scheduler(
    backbone: nn.Module,
    head: TokenHead,
    args: argparse.Namespace,
    steps_per_epoch: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    backbone_decay, backbone_nodecay = [], []
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            backbone_nodecay.append(param)
        else:
            backbone_decay.append(param)

    head_params = list(head.parameters())
    param_groups = [
        {"params": head_params, "lr": args.lr_head, "weight_decay": args.wd_head},
        {"params": backbone_decay, "lr": args.lr_backbone, "weight_decay": args.wd_backbone},
        {"params": backbone_nodecay, "lr": args.lr_backbone, "weight_decay": 0.0},
    ]
    use_fused = args.device.startswith("cuda") and torch.cuda.is_available()
    optimizer = torch.optim.AdamW(param_groups, fused=use_fused)

    total_steps = max(1, args.max_epochs * steps_per_epoch)
    warmup_steps = max(0, int(round(args.warmup_epochs * steps_per_epoch)))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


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
        tokens = backbone.down_projection(batch)
        tokens = rearrange(tokens, "b c w h d -> b (w h d) c")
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
    """Single-pass batched forward+backward across down_projection and all 40 EVA blocks."""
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


def encoder_state(backbone: nn.Module, head: TokenHead, *, bf16: bool = False) -> dict:
    """Save only active encoder (`down_projection.` / `eva.`) + `head` to keep checkpoints small."""
    active_names = {n for n, p in backbone.named_parameters() if p.requires_grad}
    active_buffers = {
        n for n, _ in backbone.named_buffers() if n.startswith(("down_projection.", "eva."))
    }
    keep = active_names | active_buffers

    def _convert(tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.detach().cpu()
        if bf16 and out.is_floating_point():
            return out.to(torch.bfloat16)
        return out

    return {
        "backbone": {k: _convert(v) for k, v in backbone.state_dict().items() if k in keep},
        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }


def load_encoder_state(backbone: nn.Module, head: TokenHead, state: dict) -> None:
    backbone.load_state_dict(state["backbone"], strict=False)
    head.load_state_dict(state["head"], strict=True)


def run_smoke_test(args: argparse.Namespace) -> None:
    device = args.device
    print("=== nnFoundationViT full fine-tuning smoke test ===", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    backbone = build_model(device=device)
    active_params, frozen_params = configure_full_ft_encoder(backbone)
    ckpt_mode = enable_eva_checkpointing(backbone)

    embed_dim = 1056
    head = TokenHead(embed_dim * 2, n_outputs=TASKS[args.task].n_outputs).to(device)
    head_params = sum(p.numel() for p in head.parameters())
    total_trainable = active_params + head_params
    print(f"Gradient checkpointing: {ckpt_mode}", flush=True)
    print(
        f"Trainable params: total={total_trainable:,} "
        f"(Encoder={active_params:,}, Head={head_params:,} | "
        f"Frozen MAE decoder={frozen_params:,})",
        flush=True,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(backbone, head, args, steps_per_epoch=355)
    all_trainable = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())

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
        dp_grad = sum(
            float(p.grad.detach().abs().sum().item())
            for n, p in backbone.named_parameters()
            if n.startswith("down_projection.") and p.grad is not None
        )
        eva_grad = sum(
            float(p.grad.detach().abs().sum().item())
            for n, p in backbone.named_parameters()
            if n.startswith("eva.") and p.grad is not None
        )
        head_grad = sum(
            float(p.grad.detach().abs().sum().item())
            for p in head.parameters()
            if p.grad is not None
        )
        assert dp_grad > 0, "down_projection gradients are zero!"
        assert eva_grad > 0, "EVA gradients are zero!"
        assert head_grad > 0, "Head gradients are zero!"
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize(device)
        step_sec = time.time() - t_step
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        tag = "warmup" if step_i == 0 else "timed "
        print(
            f"[{tag}] 1 study (2 crops x 2 streams, crop_bs={args.crop_batch_size}): "
            f"{step_sec:.2f}s | loss={loss_val:.4f} | "
            f"grad_L1(dp={dp_grad:.2f}, eva={eva_grad:.2f}, head={head_grad:.2f}) | "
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
    parser.add_argument("--batch-size", type=int, default=2, help="Studies per optimizer step.")
    parser.add_argument(
        "--crop-batch-size",
        type=int,
        default=4,
        help="Crops encoded per GPU forward (lower to 2 if free VRAM < 45 GB).",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--wd-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--wd-head", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=RUNS_ROOT / "study_extra" / "nnfoundation_ft",
        help="Root directory for checkpoints and per-fold predictions.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic forward+backward step to verify VRAM, speed and full gradients.",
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
    active_params, frozen_params = configure_full_ft_encoder(backbone)
    ckpt_mode = enable_eva_checkpointing(backbone)

    embed_dim = 1056
    head = TokenHead(embed_dim * 2, n_outputs=task.n_outputs).to(args.device)
    head_params = sum(p.numel() for p in head.parameters())
    n_trainable = active_params + head_params

    config_record = {
        "mode": "full_finetuning",
        "task": args.task,
        "fold": args.fold,
        "batch_size": args.batch_size,
        "crop_batch_size": args.crop_batch_size,
        "num_workers": args.num_workers,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "lr_backbone": args.lr_backbone,
        "wd_backbone": args.wd_backbone,
        "lr_head": args.lr_head,
        "wd_head": args.wd_head,
        "warmup_epochs": args.warmup_epochs,
        "grad_clip": args.grad_clip,
        "focal_gamma": args.focal_gamma,
        "focal_alpha": args.focal_alpha,
        "seed": args.seed,
        "augment": not args.no_augment,
        "checkpointing": ckpt_mode,
        "trainable_parameters": n_trainable,
        "encoder_parameters": active_params,
        "head_parameters": head_params,
        "frozen_mae_decoder_parameters": frozen_params,
    }
    (run_dir / "config.json").write_text(json.dumps(config_record, indent=2))
    print(json.dumps(config_record, indent=2), flush=True)

    steps_per_epoch = len(train_df) // args.batch_size
    optimizer, scheduler = build_optimizer_and_scheduler(backbone, head, args, steps_per_epoch)
    all_trainable = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())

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

    best_auroc, best_epoch = -1.0, -1
    elapsed, first_epoch = 0.0, 0
    checkpoint_path = run_dir / "last.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        load_encoder_state(backbone, head, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng"].cpu())
        best_auroc, best_epoch = checkpoint["best_auroc"], checkpoint["best_epoch"]
        elapsed, first_epoch = checkpoint["elapsed"], checkpoint["epoch"] + 1
        del checkpoint
        torch.cuda.empty_cache()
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
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step_idx % 25 == 0 or step_idx == usable:
                ep_elapsed = time.time() - ep_t0
                sec_per = ep_elapsed / step_idx
                eta_min = (usable - step_idx) * sec_per / 60.0
                vram_gb = torch.cuda.max_memory_allocated(args.device) / 1e9
                lr_now = optimizer.param_groups[1]["lr"]
                print(
                    f"  [ep {epoch} | {step_idx:3d}/{usable} | {sec_per:.2f}s/study | "
                    f"ETA {eta_min:.1f}m | loss={np.mean(losses[-25:]):.4f} | "
                    f"lr={lr_now:.2e} | VRAM={vram_gb:.1f}GB]",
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
            save_checkpoint(run_dir / "best.pt", encoder_state(backbone, head, bf16=True))

        epochs_run = epoch + 1
        save_checkpoint(
            checkpoint_path,
            {
                "model": encoder_state(backbone, head, bf16=False),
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

    # Free optimizer memory before final test inference and load best checkpoint from disk.
    del optimizer, scheduler
    torch.cuda.empty_cache()
    best_state = torch.load(run_dir / "best.pt", map_location="cpu")
    load_encoder_state(backbone, head, best_state)
    del best_state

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
