#!/usr/bin/env python3
"""
train_ddp.py — Multi-Node / Multi-GPU DDP Training Loop for Joint_MoE_TIGER (e.g. 6 GPUs via torchrun)

Objective:
    L_tot = L_separator + lambda_cls * L_classifier
where:
    - L_separator = mean_b [ sum_{k=0..4} probs[b, k] * PIT_neg_SISDR(est_k[b], sources[b]) ]
    - L_classifier = SmoothL1Loss(pred_df0, true_df0)
"""

import argparse
import csv
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

for _v in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_NTASKS"):
    os.environ.pop(_v, None)

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr
from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset, subsample_records_stratified
from model import Joint_MoE_TIGER


def setup_distributed():
    """Initialize NCCL process group when launched via torchrun; fallback to single-GPU otherwise."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(hours=2))
    else:
        rank, local_rank, world_size = 0, 0, 1
    return rank, local_rank, world_size


def reduce_sums(values: list, device: torch.device) -> list:
    """Sum scalar accumulators across all DDP ranks."""
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def per_sample_pit_loss(pit_wrapper: PITLossWrapper, ests: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return per-utterance PIT negative SI-SDR loss of shape (B,) without averaging across the batch."""
    pw_mtx = pairwise_neg_sisdr(ests, targets)  # (B, 2, 2)
    min_loss, _ = pit_wrapper.find_best_perm(pw_mtx)  # (B,)
    return min_loss


@torch.no_grad()
def evaluate_hard_ddp(model_raw: Joint_MoE_TIGER, loader: DataLoader, pit_wrapper: PITLossWrapper, device: torch.device) -> dict:
    """Evaluate hard-routed MoE across all DDP ranks (SI-SDRi, Delta F0 MAE, and quintile accuracy)."""
    model_raw.eval()
    sum_sisdri = 0.0
    sum_mae = 0.0
    sum_correct = 0.0
    sum_samples = 0.0

    for mix, sources, true_df0, true_quintile in loader:
        mix = mix.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)
        true_df0 = true_df0.to(device, non_blocking=True)
        true_quintile = true_quintile.to(device, non_blocking=True)

        est_sources, pred_df0, _, pred_quintile = model_raw.forward_hard(mix)

        est_sisdr = -per_sample_pit_loss(pit_wrapper, est_sources, sources)  # (B,)
        mix_2ch = mix.unsqueeze(1).expand_as(sources)
        mix_sisdr = -per_sample_pit_loss(pit_wrapper, mix_2ch, sources)  # (B,)
        sisdri = est_sisdr - mix_sisdr

        sum_sisdri += sisdri.sum().item()
        sum_mae += torch.abs(pred_df0 - true_df0).sum().item()
        sum_correct += (pred_quintile == true_quintile).sum().item()
        sum_samples += mix.size(0)

    sum_sisdri, sum_mae, sum_correct, sum_samples = reduce_sums(
        [sum_sisdri, sum_mae, sum_correct, sum_samples], device
    )
    denom = max(sum_samples, 1.0)
    return {
        "sisdri": sum_sisdri / denom,
        "df0_mae": sum_mae / denom,
        "route_acc": 100.0 * sum_correct / denom,
    }


def load_pretrained_into_experts(model: Joint_MoE_TIGER, ckpt_path: Path, is_main: bool) -> None:
    """Initialize all 5 TIGER experts from a pretrained baseline TIGER checkpoint (.pth or .ckpt)."""
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = pkg.get("state_dict", pkg) if isinstance(pkg, dict) else pkg.state_dict()
    clean_sd = {
        (k[len("audio_model."):] if k.startswith("audio_model.") else k): v
        for k, v in state_dict.items()
    }
    for expert in model.experts:
        expert.load_state_dict(clean_sd, strict=True)
    if is_main:
        print(f"[Init] Loaded pretrained weights into all {len(model.experts)} experts from {ckpt_path}")


def load_pretrained_router(model: Joint_MoE_TIGER, ckpt_path: Path, is_main: bool) -> None:
    """Initialize `model.router` from a standalone pretrained DeltaF0Router checkpoint."""
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = pkg.get("state_dict", pkg) if isinstance(pkg, dict) else pkg.state_dict()
    clean_sd = {
        (k[len("router."):] if k.startswith("router.") else k): v
        for k, v in state_dict.items()
    }
    model.router.load_state_dict(clean_sd, strict=True)
    if is_main:
        print(f"[Init] Loaded pretrained router weights from {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU DDP training for Joint_MoE_TIGER")
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    parser.add_argument("--save_dir", type=str, default=str(MOE_ROOT / "checkpoints" / "moe_tiny_ddp"))
    parser.add_argument("--expert_init_ckpt", type=str, default=None, help="Optional pretrained TIGER checkpoint to initialize the experts")
    parser.add_argument("--router_init_ckpt", type=str, default=None, help="Optional pretrained DeltaF0Router checkpoint to initialize the router")
    parser.add_argument("--freeze_router", action="store_true", help="Freeze router weights and keep router in eval mode (auto-enabled if lr_router == 0)")

    parser.add_argument("--nb_experts", type=int, default=5, help="Number of MoE experts (e.g. 2 or 5)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU batch size (eff = batch_size * world_size)")
    parser.add_argument("--segment", type=float, default=3.0)
    parser.add_argument(
        "--val_crop_mode",
        type=str,
        default="active",
        choices=["active", "center", "none"],
        help="Validation crop mode: 'active', 'center', or 'none' (full signal, no crop)",
    )
    parser.add_argument(
        "--val_subsample",
        type=float,
        default=1.0,
        help="Stratified fraction in (0, 1] of validation set to evaluate each epoch",
    )
    parser.add_argument("--val_subsample_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--early_stop_patience", type=int, default=20)

    parser.add_argument("--lambda_cls", type=float, default=3.0, help="Weight on router SmoothL1 loss")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr_router", type=float, default=1e-3)
    parser.add_argument("--lr_experts", type=float, default=2e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--wandb_project", type=str, default="TIGER-MoE-Adrien")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    rank, local_rank, world_size = setup_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    save_dir = Path(args.save_dir)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    if (save_dir / "done.flag").exists():
        if is_main:
            print(f"[Skip] {save_dir} already finished (done.flag found).")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    wandb_run = None
    if is_main and not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or save_dir.name,
                config=vars(args),
                dir=str(save_dir),
                resume="allow",
            )
        except Exception as e:
            print(f"[W&B Warning] Failed to initialize wandb ({e}); continuing without W&B.")
            wandb_run = None

    # 1. Thresholds & Datasets
    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)
    t_info = compute_train_thresholds(data_root / "train/mix.json", parq_root / "egemaps_summary_train.parquet", num_experts=args.nb_experts)
    thresholds = t_info["thresholds_semitones"]
    centers = t_info["centers_semitones"]
    f0_col = t_info["feature"]
    if is_main:
        print(f"[DDP] world_size={world_size} | batch_size={args.batch_size}/GPU (eff={args.batch_size * world_size})")
        print(f"[Data] Thresholds (st): {[round(x, 2) for x in thresholds]} | Centers (st): {[round(x, 2) for x in centers]}")

    val_records = load_split_records(data_root / "val", parq_root / "egemaps_summary_val.parquet", thresholds, f0_col)
    if args.val_subsample < 1.0:
        val_records = subsample_records_stratified(val_records, args.val_subsample, seed=args.val_subsample_seed)

    val_segment = None if args.val_crop_mode == "none" else 3.0
    val_batch_size = 1 if val_segment is None else args.batch_size
    if is_main:
        print(
            f"[Val] samples={len(val_records)} (subsample={args.val_subsample}) | "
            f"crop_mode={args.val_crop_mode} | segment={val_segment} | val_bs={val_batch_size}"
        )

    train_ds = MoEEchoSetDataset(load_split_records(data_root / "train", parq_root / "egemaps_summary_train.parquet", thresholds, f0_col), 16000, args.segment, is_train=True)
    val_ds = MoEEchoSetDataset(val_records, 16000, segment=val_segment, is_train=False, crop_mode=args.val_crop_mode)
    test_ds = MoEEchoSetDataset(load_split_records(data_root / "test", parq_root / "egemaps_summary_test.parquet", thresholds, f0_col), 16000, segment=None, is_train=False)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if dist.is_initialized() else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False) if dist.is_initialized() else None
    test_sampler = DistributedSampler(test_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False) if dist.is_initialized() else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, sampler=val_sampler, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, sampler=test_sampler, num_workers=args.num_workers, pin_memory=True)

    # 2. Model & DDP Wrapper
    freeze_router = bool(args.freeze_router or args.lr_router <= 0.0)
    model = Joint_MoE_TIGER(
        centers_semitones=centers,
        thresholds_semitones=thresholds,
        temperature=args.temperature,
        num_experts=args.nb_experts,
        freeze_router=freeze_router,
    )
    if args.expert_init_ckpt:
        load_pretrained_into_experts(model, Path(args.expert_init_ckpt), is_main=is_main)
    if args.router_init_ckpt:
        load_pretrained_router(model, Path(args.router_init_ckpt), is_main=is_main)
    if freeze_router:
        model.set_router_frozen(True)
        if is_main:
            print("[Router] Frozen (requires_grad=False, eval mode, lr_router=0.0)")
    model = model.to(device)

    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True) if dist.is_initialized() else model
    model_raw = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

    # 3. Optimizer, Scheduler & Losses
    if freeze_router:
        optimizer = torch.optim.AdamW([
            {"params": model_raw.experts.parameters(), "lr": args.lr_experts},
        ], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW([
            {"params": model_raw.router.parameters(), "lr": args.lr_router},
            {"params": model_raw.experts.parameters(), "lr": args.lr_experts},
        ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=args.patience)
    pit_wrapper = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    use_amp = (device.type == "cuda")

    # 4. Auto-resume from last.pt
    start_epoch = 1
    best_val_sisdri = -float("inf")
    no_improve = 0
    last_ckpt = save_dir / "last.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model_raw.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_sisdri = float(ck["best_val_sisdri"])
        no_improve = int(ck.get("no_improve", 0))
        if is_main:
            print(f"[Resume] Resuming from epoch {start_epoch} (best_val_sisdri={best_val_sisdri:.2f} dB)")

    # 5. DDP Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_model.train()

        sum_tot, sum_sep, sum_cls, n_batches = 0.0, 0.0, 0.0, 0.0

        for mix, sources, true_df0, _ in train_loader:
            mix = mix.to(device, non_blocking=True)
            sources = sources.to(device, non_blocking=True)
            true_df0 = true_df0.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred_df0, probs, _, est_sources_list = ddp_model(mix)

                expert_losses = torch.stack([
                    per_sample_pit_loss(pit_wrapper, est_k, sources)
                    for est_k in est_sources_list
                ], dim=1)

                L_separator = (probs * expert_losses).sum(dim=1).mean()
                L_classifier = F.smooth_l1_loss(pred_df0, true_df0)
                loss = L_separator if freeze_router else (L_separator + args.lambda_cls * L_classifier)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
            optimizer.step()

            sum_tot += loss.item()
            sum_sep += L_separator.item()
            sum_cls += L_classifier.item()
            n_batches += 1.0

        # Synchronize train averages & validation metrics across all 6 GPUs
        sum_tot, sum_sep, sum_cls, n_batches = reduce_sums([sum_tot, sum_sep, sum_cls, n_batches], device)
        val_metrics = evaluate_hard_ddp(model_raw, val_loader, pit_wrapper, device)
        val_sisdri = val_metrics["sisdri"]
        scheduler.step(val_sisdri)

        if val_sisdri > best_val_sisdri:
            best_val_sisdri = val_sisdri
            no_improve = 0
            if is_main:
                torch.save({
                    "epoch": epoch,
                    "state_dict": model_raw.state_dict(),
                    "val_sisdri": best_val_sisdri,
                    "thresholds": thresholds,
                    "centers": centers,
                    "args": vars(args),
                }, save_dir / "best.pt")
        else:
            no_improve += 1

        if is_main:
            dt = time.time() - t0
            avg_tot = sum_tot / max(n_batches, 1)
            avg_sep = sum_sep / max(n_batches, 1)
            avg_cls = sum_cls / max(n_batches, 1)
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
                f"L_tot={avg_tot:.3f} (L_sep={avg_sep:.3f}, L_cls={avg_cls:.3f}) | "
                f"Val SI-SDRi={val_sisdri:.2f} dB (best={best_val_sisdri:.2f}) | "
                f"Val MAE={val_metrics['df0_mae']:.2f} st | Route Acc={val_metrics['route_acc']:.1f}%"
            )
            csv_path = save_dir / "metrics.csv"
            write_header = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow([
                        "epoch", "lr_router", "lr_experts",
                        "train_loss_tot", "train_loss_sep", "train_loss_cls",
                        "val_sisdri", "val_df0_mae", "val_route_acc", "epoch_time_s",
                    ])
                cur_lr_router = 0.0 if freeze_router else optimizer.param_groups[0]["lr"]
                cur_lr_experts = optimizer.param_groups[0]["lr"] if freeze_router else optimizer.param_groups[1]["lr"]
                w.writerow([
                    epoch,
                    cur_lr_router,
                    cur_lr_experts,
                    round(avg_tot, 6),
                    round(avg_sep, 6),
                    round(avg_cls, 6),
                    round(val_sisdri, 4),
                    round(val_metrics["df0_mae"], 4),
                    round(val_metrics["route_acc"], 2),
                    round(dt, 1),
                ])
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch,
                        "lr/router": cur_lr_router,
                        "lr/experts": cur_lr_experts,
                        "train/loss_tot": avg_tot,
                        "train/loss_sep": avg_sep,
                        "train/loss_cls": avg_cls,
                        "val/sisdri": val_sisdri,
                        "val/best_sisdri": best_val_sisdri,
                        "val/df0_mae": val_metrics["df0_mae"],
                        "val/route_acc": val_metrics["route_acc"],
                        "time/epoch_s": dt,
                    },
                    step=epoch,
                )
            tmp_last = save_dir / "last.tmp.pt"
            torch.save({
                "epoch": epoch,
                "state_dict": model_raw.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_sisdri": best_val_sisdri,
                "no_improve": no_improve,
            }, tmp_last)
            os.replace(tmp_last, last_ckpt)

        if no_improve >= args.early_stop_patience:
            if is_main:
                print(f"[EarlyStop] No improvement for {args.early_stop_patience} epochs. Stopping at epoch {epoch}.")
            break

    if dist.is_initialized():
        dist.barrier()

    # 6. Final Test Evaluation on best.pt
    best_pt = save_dir / "best.pt"
    if best_pt.exists():
        best_ck = torch.load(best_pt, map_location=device, weights_only=False)
        model_raw.load_state_dict(best_ck["state_dict"])
    test_metrics = evaluate_hard_ddp(model_raw, test_loader, pit_wrapper, device)

    if is_main:
        print(
            f"\n✅ Finished DDP Training | Best Val SI-SDRi={best_val_sisdri:.2f} dB | "
            f"Test SI-SDRi={test_metrics['sisdri']:.2f} dB | "
            f"Test MAE={test_metrics['df0_mae']:.2f} st | Test Route Acc={test_metrics['route_acc']:.1f}%"
        )
        (save_dir / "done.flag").write_text("done\n")
        if wandb_run is not None:
            wandb_run.log(
                {
                    "test/sisdri": test_metrics["sisdri"],
                    "test/df0_mae": test_metrics["df0_mae"],
                    "test/route_acc": test_metrics["route_acc"],
                }
            )
            wandb_run.finish()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
