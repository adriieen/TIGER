#!/usr/bin/env python3
"""
train_router_2bins.py — Standalone DDP / Single-GPU trainer for `DeltaF0Router`
(2 halves: low Delta F0 vs high Delta F0) using the exact `pipeline_adrien`
`DeltaF0Router` architecture (GroupNorm) so `best_router.pt` loads strictly into
`Joint_MoE_TIGER.router`.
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

from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset, subsample_records_stratified
from router_model import DeltaF0Router


def setup_distributed():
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
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


@torch.no_grad()
def evaluate_router(router_raw: DeltaF0Router, loader: DataLoader, device: torch.device) -> dict:
    router_raw.eval()
    sum_loss = 0.0
    sum_mae = 0.0
    sum_correct = 0.0
    sum_samples = 0.0

    for mix, _, true_df0, true_label in loader:
        mix = mix.to(device, non_blocking=True)
        true_df0 = true_df0.to(device, non_blocking=True)
        true_label = true_label.to(device, non_blocking=True)

        pred_df0, _, pred_idx = router_raw.route(mix)
        loss = F.smooth_l1_loss(pred_df0, true_df0, reduction="sum")
        sum_loss += loss.item()
        sum_mae += torch.abs(pred_df0 - true_df0).sum().item()
        sum_correct += (pred_idx == true_label).sum().item()
        sum_samples += mix.size(0)

    sum_loss, sum_mae, sum_correct, sum_samples = reduce_sums(
        [sum_loss, sum_mae, sum_correct, sum_samples], device
    )
    denom = max(sum_samples, 1.0)
    return {
        "loss": sum_loss / denom,
        "mae": sum_mae / denom,
        "acc": 100.0 * sum_correct / denom,
    }


def main():
    parser = argparse.ArgumentParser(description="Standalone DeltaF0Router trainer (2 halves)")
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--nb_experts", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--segment", type=float, default=3.0)
    parser.add_argument("--val_crop_mode", type=str, default="active", choices=["active", "center", "none"])
    parser.add_argument("--val_subsample", type=float, default=1.0)
    parser.add_argument("--val_subsample_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--crop_freq", dest="crop_freq", action="store_true", help="Crop spectrogram to [0, 3000 Hz[ (default)")
    parser.add_argument("--no_crop_freq", dest="crop_freq", action="store_false", help="Use full [0, 8000 Hz[ spectrum")
    parser.set_defaults(crop_freq=True)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "plateau"], help="LR scheduler (default: cosine)")
    parser.add_argument("--patience", type=int, default=10, help="Patience for ReduceLROnPlateau (if --scheduler plateau)")
    parser.add_argument("--early_stop_patience", type=int, default=25)
    parser.add_argument("--grad_clip", type=float, default=5.0)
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
            print(f"[Skip] Router already trained at {save_dir} (done.flag found).")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)
    t_info = compute_train_thresholds(
        data_root / "train/mix.json",
        parq_root / "egemaps_summary_train.parquet",
        num_experts=args.nb_experts,
    )
    thresholds = t_info["thresholds_semitones"]
    centers = t_info["centers_semitones"]
    f0_col = t_info["feature"]

    if is_main:
        print(f"[Router DDP] world_size={world_size} | bs={args.batch_size}/GPU | nb_experts={args.nb_experts} | crop_freq={args.crop_freq} | sched={args.scheduler}")
        print(f"[Data] Thresholds (st): {[round(x, 2) for x in thresholds]} | Centers (st): {[round(x, 2) for x in centers]}")

    val_records = load_split_records(data_root / "val", parq_root / "egemaps_summary_val.parquet", thresholds, f0_col)
    if args.val_subsample < 1.0:
        val_records = subsample_records_stratified(val_records, args.val_subsample, seed=args.val_subsample_seed)
    val_segment = None if args.val_crop_mode == "none" else 3.0
    val_batch_size = 1 if val_segment is None else args.batch_size
    if is_main:
        print(
            f"[Router Val] samples={len(val_records)} (subsample={args.val_subsample}) | "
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

    router = DeltaF0Router(
        num_experts=args.nb_experts,
        sample_rate=16000,
        crop_freq=args.crop_freq,
        channels=(8, 16, 32, 64),
        dropout=args.dropout,
        mode="regression",
        thresholds=thresholds,
        centers=centers,
        temperature=args.temperature,
    ).to(device)

    ddp_router = DDP(router, device_ids=[local_rank], output_device=local_rank) if dist.is_initialized() else router
    router_raw = ddp_router.module if isinstance(ddp_router, DDP) else ddp_router

    optimizer = torch.optim.AdamW(router_raw.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.patience)

    best_val_mae = float("inf")
    best_val_acc = 0.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_router.train()

        sum_loss, n_batches = 0.0, 0.0
        for mix, _, true_df0, _ in train_loader:
            mix = mix.to(device, non_blocking=True)
            true_df0 = true_df0.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_df0 = ddp_router(mix).squeeze(-1)
            loss = F.smooth_l1_loss(pred_df0, true_df0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_router.parameters(), args.grad_clip)
            optimizer.step()

            sum_loss += loss.item()
            n_batches += 1.0

        sum_loss, n_batches = reduce_sums([sum_loss, n_batches], device)
        val_metrics = evaluate_router(router_raw, val_loader, device)
        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["mae"])

        improved = (val_metrics["acc"] > best_val_acc) or (
            abs(val_metrics["acc"] - best_val_acc) < 1e-6 and val_metrics["mae"] < best_val_mae
        )
        if improved:
            best_val_mae = val_metrics["mae"]
            best_val_acc = val_metrics["acc"]
            no_improve = 0
            if is_main:
                torch.save({
                    "epoch": epoch,
                    "state_dict": router_raw.state_dict(),
                    "val_mae": best_val_mae,
                    "val_acc": best_val_acc,
                    "thresholds": thresholds,
                    "centers": centers,
                    "args": vars(args),
                }, save_dir / "best_router.pt")
        else:
            no_improve += 1

        if is_main:
            dt = time.time() - t0
            avg_loss = sum_loss / max(n_batches, 1.0)
            print(
                f"[Router] Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
                f"Train SmoothL1={avg_loss:.4f} | Val MAE={val_metrics['mae']:.3f} st (best={best_val_mae:.3f}) | "
                f"Val Acc={val_metrics['acc']:.2f}% | LR={optimizer.param_groups[0]['lr']:.2e}"
            )
            csv_path = save_dir / "router_metrics.csv"
            write_header = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["epoch", "lr", "train_loss", "val_loss", "val_mae", "val_acc", "epoch_time_s"])
                w.writerow([
                    epoch,
                    optimizer.param_groups[0]["lr"],
                    round(avg_loss, 6),
                    round(val_metrics["loss"], 6),
                    round(val_metrics["mae"], 4),
                    round(val_metrics["acc"], 2),
                    round(dt, 1),
                ])

        if no_improve >= args.early_stop_patience:
            if is_main:
                print(f"[Router EarlyStop] No MAE improvement for {args.early_stop_patience} epochs. Stopping at epoch {epoch}.")
            break

    if dist.is_initialized():
        dist.barrier()

    best_pt = save_dir / "best_router.pt"
    if best_pt.exists():
        ck = torch.load(best_pt, map_location=device, weights_only=False)
        router_raw.load_state_dict(ck["state_dict"])
    test_metrics = evaluate_router(router_raw, test_loader, device)

    if is_main:
        print(
            f"\n✅ Finished Router Training | Best Val MAE={best_val_mae:.3f} st (Acc={best_val_acc:.2f}%) | "
            f"Test MAE={test_metrics['mae']:.3f} st | Test Acc={test_metrics['acc']:.2f}%"
        )
        (save_dir / "done.flag").write_text("done\n")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
