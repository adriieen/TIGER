#!/usr/bin/env python3
"""
train_low_rank_tiger.py (Phase 2)

Standalone Low-Rank TIGER training & evaluation benchmark on `EchoSet_cleaned_small`.
Supports Single-GPU and Multi-Node DDP (`torchrun`) with `bfloat16` autocast,
measures exact Params, 3.0s MACs, Peak VRAM, Best Val SI-SDRi, Test SI-SDRi, and Test SDRi,
and appends results to `benchmark_results.csv`.
"""

import os
import sys
import csv
import time
import fcntl
import random
import argparse
from pathlib import Path
from datetime import timedelta

for _v in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_NTASKS"):
    os.environ.pop(_v, None)

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

LORA_DIR = Path(__file__).resolve().parent
MOE_DIR = LORA_DIR.parent
TIGER_ROOT = Path("/idiap/home/adubois/project_ma1/TIGER")
for p in (str(LORA_DIR), str(MOE_DIR), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.models import TIGER
from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr, pairwise_neg_snr
from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset
from low_rank_layers import apply_low_rank_to_tiger, count_params, estimate_macs

FAMILY_DIMS = {
    "small": (128, 256),
    "mid":   (64, 128),
    "tiny":  (24, 64),
}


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
def evaluate_split(model_raw, loader, pit_sisdr, pit_snr, device, use_amp: bool, limit_frac: float = 1.0, is_main: bool = False, desc: str = "Val"):
    model_raw.eval()
    sum_neg_sisdr, sum_sisdri, sum_snri, tot_n = 0.0, 0.0, 0.0, 0.0
    max_batches = max(1, int(len(loader) * limit_frac)) if limit_frac < 1.0 else len(loader)
    it = tqdm(loader, total=max_batches, desc=desc, leave=False) if is_main else loader
    for b_idx, (mix, sources, _, _) in enumerate(it):
        if b_idx >= max_batches:
            break
        mix = mix.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)
        bs = mix.size(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            est = model_raw(mix)
        est_f = est.float()
        src_f = sources.float()
        mix_rep = mix.unsqueeze(1).expand_as(src_f).float()

        neg_sisdr_est, _ = pit_sisdr.find_best_perm(pairwise_neg_sisdr(est_f, src_f))
        neg_sisdr_mix, _ = pit_sisdr.find_best_perm(pairwise_neg_sisdr(mix_rep, src_f))
        neg_snr_est, _ = pit_snr.find_best_perm(pairwise_neg_snr(est_f, src_f))
        neg_snr_mix, _ = pit_snr.find_best_perm(pairwise_neg_snr(mix_rep, src_f))

        sisdri = (-neg_sisdr_est) - (-neg_sisdr_mix)
        snri = (-neg_snr_est) - (-neg_snr_mix)

        sum_neg_sisdr += float(neg_sisdr_est.sum().item())
        sum_sisdri += float(sisdri.sum().item())
        sum_snri += float(snri.sum().item())
        tot_n += float(bs)

    red = reduce_sums([sum_neg_sisdr, sum_sisdri, sum_snri, tot_n], device)
    n = max(1.0, red[3])
    return red[0] / n, red[1] / n, red[2] / n


def append_benchmark_csv(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_family", "scope", "rank_or_rho", "params_total", "params_pct_baseline",
        "macs_3s", "peak_vram_mb", "best_val_sisdri", "test_sisdri", "test_snri",
    ]
    with open(csv_path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        has_header = bool(f.readline())
        f.seek(0, os.SEEK_END)
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not has_header:
            writer.writeheader()
        writer.writerow(row)
        fcntl.flock(f, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Standalone Low-Rank TIGER Benchmark")
    parser.add_argument("--model_family", choices=["small", "mid", "tiny"], default="small")
    parser.add_argument("--scope", choices=["none", "separator_only", "separator_no_attn", "sep_and_mask"], default="sep_and_mask")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--max_ratio", type=float, default=0.85)
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--benchmark_csv", type=str, default=str(LORA_DIR / "results" / "benchmark_results.csv"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early_stop_patience", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--segment", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_limit", type=float, default=0.2, help="Fraction of val batches per epoch (test always uses 1.0)")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    rank_or_rho = "full" if args.scope == "none" else (f"r={args.rank}" if args.rank is not None else f"rho={args.rho}")
    if args.save_dir is None:
        tag = f"{args.model_family}_{args.scope}_{rank_or_rho}".replace("=", "")
        save_dir = LORA_DIR / "checkpoints" / tag
    else:
        save_dir = Path(args.save_dir)

    ddp_rank, local_rank, world_size = setup_distributed()
    is_main = (ddp_rank == 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and torch.cuda.is_available()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed + ddp_rank)
    random.seed(args.seed + ddp_rank)

    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    if (save_dir / "done.flag").exists():
        if is_main:
            print(f"[Skip] {save_dir} already completed (done.flag found).")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)
    thresh_info = compute_train_thresholds(data_root / "train/mix.json", parq_root / "egemaps_summary_train.parquet")
    th, f0_col = thresh_info["thresholds_semitones"], thresh_info["feature"]

    train_ds = MoEEchoSetDataset(load_split_records(data_root / "train", parq_root / "egemaps_summary_train.parquet", th, f0_col), 16000, args.segment, True)
    val_ds = MoEEchoSetDataset(load_split_records(data_root / "val", parq_root / "egemaps_summary_val.parquet", th, f0_col), 16000, None, False)
    test_ds = MoEEchoSetDataset(load_split_records(data_root / "test", parq_root / "egemaps_summary_test.parquet", th, f0_col), 16000, None, False)

    tr_samp = DistributedSampler(train_ds, world_size, ddp_rank, shuffle=True) if dist.is_initialized() else None
    va_samp = DistributedSampler(val_ds, world_size, ddp_rank, shuffle=False, drop_last=False) if dist.is_initialized() else None
    te_samp = DistributedSampler(test_ds, world_size, ddp_rank, shuffle=False, drop_last=False) if dist.is_initialized() else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(tr_samp is None), sampler=tr_samp, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, sampler=va_samp, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, sampler=te_samp, num_workers=args.num_workers, pin_memory=True)

    oc, ic = FAMILY_DIMS[args.model_family]
    model = TIGER(out_channels=oc, in_channels=ic, num_blocks=4, upsampling_depth=5, win=640, stride=160, num_sources=2, sample_rate=16000)
    base_params = count_params(model)
    replaced = apply_low_rank_to_tiger(model, rank=args.rank, rho=args.rho, scope=args.scope, max_ratio=args.max_ratio, init_mode="kaiming")
    params_total = count_params(model)
    params_pct = 100.0 * params_total / base_params
    macs_3s = estimate_macs(model, 48000)
    model = model.to(device)

    if is_main:
        print(f"[Rank 0] {args.model_family} | scope={args.scope} | {rank_or_rho} | layers_lr={len(replaced)} | params={params_total:,} ({params_pct:.1f}%) | MACs(3s)={macs_3s/1e9:.3f}G")

    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True) if dist.is_initialized() else model
    model_raw = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

    pit_sisdr = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    pit_snr = PITLossWrapper(pairwise_neg_snr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.patience)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    best_val_sisdri = -float("inf")
    no_improve = 0
    start_epoch = 1

    last_ckpt_path = save_dir / "last.pt"
    best_ckpt_path = save_dir / "best.pt"
    if last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model_raw.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_sisdri = float(ckpt.get("best_val_sisdri", -float("inf")))
        no_improve = int(ckpt.get("no_improve", 0))
        if is_main:
            print(f"[Resume] Resuming from {last_ckpt_path} at epoch {start_epoch} (best_val_sisdri={best_val_sisdri:.3f} dB)")
    elif best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model_raw.load_state_dict(ckpt["state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_sisdri = float(ckpt.get("val_sisdri", -float("inf")))
        if is_main:
            print(f"[Resume] Fallback resuming from {best_ckpt_path} at epoch {start_epoch} (best_val_sisdri={best_val_sisdri:.3f} dB)")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        if tr_samp is not None:
            tr_samp.set_epoch(epoch)
        ddp_model.train()
        sum_tr, tot_n = 0.0, 0.0

        it = tqdm(train_loader, desc=f"Ep {epoch:03d}/{args.epochs:03d} [Train]", leave=False) if is_main else train_loader
        for mix, sources, _, _ in it:
            mix = mix.to(device, non_blocking=True)
            sources = sources.to(device, non_blocking=True)
            bs = mix.size(0)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                est = ddp_model(mix)
            loss_vec, _ = pit_sisdr.find_best_perm(pairwise_neg_sisdr(est.float(), sources.float()))
            loss = loss_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
            optimizer.step()
            sum_tr += float(loss.item()) * bs
            tot_n += float(bs)
            if is_main:
                it.set_postfix(loss=f"{loss.item():.2f}")

        tr_red = reduce_sums([sum_tr, tot_n], device)
        tr_loss = tr_red[0] / max(1.0, tr_red[1])
        val_neg_sisdr, val_sisdri, _ = evaluate_split(
            model_raw, val_loader, pit_sisdr, pit_snr, device, use_amp,
            limit_frac=args.val_limit, is_main=is_main, desc=f"Ep {epoch:03d} [Val]"
        )
        scheduler.step(val_neg_sisdr)

        if is_main:
            print(f"Ep {epoch:03d}/{args.epochs:03d} ({time.time()-t0:.1f}s) | Tr neg-SISDR={tr_loss:.3f} | Val SI-SDRi={val_sisdri:.3f} dB")

        if val_sisdri > best_val_sisdri:
            best_val_sisdri = val_sisdri
            no_improve = 0
            if is_main:
                torch.save({"epoch": epoch, "state_dict": model_raw.state_dict(), "val_sisdri": best_val_sisdri, "args": vars(args)}, save_dir / "best.pt")
        else:
            no_improve += 1

        if no_improve >= args.early_stop_patience:
            if is_main:
                print(f"[EarlyStop] No improvement for {args.early_stop_patience} epochs.")
            if is_main:
                tmp_last = save_dir / "last.tmp.pt"
                torch.save({
                    "epoch": epoch,
                    "state_dict": model_raw.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_sisdri": best_val_sisdri,
                    "no_improve": no_improve,
                }, tmp_last)
                os.replace(tmp_last, last_ckpt_path)
            break

        if is_main:
            tmp_last = save_dir / "last.tmp.pt"
            torch.save({
                "epoch": epoch,
                "state_dict": model_raw.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_sisdri": best_val_sisdri,
                "no_improve": no_improve,
            }, tmp_last)
            os.replace(tmp_last, last_ckpt_path)

    if dist.is_initialized():
        dist.barrier()

    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    best_ckpt = torch.load(save_dir / "best.pt", map_location=device, weights_only=False)
    model_raw.load_state_dict(best_ckpt["state_dict"])
    _, test_sisdri, test_snri = evaluate_split(model_raw, test_loader, pit_sisdr, pit_snr, device, use_amp, limit_frac=1.0, is_main=is_main, desc="Test")

    if is_main:
        print(f"\n✅ Finished {args.model_family} ({args.scope}, {rank_or_rho}) | Best Val SI-SDRi={best_val_sisdri:.3f} dB | Test SI-SDRi={test_sisdri:.3f} dB | Test SNRi={test_snri:.3f} dB | Peak VRAM={peak_vram_mb:.1f} MB")
        append_benchmark_csv(Path(args.benchmark_csv), {
            "model_family": args.model_family,
            "scope": args.scope,
            "rank_or_rho": rank_or_rho,
            "params_total": params_total,
            "params_pct_baseline": round(params_pct, 2),
            "macs_3s": macs_3s,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "best_val_sisdri": round(best_val_sisdri, 4),
            "test_sisdri": round(test_sisdri, 4),
            "test_snri": round(test_snri, 4),
        })
        (save_dir / "done.flag").write_text("done\n")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
