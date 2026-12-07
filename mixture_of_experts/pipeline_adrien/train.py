#!/usr/bin/env python3
"""
train.py — Single-GPU Joint Training Loop for Joint_MoE_TIGER

Objective:
    L_tot = L_separator + lambda_cls * L_classifier
where:
    - L_separator = mean_b [ sum_{k=0..4} probs[b, k] * PIT_neg_SISDR(est_k[b], sources[b]) ]
    - L_classifier = SmoothL1Loss(pred_df0, true_df0)
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr
from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset
from model import Joint_MoE_TIGER


def per_sample_pit_loss(pit_wrapper: PITLossWrapper, ests: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return per-utterance PIT negative SI-SDR loss of shape (B,) without averaging across the batch."""

    pw_mtx = pairwise_neg_sisdr(ests, targets)  # (B, 2, 2)
    min_loss, _ = pit_wrapper.find_best_perm(pw_mtx)  # (B,)
    return min_loss


@torch.no_grad()
def validate(model: Joint_MoE_TIGER, loader: DataLoader, pit_wrapper: PITLossWrapper, device: torch.device) -> dict:
    """Evaluate hard-routed MoE on validation set (SI-SDRi, Delta F0 MAE, and quintile accuracy)."""
    model.eval()
    total_sisdri = 0.0
    total_mae = 0.0
    total_correct = 0
    total_samples = 0

    for mix, sources, true_df0, true_quintile in loader:
        mix = mix.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)
        true_df0 = true_df0.to(device, non_blocking=True)
        true_quintile = true_quintile.to(device, non_blocking=True)

        est_sources, pred_df0, _, pred_quintile = model.forward_hard(mix)

        # SI-SDR improvement = SI-SDR(est, sources) - SI-SDR(mix, sources)
        est_sisdr = -per_sample_pit_loss(pit_wrapper, est_sources, sources)  # (B,)
        mix_2ch = mix.unsqueeze(1).expand_as(sources)
        mix_sisdr = -per_sample_pit_loss(pit_wrapper, mix_2ch, sources)  # (B,)
        sisdri = est_sisdr - mix_sisdr

        B = mix.size(0)
        total_sisdri += sisdri.sum().item()
        total_mae += torch.abs(pred_df0 - true_df0).sum().item()
        total_correct += (pred_quintile == true_quintile).sum().item()
        total_samples += B

    return {
        "val_sisdri": total_sisdri / max(total_samples, 1),
        "val_df0_mae": total_mae / max(total_samples, 1),
        "val_route_acc": 100.0 * total_correct / max(total_samples, 1),
    }


def load_pretrained_into_experts(model: Joint_MoE_TIGER, ckpt_path: Path) -> None:
    """Initialize all 5 TIGER experts from a pretrained baseline TIGER checkpoint (.pth or .ckpt)."""
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = pkg.get("state_dict", pkg) if isinstance(pkg, dict) else pkg.state_dict()
    clean_sd = {
        (k[len("audio_model."):] if k.startswith("audio_model.") else k): v
        for k, v in state_dict.items()
    }
    for expert in model.experts:
        expert.load_state_dict(clean_sd, strict=True)
    print(f"[Init] Loaded pretrained weights into all {len(model.experts)} experts from {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(description="Single-GPU training for Joint_MoE_TIGER")
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    parser.add_argument("--save_dir", type=str, default=str(MOE_ROOT / "checkpoints" / "moe_tiny_single_gpu"))
    parser.add_argument("--expert_init_ckpt", type=str, default=None, help="Optional pretrained TIGER checkpoint to initialize the 5 experts")

    parser.add_argument("--nb_experts", type=int, default=5, help="Number of MoE experts (e.g. 2 or 5)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--segment", type=float, default=3.0)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--lambda_cls", type=float, default=3.0, help="Weight on router SmoothL1 loss")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr_router", type=float, default=1e-3)
    parser.add_argument("--lr_experts", type=float, default=2e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Thresholds & Datasets
    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)
    t_info = compute_train_thresholds(data_root / "train/mix.json", parq_root / "egemaps_summary_train.parquet", num_experts=args.nb_experts)
    thresholds = t_info["thresholds_semitones"]
    centers = t_info["centers_semitones"]
    f0_col = t_info["feature"]
    print(f"[Data] Thresholds (st): {[round(x, 2) for x in thresholds]} | Centers (st): {[round(x, 2) for x in centers]}")

    train_ds = MoEEchoSetDataset(load_split_records(data_root / "train", parq_root / "egemaps_summary_train.parquet", thresholds, f0_col), 16000, args.segment, is_train=True)
    val_ds = MoEEchoSetDataset(load_split_records(data_root / "val", parq_root / "egemaps_summary_val.parquet", thresholds, f0_col), 16000, segment=3.0, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 2. Model
    model = Joint_MoE_TIGER(
        centers_semitones=centers,
        thresholds_semitones=thresholds,
        temperature=args.temperature,
        num_experts=args.nb_experts,
    )
    if args.expert_init_ckpt:
        load_pretrained_into_experts(model, Path(args.expert_init_ckpt))
    model = model.to(device)

    # 3. Optimizer, Scheduler & Losses
    optimizer = torch.optim.AdamW([
        {"params": model.router.parameters(), "lr": args.lr_router},
        {"params": model.experts.parameters(), "lr": args.lr_experts},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8)
    pit_wrapper = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    use_amp = (device.type == "cuda")

    # 4. Optional auto-resume
    start_epoch = 1
    best_val_sisdri = -float("inf")
    last_ckpt = save_dir / "last.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_sisdri = float(ck["best_val_sisdri"])
        print(f"[Resume] Resuming from epoch {start_epoch} (best_val_sisdri={best_val_sisdri:.2f} dB)")

    # 5. Classic Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()

        sum_tot, sum_sep, sum_cls, n_batches = 0.0, 0.0, 0.0, 0

        for mix, sources, true_df0, _ in train_loader:
            mix = mix.to(device, non_blocking=True)          # (B, L)
            sources = sources.to(device, non_blocking=True)  # (B, 2, L)
            true_df0 = true_df0.to(device, non_blocking=True)  # (B,)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred_df0, probs, _, est_sources_list = model(mix)

                # Per-sample PIT loss for each expert k -> shape (B, 5)
                expert_losses = torch.stack([
                    per_sample_pit_loss(pit_wrapper, est_k, sources)
                    for est_k in est_sources_list
                ], dim=1)

                L_separator = (probs * expert_losses).sum(dim=1).mean()
                L_classifier = F.smooth_l1_loss(pred_df0, true_df0)
                loss = L_separator + args.lambda_cls * L_classifier

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            sum_tot += loss.item()
            sum_sep += L_separator.item()
            sum_cls += L_classifier.item()
            n_batches += 1

        # Validation (hard routing)
        val_metrics = validate(model, val_loader, pit_wrapper, device)
        val_sisdri = val_metrics["val_sisdri"]
        scheduler.step(val_sisdri)

        dt = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s) | "
            f"L_tot={sum_tot/n_batches:.3f} (L_sep={sum_sep/n_batches:.3f}, L_cls={sum_cls/n_batches:.3f}) | "
            f"Val SI-SDRi={val_sisdri:.2f} dB | Val MAE={val_metrics['val_df0_mae']:.2f} st | "
            f"Route Acc={val_metrics['val_route_acc']:.1f}%"
        )

        # Save checkpoints
        if val_sisdri > best_val_sisdri:
            best_val_sisdri = val_sisdri
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_sisdri": best_val_sisdri,
                "thresholds": thresholds,
                "centers": centers,
                "args": vars(args),
            }, save_dir / "best.pt")

        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_sisdri": best_val_sisdri,
        }, last_ckpt)


if __name__ == "__main__":
    main()
