#!/usr/bin/env python3
"""
measure_router_accuracy.py

Evaluate a standalone `DeltaF0Router` checkpoint (e.g. `best_router.pt`) on
the full EchoSet_cleaned_small test set and plot its confusion matrix
(counts + row-normalized %) into the checkpoint directory.

Usage:
    python measure_router_accuracy.py
    python measure_router_accuracy.py --ckpt /path/to/best_router.pt
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset
from router_model import DeltaF0Router


DEFAULT_CKPT = (
    MOE_ROOT / "checkpoints" / "2_experts_frozen_router" / "router_2bins" / "best_router.pt"
)


def resolve_data_paths(data_root_arg: str = None, parquet_root_arg: str = None):
    if data_root_arg and parquet_root_arg:
        return Path(data_root_arg), Path(parquet_root_arg)

    candidates = [
        (
            Path("/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small"),
            Path("/idiap/temp/adubois/EchoSet_cleaned_small"),
        ),
        (
            Path("/users/eleves-a/2023/adrien.dubois/4A/project_ma1/X_training/DataPreProcess/EchoSet_cleaned_small"),
            Path("/Data/adrien.dubois/EchoSet_cleaned_small"),
        ),
    ]
    for d, p in candidates:
        if (d / "train/mix.json").exists() and (p / "egemaps_summary_train.parquet").exists():
            return d, p
    raise FileNotFoundError("Could not locate EchoSet_cleaned_small data/parquet directories.")


@torch.no_grad()
def evaluate_and_plot(args):
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = pkg.get("state_dict", pkg)
    ck_args = pkg.get("args", {})

    nb_experts = int(ck_args.get("nb_experts", 2))
    crop_freq = bool(ck_args.get("crop_freq", True))
    freq_bins = int(ck_args.get("freq_bins", 384))
    temperature = float(ck_args.get("temperature", 1.0))

    data_root, parq_root = resolve_data_paths(args.data_root, args.parquet_root)
    t_info = compute_train_thresholds(
        data_root / "train/mix.json",
        parq_root / "egemaps_summary_train.parquet",
        num_experts=nb_experts,
    )
    thresholds = pkg.get("thresholds", t_info["thresholds_semitones"])
    centers = pkg.get("centers", t_info["centers_semitones"])

    router = DeltaF0Router(
        num_experts=nb_experts,
        sample_rate=16000,
        channels=(8, 16, 32, 64),
        dropout=float(ck_args.get("dropout", 0.2)),
        mode="regression",
        thresholds=thresholds,
        centers=centers,
        temperature=temperature,
        crop_freq=crop_freq,
        freq_bins=freq_bins,
    )
    router.load_state_dict(sd, strict=True)
    router.to(device).eval()

    test_records = load_split_records(
        data_root / args.split,
        parq_root / f"egemaps_summary_{args.split}.parquet",
        thresholds,
        t_info["feature"],
    )
    ds = MoEEchoSetDataset(test_records, sample_rate=16000, segment=None, is_train=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    cm = np.zeros((nb_experts, nb_experts), dtype=np.int64)
    abs_errs = []

    for mix, _, true_df0, true_label in tqdm(loader, desc=f"Router Eval ({args.split})"):
        mix = mix.to(device)
        pred_df0, _, pred_idx = router.route(mix)
        yt = int(true_label.item())
        yp = int(pred_idx.item())
        cm[yt, yp] += 1
        abs_errs.append(abs(float(pred_df0.item()) - float(true_df0.item())))

    n_total = int(cm.sum())
    acc = 100.0 * np.trace(cm) / max(n_total, 1)
    mae = float(np.mean(abs_errs))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = 100.0 * cm / np.maximum(row_sums, 1)

    # Labels with exact semitone threshold
    if nb_experts == 2:
        th = thresholds[0]
        class_names = [f"Low ΔF0\n(< {th:.2f} st)", f"High ΔF0\n(≥ {th:.2f} st)"]
    else:
        class_names = [f"Bin {i}" for i in range(nb_experts)]

    # Print & save text summary
    lines = [
        "=" * 68,
        f"Router Confusion Matrix ({args.split}, n={n_total})",
        f"Checkpoint  : {ckpt_path}",
        f"Threshold   : {[round(x, 4) for x in thresholds]} st | crop_freq={crop_freq} ({freq_bins} bins)",
        f"Accuracy    : {acc:.2f}% ({np.trace(cm)}/{n_total})",
        f"Delta F0 MAE: {mae:.4f} st",
        "-" * 68,
        "Confusion Matrix (rows=True, cols=Pred):",
    ]
    for i in range(nb_experts):
        row_str = " | ".join(f"Pred {j}: {cm[i, j]:4d} ({cm_pct[i, j]:5.1f}%)" for j in range(nb_experts))
        lines.append(f"  True {i} (n={int(row_sums[i,0]):4d}): {row_str}")
    lines.append("=" * 68)
    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / f"confusion_matrix_{args.split}.txt").write_text(report + "\n", encoding="utf-8")

    # Plot matrix
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized Accuracy (%)", fontsize=10)

    ax.set(
        xticks=np.arange(nb_experts),
        yticks=np.arange(nb_experts),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Regime",
        xlabel="Predicted Regime",
        title=f"DeltaF0Router Confusion Matrix ({args.split}, n={n_total})\nAccuracy = {acc:.2f}% | MAE = {mae:.3f} st",
    )
    ax.tick_params(axis="both", labelsize=10)

    for i in range(nb_experts):
        for j in range(nb_experts):
            val_pct = cm_pct[i, j]
            color = "white" if val_pct > 55.0 else "black"
            ax.text(
                j,
                i,
                f"{val_pct:.1f}%\n({cm[i, j]})",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout()
    out_png = out_dir / f"confusion_matrix_{args.split}.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DeltaF0Router and plot confusion matrix.")
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--parquet_root", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    evaluate_and_plot(args)


if __name__ == "__main__":
    main()
