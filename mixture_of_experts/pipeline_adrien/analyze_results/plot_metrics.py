#!/usr/bin/env python3
"""
plot_metrics.py

Analyze and plot training/validation metrics from MoE `metrics.csv` files,
marking epochs where the learning rate was halved with vertical dashed lines.

Usage:
    python plot_metrics.py --csv ../checkpoints/moe_tiny_2experts_from_490ep/metrics.csv
    python plot_metrics.py --csv run1/metrics.csv run2/metrics.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def detect_lr_drops(df: pd.DataFrame, col: str = "lr_router"):
    """Return list of (epoch, new_lr) where learning rate decreased."""
    drops = []
    if col not in df.columns or len(df) < 2:
        return drops
    lrs = df[col].values
    epochs = df["epoch"].values
    for i in range(1, len(df)):
        if lrs[i] < lrs[i - 1] * 0.99:
            drops.append((int(epochs[i]), float(lrs[i])))
    return drops


def print_summary(df: pd.DataFrame, name: str, drops: list):
    best_sisdr_row = df.loc[df["val_sisdri"].idxmax()]
    best_acc_row = df.loc[df["val_route_acc"].idxmax()]
    best_mae_row = df.loc[df["val_df0_mae"].idxmin()]
    last_row = df.iloc[-1]
    total_hours = df["epoch_time_s"].sum() / 3600.0 if "epoch_time_s" in df.columns else 0.0

    print("=" * 72)
    print(f"Run: {name} ({len(df)} epochs, {total_hours:.2f} h)")
    print(f"  Best val_sisdri    : {best_sisdr_row['val_sisdri']:.4f} dB  (epoch {int(best_sisdr_row['epoch'])})")
    print(f"  Best val_route_acc : {best_acc_row['val_route_acc']:.2f} %   (epoch {int(best_acc_row['epoch'])})")
    print(f"  Best val_df0_mae   : {best_mae_row['val_df0_mae']:.4f} st  (epoch {int(best_mae_row['epoch'])})")
    print(
        f"  Latest (ep {int(last_row['epoch']):3d})    : "
        f"SI-SDRi={last_row['val_sisdri']:.4f} dB | "
        f"Acc={last_row['val_route_acc']:.2f}% | "
        f"MAE={last_row['val_df0_mae']:.4f} st | "
        f"lr_r={last_row['lr_router']:.2e}"
    )
    if drops:
        drop_str = ", ".join(f"ep {ep} (-> {lr:.2e})" for ep, lr in drops)
        print(f"  LR halved at       : {drop_str}")
    else:
        print("  LR halved at       : none")
    print("=" * 72)


def add_lr_vlines(ax, drops: list, label_prefix: str = "lr/2", color: str = "crimson", annotate: bool = False):
    ymin, ymax = ax.get_ylim()
    for ep, lr in drops:
        ax.axvline(ep, color=color, linestyle="--", linewidth=1.1, alpha=0.75)
        if annotate:
            ax.text(
                ep + 0.4,
                ymax - 0.04 * (ymax - ymin),
                f"{label_prefix}\n{lr:.1e}",
                color=color,
                fontsize=7.5,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.7),
            )


def plot_single_run(csv_path: Path, out_dir: Path):
    df = pd.read_csv(csv_path)
    run_name = csv_path.parent.name
    drops_router = detect_lr_drops(df, col="lr_router")
    drops_experts = detect_lr_drops(df, col="lr_experts")
    print_summary(df, run_name, drops_router)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.suptitle(f"Training & Validation Metrics — {run_name}", fontsize=13, fontweight="bold")
    epochs = df["epoch"]

    # 1. val_sisdri -> TIGER experts LR
    ax = axes[0, 0]
    ax.plot(epochs, df["val_sisdri"], color="#1f77b4", linewidth=1.8, label="val_sisdri")
    best_idx = df["val_sisdri"].idxmax()
    ax.scatter(df.loc[best_idx, "epoch"], df.loc[best_idx, "val_sisdri"], color="#1f77b4", zorder=5, s=45)
    ax.set_title(f"Validation SI-SDRi (best: {df.loc[best_idx, 'val_sisdri']:.3f} dB @ ep {int(df.loc[best_idx, 'epoch'])})")
    ax.set_ylabel("SI-SDRi (dB)")
    ax.grid(True, alpha=0.3)
    add_lr_vlines(ax, drops_experts, label_prefix="lr_exp/2", color="navy", annotate=True)

    # 2. val_route_acc -> Router LR
    ax = axes[0, 1]
    ax.plot(epochs, df["val_route_acc"], color="#2ca02c", linewidth=1.8, label="val_route_acc")
    best_acc_idx = df["val_route_acc"].idxmax()
    ax.scatter(df.loc[best_acc_idx, "epoch"], df.loc[best_acc_idx, "val_route_acc"], color="#2ca02c", zorder=5, s=45)
    ax.set_title(f"Validation Routing Accuracy (best: {df.loc[best_acc_idx, 'val_route_acc']:.2f}% @ ep {int(df.loc[best_acc_idx, 'epoch'])})")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)
    add_lr_vlines(ax, drops_router, label_prefix="lr_rtr/2", color="crimson", annotate=True)

    # 3. val_df0_mae & train_loss_cls -> Router LR
    ax = axes[1, 0]
    ax.plot(epochs, df["val_df0_mae"], color="#ff7f0e", linewidth=1.8, label="val_df0_mae (semitones)")
    if "train_loss_cls" in df.columns:
        ax.plot(epochs, df["train_loss_cls"], color="#9467bd", linewidth=1.3, alpha=0.85, label="train_loss_cls")
    best_mae_idx = df["val_df0_mae"].idxmin()
    ax.set_title(f"Delta F0 MAE & Cls Loss (best MAE: {df.loc[best_mae_idx, 'val_df0_mae']:.3f} st @ ep {int(df.loc[best_mae_idx, 'epoch'])})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Semitones / Loss")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    add_lr_vlines(ax, drops_router, label_prefix="lr_rtr/2", color="crimson", annotate=False)

    # 4. train_loss_tot & train_loss_sep -> TIGER experts LR
    ax = axes[1, 1]
    ax.plot(epochs, df["train_loss_tot"], color="#17becf", linewidth=1.6, label="train_loss_tot")
    ax.plot(epochs, df["train_loss_sep"], color="#7f7f7f", linewidth=1.6, label="train_loss_sep")
    ax.set_title("Training Losses (Total & Separation)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    add_lr_vlines(ax, drops_experts, label_prefix="lr_exp/2", color="navy", annotate=False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}_metrics.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot: {out_path}\n")


def main():
    default_csv = Path(__file__).resolve().parent.parent / "checkpoints" / "moe_tiny_2experts_from_490ep" / "metrics.csv"
    parser = argparse.ArgumentParser(description="Plot MoE metrics.csv with LR halving vertical bars.")
    parser.add_argument(
        "--csv",
        nargs="+",
        type=Path,
        default=[default_csv],
        help="Path(s) to metrics.csv file(s).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for PNG plots.",
    )
    args = parser.parse_args()

    for p in args.csv:
        if not p.exists():
            print(f"[WARNING] File not found: {p}")
            continue
        plot_single_run(p, args.out_dir)


if __name__ == "__main__":
    main()
