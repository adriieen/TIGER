#!/usr/bin/env python3
"""
eval_experts_specialization.py

Idiap-ready single-pass test evaluation for Joint_MoE_TIGER checkpoints:
Computes BOTH in a single pass over the full test set (2650 pairs):
  1. Individual Expert Specialization Matrix (Expert 0 alone, Expert 1 alone,
     overall & per true Delta F0 bin, plus Diagonal Advantage).
  2. Oracle Routing vs Real Router analysis (Routing Acc, Delta F0 MAE,
     Real Router SI-SDRi, Oracle SI-SDRi, and per-bin Gap).

Saves `<name>_specialization.txt/.json` and `<name>_oracle.txt/.json` in `--out_dir`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr
from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset
from model import Joint_MoE_TIGER


def per_sample_sisdr(pit_wrapper: PITLossWrapper, ests: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    pw_mtx = pairwise_neg_sisdr(ests, targets)
    min_neg_sisdr, _ = pit_wrapper.find_best_perm(pw_mtx)
    return -min_neg_sisdr


@torch.no_grad()
def evaluate_specialization_and_oracle(args):
    ckpt_p = Path(args.ckpt)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    use_amp = (device.type == "cuda")

    pkg = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = pkg.get("state_dict", pkg) if isinstance(pkg, dict) else pkg.state_dict()
    ckpt_args = pkg.get("args", {}) if isinstance(pkg, dict) else {}

    nb_experts = int(ckpt_args.get("nb_experts", 2))
    data_r = Path(args.data_root)
    parq_r = Path(args.parquet_root)

    t_info = compute_train_thresholds(
        data_r / "train/mix.json",
        parq_r / "egemaps_summary_train.parquet",
        num_experts=nb_experts,
    )
    thresholds = pkg.get("thresholds", t_info["thresholds_semitones"])
    centers = pkg.get("centers", t_info["centers_semitones"])

    if "crop_freq" in ckpt_args:
        crop_freq = bool(ckpt_args["crop_freq"])
    else:
        crop_freq = bool(ckpt_args.get("router_init_ckpt"))
    freq_bins = int(ckpt_args.get("freq_bins", 384))
    temperature = float(args.temperature if args.temperature is not None else ckpt_args.get("temperature", 1.0))

    model = Joint_MoE_TIGER(
        centers_semitones=centers,
        thresholds_semitones=thresholds,
        temperature=temperature,
        num_experts=nb_experts,
        router_crop_freq=crop_freq,
        router_freq_bins=freq_bins,
    )
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    test_records = load_split_records(
        data_r / "test",
        parq_r / "egemaps_summary_test.parquet",
        thresholds,
        t_info["feature"],
    )
    test_ds = MoEEchoSetDataset(test_records, sample_rate=16000, segment=None, is_train=False)
    loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    pit_wrapper = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)

    all_scores = {k: [] for k in range(nb_experts)}
    bin_scores = {k: {b: [] for b in range(nb_experts)} for k in range(nb_experts)}
    router_vals, oracle_vals = [], []
    bin_router = {b: [] for b in range(nb_experts)}
    bin_oracle = {b: [] for b in range(nb_experts)}
    n_correct = 0
    mae_sum = 0.0

    for mix, sources, true_df0, true_bin in tqdm(loader, desc=f"Spec+Oracle ({args.name})"):
        mix = mix.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)
        true_df0 = true_df0.to(device, non_blocking=True)
        k_true = int(true_bin.item())

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_df0, _, pred_bin = model.router.route(mix)
            k_pred = int(pred_bin.item())
            ests = [model.experts[k](mix) for k in range(nb_experts)]

        mix_2ch = mix.unsqueeze(1).expand_as(sources)
        mix_sisdr = per_sample_sisdr(pit_wrapper, mix_2ch, sources).item()

        sisdri_k = []
        for k in range(nb_experts):
            sd_k = per_sample_sisdr(pit_wrapper, ests[k].float(), sources).item() - mix_sisdr
            sisdri_k.append(sd_k)
            all_scores[k].append(sd_k)
            bin_scores[k][k_true].append(sd_k)

        router_vals.append(sisdri_k[k_pred])
        oracle_vals.append(sisdri_k[k_true])
        bin_router[k_true].append(sisdri_k[k_pred])
        bin_oracle[k_true].append(sisdri_k[k_true])
        n_correct += int(k_pred == k_true)
        mae_sum += float(torch.abs(pred_df0 - true_df0).item())

    n_total = len(router_vals)
    meta = {
        "name": args.name,
        "ckpt": str(ckpt_p),
        "nb_experts": nb_experts,
        "crop_freq": crop_freq,
        "freq_bins": freq_bins,
        "temperature": temperature,
        "n_test": n_total,
    }

    # --- 1. Specialization report ---
    spec_lines = [
        "=" * 76,
        f"INDIVIDUAL EXPERT SPECIALIZATION MATRIX ({args.name})",
        f"Checkpoint   : {ckpt_p}",
        f"Test samples : {n_total} | Experts: {nb_experts}",
        "-" * 76,
    ]
    spec_summary = {}
    for k in range(nb_experts):
        overall = float(np.mean(all_scores[k]))
        bins_k = {str(b): float(np.mean(bin_scores[k][b])) for b in range(nb_experts)}
        spec_summary[f"expert_{k}"] = {"overall_sisdri": overall, "bins": bins_k}
        bin_str = " | ".join(f"Bin {b}={bins_k[str(b)]:6.2f} dB" for b in range(nb_experts))
        spec_lines.append(f"  Expert {k} alone | Overall={overall:7.4f} dB | {bin_str}")

    if nb_experts == 2:
        e0_b0 = spec_summary["expert_0"]["bins"]["0"]
        e1_b0 = spec_summary["expert_1"]["bins"]["0"]
        e0_b1 = spec_summary["expert_0"]["bins"]["1"]
        e1_b1 = spec_summary["expert_1"]["bins"]["1"]
        spec_lines.extend([
            "-" * 76,
            "  Specialization Check (Diagonal Advantage):",
            f"    On Bin 0 (low  Delta F0): Expert 0 - Expert 1 = {e0_b0 - e1_b0:+6.3f} dB",
            f"    On Bin 1 (high Delta F0): Expert 1 - Expert 0 = {e1_b1 - e0_b1:+6.3f} dB",
        ])
    spec_lines.append("=" * 76)
    spec_report = "\n".join(spec_lines)

    # --- 2. Oracle report ---
    mean_r = float(np.mean(router_vals))
    mean_o = float(np.mean(oracle_vals))
    gap = mean_o - mean_r
    acc = 100.0 * n_correct / max(n_total, 1)
    mae = mae_sum / max(n_total, 1)

    ora_lines = [
        "=" * 76,
        f"ORACLE ROUTING ANALYSIS ({args.name})",
        f"Checkpoint   : {ckpt_p}",
        f"Router cfg   : crop_freq={crop_freq} (bins={freq_bins}), T={temperature}",
        f"Test samples : {n_total} | Routing Acc: {acc:.2f}% | Delta F0 MAE: {mae:.4f} st",
        "-" * 76,
        f"  Real Router SI-SDRi : {mean_r:7.4f} dB (std={np.std(router_vals):.4f})",
        f"  Oracle      SI-SDRi : {mean_o:7.4f} dB (std={np.std(oracle_vals):.4f})",
        f"  Routing Loss (Gap)  : {gap:+7.4f} dB  (Oracle - Router)",
        "-" * 76,
        "  Per-Bin Breakdown:",
    ]
    bin_summary = {}
    for b in range(nb_experts):
        rk = float(np.mean(bin_router[b]))
        ok = float(np.mean(bin_oracle[b]))
        gk = ok - rk
        bin_summary[str(b)] = {"n": len(bin_router[b]), "router_sisdri": rk, "oracle_sisdri": ok, "gap_db": gk}
        ora_lines.append(
            f"    Bin {b} (n={len(bin_router[b]):4d}) | Router={rk:6.2f} dB | Oracle={ok:6.2f} dB | Gap={gk:+6.3f} dB"
        )
    ora_lines.append("=" * 76)
    ora_report = "\n".join(ora_lines)

    print("\n" + spec_report + "\n\n" + ora_report)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}_specialization.txt").write_text(spec_report + "\n", encoding="utf-8")
    (out_dir / f"{args.name}_specialization.json").write_text(
        json.dumps({"meta": meta, "experts": spec_summary}, indent=2), encoding="utf-8"
    )
    (out_dir / f"{args.name}_oracle.txt").write_text(ora_report + "\n", encoding="utf-8")
    (out_dir / f"{args.name}_oracle.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "routing_acc_pct": acc,
                "df0_mae_st": mae,
                "router_sisdri": mean_r,
                "oracle_sisdri": mean_o,
                "routing_gap_db": gap,
                "bins": bin_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Idiap single-pass Expert Specialization + Oracle Routing evaluation.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to MoE best.pt checkpoint")
    parser.add_argument("--name", type=str, required=True, help="Output prefix (e.g. moe_300ep_lr_5e-4)")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save reports")
    parser.add_argument("--temperature", type=float, default=None, help="Optional temperature override")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    args = parser.parse_args()
    evaluate_specialization_and_oracle(args)


if __name__ == "__main__":
    main()
