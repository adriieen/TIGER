#!/usr/bin/env python3
"""Evaluate existing low-rank checkpoints (best.pt) on EchoSet test set without training."""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

LORA_DIR = Path(__file__).resolve().parent
TIGER_ROOT = Path("/idiap/home/adubois/project_ma1/TIGER")
MOE_DIR = TIGER_ROOT / "mixture_of_experts" / "classifier+moe_full_model"
for p in (str(LORA_DIR), str(MOE_DIR), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.models import TIGER
from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr, pairwise_neg_snr
from dataset import compute_train_thresholds, load_split_records, MoEEchoSetDataset
from low_rank_layers import apply_low_rank_to_tiger, count_params, estimate_macs
from train_low_rank_tiger import FAMILY_DIMS, evaluate_split, append_benchmark_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_family", choices=["small", "mid", "tiny"], required=True)
    parser.add_argument("--scope", default="sep_and_mask")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    parser.add_argument("--out_csv", type=str, default=str(LORA_DIR / "results" / "benchmark_results_eval.csv"))
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)
    thresh_info = compute_train_thresholds(data_root / "train/mix.json", parq_root / "egemaps_summary_train.parquet")
    test_ds = MoEEchoSetDataset(
        load_split_records(data_root / "test", parq_root / "egemaps_summary_test.parquet", thresh_info["thresholds_semitones"], thresh_info["feature"]),
        16000, None, False,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    oc, ic = FAMILY_DIMS[args.model_family]
    model = TIGER(out_channels=oc, in_channels=ic, num_blocks=4, upsampling_depth=5, win=640, stride=160, num_sources=2, sample_rate=16000)
    base_params = count_params(model)
    apply_low_rank_to_tiger(model, rank=args.rank, scope=args.scope, max_ratio=0.85, init_mode="kaiming")
    params_total = count_params(model)
    params_pct = 100.0 * params_total / base_params
    macs_3s = estimate_macs(model, 48000)

    ck = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device)

    pit_sisdr = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    pit_snr = PITLossWrapper(pairwise_neg_snr, pit_from="pw_mtx", threshold_byloss=False).to(device)
    _, test_sisdri, test_snri = evaluate_split(model, test_loader, pit_sisdr, pit_snr, device, use_amp=True, limit_frac=1.0, is_main=True, desc="Test")

    best_val = float(ck.get("val_sisdri", ck.get("best_val_sisdri", float("nan"))))
    ep = ck.get("epoch", "?")
    print(f"\n✅ Eval {args.model_family} {args.scope} r={args.rank} (ep={ep}) | Val={best_val:.4f} | Test SI-SDRi={test_sisdri:.4f} dB | Test SNRi={test_snri:.4f} dB")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    append_benchmark_csv(out_csv, {
        "model_family": args.model_family,
        "scope": args.scope,
        "rank_or_rho": f"r={args.rank} (ep={ep})",
        "params_total": params_total,
        "params_pct_baseline": round(params_pct, 2),
        "macs_3s": macs_3s,
        "peak_vram_mb": 0.0,
        "best_val_sisdri": round(best_val, 4),
        "test_sisdri": round(test_sisdri, 4),
        "test_snri": round(test_snri, 4),
    })


if __name__ == "__main__":
    main()
