#!/usr/bin/env python3
"""
eval_model.py

Evaluate either a standalone TIGER checkpoint (.ckpt / .pth) or a Joint_MoE_TIGER
checkpoint (best.pt / last.pt) on EchoSet_cleaned_small (`val` or `test`).

Supports:
  - --segment none (full utterance, e.g. 6.0s) or --segment 3.0
  - --crop_mode center (default deterministic center crop)
  - --crop_mode active (deterministic crop maximizing min relative RMS of both speakers)

Outputs raw SI-SDR (comparable to Lightning val_loss), mix SI-SDR, SI-SDRi,
and (for MoE) Delta F0 MAE, routing accuracy, and per-expert breakdown.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.losses import PITLossWrapper, pairwise_neg_sisdr
from look2hear.models import TIGER
from dataset import compute_train_thresholds, load_split_records
from model import Joint_MoE_TIGER


def pick_deterministic_active_start(
    s1: np.ndarray,
    s2: np.ndarray,
    seg_len: int,
    hop: int = 1600,
) -> int:
    """
    Deterministically find the window of length `seg_len` where both speakers
    are most simultaneously active (maximizing min(rms1/rms1_full, rms2/rms2_full)).
    """
    total_len = len(s1)
    if total_len <= seg_len:
        return 0

    rms1_full = float(np.sqrt(np.mean(s1 ** 2) + 1e-12))
    rms2_full = float(np.sqrt(np.mean(s2 ** 2) + 1e-12))

    # Cumulative sum of squares for fast exact window RMS
    cs1 = np.concatenate(([0.0], np.cumsum(s1.astype(np.float64) ** 2)))
    cs2 = np.concatenate(([0.0], np.cumsum(s2.astype(np.float64) ** 2)))

    starts = list(range(0, total_len - seg_len + 1, hop))
    if starts[-1] != total_len - seg_len:
        starts.append(total_len - seg_len)

    best_start = (total_len - seg_len) // 2
    best_score = -1.0
    for st in starts:
        ed = st + seg_len
        r1 = float(np.sqrt((cs1[ed] - cs1[st]) / seg_len + 1e-12)) / rms1_full
        r2 = float(np.sqrt((cs2[ed] - cs2[st]) / seg_len + 1e-12)) / rms2_full
        score = min(r1, r2)
        if score > best_score:
            best_score = score
            best_start = st
    return best_start


class EvalEchoSetDataset(Dataset):
    def __init__(
        self,
        records: list,
        sample_rate: int = 16000,
        segment: float = None,
        crop_mode: str = "center",
    ):
        self.records = records
        self.sample_rate = sample_rate
        self.seg_len = int(round(segment * sample_rate)) if segment is not None else None
        self.crop_mode = crop_mode

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _read_mono(path: str) -> np.ndarray:
        wav, _ = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav[:, 0]
        return wav

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        mix = self._read_mono(rec["mix_path"])
        s1 = self._read_mono(rec["s1_path"])
        s2 = self._read_mono(rec["s2_path"])

        L = len(mix)
        if self.seg_len is not None:
            C = self.seg_len
            if L < C:
                pad = C - L
                mix = np.pad(mix, (0, pad), mode="constant")
                s1 = np.pad(s1, (0, pad), mode="constant")
                s2 = np.pad(s2, (0, pad), mode="constant")
            elif L > C:
                if self.crop_mode == "active":
                    start = pick_deterministic_active_start(s1, s2, C)
                else:
                    start = (L - C) // 2
                mix = mix[start : start + C]
                s1 = s1[start : start + C]
                s2 = s2[start : start + C]

        sources = np.stack([s1, s2], axis=0).astype(np.float32)
        mix = mix.astype(np.float32)

        return (
            torch.from_numpy(mix),
            torch.from_numpy(sources),
            torch.tensor(rec["delta_f0"], dtype=torch.float32),
            torch.tensor(rec["label"], dtype=torch.long),
        )


def parse_segment(val: str):
    if val is None or val.strip().lower() in ("none", "full", "all", "-1"):
        return None
    return float(val)


def infer_num_experts_from_sd(sd: dict) -> int:
    indices = set()
    for k in sd.keys():
        m = re.match(r"^experts\.(\d+)\.", k)
        if m:
            indices.add(int(m.group(1)))
    if not indices:
        raise ValueError("Could not infer num_experts from state_dict keys.")
    return max(indices) + 1


def load_model(ckpt_path: Path, model_type: str, nb_experts: int, thresholds: list, centers: list, temperature: float, device: torch.device):
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = pkg.get("state_dict", pkg) if isinstance(pkg, dict) else pkg.state_dict()

    if model_type == "auto":
        is_moe = any(k.startswith("router.") or k.startswith("experts.") for k in sd.keys())
        model_type = "moe" if is_moe else "tiger"

    if model_type == "moe":
        k_exp = nb_experts if nb_experts is not None else infer_num_experts_from_sd(sd)
        ckpt_args = pkg.get("args", {}) if isinstance(pkg, dict) else {}
        if "crop_freq" in ckpt_args:
            crop_freq = bool(ckpt_args["crop_freq"])
        else:
            crop_freq = bool(ckpt_args.get("router_init_ckpt"))
        freq_bins = int(ckpt_args.get("freq_bins", 384))
        model = Joint_MoE_TIGER(
            centers_semitones=centers,
            thresholds_semitones=thresholds,
            temperature=temperature,
            num_experts=k_exp,
            router_crop_freq=crop_freq,
            router_freq_bins=freq_bins,
        )
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        print(f"[Load MoE] crop_freq={crop_freq} (freq_bins={freq_bins})")
        return model, "moe", k_exp

    # Standalone TIGER
    clean_sd = {
        (k[len("audio_model."):] if k.startswith("audio_model.") else k): v
        for k, v in sd.items()
    }
    tiger_cfg = dict(
        out_channels=24,
        in_channels=64,
        num_blocks=4,
        upsampling_depth=5,
        win=640,
        stride=160,
        num_sources=2,
        sample_rate=16000,
    )
    conf_path = ckpt_path.parent / "conf.yml"
    if conf_path.exists():
        import yaml
        with open(conf_path, "r") as f:
            conf = yaml.safe_load(f)
        ac = conf.get("audionet", {}).get("audionet_config", {})
        for k in ("out_channels", "in_channels", "num_blocks", "upsampling_depth", "win", "stride", "num_sources", "frequency_split"):
            if k in ac:
                tiger_cfg[k] = ac[k]

    model = TIGER(**tiger_cfg)
    model.load_state_dict(clean_sd, strict=True)
    model.to(device).eval()
    return model, "tiger", 1


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    segment = parse_segment(args.segment)
    data_root = Path(args.data_root)
    parq_root = Path(args.parquet_root)

    # First peek checkpoint to know nb_experts for threshold computation
    pkg_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd_meta = pkg_meta.get("state_dict", pkg_meta) if isinstance(pkg_meta, dict) else pkg_meta.state_dict()
    is_moe_auto = any(k.startswith("router.") or k.startswith("experts.") for k in sd_meta.keys())
    eff_type = ("moe" if is_moe_auto else "tiger") if args.model_type == "auto" else args.model_type
    nb_experts = args.nb_experts
    if eff_type == "moe" and nb_experts is None:
        nb_experts = infer_num_experts_from_sd(sd_meta)
    elif eff_type == "tiger" and nb_experts is None:
        nb_experts = 5  # only used to display quintile breakdown

    t_info = compute_train_thresholds(
        data_root / "train/mix.json",
        parq_root / "egemaps_summary_train.parquet",
        num_experts=nb_experts,
    )
    thresholds = t_info["thresholds_semitones"]
    centers = t_info["centers_semitones"]

    model, model_type, k_exp = load_model(
        Path(args.ckpt), args.model_type, nb_experts, thresholds, centers, args.temperature, device
    )

    records = load_split_records(
        data_root / args.split,
        parq_root / f"egemaps_summary_{args.split}.parquet",
        thresholds,
        t_info["feature"],
    )
    ds = EvalEchoSetDataset(records, sample_rate=16000, segment=segment, crop_mode=args.crop_mode)
    bs = 1 if segment is None else args.batch_size
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    pit_wrapper = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx", threshold_byloss=False).to(device)

    sum_est_sisdr = 0.0
    sum_mix_sisdr = 0.0
    sum_sisdri = 0.0
    all_sisdri = []
    sum_mae = 0.0
    sum_correct = 0.0
    n_samples = 0

    bin_stats = {k: {"n": 0, "est_sisdr": 0.0, "mix_sisdr": 0.0, "sisdri": 0.0, "sisdri_list": []} for k in range(nb_experts)}
    use_amp = (device.type == "cuda")
    print(f"Evaluating {model_type} on {args.split} ({len(ds)} pairs, bs={bs}, device={device}, bf16={use_amp})...")

    for mix, sources, true_df0, true_bin in tqdm(loader, desc=f"Eval {args.split}", unit="batch"):
        mix = mix.to(device, non_blocking=True)
        sources = sources.to(device, non_blocking=True)
        true_df0 = true_df0.to(device, non_blocking=True)
        true_bin = true_bin.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            if model_type == "moe":
                est_sources, pred_df0, _, pred_bin = model.forward_hard(mix)
                sum_mae += torch.abs(pred_df0.float() - true_df0).sum().item()
                sum_correct += (pred_bin == true_bin).sum().item()
            else:
                est_sources = model(mix)

        est_sources = est_sources.float()

        pw_est = pairwise_neg_sisdr(est_sources, sources)
        est_sisdr, _ = pit_wrapper.find_best_perm(pw_est)
        est_sisdr = -est_sisdr

        mix_2ch = mix.unsqueeze(1).expand_as(sources)
        pw_mix = pairwise_neg_sisdr(mix_2ch, sources)
        mix_sisdr, _ = pit_wrapper.find_best_perm(pw_mix)
        mix_sisdr = -mix_sisdr

        sisdri = est_sisdr - mix_sisdr

        sum_est_sisdr += est_sisdr.sum().item()
        sum_mix_sisdr += mix_sisdr.sum().item()
        sum_sisdri += sisdri.sum().item()
        all_sisdri.extend(sisdri.detach().cpu().tolist())
        n_samples += mix.size(0)

        for i in range(mix.size(0)):
            b = int(true_bin[i].item())
            val_i = float(sisdri[i].item())
            bin_stats[b]["n"] += 1
            bin_stats[b]["est_sisdr"] += float(est_sisdr[i].item())
            bin_stats[b]["mix_sisdr"] += float(mix_sisdr[i].item())
            bin_stats[b]["sisdri"] += val_i
            bin_stats[b]["sisdri_list"].append(val_i)

    sisdri_arr = np.array(all_sisdri, dtype=np.float64)
    sisdri_mean = float(np.mean(sisdri_arr))
    sisdri_std = float(np.std(sisdri_arr))
    sisdri_var = float(np.var(sisdri_arr))

    seg_desc = "full (None)" if segment is None else f"{segment}s ({args.crop_mode})"
    print("=" * 72)
    print(f"Checkpoint : {args.ckpt}")
    print(f"Model type : {model_type} (experts={k_exp}) | Device: {device}")
    print(f"Split      : {args.split} ({n_samples} pairs) | Segment: {seg_desc}")
    print("-" * 72)
    print(f"  Raw Est SI-SDR : {sum_est_sisdr / n_samples:7.4f} dB")
    print(f"  Raw Mix SI-SDR : {sum_mix_sisdr / n_samples:7.4f} dB")
    print(f"  SI-SDRi        : {sisdri_mean:7.4f} dB  (std={sisdri_std:.4f} dB, var={sisdri_var:.4f} dB^2)")
    if model_type == "moe":
        print(f"  Delta F0 MAE   : {sum_mae / n_samples:7.4f} st")
        print(f"  Routing Acc    : {100.0 * sum_correct / n_samples:6.2f} %")
    print("-" * 72)
    print("  Breakdown by true Delta F0 bin:")
    for b in range(nb_experts):
        st = bin_stats[b]
        if st["n"] > 0:
            b_arr = np.array(st["sisdri_list"], dtype=np.float64)
            print(
                f"    Bin {b} (n={st['n']:4d}) | "
                f"Est={st['est_sisdr']/st['n']:6.2f} dB | "
                f"Mix={st['mix_sisdr']/st['n']:6.2f} dB | "
                f"SI-SDRi={st['sisdri']/st['n']:6.2f} dB "
                f"(std={np.std(b_arr):.2f}, var={np.var(b_arr):.2f})"
            )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Evaluate TIGER or Joint_MoE_TIGER on EchoSet_cleaned_small")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .pt (MoE) or .ckpt/.pth (standalone TIGER)")
    parser.add_argument("--model_type", type=str, default="auto", choices=["auto", "moe", "tiger"])
    parser.add_argument("--nb_experts", type=int, default=None, help="Override number of experts (auto-detected for MoE)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--segment", type=str, default="none", help="Segment length in seconds (e.g. '3.0') or 'none' for full")
    parser.add_argument("--crop_mode", type=str, default="center", choices=["center", "active"], help="Crop strategy when segment is set")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--data_root", type=str, default="/idiap/home/adubois/project_ma1/TIGER/DataPreProcess/EchoSet_cleaned_small")
    parser.add_argument("--parquet_root", type=str, default="/idiap/temp/adubois/EchoSet_cleaned_small")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
