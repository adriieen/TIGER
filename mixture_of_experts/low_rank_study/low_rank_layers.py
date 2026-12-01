#!/usr/bin/env python3
"""
low_rank_layers.py

Low-Rank factorization (Mode 1: W ≈ B @ A) and additive LoRA adapters (Mode 2: W = W_0 + (alpha/r) B @ A)
for TIGER's Conv1d(k=1) and Conv2d(k=1x1) layers, strictly respecting `groups` (e.g. groups=2 in TIGER.mask)
and enforcing the parametric profitability guard P_LR(r) <= max_ratio * P_full.

Also provides exact parameter & 3.0s-MACs counting and Phase 0 architecture table printout.
"""

import math
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import torch
import torch.nn as nn

TIGER_ROOT = Path("/idiap/home/adubois/project_ma1/TIGER")
if str(TIGER_ROOT) not in sys.path:
    sys.path.insert(0, str(TIGER_ROOT))


class LowRankConv1d(nn.Module):
    """
    Replaces nn.Conv1d(in_ch, out_ch, k=1, groups=g) with a per-group rank-r factorization:
        Conv1d(in_ch, g*r, 1, groups=g, bias=False) -> Conv1d(g*r, out_ch, 1, groups=g, bias=has_bias)
    """

    def __init__(self, conv: nn.Conv1d, rank: int, init_mode: str = "kaiming"):
        super().__init__()
        assert conv.kernel_size == (1,), f"LowRankConv1d expects kernel_size=(1,), got {conv.kernel_size}"
        g = conv.groups
        in_ch = conv.in_channels
        out_ch = conv.out_channels
        has_bias = conv.bias is not None

        self.in_channels = in_ch
        self.out_channels = out_ch
        self.groups = g
        self.rank = rank

        self.A = nn.Conv1d(
            in_ch, g * rank, kernel_size=1, stride=conv.stride,
            padding=conv.padding, dilation=conv.dilation, groups=g, bias=False
        )
        self.B = nn.Conv1d(
            g * rank, out_ch, kernel_size=1, stride=1,
            padding=0, dilation=1, groups=g, bias=has_bias
        )

        if init_mode == "svd":
            self._init_svd_from_conv(conv)
        elif init_mode == "kaiming":
            self._init_kaiming(conv)
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    @torch.no_grad()
    def _init_kaiming(self, conv: nn.Conv1d):
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.B.weight, a=math.sqrt(5))
        if conv.bias is not None:
            self.B.bias.data.copy_(conv.bias.data)

    @torch.no_grad()
    def _init_svd_from_conv(self, conv: nn.Conv1d):
        g = self.groups
        w = conv.weight.data.squeeze(-1)  # (out_ch, in_ch // g)
        out_per_g = conv.out_channels // g
        in_per_g = conv.in_channels // g

        wA_list, wB_list = [], []
        for j in range(g):
            wj = w[j * out_per_g : (j + 1) * out_per_g, :]
            U, S, Vh = torch.linalg.svd(wj.float(), full_matrices=False)
            r_eff = min(self.rank, S.numel())
            sq_S = torch.sqrt(S[:r_eff])
            Bj = torch.zeros(out_per_g, self.rank, dtype=wj.dtype, device=wj.device)
            Aj = torch.zeros(self.rank, in_per_g, dtype=wj.dtype, device=wj.device)
            Bj[:, :r_eff] = U[:, :r_eff] * sq_S.unsqueeze(0)
            Aj[:r_eff, :] = sq_S.unsqueeze(1) * Vh[:r_eff, :]
            wB_list.append(Bj)
            wA_list.append(Aj)

        self.A.weight.data.copy_(torch.cat(wA_list, dim=0).unsqueeze(-1))
        self.B.weight.data.copy_(torch.cat(wB_list, dim=0).unsqueeze(-1))
        if conv.bias is not None:
            self.B.bias.data.copy_(conv.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))


class LowRankConv2d(nn.Module):
    """
    Replaces nn.Conv2d(in_ch, out_ch, k=(1,1), groups=g) with a per-group rank-r factorization.
    """

    def __init__(self, conv: nn.Conv2d, rank: int, init_mode: str = "kaiming"):
        super().__init__()
        assert conv.kernel_size == (1, 1), f"LowRankConv2d expects kernel_size=(1,1), got {conv.kernel_size}"
        g = conv.groups
        in_ch = conv.in_channels
        out_ch = conv.out_channels
        has_bias = conv.bias is not None

        self.in_channels = in_ch
        self.out_channels = out_ch
        self.groups = g
        self.rank = rank

        self.A = nn.Conv2d(
            in_ch, g * rank, kernel_size=1, stride=conv.stride,
            padding=conv.padding, dilation=conv.dilation, groups=g, bias=False
        )
        self.B = nn.Conv2d(
            g * rank, out_ch, kernel_size=1, stride=1,
            padding=0, dilation=1, groups=g, bias=has_bias
        )

        if init_mode == "svd":
            self._init_svd_from_conv(conv)
        elif init_mode == "kaiming":
            self._init_kaiming(conv)
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    @torch.no_grad()
    def _init_kaiming(self, conv: nn.Conv2d):
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.B.weight, a=math.sqrt(5))
        if conv.bias is not None:
            self.B.bias.data.copy_(conv.bias.data)

    @torch.no_grad()
    def _init_svd_from_conv(self, conv: nn.Conv2d):
        g = self.groups
        w = conv.weight.data.squeeze(-1).squeeze(-1)  # (out_ch, in_ch // g)
        out_per_g = conv.out_channels // g
        in_per_g = conv.in_channels // g

        wA_list, wB_list = [], []
        for j in range(g):
            wj = w[j * out_per_g : (j + 1) * out_per_g, :]
            U, S, Vh = torch.linalg.svd(wj.float(), full_matrices=False)
            r_eff = min(self.rank, S.numel())
            sq_S = torch.sqrt(S[:r_eff])
            Bj = torch.zeros(out_per_g, self.rank, dtype=wj.dtype, device=wj.device)
            Aj = torch.zeros(self.rank, in_per_g, dtype=wj.dtype, device=wj.device)
            Bj[:, :r_eff] = U[:, :r_eff] * sq_S.unsqueeze(0)
            Aj[:r_eff, :] = sq_S.unsqueeze(1) * Vh[:r_eff, :]
            wB_list.append(Bj)
            wA_list.append(Aj)

        self.A.weight.data.copy_(torch.cat(wA_list, dim=0).unsqueeze(-1).unsqueeze(-1))
        self.B.weight.data.copy_(torch.cat(wB_list, dim=0).unsqueeze(-1).unsqueeze(-1))
        if conv.bias is not None:
            self.B.bias.data.copy_(conv.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))


class MultiExpertLoRAConv1d(nn.Module):
    """
    Additive Multi-Expert LoRA wrapper around a shared Conv1d(k=1):
        y_k(x) = base(x) + (alpha / r) * B_k(A_k(x))
    where active_expert_idx selects k in {0..K-1}.
    """

    def __init__(self, base_conv: nn.Conv1d, num_experts: int, rank: int, alpha: Optional[float] = None):
        super().__init__()
        self.base = base_conv
        self.num_experts = num_experts
        self.rank = rank
        self.alpha = float(2 * rank) if alpha is None else float(alpha)
        self.scaling = self.alpha / float(rank)
        self.active_expert = 0

        g = base_conv.groups
        self.lora_A = nn.ModuleList([
            nn.Conv1d(
                base_conv.in_channels, g * rank, kernel_size=1, stride=base_conv.stride,
                padding=base_conv.padding, dilation=base_conv.dilation, groups=g, bias=False
            )
            for _ in range(num_experts)
        ])
        self.lora_B = nn.ModuleList([
            nn.Conv1d(
                g * rank, base_conv.out_channels, kernel_size=1, stride=1,
                padding=0, dilation=1, groups=g, bias=False
            )
            for _ in range(num_experts)
        ])

        for k in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A[k].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[k].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.active_expert
        return self.base(x) + self.scaling * self.lora_B[k](self.lora_A[k](x))


class MultiExpertLoRAConv2d(nn.Module):
    """
    Additive Multi-Expert LoRA wrapper around a shared Conv2d(k=(1,1)):
        y_k(x) = base(x) + (alpha / r) * B_k(A_k(x))
    """

    def __init__(self, base_conv: nn.Conv2d, num_experts: int, rank: int, alpha: Optional[float] = None):
        super().__init__()
        self.base = base_conv
        self.num_experts = num_experts
        self.rank = rank
        self.alpha = float(2 * rank) if alpha is None else float(alpha)
        self.scaling = self.alpha / float(rank)
        self.active_expert = 0

        g = base_conv.groups
        self.lora_A = nn.ModuleList([
            nn.Conv2d(
                base_conv.in_channels, g * rank, kernel_size=1, stride=base_conv.stride,
                padding=base_conv.padding, dilation=base_conv.dilation, groups=g, bias=False
            )
            for _ in range(num_experts)
        ])
        self.lora_B = nn.ModuleList([
            nn.Conv2d(
                g * rank, base_conv.out_channels, kernel_size=1, stride=1,
                padding=0, dilation=1, groups=g, bias=False
            )
            for _ in range(num_experts)
        ])

        for k in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A[k].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[k].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.active_expert
        return self.base(x) + self.scaling * self.lora_B[k](self.lora_A[k](x))


def resolve_layer_rank(mod: nn.Module, rank: Optional[int] = None, rho: Optional[float] = None) -> int:
    if rank is not None:
        return int(rank)
    if rho is not None:
        in_g = mod.in_channels // mod.groups
        out_g = mod.out_channels // mod.groups
        return max(2, int(math.floor(rho * min(in_g, out_g))))
    raise ValueError("Either `rank` or `rho` must be provided.")


def should_factorize(
    name: str,
    mod: nn.Module,
    rank: Optional[int] = None,
    rho: Optional[float] = None,
    scope: str = "sep_and_mask",
    max_ratio: float = 0.85,
) -> Tuple[bool, int]:
    """
    Eligibility guard for TIGER Conv1d/Conv2d layers:
    - Only 1x1 convolutions, never depthwise (groups == in_channels and in_channels > 2).
    - Respects scope: 'none', 'separator_only', 'separator_no_attn', 'sep_and_mask', 'all_eligible'.
    - Strict parametric profitability: P_LR(r) <= max_ratio * P_full.
    """
    if scope == "none":
        return False, 0
    if not isinstance(mod, (nn.Conv1d, nn.Conv2d)):
        return False, 0
    if any(k != 1 for k in mod.kernel_size):
        return False, 0
    if mod.groups == mod.in_channels and mod.in_channels > 2:
        return False, 0

    if scope == "separator_only" and not name.startswith("separator."):
        return False, 0
    elif scope == "separator_no_attn" and (
        not name.startswith("separator.")
        or any(tok in name for tok in ("Queries", "Keys", "Values"))
    ):
        return False, 0
    elif scope == "sep_and_mask" and not (
        name.startswith("separator.") or name.startswith("mask.")
    ):
        return False, 0
    elif scope not in ("separator_only", "separator_no_attn", "sep_and_mask", "all_eligible"):
        raise ValueError(f"Unknown scope: {scope}")

    r = resolve_layer_rank(mod, rank=rank, rho=rho)
    p_full = (mod.in_channels * mod.out_channels) / mod.groups
    p_lr = r * (mod.in_channels + mod.out_channels)
    return (p_lr <= max_ratio * p_full), r


def _set_submodule(root: nn.Module, target_name: str, new_module: nn.Module):
    parts = target_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def apply_low_rank_to_tiger(
    model: nn.Module,
    rank: Optional[int] = None,
    rho: Optional[float] = None,
    scope: str = "sep_and_mask",
    max_ratio: float = 0.85,
    init_mode: str = "kaiming",
) -> List[Dict]:
    """
    Replaces eligible Conv1d(1) / Conv2d(1x1) layers in `model` with LowRankConv1d / LowRankConv2d.
    Returns a list of replaced layer summaries.
    """
    if scope == "none":
        return []

    targets = []
    for name, mod in list(model.named_modules()):
        ok, r = should_factorize(name, mod, rank=rank, rho=rho, scope=scope, max_ratio=max_ratio)
        if ok:
            targets.append((name, mod, r))

    replaced = []
    for name, mod, r in targets:
        p_full = int((mod.in_channels * mod.out_channels) // mod.groups)
        p_lr = int(r * (mod.in_channels + mod.out_channels))
        if isinstance(mod, nn.Conv1d):
            new_mod = LowRankConv1d(mod, rank=r, init_mode=init_mode)
        else:
            new_mod = LowRankConv2d(mod, rank=r, init_mode=init_mode)
        _set_submodule(model, name, new_mod)
        replaced.append({
            "name": name,
            "type": type(mod).__name__,
            "in_ch": mod.in_channels,
            "out_ch": mod.out_channels,
            "groups": mod.groups,
            "rank": r,
            "p_full": p_full,
            "p_lr": p_lr,
        })
    return replaced


def apply_lora_to_tiger(
    model: nn.Module,
    num_experts: int = 5,
    rank: Optional[int] = None,
    rho: Optional[float] = None,
    scope: str = "sep_and_mask",
    max_ratio: float = 0.85,
    alpha: Optional[float] = None,
) -> List[Dict]:
    """
    Wraps eligible Conv1d(1) / Conv2d(1x1) layers in `model` with MultiExpertLoRAConv1d / 2d.
    """
    targets = []
    for name, mod in list(model.named_modules()):
        ok, r = should_factorize(name, mod, rank=rank, rho=rho, scope=scope, max_ratio=max_ratio)
        if ok:
            targets.append((name, mod, r))

    wrapped = []
    for name, mod, r in targets:
        if isinstance(mod, nn.Conv1d):
            new_mod = MultiExpertLoRAConv1d(mod, num_experts=num_experts, rank=r, alpha=alpha)
        else:
            new_mod = MultiExpertLoRAConv2d(mod, num_experts=num_experts, rank=r, alpha=alpha)
        _set_submodule(model, name, new_mod)
        wrapped.append({
            "name": name,
            "type": type(mod).__name__,
            "in_ch": mod.in_channels,
            "out_ch": mod.out_channels,
            "groups": mod.groups,
            "rank": r,
        })
    return wrapped


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def estimate_macs(model: nn.Module, input_length: int = 48000, device: Optional[str] = None) -> int:
    """
    Exact hook-based MACs counter for Conv1d, Conv2d, ConvTranspose1d, and Linear
    over a single mono waveform of length `input_length` (default 3.0s @ 16kHz = 48000).
    """
    was_training = model.training
    orig_device = next(model.parameters()).device
    run_device = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else orig_device
    )
    if run_device != orig_device:
        model = model.to(run_device)
    model.eval()
    total_macs = [0]
    hooks = []

    def conv1d_hook(mod, inp, out):
        # out: (B, C_out, L_out)
        b, c_out, l_out = out.shape
        k = mod.kernel_size[0]
        c_in_per_g = mod.in_channels // mod.groups
        total_macs[0] += b * c_out * l_out * c_in_per_g * k

    def conv2d_hook(mod, inp, out):
        # out: (B, C_out, H_out, W_out)
        b, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        c_in_per_g = mod.in_channels // mod.groups
        total_macs[0] += b * c_out * h_out * w_out * c_in_per_g * kh * kw

    def convt1d_hook(mod, inp, out):
        x = inp[0]
        b, c_in, l_in = x.shape
        k = mod.kernel_size[0]
        c_out_per_g = mod.out_channels // mod.groups
        total_macs[0] += b * c_in * l_in * c_out_per_g * k

    def linear_hook(mod, inp, out):
        x = inp[0]
        n_vecs = x.numel() // mod.in_features
        total_macs[0] += n_vecs * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.ConvTranspose1d):
            hooks.append(m.register_forward_hook(convt1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    dummy = torch.zeros(1, input_length, device=run_device)
    _ = model(dummy)

    for h in hooks:
        h.remove()
    if run_device != orig_device:
        model.to(orig_device)
    if was_training:
        model.train()
    return int(total_macs[0])


def run_phase0_audit():
    """Phase 0 Verification: Exact (scope, r) -> (params_total, MACs_3s) table without training."""
    from look2hear.models import TIGER

    configs = [
        ("TIGER-small (128/256)", 128, 256, ["none", "separator_only", "sep_and_mask"], [48, 32, 24, 16, 12, 8, 4]),
        ("TIGER-mid (64/128)",    64,  128, ["none", "separator_only", "sep_and_mask"], [24, 16, 12, 8, 4]),
        ("TIGER-tiny (24/64)",    24,  64,  ["none", "separator_no_attn", "sep_and_mask"], [16, 12, 8, 6, 4, 2]),
    ]

    print("=" * 98)
    print(f"{'Model Family':<24} {'Scope':<19} {'Rank':>5} {'Layers':>7} {'Params':>10} {'% Base':>8} {'MACs (3s)':>14}")
    print("=" * 98)

    for label, oc, ic, scopes, ranks in configs:
        base_m = TIGER(out_channels=oc, in_channels=ic, num_blocks=4, upsampling_depth=5, win=640, stride=160, num_sources=2, sample_rate=16000)
        base_p = count_params(base_m)
        base_macs = estimate_macs(base_m, 48000)
        print(f"{label:<24} {'baseline_full':<19} {'-':>5} {0:>7} {base_p:>10,} {'100.0%':>8} {base_macs/1e9:>11.3f} G")

        for sc in scopes:
            if sc == "none":
                continue
            for r in ranks:
                m = TIGER(out_channels=oc, in_channels=ic, num_blocks=4, upsampling_depth=5, win=640, stride=160, num_sources=2, sample_rate=16000)
                rep = apply_low_rank_to_tiger(m, rank=r, scope=sc, max_ratio=0.85, init_mode="kaiming")
                for row in rep:
                    assert row["p_lr"] < row["p_full"], f"Profitability guard failed on {row}"
                p = count_params(m)
                macs = estimate_macs(m, 48000)
                pct = 100.0 * p / base_p
                print(f"{label:<24} {sc:<19} {r:>5} {len(rep):>7} {p:>10,} {pct:>7.1f}% {macs/1e9:>11.3f} G")
        print("-" * 98)


if __name__ == "__main__":
    run_phase0_audit()
