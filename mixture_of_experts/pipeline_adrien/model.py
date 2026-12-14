#!/usr/bin/env python3
"""
model.py

Joint MoE Speech Separation Model (`Joint_MoE_TIGER`):
- Router: `DeltaF0Router` (channels=(8,16,32,64), mode="regression"),
  initialized from scratch, trained with SmoothL1 + gradient from MoE separation.
- `num_experts` TIGER Tiny Specialists, initialized from scratch (or pretrained ckpt):
  out_channels=24, in_channels=64, num_blocks=4, upsampling_depth=5,
  win=640, stride=160, num_sources=2, sample_rate=16000.

Training objective (Method B):
  L_total = sum_k p_k * L_PIT(est_k, targets) + lambda_cls * SmoothL1(pred_df0, true_df0)
Testing / Validation Hard-Routing:
  Routes each mixture strictly to expert k* = argmax_k p_k.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

TIGER_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = Path(__file__).resolve().parent
for p in (str(MOE_ROOT), str(TIGER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from look2hear.models import TIGER
from router_model import DeltaF0Router


class Joint_MoE_TIGER(nn.Module):
    def __init__(
        self,
        centers_semitones: list,
        thresholds_semitones: list,
        temperature: float = 1.0,
        router_channels: tuple = (8, 16, 32, 64),
        router_dropout: float = 0.1,
        num_experts: int = 5,
        freeze_router: bool = False,
        router_crop_freq: bool = True,
        router_freq_bins: int = 384,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.freeze_router = freeze_router

        # Thresholds, centers & temperature are stored directly inside self.router
        self.router = DeltaF0Router(
            num_experts=num_experts,
            sample_rate=16000,
            channels=router_channels,
            dropout=router_dropout,
            mode="regression",
            thresholds=thresholds_semitones,
            centers=centers_semitones, # centers can be set to None, and then they are computed back by the router, but thresholds cannot be None
            temperature=temperature,
            crop_freq=router_crop_freq,
            freq_bins=router_freq_bins,
        )

        # `num_experts` TIGER Tiny Specialists
        self.experts = nn.ModuleList([
            TIGER(
                out_channels=24,
                in_channels=64,
                num_blocks=4,
                upsampling_depth=5,
                win=640,
                stride=160,
                num_sources=2,
                sample_rate=16000,
            )
            for _ in range(num_experts)
        ])

        if self.freeze_router:
            self.set_router_frozen(True)

    def set_router_frozen(self, frozen: bool = True) -> None:
        """Freeze or unfreeze router weights and keep router in eval mode when frozen."""
        self.freeze_router = frozen
        for p in self.router.parameters():
            p.requires_grad = not frozen
        if frozen:
            self.router.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_router:
            self.router.eval()
        return self

    def forward(self, mix: torch.Tensor):
        """
        Runs router + all `num_experts` TIGER Tiny experts.
        Returns:
            pred_df0: (B,)
            probs: (B, num_experts)
            predicted_expert: (B,)
            estimated_sources_list: list of `num_experts` tensors, each of shape (B, 2, L)
        """

        # pitch diff, probabilities, routed expert index from router
        if self.freeze_router:
            with torch.no_grad():
                pred_df0, probs, predicted_expert = self.router.route(mix)
        else:
            pred_df0, probs, predicted_expert = self.router.route(mix)

        # run all experts
        estimated_sources_list = [expert(mix) for expert in self.experts]

        return pred_df0, probs, predicted_expert, estimated_sources_list



    @torch.no_grad()
    def forward_hard(self, mix: torch.Tensor):
        """
        Hard-routing inference pass: each sample is routed only to its assigned specialist.
        Returns:
            estimated_sources: (B, 2, L)
            pred_df0: (B,)
            probs: (B, num_experts)
            predicted_expert: (B,)
        """


        was_training = self.training

        self.eval() # no dropout at inference
        pred_df0, probs, predicted_expert = self.router.route(mix) # (B,L) --> router --> (B,), (B, num_experts), (B,)


        batch_size = mix.size(0)

        if batch_size == 1: # Direct call when B=1

            k = int(predicted_expert.item())
            estimated_sources = self.experts[k](mix)
        
        
        
        else: # per-sample call when B>1 (different samples in a batch may pick different experts k)

            estimated_sources = torch.cat([
                self.experts[int(k.item())](mix[sample : sample + 1])
                for sample, k in enumerate(predicted_expert)
            ], dim=0)

        if was_training:
            self.train()
        return estimated_sources, pred_df0, probs, predicted_expert
