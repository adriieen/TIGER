#!/usr/bin/env python3
"""
router_model.py

Autonomous definition of `DeltaF0Router`:
A lightweight 2D-ResNet acoustic regime router operating on raw 16 kHz mono
mixed speech waveforms `(B, L)` to route mixtures across `num_experts` Delta F0
regimes for specialized TIGER experts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock2D(nn.Module):
    """Standard 2D Residual Block with 1x1 projection shortcut on resolution changes."""

    def __init__(self, in_channels: int, out_channels: int, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        # [MODIF] GroupNorm(1, C) instead of BatchNorm2d(C): batch-size invariant (safe for BS=2 & train/eval)
        self.bn1 = nn.GroupNorm(1, out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        # [MODIF] GroupNorm(1, C) instead of BatchNorm2d(C)
        self.bn2 = nn.GroupNorm(1, out_channels)

        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                # [MODIF] GroupNorm(1, C) instead of BatchNorm2d(C)
                nn.GroupNorm(1, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.act(out)


class DeltaF0Router(nn.Module):
    """
    STFT Front-end + ResNet2D Backbone for `num_experts`-way Delta F0 routing.

    STFT Front-end:
        - fs = 16000 Hz
        - n_fft = 2000 (df = 8.0 Hz/bin), win_length = 2000 (125 ms), hop_length = 500 (31.25 ms)
        - Hann window registered as buffer
        - Log-magnitude: log(|X| + 1e-6)
        - Frequency crop: first 375 bins [0 Hz, 3000 Hz[ --> or not...
        - Per-utterance CMVN over (F, T)
    """

    def __init__(
        self,
        num_experts: int = 5,
        sample_rate: int = 16000,
        n_fft: int = 2048,
        win_length: int = 2048,
        hop_length: int = 512,
        crop_freq: bool = True,
        freq_bins: int = 384,
        channels: tuple = (8, 16, 32, 64),
        dropout: float = 0.4,
        mode: str = "regression",

        # Added thresholds, optional centers & temperature directly on the router
        thresholds=None,
        centers=None,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.crop_freq = bool(crop_freq)
        self.freq_bins = int(freq_bins)
        self.channels = tuple(channels)
        self.mode = mode
        self.temperature = float(temperature)

        c1, c2, c3, c4 = self.channels
        self.register_buffer("window", torch.hann_window(win_length))

        # Fixed thresholds (and optional explicit centers) initialized once at router creation
        if self.mode == "regression":
            if thresholds is None:
                raise ValueError(f"`thresholds` ({self.num_experts - 1} semitone boundaries) must be provided at init when mode='regression'.")
            torch_thresholds = torch.as_tensor(thresholds, dtype=torch.float32)
            if torch_thresholds.numel() != self.num_experts - 1:
                raise ValueError(f"Expected {self.num_experts - 1} thresholds, got {torch_thresholds.numel()}.")
            torch_centers = torch.as_tensor(centers, dtype=torch.float32) if centers is not None else self.get_centers_from_thresholds(torch_thresholds)
            self.register_buffer("thresholds", torch_thresholds)
            self.register_buffer("centers", torch_centers)
        else:
            self.register_buffer("thresholds", None)
            self.register_buffer("centers", None)

        # Stem: (B, 1, 1025, T) -> (B, c1, 512, T)
        self.stem = nn.Sequential(
            nn.Conv2d(
                1,
                c1,
                kernel_size=(7, 5),
                stride=(2, 1),
                padding=(3, 2),
                bias=False,
            ),
            # [MODIF] GroupNorm(1, c1) instead of BatchNorm2d(c1)
            nn.GroupNorm(1, c1),
            nn.GELU(),
        )

        # Residual Stages
        self.stage1 = nn.Sequential(
            ResidualBlock2D(c1, c1, stride=(1, 1)),
            ResidualBlock2D(c1, c1, stride=(1, 1)),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock2D(c1, c2, stride=(2, 2)),
            ResidualBlock2D(c2, c2, stride=(1, 1)),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock2D(c2, c3, stride=(2, 2)),
            ResidualBlock2D(c3, c3, stride=(1, 1)),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock2D(c3, c4, stride=(2, 2)),
            ResidualBlock2D(c4, c4, stride=(1, 1)),
        )

        # Duration-invariant aggregation & head
        out_dim = 1 if mode == "regression" else num_experts


        self.pool = nn.AdaptiveAvgPool2d((1, 1))


        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4, out_dim),
        )

    def compute_log_stft(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Convert raw waveform (B, L) or (B, 1, L) into normalized log-spectrogram (B, 1, nfft//2+1, T).
        """
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)

        X = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        # Magnitude + log compression
        M = torch.abs(X) + 1e-6
        S = torch.log(M)

        # Keep [0 Hz, 3000 Hz[ (384 bins for n_fft=2048 @ 16 kHz) when crop_freq=True
        if self.crop_freq:
            S = S[:, :self.freq_bins, :]

        # Per-utterance CMVN over (F, T)
        mean = S.mean(dim=(-2, -1), keepdim=True)
        std = S.std(dim=(-2, -1), keepdim=True) + 1e-6
        S_norm = (S - mean) / std

        return S_norm.unsqueeze(1)  # (B, 1, F_crop, T)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: Tensor of shape (B, L) or (B, 1, L) at 16 kHz.
        Returns
        if mode == classification:
            logits: Raw class logits of shape (B, num_experts).
        else:
            logits: Raw regression logits of shape (B, 1) with the predicted semitone difference between the pitches of the 2 speakers.
        """

        x = self.compute_log_stft(waveform) # (B,L)->(B,1,F,T)
        x = self.stem(x) # (B,c1,F/2,T)
        x = self.stage1(x) # (B,c1,F/2,T)
        x = self.stage2(x) # (B,c2,F/4,T)
        x = self.stage3(x) # (B,c3,F/8,T)
        x = self.stage4(x) # (B,c4,F/16,T)
        x = self.pool(x) # (B,c4,1,1)
        return self.head(x) # (B,out_dim) -> (B,1) if regression or (B,num_experts) if classification.


    @staticmethod
    def get_centers_from_thresholds(th: torch.Tensor) -> torch.Tensor:
        """Compute K bin centers generically from (K-1) semitone thresholds."""
        parts = [0.5 * th[0]]
        for i in range(1, th.numel()):
            parts.append(0.5 * (th[i - 1] + th[i]))
        tail_offset = 3.9 if th.numel() == 1 else 2.0
        parts.append(th[-1] + tail_offset)
        return torch.stack(parts)



    # Uses fixed self.thresholds & self.centers directly
    def route(self, waveform: torch.Tensor):
        """
        Unified differentiable routing method (used in both training & inference).

        Returns:

            raw_pred:
                (B,) predicted Delta F0 in semitones if mode='regression', else (B, num_experts) logits.

            probs:
                Soft routing weights (B, num_experts) used to weight expert losses.

            expert_idx:
                Discrete hard-routing indices in {0..num_experts-1}.
        """
        if waveform.dim() == 1:  # (L,) -> (1, L)
            waveform = waveform.unsqueeze(0)

        out = self.forward(waveform)

        if self.mode == "regression":
            predicted_deltaF0 = out.squeeze(-1)  # (B,)

            thresholds = self.thresholds.to(dtype=predicted_deltaF0.dtype)

            if thresholds.numel() == 1:
                p0 = torch.sigmoid(-(predicted_deltaF0 - thresholds[0]) / self.temperature)
                probs = torch.stack([p0, 1.0 - p0], dim=-1)
            else:
                centers = self.centers.to(dtype=predicted_deltaF0.dtype)
                dists = torch.abs(predicted_deltaF0.unsqueeze(-1) - centers.unsqueeze(0))  # (B, num_experts)
                probs = F.softmax(-dists / self.temperature, dim=-1)

            expert_idx = torch.bucketize(predicted_deltaF0, thresholds, right=True) #argmax routing

            return predicted_deltaF0, probs, expert_idx

        # classification mode
        else:
            probs = F.softmax(out / self.temperature, dim=-1)
            expert_idx = torch.argmax(probs, dim=-1)
            return out, probs, expert_idx

    @torch.no_grad()
    def predict_expert(self, waveform: torch.Tensor):
        """Inference-only convenience wrapper around route()."""
        was_training = self.training
        self.eval()
        _, probs, expert_idx = self.route(waveform)
        if was_training:
            self.train()
        return expert_idx, probs

