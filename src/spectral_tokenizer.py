"""
Differentiable Multi-Scale Spectral Tokenizer for EEG.

Decomposes raw multichannel EEG into 5 neurophysiologically-grounded canonical frequency bands:
- Delta (0.5 - 4.0 Hz): Pathological slow-wave activity
- Theta (4.0 - 8.0 Hz): Frontal theta power dysregulation in alcoholism & reward processing
- Alpha (8.0 - 13.0 Hz): Alpha asymmetry (cortical hypo-arousal and hemispheric imbalance)
- Beta (13.0 - 30.0 Hz): Cortical hyper-arousal and withdrawal dynamics
- Gamma (30.0 - 45.0 Hz): Local cortical synchronization and binding

Operates purely in PyTorch with CUDA acceleration via Depthwise 1D Convolutions initialized
with exact analytical bandpass FIR filters.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as signal
import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def design_fir_bandpass(
    low_cut: float,
    high_cut: float,
    sfreq: float,
    num_taps: int = 65,
) -> np.ndarray:
    """
    Design an FIR bandpass filter using Hamming window.
    """
    nyq = 0.5 * sfreq
    low = max(0.01, low_cut / nyq)
    high = min(0.99, high_cut / nyq)
    taps = signal.firwin(num_taps, [low, high], pass_zero=False, window="hamming")
    return taps.astype(np.float32)


class DifferentiableSpectralTokenizer(nn.Module):
    """
    Transforms raw EEG (B, C, T) into multi-scale spectral tokens (B, 5, C, T)
    using 5 parallel bandpass filter kernels.

    Supports:
    - filter_mode="sinc": Parametric SincNet-style bandpass filters with
      bounded learnable [f_low, f_high] cutoffs anchored to canonical EEG bands.
    - filter_mode="fixed_fir": Fixed Hamming-windowed FIR filters.
    - filter_mode="free_fir": Unconstrained FIR filter taps (legacy ablation).
    """

    # Physiological bounds: (init_low, init_high, min_low, max_low, min_bw, max_bw)
    BAND_BOUNDS: List[Tuple[float, float, float, float, float, float]] = [
        (0.5, 4.0, 0.3, 2.0, 1.5, 4.5),    # Delta
        (4.0, 8.0, 2.5, 5.5, 2.5, 5.5),    # Theta
        (8.0, 13.0, 6.5, 9.5, 3.5, 6.5),   # Alpha
        (13.0, 30.0, 11.0, 16.0, 10.0, 20.0),  # Beta
        (30.0, 45.0, 25.0, 34.0, 10.0, 22.0),  # Gamma
    ]

    def __init__(
        self,
        in_channels: int = 64,
        sfreq: float = 256.0,
        filter_length: int = 65,
        learnable: bool = True,
        filter_mode: str = "sinc",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.sfreq = sfreq
        self.filter_length = filter_length
        self.num_bands = len(CANONICAL_BANDS)
        self.padding = filter_length // 2
        self.filter_mode = filter_mode if learnable else "fixed_fir"

        if self.filter_mode == "sinc":
            # Initialize unconstrained logit parameters matching canonical band cutoffs
            init_low_logits = []
            init_bw_logits = []
            min_lows, max_lows, min_bws, max_bws = [], [], [], []
            for f_lo, f_hi, lo_min, lo_max, bw_min, bw_max in self.BAND_BOUNDS:
                p_lo = np.clip((f_lo - lo_min) / (lo_max - lo_min), 1e-3, 1 - 1e-3)
                bw = f_hi - f_lo
                p_bw = np.clip((bw - bw_min) / (bw_max - bw_min), 1e-3, 1 - 1e-3)
                init_low_logits.append(np.log(p_lo / (1.0 - p_lo)))
                init_bw_logits.append(np.log(p_bw / (1.0 - p_bw)))
                min_lows.append(lo_min)
                max_lows.append(lo_max)
                min_bws.append(bw_min)
                max_bws.append(bw_max)

            self.low_logit = nn.Parameter(torch.tensor(init_low_logits, dtype=torch.float32))
            self.bw_logit = nn.Parameter(torch.tensor(init_bw_logits, dtype=torch.float32))
            self.register_buffer("min_low", torch.tensor(min_lows, dtype=torch.float32))
            self.register_buffer("max_low", torch.tensor(max_lows, dtype=torch.float32))
            self.register_buffer("min_bw", torch.tensor(min_bws, dtype=torch.float32))
            self.register_buffer("max_bw", torch.tensor(max_bws, dtype=torch.float32))

            half = (filter_length - 1) // 2
            n_grid = torch.arange(1, half + 1, dtype=torch.float32) / sfreq
            self.register_buffer("t_right", n_grid)
            window = 0.54 - 0.46 * torch.cos(
                2.0 * np.pi * torch.arange(filter_length, dtype=torch.float32) / (filter_length - 1)
            )
            self.register_buffer("hamming_window", window)
        else:
            filters_list = []
            for _, (low, high) in CANONICAL_BANDS.items():
                taps = design_fir_bandpass(low, high, sfreq, num_taps=filter_length)
                filters_list.append(taps)
            filters_weight = np.stack(filters_list, axis=0)[:, np.newaxis, :]
            tensor_weight = torch.from_numpy(filters_weight).float()
            if self.filter_mode == "free_fir":
                self.filter_weights = nn.Parameter(tensor_weight)
            else:
                self.register_buffer("filter_weights", tensor_weight)

        # Learnable per-band affine scale/shift (used with mask-aware per-sample normalization)
        self.band_gamma = nn.Parameter(torch.ones(1, self.num_bands, 1, 1))
        self.band_beta = nn.Parameter(torch.zeros(1, self.num_bands, 1, 1))

    def get_cutoffs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return bounded (low_hz, high_hz) tensors of shape (num_bands,)."""
        if self.filter_mode != "sinc":
            lows = torch.tensor([v[0] for v in CANONICAL_BANDS.values()], device=self.band_gamma.device)
            highs = torch.tensor([v[1] for v in CANONICAL_BANDS.values()], device=self.band_gamma.device)
            return lows, highs
        low_hz = self.min_low + (self.max_low - self.min_low) * torch.sigmoid(self.low_logit)
        bw_hz = self.min_bw + (self.max_bw - self.min_bw) * torch.sigmoid(self.bw_logit)
        nyq_safe = 0.48 * self.sfreq
        high_hz = torch.clamp(low_hz + bw_hz, max=nyq_safe)
        return low_hz, high_hz

    def _build_sinc_kernels(self) -> torch.Tensor:
        """Synthesize symmetric L1-normalized Hamming-windowed Sinc bandpass kernels (5, 1, L)."""
        low_hz, high_hz = self.get_cutoffs()
        f1 = low_hz.unsqueeze(1)   # (5, 1)
        f2 = high_hz.unsqueeze(1)  # (5, 1)
        t = self.t_right.unsqueeze(0)  # (1, half)

        # Analytical bandpass impulse response: 2*f2*sinc(2*f2*t) - 2*f1*sinc(2*f1*t)
        h_right = (torch.sin(2.0 * np.pi * f2 * t) - torch.sin(2.0 * np.pi * f1 * t)) / (np.pi * t)
        h_center = 2.0 * (f2 - f1)
        h_left = torch.flip(h_right, dims=[1])
        kernels = torch.cat([h_left, h_center, h_right], dim=1) * self.hamming_window.unsqueeze(0)

        # Remove DC offset and L1-normalize each band filter
        kernels = kernels - torch.mean(kernels, dim=1, keepdim=True)
        kernels = kernels / (torch.sum(torch.abs(kernels), dim=1, keepdim=True) + 1e-8)
        return kernels.unsqueeze(1)  # (5, 1, filter_length)

    def forward(self, x: torch.Tensor, channel_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Decomposes input EEG into 5 frequency sub-bands.

        Args:
            x: Raw EEG tensor of shape (B, C, T)
            channel_mask: Optional binary mask (B, C) where 1 = active channel, 0 = padded/missing

        Returns:
            spectral_tokens: Normalized sub-band tensor of shape (B, 5, C, T)
        """
        B, C, T = x.shape
        x_flat = x.reshape(B * C, 1, T)

        weights = self._build_sinc_kernels() if self.filter_mode == "sinc" else self.filter_weights.to(x.device)
        filtered = F.conv1d(x_flat, weights, padding=self.padding)
        filtered = filtered.view(B, C, self.num_bands, T).permute(0, 2, 1, 3)  # (B, 5, C, T)

        # Mask-aware per-trial per-band normalization (invariant to zero-padded channels)
        if channel_mask is not None:
            m = channel_mask.to(x.device).view(B, 1, C, 1)
            filtered = filtered * m
            denom = (m.sum(dim=2, keepdim=True) * T).clamp(min=1.0)
            mean = filtered.sum(dim=(2, 3), keepdim=True) / denom
            var = (((filtered - mean) * m) ** 2).sum(dim=(2, 3), keepdim=True) / denom
            filtered = ((filtered - mean) / torch.sqrt(var + 1e-5)) * m
        else:
            mean = filtered.mean(dim=(2, 3), keepdim=True)
            std = filtered.std(dim=(2, 3), keepdim=True, unbiased=False)
            filtered = (filtered - mean) / (std + 1e-5)

        return (filtered * self.band_gamma + self.band_beta) * (
            channel_mask.to(x.device).view(B, 1, C, 1) if channel_mask is not None else 1.0
        )

    def get_band_power(self, x: torch.Tensor, channel_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute relative band power features for routing/gating.

        Args:
            x: Raw EEG tensor of shape (B, C, T)
            channel_mask: Optional binary mask (B, C)

        Returns:
            band_power: (B, 5, C) relative power in each band per channel
        """
        tokens = self.forward(x, channel_mask=channel_mask)  # (B, 5, C, T)
        power = torch.mean(tokens ** 2, dim=-1)  # (B, 5, C)
        if channel_mask is not None:
            power = power * channel_mask.to(x.device).unsqueeze(1)
        total_power = torch.sum(power, dim=1, keepdim=True) + 1e-6
        return power / total_power


if __name__ == "__main__":
    tokenizer = DifferentiableSpectralTokenizer(in_channels=64, sfreq=256.0)
    x = torch.randn(4, 64, 256)
    tokens = tokenizer(x)
    power = tokenizer.get_band_power(x)

    print("Tokenizer Test:")
    print("  Input shape:", x.shape)
    print("  Spectral tokens shape (B, 5, C, T):", tokens.shape)
    print("  Band power shape (B, 5, C):", power.shape)
    assert tokens.shape == (4, 5, 64, 256)
    print("  Unit test passed successfully!")
