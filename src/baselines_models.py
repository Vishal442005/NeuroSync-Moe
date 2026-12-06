"""
Publication Baseline Architectures for EEG Alcoholism Classification.

Includes:
1. EEGNet (Lawhern et al., 2018): Temporal conv + Depthwise spatial conv + Separable conv.
2. FBCNet (Mane et al., 2021): Multi-band filterbank + depthwise spatial filter + log-variance pooling.
3. EEGConformer (Song et al., 2023): Spatio-temporal patch embedding + Multi-Head Transformer Encoder.
4. BIOTBackbone (Yang et al., NeurIPS 2023): Multi-channel biosignal patch-token Transformer (trained from scratch).
5. FlatMoE: Single-layer 4-expert MoE ablation without hierarchical decomposition.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_tokenizer import DifferentiableSpectralTokenizer


class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with functional max-norm constraint along kernel axes."""

    def __init__(self, *args, max_norm=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        w = self.weight
        if self.max_norm is not None:
            norms = torch.sqrt(torch.sum(w ** 2, dim=(1, 2, 3), keepdim=True) + 1e-8)
            scale = torch.clamp(self.max_norm / norms, max=1.0)
            w = w * scale
        return F.conv2d(
            x, w, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class EEGNet(nn.Module):
    """Standard EEGNet architecture (Lawhern et al., 2018)."""

    def __init__(
        self,
        in_channels: int = 57,
        num_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = Conv2dWithConstraint(F1, F1 * D, (in_channels, 1), groups=F1, bias=False, max_norm=1.0)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout_rate)

        self.separable = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(F2 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(self.bn1(self.conv1(x)))))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.separable(x)))))
        return self.fc(x.flatten(start_dim=1))


class FBCNet(nn.Module):
    """
    Filter-Bank Convolutional Network (Mane et al., 2021).
    Applies fixed canonical bandpass filterbank -> depthwise spatial filters per band ->
    multi-window temporal log-variance pooling -> linear classifier.
    """

    def __init__(
        self,
        in_channels: int = 57,
        num_classes: int = 2,
        sfreq: float = 256.0,
        m_filters: int = 16,
        stride_factor: int = 4,
        dropout_rate: float = 0.4,
    ):
        super().__init__()
        self.num_bands = 5
        self.m_filters = m_filters
        self.stride_factor = stride_factor

        self.filterbank = DifferentiableSpectralTokenizer(
            in_channels=in_channels, sfreq=sfreq, learnable=False, filter_mode="fixed_fir"
        )
        # Spatial filtering separately for each spectral band via grouped conv
        self.spatial_conv = Conv2dWithConstraint(
            self.num_bands,
            self.num_bands * m_filters,
            kernel_size=(in_channels, 1),
            groups=self.num_bands,
            bias=False,
            max_norm=2.0,
        )
        self.bn = nn.BatchNorm2d(self.num_bands * m_filters)
        self.drop = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(self.num_bands * m_filters * stride_factor, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, 5, C, T)
        xb = self.filterbank(x)
        xs = F.elu(self.bn(self.spatial_conv(xb)))  # (B, 5*M, 1, T)
        B, FM, _, T = xs.shape
        seg = T // self.stride_factor
        xs = xs[:, :, 0, : seg * self.stride_factor].view(B, FM, self.stride_factor, seg)
        # Temporal log-variance layer across segments
        var = torch.clamp(torch.var(xs, dim=-1, unbiased=False), min=1e-6)
        log_var = torch.log(var).flatten(start_dim=1)
        return self.fc(self.drop(log_var))


class EEGConformer(nn.Module):
    """
    Convolutional-Transformer for EEG (Song et al., IEEE TNSRE 2023).
    Local temporal-spatial Conv stem followed by Multi-Head Self-Attention blocks.
    """

    def __init__(
        self,
        in_channels: int = 57,
        num_classes: int = 2,
        emb_size: int = 40,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(1, emb_size, (1, 25), stride=(1, 1), bias=False),
            nn.Conv2d(emb_size, emb_size, (in_channels, 1), stride=(1, 1), bias=False),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d((1, 75), stride=(1, 15)),
            nn.Dropout(dropout),
        )
        # For T=256: 256 - 24 = 232 -> (232 - 75)//15 + 1 = 11 tokens
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_size,
            nhead=num_heads,
            dim_feedforward=emb_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(emb_size),
            nn.Dropout(dropout),
            nn.Linear(emb_size, 32),
            nn.ELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        z = self.patch_embed(x).squeeze(2).permute(0, 2, 1)  # (B, L, emb_size)
        z = self.transformer(z)
        return self.cls_head(z.mean(dim=1))


class BIOTBackbone(nn.Module):
    """
    BIOT-style Multi-Channel Biosignal Patch Transformer (Yang et al., NeurIPS 2023),
    trained cleanly from scratch on identical 57-channel EEG patches without external
    pretraining leakage. Converts multi-channel epochs into spectro-temporal patch tokens
    with learnable channel and temporal position embeddings.
    """

    def __init__(
        self,
        in_channels: int = 57,
        num_classes: int = 2,
        emb_size: int = 64,
        n_fft_patches: int = 8,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        # Patch temporal axis into n_fft_patches segments of width (T // n_fft_patches)
        self.n_patches = n_fft_patches
        self.in_channels = in_channels
        self.patch_proj = nn.Sequential(
            nn.Conv1d(in_channels, emb_size, kernel_size=32, stride=32, bias=False),
            nn.GroupNorm(4, emb_size),
            nn.GELU(),
        )
        # Also include spectral summary tokens (5 bands) projected into same token space
        self.band_proj = nn.Sequential(
            nn.Linear(in_channels, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 16, emb_size) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_size,
            nhead=num_heads,
            dim_feedforward=emb_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(emb_size),
            nn.Dropout(dropout),
            nn.Linear(emb_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Temporal tokens: (B, emb_size, T//32=8) -> (B, 8, emb_size)
        t_toks = self.patch_proj(x).permute(0, 2, 1)
        # FFT power summary tokens over 5 spectral bins: (B, 5, C) -> (B, 5, emb_size)
        fft_mag = torch.abs(torch.fft.rfft(x, dim=-1))[:, :, 1:46]  # 1-45 Hz (45 bins)
        fft_bins = torch.stack([
            fft_mag[:, :, 0:4].mean(dim=-1),
            fft_mag[:, :, 4:8].mean(dim=-1),
            fft_mag[:, :, 8:13].mean(dim=-1),
            fft_mag[:, :, 13:30].mean(dim=-1),
            fft_mag[:, :, 30:45].mean(dim=-1),
        ], dim=1)  # (B, 5, C)
        s_toks = self.band_proj(fft_bins)
        tokens = torch.cat([t_toks, s_toks], dim=1)  # (B, 13, emb_size)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1], :]
        z = self.encoder(tokens)
        return self.head(z.mean(dim=1))


class FlatMoE(nn.Module):
    """
    Standard Flat Mixture of Experts baseline (without hierarchical decomposition).
    Uses 4 identical generic 1D CNN experts with a single softmax router.
    """

    def __init__(self, in_channels: int = 57, num_classes: int = 2, num_experts: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts),
            nn.Softmax(dim=-1),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, hidden_dim, kernel_size=15, stride=2, padding=7),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
            for _ in range(num_experts)
        ])
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.gate(x)
        expert_outputs = [expert(x) for expert in self.experts]
        stacked_experts = torch.stack(expert_outputs, dim=1)
        pooled = (stacked_experts * gates.unsqueeze(-1)).sum(dim=1)
        return self.classifier(pooled)
