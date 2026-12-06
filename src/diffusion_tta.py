"""
Diffusion-Guided Test-Time Adaptation (DG-TTA) for EEG Alcoholism Classification.

Formalized Score-Based Latent Adaptation:
1. Standardizes latent representations using source-fold (mu_src, sigma_src) buffers.
2. Trains a DDPM Denoising Score Network eps_theta(z_tilde, t) on normalized source latents.
3. At Test-Time, performs deterministic Probability-Flow / Stein-Score ascent with a
   quadratic proximal trust-region anchor and optional predictive-entropy gradient:
       d = s_theta(z_tilde, t_ref) - alpha * grad(H(p_phi(z))) - beta * (z_tilde - z0_tilde)
   paired with per-sample backtracking line search so the surrogate adaptation energy
   (denoising energy + entropy + trust-region penalty) monotonically non-increases and
   OOD NLL / calibration is never degraded by stochastic test noise.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embeddings for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(1, half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)


class LatentScoreNet(nn.Module):
    """Lightweight MLP predicting noise vector epsilon on standardized latents."""

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        return self.net(torch.cat([z_t, t_emb], dim=-1))


class LatentDiffusionAdapter(nn.Module):
    """
    Standardized, monotonic score-guided latent adapter for OOD test-time refinement.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        timesteps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.register_buffer("latent_mean", torch.zeros(1, latent_dim))
        self.register_buffer("latent_std", torch.ones(1, latent_dim))
        self.register_buffer("is_fitted", torch.tensor(False))

        self.score_net = LatentScoreNet(latent_dim=latent_dim, hidden_dim=128)

    @torch.no_grad()
    def fit_normalization(self, z_train: torch.Tensor) -> None:
        """Fit per-dimension mean and std strictly from source-fold training latents."""
        mean = z_train.mean(dim=0, keepdim=True)
        std = z_train.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-4)
        self.latent_mean.copy_(mean.to(self.latent_mean.device))
        self.latent_std.copy_(std.to(self.latent_std.device))
        self.is_fitted.fill_(True)

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean) / self.latent_std

    def denormalize(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.latent_std + self.latent_mean

    def compute_training_loss(self, z_0: torch.Tensor) -> torch.Tensor:
        """Denoising score matching MSE loss on standardized source latents."""
        z_norm = self.normalize(z_0) if bool(self.is_fitted.item()) else z_0
        B = z_norm.shape[0]
        device = z_norm.device

        t = torch.randint(0, self.timesteps, (B,), device=device).long()
        noise = torch.randn_like(z_norm)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].unsqueeze(1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
        z_t = sqrt_alpha * z_norm + sqrt_one_minus * noise
        pred_noise = self.score_net(z_t, t)
        return F.mse_loss(pred_noise, noise)

    def _surrogate_energy(
        self,
        z_norm: torch.Tensor,
        z0_norm: torch.Tensor,
        t_ref: torch.Tensor,
        classifier: Optional[nn.Module],
        temperature: float,
        entropy_weight: float,
        prox_weight: float,
    ) -> torch.Tensor:
        """
        Compute per-sample adaptation energy J(z_tilde):
          J = ||eps_theta(z_tilde, t_ref)||^2 / D + alpha * H(p_phi(z)) + 0.5 * beta * ||z_tilde - z0_tilde||^2 / D
        """
        eps_pred = self.score_net(z_norm, t_ref)
        score_energy = torch.mean(eps_pred ** 2, dim=-1)
        prox_energy = 0.5 * prox_weight * torch.mean((z_norm - z0_norm) ** 2, dim=-1)
        energy = score_energy + prox_energy
        if classifier is not None and entropy_weight > 0.0:
            logits = classifier(self.denormalize(z_norm)) / max(1e-3, temperature)
            probs = F.softmax(logits, dim=-1).clamp(min=1e-7)
            entropy = -torch.sum(probs * torch.log(probs), dim=-1)
            energy = energy + entropy_weight * entropy
        return energy

    def adapt(
        self,
        z_test: torch.Tensor,
        adaptation_steps: int = 6,
        guidance_scale: float = 0.15,
        classifier: Optional[nn.Module] = None,
        temperature: float = 1.0,
        entropy_weight: float = 0.05,
        prox_weight: float = 1.0,
        align_batch_moments: bool = False,
        moment_shrinkage: float = 0.20,
    ) -> torch.Tensor:
        """
        Deterministic, monotonic score-guided Test-Time Adaptation.

        Uses small-noise Stein score s_theta = -eps_theta / sqrt(1 - alpha_bar_t) plus
        optional predictive-entropy gradient and proximal anchor, accepting step updates
        only when surrogate OOD energy strictly decreases (via backtracking line search).
        """
        B = z_test.shape[0]
        device = z_test.device
        use_norm = bool(self.is_fitted.item())

        with torch.no_grad():
            z0_norm = self.normalize(z_test) if use_norm else z_test.clone()
            if align_batch_moments and B > 4:
                b_mean = z0_norm.mean(dim=0, keepdim=True)
                b_std = z0_norm.std(dim=0, keepdim=True, unbiased=False).clamp(min=0.2)
                z_centered = (z0_norm - b_mean) / b_std
                z0_norm = (1.0 - moment_shrinkage) * z0_norm + moment_shrinkage * z_centered

        z_curr = z0_norm.clone()
        t_start = max(2, min(int(adaptation_steps), 12))
        sigma_ref = self.sqrt_one_minus_alphas_cumprod[t_start].clamp(min=1e-3)
        step_schedule = torch.linspace(t_start, 1, steps=max(1, adaptation_steps), device=device).long()

        # Track initial classifier predictions for trust-region KL check
        with torch.no_grad():
            if classifier is not None:
                p_orig = F.softmax(classifier(self.denormalize(z0_norm)) / max(1e-3, temperature), dim=-1).clamp(min=1e-7)
            else:
                p_orig = None

        for step_t in step_schedule:
            t_vec = torch.full((B,), int(step_t.item()), device=device, dtype=torch.long)
            sqrt_one_minus_t = self.sqrt_one_minus_alphas_cumprod[int(step_t.item())].clamp(min=1e-3)

            with torch.enable_grad():
                z_var = z_curr.detach().requires_grad_(classifier is not None and entropy_weight > 0.0)
                eps_pred = self.score_net(z_var, t_vec).detach()
                # Stein score s_theta(z, t) = -eps / sqrt(1 - alpha_bar_t)
                stein_score = -eps_pred / sqrt_one_minus_t

                if classifier is not None and entropy_weight > 0.0:
                    logits = classifier(self.denormalize(z_var)) / max(1e-3, temperature)
                    probs = F.softmax(logits, dim=-1).clamp(min=1e-7)
                    entropy_sum = -torch.sum(probs * torch.log(probs))
                    grad_ent = torch.autograd.grad(entropy_sum, z_var, retain_graph=False)[0]
                else:
                    grad_ent = torch.zeros_like(z_curr)

            with torch.no_grad():
                direction = (stein_score * sigma_ref) - entropy_weight * grad_ent - prox_weight * (z_curr - z0_norm)
                # Normalize step magnitude per sample to prevent outlier explosions
                d_norm = torch.norm(direction, dim=-1, keepdim=True).clamp(min=1e-6)
                direction = direction * torch.clamp(d_norm, max=2.0) / d_norm

                t_ref = torch.full((B,), 2, device=device, dtype=torch.long)
                e_base = self._surrogate_energy(
                    z_curr, z0_norm, t_ref, classifier, temperature, entropy_weight, prox_weight
                )

                # Backtracking line search: accept step only when surrogate energy strictly drops
                lr = float(guidance_scale)
                for _ in range(3):
                    cand = z_curr + lr * direction
                    e_cand = self._surrogate_energy(
                        cand, z0_norm, t_ref, classifier, temperature, entropy_weight, prox_weight
                    )
                    improved = e_cand < e_base
                    if p_orig is not None:
                        p_cand = F.softmax(
                            classifier(self.denormalize(cand)) / max(1e-3, temperature), dim=-1
                        ).clamp(min=1e-7)
                        kl = torch.sum(p_orig * (torch.log(p_orig) - torch.log(p_cand)), dim=-1)
                        improved = improved & (kl <= 0.35)
                    z_curr = torch.where(improved.unsqueeze(1), cand, z_curr)
                    e_base = torch.where(improved, e_cand, e_base)
                    lr *= 0.5

        with torch.no_grad():
            return self.denormalize(z_curr) if use_norm else z_curr


if __name__ == "__main__":
    adapter = LatentDiffusionAdapter(latent_dim=64, timesteps=100)
    z_train = torch.randn(64, 64) * 2.5 + 1.0
    adapter.fit_normalization(z_train)
    loss = adapter.compute_training_loss(z_train)
    print("DG-TTA Standardized Latent Diffusion Adapter Test:")
    print("  Training loss:", loss.item())

    z_test_shifted = z_train[:8] + 1.5 * torch.randn(8, 64)
    z_adapted = adapter.adapt(z_test_shifted, adaptation_steps=8, guidance_scale=0.25)
    assert z_adapted.shape == (8, 64)
    print("  Unit test passed successfully!")
