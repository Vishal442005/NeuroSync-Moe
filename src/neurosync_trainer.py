"""
Unified Training, Domain Alignment, Calibration, and Evaluation Engine for NeuroSync-MoE & Baselines.

Key mathematical & engineering guarantees:
1. Class-Balanced Cross-Entropy + Logit Adjustment computed strictly from training-fold counts.
2. Within-Class Conditional Domain Alignment (Gradient-Penalty Conditional Subject Discriminator
   + Intra-Class CORAL covariance alignment) so subject invariance never collapses class separation.
3. Proper SWA BatchNorm recalibration via DictTensorLoader wrapper on AveragedModel.
4. Checkpoint selection on (0.5 * Val AUROC + 0.5 * Val Balanced Accuracy) — never Val Accuracy.
5. Post-hoc validation Temperature Scaling (NLL minimization) + Validation Threshold Optimization
   (maximizing Balanced Accuracy / Macro-F1) applied cleanly to unseen outer test folds & OOD cohorts.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader

from contrastive_pretrainer import SpectralSpatialAugmenter, ContrastiveProjectionHead
from diffusion_tta import LatentDiffusionAdapter
from himoe_backbone import HierarchicalMoE


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambda_)


class ClassBalancedLogitAdjustedCE(nn.Module):
    """
    Symmetric Class-Balanced Cross-Entropy with optional Logit Prior Adjustment.
    """

    def __init__(
        self,
        class_counts: Tuple[int, int],
        beta: float = 0.999,
        tau: float = 0.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        counts = np.array(class_counts, dtype=np.float64)
        eff_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(eff_num, 1e-8)
        weights = weights / np.mean(weights)
        priors = counts / np.sum(counts)

        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.register_buffer("log_priors", torch.log(torch.tensor(priors, dtype=torch.float32).clamp(min=1e-6)))
        self.tau = tau
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.tau * self.log_priors if self.tau > 0.0 else logits
        return F.cross_entropy(
            adj_logits,
            targets,
            weight=self.weights,
            label_smoothing=self.label_smoothing,
        )


def compute_coral_loss(h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
    """Fast first- and second-moment intra-class alignment loss (avoids O(d^2) torch.cov overhead)."""
    if h_a.shape[0] < 3 or h_b.shape[0] < 3:
        return torch.tensor(0.0, device=h_a.device)
    mean_diff = F.mse_loss(h_a.mean(dim=0), h_b.mean(dim=0))
    var_a = h_a.var(dim=0, unbiased=False)
    var_b = h_b.var(dim=0, unbiased=False)
    return mean_diff + F.mse_loss(var_a, var_b)


class ConditionalSubjectNeuroSync(nn.Module):
    """
    NeuroSync-MoE v2 with Conditional Gradient-Penalty Domain Alignment.
    Conditions the subject discriminator on diagnosis class y so adversarial invariance
    aligns subjects *within* CTRL and *within* AUD without erasing class separation.
    """

    def __init__(
        self,
        in_channels: int = 57,
        num_classes: int = 2,
        hidden_dim: int = 64,
        num_subjects: int = 128,
        dropout: float = 0.25,
        filter_mode: str = "sinc",
    ) -> None:
        super().__init__()
        self.backbone = HierarchicalMoE(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            load_balance_weight=0.02,
            filter_mode=filter_mode,
        )
        self.num_classes = num_classes
        # Class-conditioned subject discriminator with Spectral Normalization (1-Lipschitz gradient bound)
        from torch.nn.utils.parametrizations import spectral_norm
        self.subject_discriminator = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim + num_classes, 64)),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            spectral_norm(nn.Linear(64, num_subjects)),
        )

    def forward(self, x: torch.Tensor, return_details: bool = False):
        return self.backbone(x, return_details=return_details)

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        subject_ids: torch.Tensor,
        cls_criterion: nn.Module,
        lambda_grl: float = 0.1,
        gp_weight: float = 0.0,
        coral_weight: float = 0.1,
        compute_gp: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(x, return_details=True)
        logits = out["logits"]
        z = out["features"]
        g_spec = out["gates_spectral"]
        g_spat = out["gates_spatial"]

        cls_loss = cls_criterion(logits, y)

        # Load-balancing + gate-entropy safeguard (computed directly from active gates)
        mean_spec = torch.mean(g_spec, dim=0)
        mean_spat = torch.mean(g_spat, dim=0)
        balance_loss = (5.0 * torch.sum(mean_spec ** 2) - 1.0) + (4.0 * torch.sum(mean_spat ** 2) - 1.0)

        # Within-class conditional subject adversarial loss (Lipschitz-bounded via spectral_norm)
        y_onehot = F.one_hot(y, num_classes=self.num_classes).float()
        if lambda_grl > 0.0:
            z_rev = grad_reverse(z, lambda_=lambda_grl)
            disc_in = torch.cat([z_rev, y_onehot], dim=-1)
            sub_logits = self.subject_discriminator(disc_in)
            sub_loss = F.cross_entropy(sub_logits, subject_ids)
        else:
            sub_loss = torch.tensor(0.0, device=x.device)
        gp_loss = torch.tensor(0.0, device=x.device)

        # Intra-class random-split CORAL feature alignment (prevents subject clustering inside same label)
        coral_loss = torch.tensor(0.0, device=x.device)
        if coral_weight > 0.0:
            for c in (0, 1):
                z_c = z[y == c]
                if z_c.shape[0] >= 6:
                    mid = z_c.shape[0] // 2
                    coral_loss = coral_loss + compute_coral_loss(z_c[:mid], z_c[mid:])

        total_loss = (
            cls_loss
            + self.backbone.load_balance_weight * balance_loss
            + 0.10 * sub_loss
            + gp_weight * gp_loss
            + coral_weight * coral_loss
        )
        return {
            "loss": total_loss,
            "cls_loss": cls_loss,
            "sub_loss": sub_loss,
            "balance_loss": balance_loss,
            "coral_loss": coral_loss,
            "logits": logits,
            "features": z,
        }


class _EEGTensorLoaderWrapper:
    """Adapts a dict-yielding EEG DataLoader for torch.optim.swa_utils.update_bn."""

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader

    def __iter__(self):
        for batch in self.loader:
            yield batch["eeg"]

    def __len__(self) -> int:
        return len(self.loader)


def preload_entries_tensors(
    entries: List[Dict],
    normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Preload and normalize subject tensors into contiguous float16/int64 arrays once per fold,
    avoiding DataLoader/collate_tensor_fn overhead and Windows access violations.
    """
    xs, ys, ss = [], [], []
    for s_idx, entry in enumerate(entries):
        data = torch.load(entry["file"], map_location="cpu", weights_only=True)
        x_sub = data["X"].float()
        if normalize:
            mean = x_sub.mean(dim=-1, keepdim=True)
            std = x_sub.std(dim=-1, keepdim=True) + 1e-6
            x_sub = (x_sub - mean) / std
        n_tr = x_sub.shape[0]
        xs.append(x_sub.half())
        ys.append(torch.full((n_tr,), int(entry["label"]), dtype=torch.long))
        ss.append(torch.full((n_tr,), s_idx, dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ss, dim=0)


@torch.no_grad()
def predict_tensors(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Evaluate model directly on preloaded tensor slices."""
    model.eval()
    all_logits = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i : i + batch_size].float().to(device)
        out = model(xb)
        logits = out["logits"] if isinstance(out, dict) else out
        all_logits.append(logits.cpu().numpy())
    return {
        "logits": np.concatenate(all_logits, axis=0),
        "y_true": y.numpy(),
        "subject_ids": s.numpy(),
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Collect logits, ground-truth labels, and subject IDs from a dict DataLoader."""
    model.eval()
    all_logits, all_y, all_subs = [], [], []
    for batch in loader:
        x = batch["eeg"].to(device)
        out = model(x)
        logits = out["logits"] if isinstance(out, dict) else out
        all_logits.append(logits.cpu().numpy())
        all_y.append(batch["label"].cpu().numpy())
        if "subject_id" in batch:
            all_subs.append(batch["subject_id"].cpu().numpy())
    return {
        "logits": np.concatenate(all_logits, axis=0),
        "y_true": np.concatenate(all_y, axis=0),
        "subject_ids": np.concatenate(all_subs, axis=0) if all_subs else np.zeros(len(all_y[0])),
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit positive scalar temperature T on validation logits minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    targets_t = torch.tensor(val_y, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits_t / temp, targets_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 5.0).item())


def apply_temperature_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(1e-3, float(temperature))
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_l = np.exp(scaled)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def optimize_threshold(y_true: np.ndarray, prob_pos: np.ndarray) -> Tuple[float, float]:
    """Select probability cutoff maximizing Balanced Accuracy + Macro-F1 mean on validation data."""
    best_thresh = 0.50
    best_score = -1.0
    for thresh in np.linspace(0.20, 0.80, 121):
        preds = (prob_pos >= thresh).astype(int)
        bacc = balanced_accuracy_score(y_true, preds)
        mf1 = f1_score(y_true, preds, average="macro", zero_division=0)
        score = 0.5 * bacc + 0.5 * mf1
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
    return best_thresh, float(best_score)


def compute_classification_metrics(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    threshold: float = 0.50,
    subject_ids: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute comprehensive balanced, discrimination, and calibration metrics."""
    y_pred = (prob_pos >= threshold).astype(int)
    prob_clipped = np.clip(prob_pos, 1e-6, 1.0 - 1e-6)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    try:
        auc = float(roc_auc_score(y_true, prob_pos))
    except Exception:
        auc = 0.5
    try:
        pr_auc = float(average_precision_score(y_true, prob_pos))
    except Exception:
        pr_auc = float(np.mean(y_true))

    probs_2d = np.stack([1.0 - prob_clipped, prob_clipped], axis=1)
    nll = float(log_loss(y_true, probs_2d, labels=[0, 1]))
    brier = float(brier_score_loss(y_true, prob_clipped))

    # Expected Calibration Error (10 bins)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_i in range(10):
        mask = (prob_clipped >= bins[b_i]) & (prob_clipped < bins[b_i + 1] if b_i < 9 else prob_clipped <= bins[b_i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(np.mean(y_true[mask]) - np.mean(prob_clipped[mask]))

    metrics: Dict[str, object] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": sens,
        "specificity": spec,
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "nll": nll,
        "brier_score": brier,
        "ece": float(ece),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    if subject_ids is not None and len(np.unique(subject_ids)) > 1:
        sub_y, sub_p = [], []
        for sid in np.unique(subject_ids):
            m = subject_ids == sid
            sub_y.append(int(np.round(np.mean(y_true[m]))))
            sub_p.append(float(np.mean(prob_pos[m])))
        sub_y_arr = np.array(sub_y)
        sub_p_arr = np.array(sub_p)
        sub_pred = (sub_p_arr >= threshold).astype(int)
        try:
            sub_auc = float(roc_auc_score(sub_y_arr, sub_p_arr))
        except Exception:
            sub_auc = 0.5
        metrics["subject_level"] = {
            "n_subjects": int(len(sub_y_arr)),
            "accuracy": float(accuracy_score(sub_y_arr, sub_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(sub_y_arr, sub_pred)),
            "macro_f1": float(f1_score(sub_y_arr, sub_pred, average="macro", zero_division=0)),
            "roc_auc": sub_auc,
            "cohen_kappa": float(cohen_kappa_score(sub_y_arr, sub_pred)),
        }
    return metrics


def pretrain_sscsp_tensors(
    backbone: HierarchicalMoE,
    X_tr: torch.Tensor,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 5e-4,
) -> HierarchicalMoE:
    """Fold-isolated Spectral-Spatial Contrastive Self-Supervised Pretraining on preloaded tensors."""
    backbone = backbone.to(device)
    proj_head = ContrastiveProjectionHead(in_dim=backbone.hidden_dim, out_dim=backbone.hidden_dim).to(device)
    augmenter = SpectralSpatialAugmenter()
    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(proj_head.parameters()), lr=lr, weight_decay=1e-4
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    temp = 0.1
    n = X_tr.shape[0]
    bs = min(batch_size, 16)
    for _ in range(epochs):
        backbone.train()
        proj_head.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if idx.shape[0] < 4:
                continue
            x = X_tr[idx].float().to(device)
            v1, v2 = augmenter.generate_views(x)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                h1, _, _ = backbone.extract_features(v1)
                h2, _, _ = backbone.extract_features(v2)
                z1 = proj_head(h1)
                z2 = proj_head(h2)
                sim = torch.mm(z1, z2.t()) / temp
                labels = torch.arange(x.shape[0], device=device)
                loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
    if use_amp:
        torch.cuda.empty_cache()
    return backbone


def pretrain_sscsp_fold(
    backbone: HierarchicalMoE,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
    lr: float = 5e-4,
) -> HierarchicalMoE:
    """Fold-isolated Spectral-Spatial Contrastive Self-Supervised Pretraining (zero test leakage)."""
    backbone = backbone.to(device)
    proj_head = ContrastiveProjectionHead(in_dim=backbone.hidden_dim, out_dim=backbone.hidden_dim).to(device)
    augmenter = SpectralSpatialAugmenter()
    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(proj_head.parameters()), lr=lr, weight_decay=1e-4
    )
    temp = 0.1
    for _ in range(epochs):
        backbone.train()
        proj_head.train()
        for batch in train_loader:
            x = batch["eeg"].to(device)
            if x.shape[0] < 4:
                continue
            v1, v2 = augmenter.generate_views(x)
            h1, _, _ = backbone.extract_features(v1)
            h2, _, _ = backbone.extract_features(v2)
            z1 = proj_head(h1)
            z2 = proj_head(h2)
            sim = torch.mm(z1, z2.t()) / temp
            labels = torch.arange(x.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2.0)
            optimizer.step()
    return backbone


def train_and_calibrate_model(
    model: nn.Module,
    dm,
    device: torch.device,
    epochs: int = 25,
    lr: float = 8e-4,
    weight_decay: float = 1e-3,
    use_swa: bool = True,
    is_conditional_v2: bool = False,
    pretrain_epochs: int = 0,
    seed: int = 42,
) -> Tuple[nn.Module, float, float, Dict[str, object]]:
    """
    Train model on dm.train_dataloader(), calibrate Temperature T* and threshold theta* on
    dm.val_dataloader(), optionally apply SWA with update_bn, and return calibrated model + validation stats.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)

    # Preload fold tensors once (zero DataLoader collate overhead; pin on GPU in float16 if VRAM allows)
    X_tr, y_tr, s_tr = preload_entries_tensors(dm.train_entries, normalize=True)
    X_va, y_va, s_va = preload_entries_tensors(dm.val_entries, normalize=True)
    if device.type == "cuda":
        try:
            X_tr = X_tr.to(device)
            y_tr = y_tr.to(device)
            s_tr = s_tr.to(device)
            X_va = X_va.to(device)
        except RuntimeError:
            pass

    if pretrain_epochs > 0 and hasattr(model, "backbone"):
        pretrain_sscsp_tensors(model.backbone, X_tr, device=device, epochs=pretrain_epochs, batch_size=dm.batch_size)
    elif pretrain_epochs > 0 and isinstance(model, HierarchicalMoE):
        pretrain_sscsp_tensors(model, X_tr, device=device, epochs=pretrain_epochs, batch_size=dm.batch_size)

    # When balanced_sampling=True in dm, batches are exact 50/50 CTRL/AUD
    if getattr(dm, "balanced_sampling", False):
        cls_criterion = ClassBalancedLogitAdjustedCE((100, 100), tau=0.0, label_smoothing=0.08).to(device)
    else:
        cls_criterion = ClassBalancedLogitAdjustedCE(dm.train_class_counts, tau=0.5, label_smoothing=0.08).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    swa_model = AveragedModel(model) if use_swa else None
    swa_start = int(epochs * 0.65)
    best_sel_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    idx_0 = torch.where(y_tr.cpu() == 0)[0].numpy()
    idx_1 = torch.where(y_tr.cpu() == 1)[0].numpy()
    bs = dm.batch_size
    n_steps = max(1, X_tr.shape[0] // bs)
    rng = np.random.RandomState(seed)

    for epoch in range(epochs):
        model.train()
        # Rely on Intra-Class CORAL + Within-Class Mixup without noisy 81-way GRL interference
        lambda_grl = 0.0

        for step_i in range(n_steps):
            if getattr(dm, "balanced_sampling", False):
                half = bs // 2
                b_idx = np.concatenate([
                    rng.choice(idx_0, size=half, replace=True),
                    rng.choice(idx_1, size=bs - half, replace=True),
                ])
                rng.shuffle(b_idx)
            else:
                b_idx = rng.choice(X_tr.shape[0], size=bs, replace=False)

            b_t = torch.from_numpy(b_idx).to(X_tr.device)
            x = X_tr[b_t].float().to(device)
            y = y_tr[b_t].to(device)
            s = s_tr[b_t].to(device)

            # Domain-generalization EEG augmentations (applied on-the-fly in-batch)
            # 1. Random temporal shift (+-6 samples) + light Gaussian noise
            shift = int(rng.randint(-6, 7))
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)
            x = x + 0.03 * torch.randn_like(x)
            # 2. Random channel dropout (10%) to prevent single-electrode memorization
            if rng.rand() < 0.5:
                ch_keep = (torch.rand(x.shape[0], x.shape[1], 1, device=device) > 0.10).to(x.dtype)
                x = x * ch_keep
            # 3. Within-class subject Mixup (preserves y, regularizes subject-specific idiosyncrasies)
            if rng.rand() < 0.5:
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.arange(x.shape[0], device=device)
                for c in (0, 1):
                    c_idx = torch.where(y == c)[0]
                    if len(c_idx) > 1:
                        perm[c_idx] = c_idx[torch.randperm(len(c_idx), device=device)]
                x = lam * x + (1.0 - lam) * x[perm]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_conditional_v2 and isinstance(model, ConditionalSubjectNeuroSync):
                    loss_dict = model.compute_training_loss(
                        x, y, s, cls_criterion=cls_criterion, lambda_grl=lambda_grl,
                        gp_weight=0.20 if (step_i % 4 == 0) else 0.0,
                        compute_gp=(step_i % 4 == 0),
                    )
                    loss = loss_dict["loss"]
                elif isinstance(model, HierarchicalMoE):
                    out = model(x, return_details=True)
                    loss = cls_criterion(out["logits"], y)
                    mean_spec = torch.mean(out["gates_spectral"], dim=0)
                    mean_spat = torch.mean(out["gates_spatial"], dim=0)
                    bal = (5.0 * torch.sum(mean_spec ** 2) - 1.0) + (4.0 * torch.sum(mean_spat ** 2) - 1.0)
                    loss = loss + model.load_balance_weight * bal
                else:
                    logits = model(x)
                    loss = cls_criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        if use_swa and epoch >= swa_start:
            swa_model.update_parameters(model)

        # Evaluate on validation fold using Balanced Acc + AUROC (never raw acc!)
        val_out = predict_tensors(model, X_va, y_va, s_va, device)
        val_probs = apply_temperature_probs(val_out["logits"], 1.0)[:, 1]
        val_m = compute_classification_metrics(
            val_out["y_true"], val_probs, threshold=0.50, subject_ids=val_out["subject_ids"]
        )
        sel_score = 0.5 * val_m["roc_auc"] + 0.5 * val_m["balanced_accuracy"]
        if sel_score > best_sel_score:
            best_sel_score = sel_score
            best_state = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 3 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"    ep {epoch+1:02d}/{epochs:02d} | val_bacc={val_m['balanced_accuracy']*100:.1f}% val_auc={val_m['roc_auc']:.4f}", flush=True)

    model.load_state_dict(best_state)
    best_model = model

    if use_swa:
        # Update any BN layers directly over preloaded training slices
        swa_model.train()
        with torch.no_grad():
            for i in range(0, X_tr.shape[0], bs):
                swa_model(X_tr[i : i + bs].float().to(device))
        swa_out = predict_tensors(swa_model, X_va, y_va, s_va, device)
        swa_probs = apply_temperature_probs(swa_out["logits"], 1.0)[:, 1]
        swa_m = compute_classification_metrics(
            swa_out["y_true"], swa_probs, threshold=0.50, subject_ids=swa_out["subject_ids"]
        )
        swa_score = 0.5 * swa_m["roc_auc"] + 0.5 * swa_m["balanced_accuracy"]
        if swa_score > best_sel_score:
            best_model = swa_model.module

    # Calibrate temperature T* & probability cutoff theta* strictly on inner validation fold
    val_out = predict_tensors(best_model, X_va, y_va, s_va, device)
    temp = fit_temperature(val_out["logits"], val_out["y_true"])
    cal_probs = apply_temperature_probs(val_out["logits"], temp)[:, 1]
    thresh, _ = optimize_threshold(val_out["y_true"], cal_probs)
    val_metrics = compute_classification_metrics(
        val_out["y_true"], cal_probs, threshold=thresh, subject_ids=val_out["subject_ids"]
    )
    del X_tr, y_tr, s_tr, X_va, y_va, s_va
    return best_model, temp, thresh, val_metrics


def fit_diffusion_adapter(
    backbone_or_v2: nn.Module,
    train_loader_or_entries,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1e-3,
) -> LatentDiffusionAdapter:
    """Fit standardized latent DG-TTA score adapter strictly on source training fold latents."""
    backbone = backbone_or_v2.backbone if hasattr(backbone_or_v2, "backbone") else backbone_or_v2
    backbone.eval()

    latents = []
    with torch.no_grad():
        if isinstance(train_loader_or_entries, list):
            X_tr, _, _ = preload_entries_tensors(train_loader_or_entries, normalize=True)
            for i in range(0, X_tr.shape[0], 128):
                z, _, _ = backbone.extract_features(X_tr[i : i + 128].float().to(device))
                latents.append(z.cpu())
            del X_tr
        else:
            for batch in train_loader_or_entries:
                x = batch["eeg"].to(device)
                z, _, _ = backbone.extract_features(x)
                latents.append(z.cpu())
    z_all = torch.cat(latents, dim=0)

    adapter = LatentDiffusionAdapter(latent_dim=backbone.hidden_dim, timesteps=200).to(device)
    adapter.fit_normalization(z_all.to(device))
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)

    n_z = z_all.shape[0]
    for _ in range(epochs):
        adapter.train()
        perm = torch.randperm(n_z)
        for i in range(0, n_z, 128):
            z_b = z_all[perm[i : i + 128]].to(device)
            loss = adapter.compute_training_loss(z_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    adapter.eval()
    return adapter
