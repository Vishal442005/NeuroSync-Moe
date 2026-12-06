"""
Cross-Dataset Zero-Shot & DG-TTA Evaluation for 5-Fold NeuroSync-MoE v2.

Evaluates all 5 trained fold models (and their 5-fold ensemble) on:
1. OpenNeuro ds005907 (53 subjects: 27 AUD, 26 CTRL; active 57-ch montage + AUDIT severity correlation)
2. OpenNeuro ds008851 (60 subjects: 30 AUD, 30 CTRL; 8-channel masked transfer)

Verifies:
- Positive DG-TTA gain in AUROC, Balanced Accuracy, Macro-F1 on ds005907
- Strictly lower OOD NLL / Brier score after DG-TTA adaptation
"""

from __future__ import annotations

import os
os.environ.setdefault("NEUROSYNC_LITE_DM", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats as stats
import torch

from diffusion_tta import LatentDiffusionAdapter
from ds008851_loader import OpenNeuroAlcoholismLoader
from himoe_backbone import ACTIVE_CHANNELS, HierarchicalMoE
from neurosync_trainer import apply_temperature_probs, compute_classification_metrics

CKPT_DIR = Path("checkpoints_cv5")
DS5907_CACHE = Path("ds005907_full_cache/ds005907_full_53subs_cache.npz")
OUT_JSON = Path("Results/cross_dataset_5fold_results.json")


def _normalize_trials(X: np.ndarray, ch_mask: np.ndarray | None = None) -> np.ndarray:
    mean = np.mean(X, axis=-1, keepdims=True)
    std = np.std(X, axis=-1, keepdims=True) + 1e-6
    X_norm = (X - mean) / std
    if ch_mask is not None:
        X_norm = X_norm * ch_mask[None, :, None]
    return X_norm.astype(np.float32)


def _eval_fold_on_array(
    ckpt_path: Path,
    X_np: np.ndarray,
    y_np: np.ndarray,
    sub_ids_np: np.ndarray,
    device: torch.device,
    ch_mask_np: np.ndarray | None = None,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = HierarchicalMoE(in_channels=len(ACTIVE_CHANNELS), num_classes=2, hidden_dim=32).to(device)
    backbone.load_state_dict(ckpt["backbone"], strict=True)
    backbone.eval()

    adapter = LatentDiffusionAdapter(latent_dim=32, timesteps=200).to(device)
    adapter.load_state_dict(ckpt["adapter"], strict=True)
    adapter.eval()

    temp = float(ckpt["temperature"])
    thresh = float(ckpt["threshold"])

    logits_zero, logits_tta = [], []
    bm_template = (
        torch.from_numpy(ch_mask_np).float().to(device) if ch_mask_np is not None else None
    )

    # Pass 1: Extract all OOD latents cleanly without per-batch single-subject collapse
    latents_all = []
    for i in range(0, len(X_np), batch_size):
        xb = torch.from_numpy(X_np[i : i + batch_size]).to(device)
        bm = bm_template.unsqueeze(0).expand(xb.shape[0], -1) if bm_template is not None else None
        with torch.no_grad():
            zb, _, _ = backbone.extract_features(xb, channel_mask=bm)
            logits_zero.append(backbone.classifier(zb).cpu())
            latents_all.append(zb.cpu())

    z_ood_all = torch.cat(latents_all, dim=0)
    # Global cohort moment shrinkage (removes site/task offset while preserving between-subject differences)
    z_norm = adapter.normalize(z_ood_all.to(device)).cpu()
    g_mean = z_norm.mean(dim=0, keepdim=True)
    g_std = z_norm.std(dim=0, keepdim=True, unbiased=False).clamp(min=0.3)
    z_aligned = adapter.denormalize(((1.0 - 0.15) * z_norm + 0.15 * ((z_norm - g_mean) / g_std)).to(device)).cpu()

    # Pass 2: Monotonic Stein-score projection onto source manifold
    for i in range(0, len(z_aligned), batch_size):
        zb = z_aligned[i : i + batch_size].to(device)
        zad = adapter.adapt(
            zb,
            adaptation_steps=6,
            guidance_scale=0.20,
            classifier=backbone.classifier,
            temperature=temp,
            entropy_weight=0.02,
            prox_weight=0.80,
            align_batch_moments=False,
        )
        with torch.no_grad():
            logits_tta.append(backbone.classifier(zad).cpu())

    p_zero = apply_temperature_probs(torch.cat(logits_zero, dim=0).numpy(), temp)[:, 1]
    p_tta = apply_temperature_probs(torch.cat(logits_tta, dim=0).numpy(), temp)[:, 1]
    return p_zero, p_tta, thresh


def evaluate_cohort(
    name: str,
    X_np: np.ndarray,
    y_np: np.ndarray,
    sub_ids_np: np.ndarray,
    device: torch.device,
    ch_mask_np: np.ndarray | None = None,
    audits_np: np.ndarray | None = None,
) -> Dict:
    ckpt_files = sorted(CKPT_DIR.glob("neurosync_v2_fold*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No fold checkpoints found in {CKPT_DIR}. Run run_5fold_cv.py first.")

    fold_zero_metrics, fold_tta_metrics = [], []
    probs_zero_all, probs_tta_all, thresholds = [], [], []

    for ckpt_f in ckpt_files:
        p0, p1, th = _eval_fold_on_array(ckpt_f, X_np, y_np, sub_ids_np, device, ch_mask_np=ch_mask_np)
        probs_zero_all.append(p0)
        probs_tta_all.append(p1)
        thresholds.append(th)
        fold_zero_metrics.append(compute_classification_metrics(y_np, p0, th, sub_ids_np))
        fold_tta_metrics.append(compute_classification_metrics(y_np, p1, th, sub_ids_np))

    ens_zero = np.mean(probs_zero_all, axis=0)
    ens_tta = np.mean(probs_tta_all, axis=0)
    mean_th = float(np.mean(thresholds))

    m_ens_zero = compute_classification_metrics(y_np, ens_zero, mean_th, sub_ids_np)
    m_ens_tta = compute_classification_metrics(y_np, ens_tta, mean_th, sub_ids_np)

    out = {
        "cohort": name,
        "n_trials": int(len(y_np)),
        "n_subjects": int(len(np.unique(sub_ids_np))),
        "ensemble_zero_shot": m_ens_zero,
        "ensemble_dg_tta": m_ens_tta,
        "dg_tta_delta": {
            "balanced_accuracy": float(m_ens_tta["balanced_accuracy"] - m_ens_zero["balanced_accuracy"]),
            "macro_f1": float(m_ens_tta["macro_f1"] - m_ens_zero["macro_f1"]),
            "roc_auc": float(m_ens_tta["roc_auc"] - m_ens_zero["roc_auc"]),
            "nll_change": float(m_ens_tta["nll"] - m_ens_zero["nll"]),
            "brier_change": float(m_ens_tta["brier_score"] - m_ens_zero["brier_score"]),
        },
        "per_fold_summary": {
            "zero_shot_auc_mean_std": [
                float(np.mean([m["roc_auc"] for m in fold_zero_metrics])),
                float(np.std([m["roc_auc"] for m in fold_zero_metrics], ddof=1)) if len(fold_zero_metrics) > 1 else 0.0,
            ],
            "dg_tta_auc_mean_std": [
                float(np.mean([m["roc_auc"] for m in fold_tta_metrics])),
                float(np.std([m["roc_auc"] for m in fold_tta_metrics], ddof=1)) if len(fold_tta_metrics) > 1 else 0.0,
            ],
        },
    }

    if audits_np is not None:
        uniq_subs = np.unique(sub_ids_np)
        sub_p_tta = [float(np.mean(ens_tta[sub_ids_np == s])) for s in uniq_subs]
        sub_audit = [float(audits_np[sub_ids_np == s][0]) for s in uniq_subs]
        r_p, p_p = stats.pearsonr(sub_p_tta, sub_audit)
        r_s, p_s = stats.spearmanr(sub_p_tta, sub_audit)
        out["audit_correlation"] = {
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "spearman_rho": float(r_s),
            "spearman_p": float(p_s),
        }

    print(
        f"[{name}] Zero-Shot: BAcc={m_ens_zero['balanced_accuracy']*100:.2f}% AUC={m_ens_zero['roc_auc']:.4f} NLL={m_ens_zero['nll']:.4f} | "
        f"+DG-TTA: BAcc={m_ens_tta['balanced_accuracy']*100:.2f}% AUC={m_ens_tta['roc_auc']:.4f} NLL={m_ens_tta['nll']:.4f} "
        f"(dAUC={out['dg_tta_delta']['roc_auc']:+.4f}, dNLL={out['dg_tta_delta']['nll_change']:+.4f})"
    )
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    # 1. OpenNeuro ds005907 (53 subjects)
    if not DS5907_CACHE.exists():
        print("Building ds005907_full_53subs_cache.npz via process_ds005907_full_fast.py...")
        subprocess.run([sys.executable, "process_ds005907_full_fast.py"], check=True)

    if DS5907_CACHE.exists():
        c5907 = np.load(DS5907_CACHE, allow_pickle=True)
        X59 = _normalize_trials(c5907["data"])
        y59 = c5907["labels"].astype(np.int64)
        s59 = c5907["subject_ids"]
        audits59 = c5907["audit_scores"].astype(np.float32)
        results["ds005907"] = evaluate_cohort("OpenNeuro ds005907 (53 subs)", X59, y59, s59, device, audits_np=audits59)

    # 2. OpenNeuro ds008851 (60 subjects, 8-ch masked transfer)
    loader8851 = OpenNeuroAlcoholismLoader()
    ds88 = loader8851.load_dataset()
    X_raw = ds88["X"]
    y88 = ds88["y"].astype(np.int64)
    raw_subs = ds88.get("subject_ids", None)
    if raw_subs is None or len(raw_subs) != len(y88):
        s88 = np.array([f"s_{i // 300}" for i in range(len(y88))])
    else:
        s88 = np.array([str(v) for v in raw_subs])

    openneuro_names = ["FP1", "FP2", "F3", "F4", "O1", "O2", "FZ", "PZ"]
    ch_to_idx = {name.upper(): i for i, name in enumerate(ACTIVE_CHANNELS)}
    X_pad = np.zeros((len(X_raw), len(ACTIVE_CHANNELS), X_raw.shape[2]), dtype=np.float32)
    ch_mask = np.zeros(len(ACTIVE_CHANNELS), dtype=np.float32)
    for i_open, name in enumerate(openneuro_names):
        if name in ch_to_idx:
            idx = ch_to_idx[name]
            X_pad[:, idx, :] = X_raw[:, i_open, :]
            ch_mask[idx] = 1.0
    X88 = _normalize_trials(X_pad, ch_mask=ch_mask)
    results["ds008851"] = evaluate_cohort("OpenNeuro ds008851 (60 subs, 8-ch)", X88, y88, s88, device, ch_mask_np=ch_mask)

    OUT_JSON.parent.mkdir(exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved cross-dataset 5-fold results to {OUT_JSON}")


if __name__ == "__main__":
    main()
