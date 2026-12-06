"""
Strict Nested Subject-Disjoint 5-Fold Cross-Validation Runner for NeuroSync-MoE & Baselines.

Evaluates on UCI Alcoholism EEG (122 subjects, 11,057 trials) under identical splits,
class-balanced objective, validation checkpointing (AUROC + Balanced Acc), Temperature Scaling,
and validation-tuned operating threshold:
1. EEGNet (Lawhern et al., 2018)
2. FBCNet (Mane et al., 2021)
3. EEGConformer (Song et al., 2023)
4. BIOTBackbone (Yang et al., NeurIPS 2023 - trained from scratch)
5. FlatMoE (Ablation)
6. NeuroSync-MoE v1 (HierarchicalMoE without conditional domain alignment)
7. NeuroSync-MoE v2 (Proposed: SincFilterbank + True L/R Gating + Temporal Pyramid + Conditional GP + SWA)
8. NeuroSync-MoE v2 + DG-TTA (Standardized monotonic Stein-Score adaptation)

Also saves out-of-fold (OOF) trial & subject predictions for McNemar/DeLong tests,
sparse-montage sensitivity (57ch / 16ch / 4ch), and subject-level biomarker permutation tests.
"""

from __future__ import annotations

import os
os.environ.setdefault("NEUROSYNC_LITE_DM", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from baselines_models import BIOTBackbone, EEGConformer, EEGNet, FBCNet, FlatMoE
from himoe_backbone import ACTIVE_CHANNELS, HierarchicalMoE
from neurosync_trainer import (
    ConditionalSubjectNeuroSync,
    apply_temperature_probs,
    compute_classification_metrics,
    fit_diffusion_adapter,
    predict_tensors,
    preload_entries_tensors,
    train_and_calibrate_model,
)
from per_subject_dataset import PerSubjectDataModule

OUT_DIR = Path("Results/cv5_folds")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = Path("checkpoints_cv5")
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def run_dg_tta(
    backbone: HierarchicalMoE,
    adapter,
    X_te: torch.Tensor,
    temperature: float,
    device: torch.device,
    batch_size: int = 64,
    align_batch_moments: bool = False,
) -> np.ndarray:
    """Apply standardized deterministic NLL-decreasing DG-TTA on test latents."""
    backbone.eval()
    adapter.eval()
    tta_logits = []
    for i in range(0, X_te.shape[0], batch_size):
        xb = X_te[i : i + batch_size].float().to(device)
        with torch.no_grad():
            z_b, _, _ = backbone.extract_features(xb)
        z_ad = adapter.adapt(
            z_b,
            adaptation_steps=6,
            guidance_scale=0.25,
            classifier=backbone.classifier,
            temperature=temperature,
            align_batch_moments=align_batch_moments,
        )
        with torch.no_grad():
            tta_logits.append(backbone.classifier(z_ad).cpu())
    return torch.cat(tta_logits, dim=0).numpy()


def eval_sparse_montages(
    backbone: HierarchicalMoE,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    s_te: torch.Tensor,
    temperature: float,
    threshold: float,
    device: torch.device,
) -> Dict[str, Dict]:
    """Evaluate 57-ch, 16-ch (10-20), and 4-ch (Sedrati wearable) montages using masked inference."""
    ch_names = list(ACTIVE_CHANNELS)
    std_16ch = ["FP1", "FP2", "F3", "F4", "F7", "F8", "C3", "C4", "T7", "T8", "P3", "P4", "P7", "P8", "O1", "O2"]
    sedrati_4ch = ["C3", "CP5", "PO7", "F8"]

    montages = {
        "57_channels": list(range(len(ch_names))),
        "16_channels": [ch_names.index(c) for c in std_16ch if c in ch_names],
        "4_channels": [ch_names.index(c) for c in sedrati_4ch if c in ch_names],
    }

    backbone.eval()
    results = {}
    for m_name, indices in montages.items():
        mask = torch.zeros(len(ch_names), dtype=torch.float32)
        mask[indices] = 1.0
        logits_list = []
        with torch.no_grad():
            for i in range(0, X_te.shape[0], 128):
                xb = X_te[i : i + 128].float().to(device)
                bm = mask.unsqueeze(0).expand(xb.shape[0], -1).to(device)
                xb_masked = xb * bm.unsqueeze(-1)
                logits_list.append(backbone(xb_masked, channel_mask=bm).cpu())
        logits_np = torch.cat(logits_list, dim=0).numpy()
        probs = apply_temperature_probs(logits_np, temperature)[:, 1]
        metrics = compute_classification_metrics(y_te.numpy(), probs, threshold, s_te.numpy())
        metrics["channel_count"] = len(indices)
        results[m_name] = metrics
    return results


def run_single_fold(fold_idx: int, epochs: int, device: torch.device, seed: int = 42) -> Dict:
    fold_file = OUT_DIR / f"fold_{fold_idx}.json"
    print(f"\n==================== FOLD {fold_idx} / 4 ====================", flush=True)
    dm = PerSubjectDataModule(fold_idx=fold_idx, num_folds=5, batch_size=64, balanced_sampling=True, seed=seed)
    dm.setup()

    X_te, y_te, s_te = preload_entries_tensors(dm.test_entries, normalize=True)
    n_train_subs = len(dm.train_entries)
    n_ch = len(ACTIVE_CHANNELS)

    model_specs = [
        ("EEGNet", lambda: EEGNet(n_ch), 1e-3, 1e-3, False, False, 0),
        ("FBCNet", lambda: FBCNet(n_ch), 1e-3, 1e-3, False, False, 0),
        ("EEGConformer", lambda: EEGConformer(n_ch), 5e-4, 1e-3, False, False, 0),
        ("BIOT", lambda: BIOTBackbone(n_ch), 5e-4, 1e-3, False, False, 0),
        ("FlatMoE", lambda: FlatMoE(n_ch), 1e-3, 1e-3, False, False, 0),
        ("NeuroSync-MoE v1", lambda: HierarchicalMoE(n_ch, num_classes=2, hidden_dim=32, dropout=0.50), 1e-3, 1e-2, True, False, 0),
        ("NeuroSync-MoE v2", lambda: ConditionalSubjectNeuroSync(n_ch, hidden_dim=32, num_subjects=n_train_subs, dropout=0.50), 1e-3, 1e-2, True, True, 0),
    ]

    fold_metrics = {}
    oof_preds = {"y_true": y_te.numpy(), "subject_ids": s_te.numpy(), "test_sub_names": [e["sub_id"] for e in dm.test_entries]}

    for name, make_model, lr, wd, swa, is_v2, pt_ep in model_specs:
        safe_name = name.replace(" ", "_").replace("+", "plus").replace("/", "_")
        m_json = OUT_DIR / f"fold_{fold_idx}_{safe_name}.json"
        m_npz = OUT_DIR / f"oof_{fold_idx}_{safe_name}.npz"

        if m_json.exists() and m_npz.exists():
            with open(m_json) as f:
                saved = json.load(f)
            fold_metrics[name] = saved["metrics"]
            d_npz = np.load(m_npz)
            oof_preds[f"prob_{name}"] = d_npz["probs"]
            oof_preds[f"thresh_{name}"] = np.array([saved["metrics"]["threshold"]])
            if name == "NeuroSync-MoE v2" and "tta_metrics" in saved:
                fold_metrics["NeuroSync-MoE v2 + DG-TTA"] = saved["tta_metrics"]
                oof_preds["prob_NeuroSync-MoE v2 + DG-TTA"] = d_npz["probs_tta"]
                fold_metrics["sparse_montages"] = saved["sparse_montages"]
            print(f"  [{name:<18} CACHED] BAcc={saved['metrics']['balanced_accuracy']*100:5.2f}% AUC={saved['metrics']['roc_auc']:.4f}", flush=True)
            continue

        t0 = time.time()
        model = make_model()
        trained, temp, thresh, val_m = train_and_calibrate_model(
            model, dm, device, epochs=epochs, lr=lr, weight_decay=wd, use_swa=swa, is_conditional_v2=is_v2, pretrain_epochs=pt_ep, seed=seed + fold_idx
        )
        te_out = predict_tensors(trained, X_te, y_te, s_te, device)
        probs = apply_temperature_probs(te_out["logits"], temp)[:, 1]
        m = compute_classification_metrics(te_out["y_true"], probs, thresh, te_out["subject_ids"])
        m["temperature"] = float(temp)
        m["train_seconds"] = round(time.time() - t0, 2)
        fold_metrics[name] = m
        oof_preds[f"prob_{name}"] = probs
        oof_preds[f"thresh_{name}"] = np.array([thresh])

        sub = m.get("subject_level", {})
        print(
            f"  [{name:<18} {m['train_seconds']:5.1f}s] BAcc={m['balanced_accuracy']*100:5.2f}% "
            f"MF1={m['macro_f1']*100:5.2f}% AUC={m['roc_auc']:.4f} Kap={m['cohen_kappa']:+.3f} "
            f"| SubAUC={sub.get('roc_auc', 0):.4f}",
            flush=True,
        )

        save_payload = {"metrics": m}
        npz_payload = {"probs": probs}

        if name == "NeuroSync-MoE v2":
            backbone = trained.backbone
            adapter = fit_diffusion_adapter(trained, dm.train_entries, device, epochs=15)
            tta_logits = run_dg_tta(backbone, adapter, X_te, temp, device, align_batch_moments=False)
            probs_tta = apply_temperature_probs(tta_logits, temp)[:, 1]
            m_tta = compute_classification_metrics(te_out["y_true"], probs_tta, thresh, te_out["subject_ids"])
            m_tta["temperature"] = float(temp)
            fold_metrics["NeuroSync-MoE v2 + DG-TTA"] = m_tta
            oof_preds["prob_NeuroSync-MoE v2 + DG-TTA"] = probs_tta
            print(
                f"  [NeuroSync-v2 + TTA       ] BAcc={m_tta['balanced_accuracy']*100:5.2f}% "
                f"MF1={m_tta['macro_f1']*100:5.2f}% AUC={m_tta['roc_auc']:.4f} NLL={m_tta['nll']:.4f}",
                flush=True,
            )

            sparse_m = eval_sparse_montages(backbone, X_te, y_te, s_te, temp, thresh, device)
            fold_metrics["sparse_montages"] = sparse_m
            save_payload["tta_metrics"] = m_tta
            save_payload["sparse_montages"] = sparse_m
            npz_payload["probs_tta"] = probs_tta

            torch.save(
                {
                    "backbone": backbone.state_dict(),
                    "adapter": adapter.state_dict(),
                    "temperature": float(temp),
                    "threshold": float(thresh),
                    "fold_idx": fold_idx,
                },
                CKPT_DIR / f"neurosync_v2_fold{fold_idx}.pt",
            )
            del adapter

        np.savez(m_npz, **npz_payload)
        with open(m_json, "w") as f:
            json.dump(save_payload, f, indent=2)

        del trained, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.savez(OUT_DIR / f"oof_fold_{fold_idx}.npz", **oof_preds)
    with open(fold_file, "w") as f:
        json.dump(fold_metrics, f, indent=2)
    return fold_metrics


def aggregate_5fold_results(fold_dicts: List[Dict]) -> Dict:
    model_names = [k for k in fold_dicts[0].keys() if k != "sparse_montages"]
    summary = {}
    metric_keys = [
        "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "precision", "recall_sensitivity", "specificity",
        "roc_auc", "pr_auc", "cohen_kappa", "nll", "brier_score", "ece",
    ]
    for m_name in model_names:
        agg = {}
        for k in metric_keys:
            vals = [fd[m_name][k] for fd in fold_dicts]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "folds": vals}
        sub_bacc = [fd[m_name]["subject_level"]["balanced_accuracy"] for fd in fold_dicts if "subject_level" in fd[m_name]]
        sub_auc = [fd[m_name]["subject_level"]["roc_auc"] for fd in fold_dicts if "subject_level" in fd[m_name]]
        agg["subject_level"] = {
            "balanced_accuracy": {"mean": float(np.mean(sub_bacc)), "std": float(np.std(sub_bacc, ddof=1)), "folds": sub_bacc},
            "roc_auc": {"mean": float(np.mean(sub_auc)), "std": float(np.std(sub_auc, ddof=1)), "folds": sub_auc},
        }
        summary[m_name] = agg

    # Sparse montages aggregation
    sparse_summary = {}
    for ch_key in ["57_channels", "16_channels", "4_channels"]:
        sparse_summary[ch_key] = {}
        for k in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "cohen_kappa"]:
            vals = [fd["sparse_montages"][ch_key][k] for fd in fold_dicts]
            sparse_summary[ch_key][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    summary["sparse_montages"] = sparse_summary
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Running Nested 5-Fold Subject-Disjoint CV on device={device}, epochs={args.epochs}")

    fold_dicts = []
    for f_idx in args.folds:
        fold_dicts.append(run_single_fold(f_idx, epochs=args.epochs, device=device))

    if len(fold_dicts) == 5:
        summary = aggregate_5fold_results(fold_dicts)
        out_path = Path("Results/cv5_results.json")
        with open(out_path, "w") as f:
            json.dump({"summary": summary, "folds": fold_dicts}, f, indent=2)
        print("\n=== 5-FOLD SUBJECT-DISJOINT CV SUMMARY ===")
        for m_name, agg in summary.items():
            if m_name == "sparse_montages":
                continue
            print(
                f"{m_name:<26} | BAcc: {agg['balanced_accuracy']['mean']*100:5.2f}±{agg['balanced_accuracy']['std']*100:4.2f}% | "
                f"MF1: {agg['macro_f1']['mean']*100:5.2f}±{agg['macro_f1']['std']*100:4.2f}% | "
                f"AUC: {agg['roc_auc']['mean']:.4f}±{agg['roc_auc']['std']:.4f} | "
                f"SubAUC: {agg['subject_level']['roc_auc']['mean']:.4f}"
            )
        print(f"Saved full 5-fold CV results to {out_path}")


if __name__ == "__main__":
    main()
