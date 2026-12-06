"""
NeuroSync-MoE 2.0: Conditional Subject-Invariant Domain Generalization,
Class-Balanced Logit-Adjusted Cross-Entropy, Lazy R1 Gradient Penalty,
SWA with BatchNorm Recalibration, and Temperature/Threshold Calibration.
"""

from __future__ import annotations

import os
os.environ.setdefault("NEUROSYNC_LITE_DM", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import torch

from himoe_backbone import ACTIVE_CHANNELS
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0, help="Subject-disjoint CV fold index (0-4), or -1 for legacy split")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    fold_arg = None if args.fold < 0 else args.fold
    dm = PerSubjectDataModule(
        processed_dir="eeg_processed",
        batch_size=args.batch_size,
        fold_idx=fold_arg,
        num_folds=5,
        balanced_sampling=True,
        seed=args.seed,
    )
    dm.setup()

    model = ConditionalSubjectNeuroSync(
        in_channels=len(ACTIVE_CHANNELS),
        num_classes=2,
        hidden_dim=64,
        num_subjects=len(dm.train_entries),
    )
    trained, temp, thresh, val_metrics = train_and_calibrate_model(
        model,
        dm,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        use_swa=True,
        is_conditional_v2=True,
        pretrain_epochs=0,
        seed=args.seed,
    )

    X_te, y_te, s_te = preload_entries_tensors(dm.test_entries, normalize=True)
    te_out = predict_tensors(trained, X_te, y_te, s_te, device)
    probs = apply_temperature_probs(te_out["logits"], temp)[:, 1]
    test_metrics = compute_classification_metrics(te_out["y_true"], probs, thresh, te_out["subject_ids"])

    adapter = fit_diffusion_adapter(trained, dm.train_entries, device=device, epochs=15)
    backbone = trained.backbone
    backbone.eval()
    tta_logits = []
    for i in range(0, X_te.shape[0], args.batch_size):
        xb = X_te[i : i + args.batch_size].float().to(device)
        with torch.no_grad():
            zb, _, _ = backbone.extract_features(xb)
        zad = adapter.adapt(zb, adaptation_steps=6, guidance_scale=0.25, classifier=backbone.classifier, temperature=temp)
        with torch.no_grad():
            tta_logits.append(backbone.classifier(zad).cpu())
    probs_tta = apply_temperature_probs(torch.cat(tta_logits, dim=0).numpy(), temp)[:, 1]
    tta_metrics = compute_classification_metrics(te_out["y_true"], probs_tta, thresh, te_out["subject_ids"])

    Path("Results").mkdir(exist_ok=True)
    Path("checkpoints_v2").mkdir(exist_ok=True)
    ckpt_path = f"checkpoints_v2/neurosync_v2_fold{args.fold}.pt"
    torch.save(
        {
            "backbone": backbone.state_dict(),
            "adapter": adapter.state_dict(),
            "temperature": float(temp),
            "threshold": float(thresh),
        },
        ckpt_path,
    )

    out_payload = {
        "fold": args.fold,
        "temperature": float(temp),
        "threshold": float(thresh),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_metrics_dg_tta": tta_metrics,
        "checkpoint": ckpt_path,
    }
    with open("Results/neurosync_v2_results.json", "w") as f:
        json.dump(out_payload, f, indent=2)

    print(
        f"NeuroSync-v2 Test | BAcc={test_metrics['balanced_accuracy']*100:.2f}% "
        f"MF1={test_metrics['macro_f1']*100:.2f}% AUC={test_metrics['roc_auc']:.4f} "
        f"| +DG-TTA BAcc={tta_metrics['balanced_accuracy']*100:.2f}% AUC={tta_metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
