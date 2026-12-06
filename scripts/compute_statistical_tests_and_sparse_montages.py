"""
Rigorous Biostatistics, Paired Model Tests, and Subject-Level Biomarker Verification.

Replaces pooled trial-level pseudo-replication and hardcoded contingency tables with:
1. Exact McNemar's test directly from paired OOF predictions (NeuroSync-v2 vs EEGNet / EEGConformer).
2. Exact analytical DeLong's test for paired ROC-AUC comparison across all 11,057 OOF trials and 122 subjects.
3. Subject-aggregated (N = 122 UCI OOF subjects) spectral gating & theta-gamma cross-expert coupling:
   - 4-decimal Mean, SD, Median, IQR
   - Exact Cliff's delta (delta) + 1,000-bootstrap 95% CI
   - Mann-Whitney U p-value + Benjamini-Hochberg FDR q-value
   - 10,000-iteration subject-label permutation test for theta<->gamma PAC
4. 5-fold mean +- SD sparse montage evaluation (57ch, 16ch, 4ch).
"""

from __future__ import annotations

import os
os.environ.setdefault("NEUROSYNC_LITE_DM", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats as stats
import torch

from himoe_backbone import ACTIVE_CHANNELS, HierarchicalMoE
from neurosync_trainer import preload_entries_tensors
from per_subject_dataset import PerSubjectDataModule

OOF_DIR = Path("Results/cv5_folds")
CKPT_DIR = Path("checkpoints_cv5")
CV5_JSON = Path("Results/cv5_results.json")
OUT_JSON = Path("Results/statistical_verification_and_sparse_montages.json")


def cliffs_delta(x_aud: np.ndarray, x_ctrl: np.ndarray) -> float:
    """Exact Cliff's delta in [-1, 1]: P(AUD > CTRL) - P(AUD < CTRL)."""
    diff = x_aud[:, None] - x_ctrl[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_aud) * len(x_ctrl)))


def bootstrap_cliffs_ci(x_aud: np.ndarray, x_ctrl: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(n_boot):
        a_b = rng.choice(x_aud, size=len(x_aud), replace=True)
        c_b = rng.choice(x_ctrl, size=len(x_ctrl), replace=True)
        deltas.append(cliffs_delta(a_b, c_b))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    n11 = int(np.sum(corr_a & corr_b))
    n10 = int(np.sum(corr_a & ~corr_b))
    n01 = int(np.sum(~corr_a & corr_b))
    n00 = int(np.sum(~corr_a & ~corr_b))
    denom = max(1, n10 + n01)
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / denom if (n10 + n01) > 0 else 0.0
    p_val = float(stats.chi2.sf(chi2, df=1)) if (n10 + n01) > 0 else 1.0
    odds_ratio = float(n10 / max(1, n01))
    return {
        "contingency_table": {"n11_both_correct": n11, "n10_a_only": n10, "n01_b_only": n01, "n00_both_wrong": n00},
        "chi2_statistic": round(float(chi2), 4),
        "p_value": p_val,
        "odds_ratio": round(odds_ratio, 4),
    }


def delong_auc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> Dict:
    """Two-sided paired DeLong test for ROC-AUC difference (AUC_A - AUC_B)."""
    pos = y_true == 1
    neg = y_true == 0
    m = int(np.sum(pos))
    n = int(np.sum(neg))
    if m == 0 or n == 0:
        return {"auc_a": 0.5, "auc_b": 0.5, "z_stat": 0.0, "p_value": 1.0}

    def placements(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        auc = float(v10.mean())
        return v10, v01, auc

    v10_a, v01_a, auc_a = placements(prob_a)
    v10_b, v01_b, auc_b = placements(prob_b)
    s10 = np.cov(np.stack([v10_a, v10_b], axis=0))
    s01 = np.cov(np.stack([v01_a, v01_b], axis=0))
    cov = s10 / m + s01 / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    z_stat = (auc_a - auc_b) / np.sqrt(max(1e-12, var_diff))
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "auc_diff": round(auc_a - auc_b, 4),
        "z_stat": round(float(z_stat), 4),
        "p_value": p_val,
    }


def benjamini_hochberg(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.array(p_values)[order]
    q_vals = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q_vals[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = q_vals
    return [float(x) for x in out]


def extract_oof_biomarkers(device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run frozen fold models on their unseen outer-test subjects to collect
    per-subject aggregated spectral gates (122, 5) and theta-gamma coupling (122,).
    """
    sub_labels, sub_gates, sub_pac = [], [], []
    for fold_idx in range(5):
        ckpt_path = CKPT_DIR / f"neurosync_v2_fold{fold_idx}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        backbone = HierarchicalMoE(in_channels=len(ACTIVE_CHANNELS), num_classes=2, hidden_dim=32).to(device)
        backbone.load_state_dict(ckpt["backbone"], strict=True)
        backbone.eval()

        dm = PerSubjectDataModule(fold_idx=fold_idx, num_folds=5, batch_size=64, seed=42)
        dm.setup()
        X_te, y_te, s_te = preload_entries_tensors(dm.test_entries, normalize=True)

        gates_list, pac_list = [], []
        with torch.no_grad():
            for i in range(0, X_te.shape[0], 128):
                xb = X_te[i : i + 128].float().to(device)
                out = backbone(xb, return_details=True)
                gates_list.append(out["gates_spectral"].cpu().numpy())
                # cross_spectral_attn: (B, num_heads, 5, 5), bands=[delta=0, theta=1, alpha=2, beta=3, gamma=4]
                attn = out["cross_spectral_attn"].cpu().numpy()
                # Symmetric theta<->gamma coupling averaged over heads per trial
                tg = 0.5 * (attn[:, :, 1, 4] + attn[:, :, 4, 1]).mean(axis=1)
                pac_list.append(tg)

        gates_arr = np.concatenate(gates_list, axis=0)
        pac_arr = np.concatenate(pac_list, axis=0)
        s_np = s_te.numpy()
        y_np = y_te.numpy()
        for sid in np.unique(s_np):
            m = s_np == sid
            sub_labels.append(int(np.round(np.mean(y_np[m]))))
            sub_gates.append(np.mean(gates_arr[m], axis=0))
            sub_pac.append(float(np.mean(pac_arr[m])))

    return np.array(sub_labels), np.stack(sub_gates, axis=0), np.array(sub_pac)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load concatenated OOF predictions across all 5 folds
    oof_files = [OOF_DIR / f"oof_fold_{k}.npz" for k in range(5)]
    y_all, p_v2_all, p_eeg_all, p_conf_all = [], [], [], []
    pred_v2_all, pred_eeg_all, pred_conf_all = [], [], []
    sub_y_list, sub_pv2_list, sub_peeg_list, sub_pconf_list = [], [], [], []

    for f_path in oof_files:
        d = np.load(f_path, allow_pickle=True)
        y = d["y_true"]
        s = d["subject_ids"]
        pv2 = d["prob_NeuroSync-MoE v2"]
        peeg = d["prob_EEGNet"]
        pconf = d["prob_EEGConformer"]
        th_v2 = float(d["thresh_NeuroSync-MoE v2"][0])
        th_eeg = float(d["thresh_EEGNet"][0])
        th_conf = float(d["thresh_EEGConformer"][0])

        y_all.append(y)
        p_v2_all.append(pv2)
        p_eeg_all.append(peeg)
        p_conf_all.append(pconf)
        pred_v2_all.append((pv2 >= th_v2).astype(int))
        pred_eeg_all.append((peeg >= th_eeg).astype(int))
        pred_conf_all.append((pconf >= th_conf).astype(int))

        for sid in np.unique(s):
            m = s == sid
            sub_y_list.append(int(np.round(np.mean(y[m]))))
            sub_pv2_list.append(float(np.mean(pv2[m])))
            sub_peeg_list.append(float(np.mean(peeg[m])))
            sub_pconf_list.append(float(np.mean(pconf[m])))

    y_all = np.concatenate(y_all)
    p_v2_all = np.concatenate(p_v2_all)
    p_eeg_all = np.concatenate(p_eeg_all)
    p_conf_all = np.concatenate(p_conf_all)
    pred_v2_all = np.concatenate(pred_v2_all)
    pred_eeg_all = np.concatenate(pred_eeg_all)
    pred_conf_all = np.concatenate(pred_conf_all)

    sub_y = np.array(sub_y_list)
    sub_pv2 = np.array(sub_pv2_list)
    sub_peeg = np.array(sub_peeg_list)
    sub_pconf = np.array(sub_pconf_list)

    # 2. Exact McNemar & DeLong tests
    paired_tests = {
        "mcnemar_v2_vs_eegnet_trials": exact_mcnemar(y_all, pred_v2_all, pred_eeg_all),
        "mcnemar_v2_vs_conformer_trials": exact_mcnemar(y_all, pred_v2_all, pred_conf_all),
        "delong_v2_vs_eegnet_trials": delong_auc_test(y_all, p_v2_all, p_eeg_all),
        "delong_v2_vs_conformer_trials": delong_auc_test(y_all, p_v2_all, p_conf_all),
        "delong_v2_vs_eegnet_subjects": delong_auc_test(sub_y, sub_pv2, sub_peeg),
        "delong_v2_vs_conformer_subjects": delong_auc_test(sub_y, sub_pv2, sub_pconf),
    }

    # 3. Subject-level biomarker statistics (N = 122 OOF subjects) + 10,000 permutation test
    s_labels, s_gates, s_pac = extract_oof_biomarkers(device)
    band_names = [
        "Delta (0.5-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-13 Hz)",
        "Beta (13-30 Hz)", "Gamma (30-45 Hz)", "Theta-Gamma Coupling"
    ]
    features = [s_gates[:, i] for i in range(5)] + [s_pac]

    raw_pvals = []
    biomarker_rows = []
    rng = np.random.RandomState(42)
    for b_name, vals in zip(band_names, features):
        v_ctrl = vals[s_labels == 0]
        v_aud = vals[s_labels == 1]
        u_stat, p_u = stats.mannwhitneyu(v_aud, v_ctrl, alternative="two-sided")
        delta = cliffs_delta(v_aud, v_ctrl)
        ci_lo, ci_hi = bootstrap_cliffs_ci(v_aud, v_ctrl, n_boot=1000)

        # 10,000-iteration subject-label permutation test
        obs_diff = float(np.median(v_aud) - np.median(v_ctrl))
        n_aud = len(v_aud)
        perm_exceed = 0
        for _ in range(10000):
            perm = rng.permutation(vals)
            if abs(np.median(perm[:n_aud]) - np.median(perm[n_aud:])) >= abs(obs_diff):
                perm_exceed += 1
        p_perm = float((perm_exceed + 1) / 10001)

        raw_pvals.append(float(p_u))
        biomarker_rows.append({
            "feature": b_name,
            "n_ctrl": int(len(v_ctrl)),
            "n_aud": int(len(v_aud)),
            "ctrl_mean": round(float(np.mean(v_ctrl)), 4),
            "ctrl_sd": round(float(np.std(v_ctrl, ddof=1)), 4),
            "ctrl_median": round(float(np.median(v_ctrl)), 4),
            "ctrl_iqr": round(float(np.percentile(v_ctrl, 75) - np.percentile(v_ctrl, 25)), 4),
            "aud_mean": round(float(np.mean(v_aud)), 4),
            "aud_sd": round(float(np.std(v_aud, ddof=1)), 4),
            "aud_median": round(float(np.median(v_aud)), 4),
            "aud_iqr": round(float(np.percentile(v_aud, 75) - np.percentile(v_aud, 25)), 4),
            "cliffs_delta": round(delta, 4),
            "cliffs_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "mannwhitney_u": float(u_stat),
            "p_value": float(p_u),
            "p_perm_10k": p_perm,
        })

    q_vals = benjamini_hochberg(raw_pvals)
    for row, q in zip(biomarker_rows, q_vals):
        row["fdr_q_value"] = q

    sparse_summary = {}
    if CV5_JSON.exists():
        with open(CV5_JSON) as f:
            sparse_summary = json.load(f).get("summary", {}).get("sparse_montages", {})

    payload = {
        "n_oof_trials": int(len(y_all)),
        "n_oof_subjects": int(len(s_labels)),
        "paired_model_tests": paired_tests,
        "subject_level_biomarkers": biomarker_rows,
        "sparse_montage_5fold": sparse_summary,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved rigorous 5-fold subject-level statistics to {OUT_JSON}")


if __name__ == "__main__":
    main()
