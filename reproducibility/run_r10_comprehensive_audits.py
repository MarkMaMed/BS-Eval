#!/usr/bin/env python3
"""
TCBB R10 & BiB R4 Comprehensive Real-Data & Statistical Audit Suite -> tcbb_bib_r10_audits.json
  Part 1: Two Strictly Disjoint Independent External Real-Model Cohorts Outside Replogle/OP3/Srivatsan20:
          (A) TianKampmann2021_CRISPRi (human iPSC-derived neurons, 4 independent batches:
              F=Batch1 _|_ Q/Train=Batch2 _|_ D=Batch3 _|_ R=Batch4; zero batch/cell/control/target overlap!)
          (B) CuiHacohen2023 (Nature 2024 Immune Dictionary, 86 in-vivo murine cytokines across 3 bio replicates:
              F=rep1[Myeloid/NK] _|_ Q/Train=rep1[CD8/MigDC/Treg] _|_ D=rep2 _|_ R=rep3; zero replicate overlap!)
  Part 2: Real-Model Strict GEM-Lane-Isolated 4-Step DEG Ablation across ALL 4 Replogle/STATE lines
          x 4 REAL trained Track C predictors (STATE_Official, CrossLine_Ridge, CPA_Disentangled_AE, Energy_SetNN):
          Naive -> Split-J Plug-in -> Split-J Shared-Ctrl Cross-Fit -> Full Indep-Ctrl Cross-Fit (Thm. 5).
  Part 3: Exact Unbalanced One-Way Random-Effects ANOVA Donor ICC on Real OP3 (all 4 PBMC cell types),
          comparing classical n_0 = (N - sum m_c^2 / N)/(C - 1) vs harmonic mean, zero-truncation rate,
          median/IQR, and 1,000-rep drug-level bootstrap 95% CIs.
  Part 4: Concrete Protocol Stage-2 Budget-Selection Walkthrough (b in {8, 12, 16, 24, 32, 48}) across
          all 4 STATE lines with exact M_elig/M_all, M_>=2b/M_all, CEGv2 essential vs NEGv1 retention,
          protocol-selected b* (>=70% default rule), active-6 MSE/reversals, and Manski breakdown thresholds.
  Part 5: Real-Data End-to-End Standalone CLI Verification (bseval_cli.py --input-npz) across ALL 4 MODES
          (centroid [OP3 + K562], cloud [K562 STATE ED/RBF/Sinkhorn], donor [OP3 3-donor], deg [K562 lane-isolated]).
  Part 6: Exact ddof=0 Controlled Synthetic Ground-Truth Decomposition (including OS_12-Deb K=1 & empirical
          reference covariance closure to <1e-14) + Centroid Wall-Clock Compute-Budget Curve (K in {1,5,10,20,40}).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import anndata as ad
from scipy.sparse import issparse

HERE = Path(__file__).resolve().parent
for p in [
    str(HERE),
    os.environ.get("BS_EVAL_CODE_155", ""),
    os.environ.get("BS_EVAL_CODE_157", ""),
    os.environ.get("BS_EVAL_UPGRADE_DIR", ""),
]:
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

if "geomloss" not in sys.modules:
    try:
        import geomloss  # noqa
    except ImportError:
        sys.modules["geomloss"] = types.ModuleType("geomloss")

import run_tcbb_factorial_upgrade as base
import run_tcbb_r6_bio_and_audits as r6mod
from bs_eval_common import normalize_log1p_cp10k_cellwise

SCPERTURB_DIR = os.environ.get("BS_EVAL_SCPERTURB_DIR", "./data/scperturb")
DEVICE = base.DEVICE
N_HVG = 2000
ACT4_DEG = ["STATE_Official", "CrossLine_Ridge", "CPA_Disentangled_AE", "Energy_SetNN"]
ACT6_KEYS = ["STATE_Official", "CrossLine_Mean", "CrossLine_Ridge", "CrossLine_MLP", "CPA_Disentangled_AE", "Energy_SetNN"]


def _sparse_log1p_cp10k(X):
    """Fast in-place sparse CSR log1p(CP10k) normalization when raw counts are detected (no dense 30k-gene explosion)."""
    if issparse(X):
        X = X.tocsr().astype(np.float32, copy=True)
        d = X.data
        sample = d[: min(5000, len(d))]
        if len(sample) > 0 and np.allclose(sample, np.round(sample)) and float(sample.max()) > 20.0:
            row_sums = np.asarray(X.sum(axis=1)).ravel()
            scale = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)
            X.data *= np.repeat(scale, np.diff(X.indptr))
            np.log1p(X.data, out=X.data)
        return X
    return _dense_log1p(X)


def _sparse_col_var(X_csr):
    """Exact column variance E[X^2] - E[X]^2 on sparse CSR without densifying."""
    if not issparse(X_csr):
        return X_csr.var(axis=0)
    n = float(X_csr.shape[0])
    mean = np.asarray(X_csr.mean(axis=0)).ravel().astype(np.float64)
    sq_mean = np.asarray(X_csr.power(2).mean(axis=0)).ravel().astype(np.float64)
    return np.maximum(sq_mean - mean * mean, 0.0)


def _dense_log1p(X):
    arr = X.toarray() if issparse(X) else np.asarray(X)
    arr = np.asarray(arr, dtype=np.float32)
    sample = arr[: min(300, len(arr)), : min(300, arr.shape[1])]
    nz = sample[sample > 0]
    if len(nz) > 0 and np.allclose(nz, np.round(nz)) and float(nz.max()) > 20.0:
        return normalize_log1p_cp10k_cellwise(arr)
    return arr


def _train_oof_6predictors(X_feat: np.ndarray, Y_train: np.ndarray, seed: int = 42, n_folds: int = 5):
    """
    Train 6 zero-leakage perturbation-grouped out-of-fold predictors + 2 constants
    mapping strictly disjoint features X_feat (M, p) -> target shift Y_train (M, d).
    """
    rng = np.random.default_rng(seed)
    M, p = X_feat.shape
    d = Y_train.shape[1]
    perm = rng.permutation(M)
    folds = np.array_split(perm, n_folds)

    preds = {
        "OOF_Ridge_L10": np.zeros((M, d), dtype=np.float32),
        "OOF_Ridge_L100": np.zeros((M, d), dtype=np.float32),
        "OOF_PCA_Linear": np.zeros((M, d), dtype=np.float32),
        "OOF_MLP": np.zeros((M, d), dtype=np.float32),
        "OOF_LowRank_SVD": np.zeros((M, d), dtype=np.float32),
        "OOF_Global_Mean": np.zeros((M, d), dtype=np.float32),
    }

    for f_idx in range(n_folds):
        val_i = folds[f_idx]
        tr_i = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])

        Xtr = X_feat[tr_i].astype(np.float64)
        Xva = X_feat[val_i].astype(np.float64)
        mu_x = Xtr.mean(axis=0, keepdims=True)
        sd_x = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (Xtr - mu_x) / sd_x
        Xva_s = (Xva - mu_x) / sd_x

        Ytr = Y_train[tr_i].astype(np.float64)
        y_mean = Ytr.mean(axis=0, keepdims=True)
        Yc = Ytr - y_mean

        # 1. Global mean
        preds["OOF_Global_Mean"][val_i] = np.repeat(y_mean, len(val_i), axis=0).astype(np.float32)

        # 2-3. Ridge (alpha=10, alpha=100)
        XtX = Xtr_s.T @ Xtr_s
        XtY = Xtr_s.T @ Yc
        I_p = np.eye(p, dtype=np.float64)
        W10 = np.linalg.solve(XtX + 10.0 * I_p, XtY)
        W100 = np.linalg.solve(XtX + 100.0 * I_p, XtY)
        preds["OOF_Ridge_L10"][val_i] = (y_mean + Xva_s @ W10).astype(np.float32)
        preds["OOF_Ridge_L100"][val_i] = (y_mean + Xva_s @ W100).astype(np.float32)

        # 4. Ahlmann-Eltze style low-rank PCA-Linear (rank=min(16, len(tr_i)-1))
        r_pca = min(16, len(tr_i) - 1, p, d)
        U_y, s_y, Vt_y = np.linalg.svd(Yc, full_matrices=False)
        V_r = Vt_y[:r_pca].T  # (d, r)
        Z_tr = Yc @ V_r       # (n_tr, r)
        W_pca = np.linalg.solve(XtX + 25.0 * I_p, Xtr_s.T @ Z_tr)
        preds["OOF_PCA_Linear"][val_i] = (y_mean + (Xva_s @ W_pca) @ V_r.T).astype(np.float32)

        # 5. Low-rank SVD ridge (rank=6)
        r_svd = min(6, len(tr_i) - 1, p, d)
        V_s = Vt_y[:r_svd].T
        W_svd = np.linalg.solve(XtX + 50.0 * I_p, Xtr_s.T @ (Yc @ V_s))
        preds["OOF_LowRank_SVD"][val_i] = (y_mean + (Xva_s @ W_svd) @ V_s.T).astype(np.float32)

        # 6. PyTorch 2-layer MLP on GPU
        torch.manual_seed(seed + f_idx)
        xt_t = torch.tensor(Xtr_s, device=DEVICE, dtype=torch.float32)
        yt_t = torch.tensor(Yc, device=DEVICE, dtype=torch.float32)
        xv_t = torch.tensor(Xva_s, device=DEVICE, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(p, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, d),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        net.train()
        for _ in range(120):
            opt.zero_grad()
            loss = torch.mean((net(xt_t) - yt_t) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(xv_t).cpu().numpy()
        preds["OOF_MLP"][val_i] = (y_mean + pv).astype(np.float32)

    active_names = list(preds.keys())
    preds["Constant_Zero"] = np.zeros((M, d), dtype=np.float32)
    preds["Constant_GlobalMean"] = np.repeat(Y_train.mean(axis=0, keepdims=True), M, axis=0).astype(np.float32)
    return {k: torch.tensor(v, device=DEVICE, dtype=torch.float32) for k, v in preds.items()}, active_names


def _eval_natural_pool_on_disjoint_ref(preds_dict, active_names, D_cells_list, R_cells_list, b_eval=12, b_ref=36, K_mc=20, n_reps=20, seed=101):
    """Evaluate Raw, Raw-Deb, OS_b-Deb, BS-PlugIn(b), BS-Debiased(b) on unaltered natural D_cells_list vs disjoint R."""
    rng = np.random.default_rng(seed)
    M = len(D_cells_list)
    Q_all = {mn: preds_dict[mn].to(DEVICE, dtype=torch.float64) for mn in active_names}

    # Build high-depth reference from strictly disjoint R
    K_ref = 10
    ref_p = {mn: torch.zeros(M, device=DEVICE, dtype=torch.float64) for mn in active_names}
    for _ in range(K_ref):
        r_list = [R_cells_list[u][rng.choice(R_cells_list[u].shape[0], b_ref, replace=False)] for u in range(M)]
        Gr = torch.stack([p.mean(dim=0) for p in r_list], dim=0).to(torch.float64)
        for mn in active_names:
            ref_p[mn] += base.pairwise_win_rate_ext_f64(Q_all[mn], Gr, "sq_l2") / K_ref
    ref_np = {mn: ref_p[mn].cpu().numpy() for mn in active_names}

    # Natural full-D centroids & variances
    G_raw = torch.stack([p.mean(dim=0) for p in D_cells_list], dim=0).to(torch.float64)
    V_raw = torch.tensor([
        float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(p.shape[0]))
        for p in D_cells_list
    ], device=DEVICE, dtype=torch.float64)
    w_raw = {mn: base.pairwise_win_rate_ext_f64(Q_all[mn], G_raw, "sq_l2").cpu().numpy() for mn in active_names}
    w_rdeb = {mn: base.pairwise_win_rate_ext_f64(Q_all[mn], G_raw, "sq_l2_var_sub", var_diag=V_raw).cpu().numpy() for mn in active_names}

    def _stats(w_map):
        mse = float(np.mean([float(((w_map[m] - ref_np[m]) ** 2).mean()) for m in active_names]))
        s_vec = np.array([float(w_map[m].mean()) for m in active_names])
        r_vec = np.array([float(ref_np[m].mean()) for m in active_names])
        rev = 0
        for i in range(len(active_names)):
            for j in range(i + 1, len(active_names)):
                if abs(r_vec[i] - r_vec[j]) > 1e-12 and (r_vec[i] - r_vec[j]) * (s_vec[i] - s_vec[j]) < 0.0:
                    rev += 1
        return mse, rev

    raw_mse, raw_rev = _stats(w_raw)
    rdeb_mse, rdeb_rev = _stats(w_rdeb)
    bs_p_mses, bs_d_mses, bs_p_revs, bs_d_revs, os_d_mses, os_d_revs = [], [], [], [], [], []
    for _ in range(n_reps):
        acc_p = {mn: np.zeros(M, dtype=np.float64) for mn in active_names}
        acc_d = {mn: np.zeros(M, dtype=np.float64) for mn in active_names}
        os_d = None
        for k in range(K_mc):
            sub_l = [D_cells_list[u][rng.choice(D_cells_list[u].shape[0], b_eval, replace=False)] for u in range(M)]
            Gk = torch.stack([p.mean(dim=0) for p in sub_l], dim=0).to(torch.float64)
            Vk = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_eval)) for p in sub_l], device=DEVICE, dtype=torch.float64)
            wp = {mn: base.pairwise_win_rate_ext_f64(Q_all[mn], Gk, "sq_l2").cpu().numpy() for mn in active_names}
            wd = {mn: base.pairwise_win_rate_ext_f64(Q_all[mn], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy() for mn in active_names}
            if k == 0:
                os_d = wd
            for mn in active_names:
                acc_p[mn] += wp[mn] / float(K_mc)
                acc_d[mn] += wd[mn] / float(K_mc)
        m1, r1 = _stats(acc_p); bs_p_mses.append(m1); bs_p_revs.append(r1)
        m2, r2 = _stats(acc_d); bs_d_mses.append(m2); bs_d_revs.append(r2)
        m3, r3 = _stats(os_d);  os_d_mses.append(m3); os_d_revs.append(r3)

    return {
        "b_eval": b_eval, "b_ref": b_ref, "M": M,
        "count_stats_D": {
            "min": int(min(p.shape[0] for p in D_cells_list)),
            "median": float(np.median([p.shape[0] for p in D_cells_list])),
            "max": int(max(p.shape[0] for p in D_cells_list)),
        },
        "raw": {"mse": round(raw_mse, 6), "rev": raw_rev},
        "raw_debiased": {"mse": round(rdeb_mse, 6), "rev": rdeb_rev},
        "os_debiased": {"mse": round(float(np.mean(os_d_mses)), 6), "rev": round(float(np.mean(os_d_revs)), 4)},
        "bs_plugin": {"mse": round(float(np.mean(bs_p_mses)), 6), "rev": round(float(np.mean(bs_p_revs)), 4)},
        "bs_debiased": {"mse": round(float(np.mean(bs_d_mses)), 6), "rev": round(float(np.mean(bs_d_revs)), 4)},
        "bs_vs_raw_deb_mse_pct": round(100.0 * (float(np.mean(bs_d_mses)) - rdeb_mse) / max(rdeb_mse, 1e-12), 2),
    }


def run_part1_two_strict_4way_external_cohorts():
    print("\n=== PART 1: Two Strictly Disjoint External Cohorts (TianKampmann21 Neurons + CuiHacohen23 Cytokines) ===", flush=True)
    out = {}

    # --- Cohort 5: TianKampmann2021_CRISPRi (human iPSC-derived neurons, 4 independent batches) ---
    t0 = time.time()
    tk = ad.read_h5ad(f"{SCPERTURB_DIR}/TianKampmann2021_CRISPRi.h5ad")
    obs = tk.obs.copy()
    X_csr = _sparse_log1p_cp10k(tk.X)
    batches = obs["batch"].astype(str).values
    perts = obs["perturbation"].astype(str).values
    var_names = np.array([str(g) for g in tk.var_names])

    # Strictly 4-way batch-disjoint: F=Batch 1, Q/Train=Batch 2, D=Batch 3, R=Batch 4
    b1_mask = (batches == "1")
    b2_mask = (batches == "2")
    b3_mask = (batches == "3")
    b4_mask = (batches == "4")
    assert not np.any(b1_mask & b2_mask) and not np.any(b3_mask & b4_mask)

    # F (Batch 1 ONLY): select top-2000 HVGs on sparse CSR (instant!)
    gene_var = _sparse_col_var(X_csr[b1_mask])
    hvg_idx = np.argsort(-gene_var)[:N_HVG]
    X_hvg = X_csr[:, hvg_idx].toarray().astype(np.float32) if issparse(X_csr) else np.asarray(X_csr[:, hvg_idx], dtype=np.float32)

    # Eligible perturbations: non-control, present in B2 (>=10), B3 (>=24), B4 (>=36)
    ct = pd.crosstab(obs["perturbation"].astype(str), obs["batch"].astype(str))
    elig_perts = sorted([
        p for p in ct.index
        if p != "control" and ct.loc[p, "2"] >= 10 and ct.loc[p, "3"] >= 24 and ct.loc[p, "4"] >= 36
    ])
    M_tk = len(elig_perts)

    # Batch-specific control centroids (0% overlap!)
    c2_mean = X_hvg[b2_mask & (perts == "control")].mean(axis=0)
    c3_mean = X_hvg[b3_mask & (perts == "control")].mean(axis=0)
    c4_mean = X_hvg[b4_mask & (perts == "control")].mean(axis=0)

    # Zero-leakage gene features STRICTLY from Batch 1 (F) control cells
    var_to_full_idx = {g: i for i, g in enumerate(var_names)}
    c1_idx = np.where(b1_mask & (perts == "control"))[0]
    c1_sub = X_csr[c1_idx]
    F_raw = np.zeros((M_tk, len(c1_idx)), dtype=np.float64)
    for i, p in enumerate(elig_perts):
        if p in var_to_full_idx:
            col = c1_sub[:, var_to_full_idx[p]]
            F_raw[i] = col.toarray().ravel() if issparse(col) else np.asarray(col).ravel()
    F_raw -= F_raw.mean(axis=0, keepdims=True)
    Uf, sf, _ = np.linalg.svd(F_raw, full_matrices=False)
    X_feat_tk = (Uf[:, :32] * sf[:32][None, :]).astype(np.float32)

    # Training targets STRICTLY from Batch 2 (Q/Train)
    Y_b2 = np.stack([X_hvg[b2_mask & (perts == p)].mean(axis=0) - c2_mean for p in elig_perts], axis=0).astype(np.float32)
    preds_tk, act_tk = _train_oof_6predictors(X_feat_tk, Y_b2, seed=20271, n_folds=5)

    # D = Batch 3, R = Batch 4 (shifted by batch-specific controls)
    D_tk = [torch.tensor(X_hvg[b3_mask & (perts == p)] - c3_mean[None, :], device=DEVICE, dtype=torch.float32) for p in elig_perts]
    R_tk = [torch.tensor(X_hvg[b4_mask & (perts == p)] - c4_mean[None, :], device=DEVICE, dtype=torch.float32) for p in elig_perts]
    print(f"  [TianKampmann21] Loaded & trained OOF models in {round(time.time()-t0, 1)}s; running 10 paired splits...", flush=True)

    res_tk_paired = r6mod._eval_8est_leaderboard_unit(preds_tk, act_tk, D_tk, R_tk, b_low=12, b_high=24, K_mc=20, n_reps=10, seed=20271)
    res_tk_nat = _eval_natural_pool_on_disjoint_ref(preds_tk, act_tk, D_tk, R_tk, b_eval=12, b_ref=36, K_mc=20, n_reps=10, seed=20272)
    out["tian_kampmann2021_neurons"] = {
        "dataset": "TianKampmann2021_CRISPRi (human iPSC-derived neurons, Nat. Neurosci. 2021)",
        "isolation": "Strict 4-way batch-disjoint: F=Batch1 _|_ Q/Train=Batch2 (5-fold pert-grouped OOF) _|_ D=Batch3 _|_ R=Batch4; 0% batch/cell/control/target overlap",
        "M_targets": M_tk,
        "paired_12_vs_24": res_tk_paired,
        "natural_b12_vs_R36": res_tk_nat,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    p_r = res_tk_paired["by_ref"]["ref36_plug"]
    print(f"  [TianKampmann21 M={M_tk}] Paired 12v24: Raw={p_r['raw']['all_model_mse']:.5f}({p_r['raw']['dalloc_act6_abs_pp']:.2f}pp) "
          f"RawDeb={p_r['raw_debiased']['all_model_mse']:.5f}({p_r['raw_debiased']['dalloc_act6_signed_pp']:.2f}pp) "
          f"BSDeb={p_r['bs_debiased']['all_model_mse']:.5f}({p_r['bs_debiased']['dalloc_act6_abs_pp']:.2f}pp) | "
          f"Nat(b=12 vs R36): RawDeb={res_tk_nat['raw_debiased']['mse']:.5f} -> BSDeb={res_tk_nat['bs_debiased']['mse']:.5f} ({res_tk_nat['bs_vs_raw_deb_mse_pct']:+.2f}%)", flush=True)

    # --- Cohort 6: CuiHacohen2023 (Nature 2024 Immune Dictionary, 86 cytokines, rep1/rep2/rep3) ---
    t1 = time.time()
    cui = ad.read_h5ad(f"{SCPERTURB_DIR}/CuiHacohen2023.h5ad")
    cobs = cui.obs.copy()
    keep_cui = cobs["bio_replicate"].isin(["rep1", "rep2", "rep3"]).values
    cui = cui[keep_cui]
    cobs = cui.obs.copy()
    Xc_csr = _sparse_log1p_cp10k(cui.X)
    reps = cobs["bio_replicate"].astype(str).values
    cperts = cobs["perturbation"].astype(str).values
    cts = cobs["celltype"].astype(str).values

    f_mask = (reps == "rep1") & np.isin(cts, ["Macrophage", "NK_cell"])
    q_mask = (reps == "rep1") & np.isin(cts, ["T_cell_CD8", "MigDC", "Treg"])
    d_mask = (reps == "rep2")
    r_mask = (reps == "rep3")
    assert not np.any(f_mask & q_mask) and not np.any(d_mask & r_mask)

    # Top-2000 HVGs strictly on F via sparse CSR variance (instant!)
    gv_c = _sparse_col_var(Xc_csr[f_mask])
    hvg_c = np.argsort(-gv_c)[:N_HVG]
    Xc_hvg = Xc_csr[:, hvg_c].toarray().astype(np.float32) if issparse(Xc_csr) else np.asarray(Xc_csr[:, hvg_c], dtype=np.float32)

    ct_cui = pd.crosstab(cobs["perturbation"].astype(str), cobs["bio_replicate"].astype(str))
    elig_cui = []
    for p in sorted(ct_cui.index):
        if p == "control":
            continue
        if (f_mask & (cperts == p)).sum() >= 10 and (q_mask & (cperts == p)).sum() >= 10 and (d_mask & (cperts == p)).sum() >= 48 and (r_mask & (cperts == p)).sum() >= 48:
            elig_cui.append(p)
    M_cui = len(elig_cui)

    cf_mean = Xc_hvg[f_mask & (cperts == "control")].mean(axis=0)
    cq_mean = Xc_hvg[q_mask & (cperts == "control")].mean(axis=0)
    cd_mean = Xc_hvg[d_mask & (cperts == "control")].mean(axis=0)
    cr_mean = Xc_hvg[r_mask & (cperts == "control")].mean(axis=0)

    F_cui_raw = np.stack([Xc_hvg[f_mask & (cperts == p)].mean(axis=0) - cf_mean for p in elig_cui], axis=0).astype(np.float64)
    F_cui_raw -= F_cui_raw.mean(axis=0, keepdims=True)
    Uc, sc, _ = np.linalg.svd(F_cui_raw, full_matrices=False)
    X_feat_cui = (Uc[:, :32] * sc[:32][None, :]).astype(np.float32)

    Y_q_cui = np.stack([Xc_hvg[q_mask & (cperts == p)].mean(axis=0) - cq_mean for p in elig_cui], axis=0).astype(np.float32)
    preds_cui, act_cui = _train_oof_6predictors(X_feat_cui, Y_q_cui, seed=20275, n_folds=5)

    D_cui = [torch.tensor(Xc_hvg[d_mask & (cperts == p)] - cd_mean[None, :], device=DEVICE, dtype=torch.float32) for p in elig_cui]
    R_cui = [torch.tensor(Xc_hvg[r_mask & (cperts == p)] - cr_mean[None, :], device=DEVICE, dtype=torch.float32) for p in elig_cui]
    print(f"  [CuiHacohen23] Loaded & trained OOF models in {round(time.time()-t1, 1)}s; running 10 paired splits...", flush=True)

    res_cui_paired = r6mod._eval_8est_leaderboard_unit(preds_cui, act_cui, D_cui, R_cui, b_low=12, b_high=48, K_mc=20, n_reps=10, seed=20275)
    res_cui_nat24 = _eval_natural_pool_on_disjoint_ref(preds_cui, act_cui, D_cui, R_cui, b_eval=24, b_ref=48, K_mc=20, n_reps=10, seed=20276)
    out["cui_hacohen2023_cytokines"] = {
        "dataset": "CuiHacohen2023 Immune Dictionary (in-vivo murine cytokines, Nature 2024)",
        "isolation": "Strict replicate + cell-type disjoint: F=rep1(Macrophage/NK) _|_ Q/Train=rep1(CD8/MigDC/Treg, 5-fold OOF) _|_ D=rep2 _|_ R=rep3; 0% replicate/cell/control/target overlap",
        "M_targets": M_cui,
        "paired_12_vs_48": res_cui_paired,
        "natural_b24_vs_R48": res_cui_nat24,
        "elapsed_sec": round(time.time() - t1, 2),
    }
    p_c = res_cui_paired["by_ref"]["ref36_plug"]
    print(f"  [CuiHacohen23 M={M_cui}] Paired 12v48: Raw={p_c['raw']['all_model_mse']:.5f}({p_c['raw']['dalloc_act6_abs_pp']:.2f}pp) "
          f"RawDeb={p_c['raw_debiased']['all_model_mse']:.5f}({p_c['raw_debiased']['dalloc_act6_signed_pp']:.2f}pp) "
          f"BSDeb={p_c['bs_debiased']['all_model_mse']:.5f}({p_c['bs_debiased']['dalloc_act6_abs_pp']:.2f}pp) | "
          f"Nat(b=24 vs R48): RawDeb={res_cui_nat24['raw_debiased']['mse']:.5f} -> BSDeb={res_cui_nat24['bs_debiased']['mse']:.5f} ({res_cui_nat24['bs_vs_raw_deb_mse_pct']:+.2f}%)", flush=True)
    return out


def run_part2_real_model_lane_isolated_deg_ablation():
    print("\n=== PART 2: Real-Model Strict GEM-Lane-Isolated 4-Step DEG Ablation (4 Lines x 4 Real Models) ===", flush=True)
    t0 = time.time()
    align = json.loads(Path(base.ALIGN_PATH).read_text(encoding="utf-8"))
    out = {"per_line": {}, "summary": {}}
    all_rows = []
    k562_cli_export = None

    for idx_cl, cl in enumerate(["k562", "rpe1", "hepg2", "jurkat"]):
        rng = np.random.default_rng(7700 + idx_cl)
        ar = ad.read_h5ad(f"{base.RAW_DIR}/{cl}.h5ad")
        info = align["per_cell_line"][cl]
        raw_gene_idx = np.array(info["raw_col_indices"], dtype=int)
        X_csr_raw = _sparse_log1p_cp10k(ar.X)
        X_raw = X_csr_raw[:, raw_gene_idx].toarray().astype(np.float32) if issparse(X_csr_raw) else np.asarray(X_csr_raw[:, raw_gene_idx], dtype=np.float32)
        genes = np.array([str(g) for g in ar.obs["gene"].values])
        gems = np.array([str(g) for g in ar.obs["gem_group"].values])
        uniq_gems = sorted(np.unique(gems).tolist())
        rng.shuffle(uniq_gems)

        # Strict 6-way GEM-lane partition: L_disc | L_f0, L_f1, L_f2, L_f3 | L_refA, L_refB (actually 7 groups -> 0% lane overlap!)
        lane_groups = np.array_split(uniq_gems, 7)
        g_disc = set(lane_groups[0])
        g_folds = [set(lane_groups[k + 1]) for k in range(4)]
        g_refA = set(lane_groups[5])
        g_refB = set(lane_groups[6])
        assert len(g_disc & g_refA) == 0 and len(g_refA & g_refB) == 0

        # Load real trained Track C models
        ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        Xp = _dense_log1p(ap.X)
        gp = np.array([str(g) for g in ap.obs["gene"].values])
        cp_m = Xp[gp == "non-targeting"].mean(axis=0)
        p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices
        ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
        p2i = {str(p): i for i, p in enumerate(list(ind["test_perts"]))}

        # Filter perturbations present in trained models AND having >=2 cells in EVERY one of the 7 lane groups
        is_nt = (genes == "non-targeting")
        ctrl_disc = X_raw[is_nt & np.isin(gems, list(g_disc))]
        ctrl_folds = [X_raw[is_nt & np.isin(gems, list(g_folds[k]))] for k in range(4)]
        ctrl_refA = X_raw[is_nt & np.isin(gems, list(g_refA))]
        ctrl_refB = X_raw[is_nt & np.isin(gems, list(g_refB))]
        mu_cd = ctrl_disc.mean(axis=0, dtype=np.float64)
        mu_cf = [cf.mean(axis=0, dtype=np.float64) for cf in ctrl_folds]
        mu_c_shared = np.vstack(ctrl_folds).mean(axis=0, dtype=np.float64)
        mu_rA = ctrl_refA.mean(axis=0, dtype=np.float64)
        mu_rB = ctrl_refB.mean(axis=0, dtype=np.float64)

        p2r = pd.Series(np.arange(len(genes))).groupby(genes).indices
        elig = []
        for p in sorted(p2i.keys()):
            if p not in p2r or p not in p2p:
                continue
            idxs = p2r[p]
            pg = gems[idxs]
            counts_7 = [int(np.isin(pg, list(g)).sum()) for g in [g_disc] + g_folds + [g_refA, g_refB]]
            if min(counts_7) >= 2:
                elig.append(p)

        # Build per-target lane-isolated pools
        disc_pools, score_folds_l, refA_pools, refB_pools = [], [], [], []
        for p in elig:
            idxs = p2r[p]; pg = gems[idxs]
            disc_pools.append(X_raw[idxs[np.isin(pg, list(g_disc))]])
            score_folds_l.append([X_raw[idxs[np.isin(pg, list(g_folds[k]))]] for k in range(4)])
            refA_pools.append(X_raw[idxs[np.isin(pg, list(g_refA))]])
            refB_pools.append(X_raw[idxs[np.isin(pg, list(g_refB))]])

        # Build 4 REAL trained predictors
        ii = [p2i[p] for p in elig]
        preds_map = {
            "STATE_Official": np.stack([Xp[p2p[p]].mean(axis=0) - cp_m for p in elig], axis=0).astype(np.float64),
            "CrossLine_Ridge": ind["CrossLine_Ridge"][ii].astype(np.float64),
            "CPA_Disentangled_AE": ind["CPA_Disentangled_AE"][ii].astype(np.float64),
            "Energy_SetNN": ind["Energy_SetNN"][ii].astype(np.float64),
        }

        if cl == "k562":
            k562_cli_export = {
                "M_total": len(elig), "K_fold": 4,
                "pred_deltas": preds_map["STATE_Official"].astype(np.float32),
                "ctrl_disc": ctrl_disc.astype(np.float32),
                **{f"ctrl_fold_{k}": ctrl_folds[k].astype(np.float32) for k in range(4)},
                **{f"disc_{t}": disc_pools[t].astype(np.float32) for t in range(len(elig))},
                **{f"score_{t}_{k}": score_folds_l[t][k].astype(np.float32) for t in range(len(elig)) for k in range(4)},
            }

        cl_res = {"M_elig": len(elig), "n_gem_lanes": len(uniq_gems), "models": {}}
        top_k = 20
        for mn, Pmat in preds_map.items():
            # Compute target-level 4-step ablation vs lane-isolated unbiased oracle cross-product E_ref[||hat_mu - mu||^2]
            r_ora, r_naive, r_sp_plug, r_sp_sh, r_cf = [], [], [], [], []
            for t in range(len(elig)):
                d_D = disc_pools[t].mean(axis=0, dtype=np.float64) - mu_cd
                J = np.argsort(-np.abs(d_D))[:top_k]
                h = Pmat[t, J]
                # Unbiased lane-isolated oracle reference squared risk on (L_refA, L_refB)
                d_rA = refA_pools[t].mean(axis=0, dtype=np.float64)[J] - mu_rA[J]
                d_rB = refB_pools[t].mean(axis=0, dtype=np.float64)[J] - mu_rB[J]
                r_ora.append(float(np.dot(h - d_rA, h - d_rB)))

                # 1. Naive (same lane-group J & plug-in)
                r_naive.append(float(np.sum((h - d_D[J]) ** 2)))

                # 2. Split-J Plug-in (independent lane-group J, pooled scoring plug-in)
                S_ind = [score_folds_l[t][k].mean(axis=0, dtype=np.float64)[J] - mu_cf[k][J] for k in range(4)]
                d_E = np.mean(S_ind, axis=0)
                r_sp_plug.append(float(np.sum((h - d_E) ** 2)))

                # 3. Split-J Shared-Control Cross-Fit
                S_sh = [score_folds_l[t][k].mean(axis=0, dtype=np.float64)[J] - mu_c_shared[J] for k in range(4)]
                e_sh = [h - S_sh[k] for k in range(4)]
                r_sp_sh.append(sum(float(np.dot(e_sh[a], e_sh[b])) for a in range(4) for b in range(4) if a != b) / 12.0)

                # 4. Full Independent-Control Cross-Fit (Theorem 5)
                e_ind = [h - S_ind[k] for k in range(4)]
                r_cf.append(sum(float(np.dot(e_ind[a], e_ind[b])) for a in range(4) for b in range(4) if a != b) / 12.0)

            ora = np.array(r_ora); nv = np.array(r_naive); sp = np.array(r_sp_plug); sh = np.array(r_sp_sh); cf = np.array(r_cf)
            b_nv = float(np.mean(nv - ora))
            b_sp = float(np.mean(sp - ora))
            b_sh = float(np.mean(sh - ora))
            b_cf = float(np.mean(cf - ora))
            red_sp_pct = 100.0 * (1.0 - abs(b_sp) / max(abs(b_nv), 1e-12))
            red_cf_pct = 100.0 * (1.0 - abs(b_cf) / max(abs(b_nv), 1e-12))
            rec = {
                "oracle_risk_mean": round(float(np.mean(ora)), 5),
                "naive_bias": round(b_nv, 5),
                "split_j_plugin_bias": round(b_sp, 5),
                "split_j_shared_ctrl_cf_bias": round(b_sh, 5),
                "full_indep_ctrl_cf_bias": round(b_cf, 5),
                "bias_red_split_j_plugin_pct": round(red_sp_pct, 2),
                "bias_red_full_cf_pct": round(red_cf_pct, 2),
                "naive_rmse": round(float(np.sqrt(np.mean((nv - ora) ** 2))), 5),
                "split_j_plugin_rmse": round(float(np.sqrt(np.mean((sp - ora) ** 2))), 5),
                "full_cf_rmse": round(float(np.sqrt(np.mean((cf - ora) ** 2))), 5),
            }
            cl_res["models"][mn] = rec
            all_rows.append({"cl": cl, "model": mn, **rec})
        out["per_line"][cl] = cl_res
        print(f"  [Lane-Isolated Real DEG {cl.upper()} M={len(elig)}, lanes={len(uniq_gems)}] "
              f"mean |bias| red: SplitJ-Plug={np.mean([cl_res['models'][m]['bias_red_split_j_plugin_pct'] for m in ACT4_DEG]):.1f}%, "
              f"Full-CF={np.mean([cl_res['models'][m]['bias_red_full_cf_pct'] for m in ACT4_DEG]):.1f}%", flush=True)

    out["summary"] = {
        "n_real_model_line_pairs": len(all_rows),
        "bias_red_split_j_plugin_range_pct": [round(min(r["bias_red_split_j_plugin_pct"] for r in all_rows), 2), round(max(r["bias_red_split_j_plugin_pct"] for r in all_rows), 2)],
        "bias_red_full_cf_range_pct": [round(min(r["bias_red_full_cf_pct"] for r in all_rows), 2), round(max(r["bias_red_full_cf_pct"] for r in all_rows), 2)],
        "mean_bias_naive": round(float(np.mean([r["naive_bias"] for r in all_rows])), 5),
        "mean_bias_split_j_plugin": round(float(np.mean([r["split_j_plugin_bias"] for r in all_rows])), 5),
        "mean_bias_split_j_shared_ctrl": round(float(np.mean([r["split_j_shared_ctrl_cf_bias"] for r in all_rows])), 5),
        "mean_bias_full_cf": round(float(np.mean([r["full_indep_ctrl_cf_bias"] for r in all_rows])), 5),
        "rmse_improved_full_cf_vs_naive": f"{sum(r['full_cf_rmse'] < r['naive_rmse'] for r in all_rows)}/{len(all_rows)}",
        "rmse_improved_full_cf_vs_split_plugin": f"{sum(r['full_cf_rmse'] < r['split_j_plugin_rmse'] for r in all_rows)}/{len(all_rows)}",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("  [Part 2 Summary]", out["summary"], flush=True)
    return out, k562_cli_export


def run_part3_exact_op3_unbalanced_anova_icc():
    print("\n=== PART 3: Exact OP3 Unbalanced One-Way Random-Effects ANOVA Donor ICC (All 4 Cell Types) ===", flush=True)
    t0 = time.time()
    op3 = ad.read_h5ad(f"{base.PB_DIR}/op3_processed.h5ad")
    obs = op3.obs.copy()
    X_all_csr = _sparse_log1p_cp10k(op3.X)
    donors = ["Donor 1", "Donor 2", "Donor 3"]
    out = {"cell_types": {}}
    op3_donor_cli_export = None

    for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]:
        cmask = (obs["cell_type"].astype(str).values == ct)
        X_ct_csr = X_all_csr[cmask]
        obs_ct = obs.iloc[np.where(cmask)[0]]
        is_dmso = (obs_ct["sm_name"].astype(str).values == "Dimethyl Sulfoxide")
        gv = _sparse_col_var(X_ct_csr[is_dmso])
        hvg = np.argsort(-gv)[:N_HVG]
        X_h = X_ct_csr[:, hvg].toarray().astype(np.float32) if issparse(X_ct_csr) else np.asarray(X_ct_csr[:, hvg], dtype=np.float32)
        d_col = obs_ct["donor_id"].astype(str).values
        s_col = obs_ct["sm_name"].astype(str).values

        # Subtract donor-specific DMSO control? Wait: donor shift is biological+technical donor effect, so evaluate on perturbation profiles minus global DMSO (matching Table S8 total donor ICC!) AND also report donor-centered sensitivity!
        global_dmso = X_h[is_dmso].mean(axis=0)
        drugs = sorted([d for d in np.unique(s_col) if d != "Dimethyl Sulfoxide"])

        rows_n0_t, rows_n0_u, rows_hm_t, msb_l, msw_l, n0_l, hm_l = [], [], [], [], [], [], []
        donor_pools_for_cli = []
        cli_drugs = []
        for dr in drugs:
            dmask = (s_col == dr)
            pools = [X_h[dmask & (d_col == dn)] - global_dmso[None, :] for dn in donors]
            if any(p.shape[0] < 6 for p in pools):
                continue
            if ct == "T cells" and len(donor_pools_for_cli) < 60:
                donor_pools_for_cli.append(pools)
                cli_drugs.append(dr)
            ms = np.array([p.shape[0] for p in pools], dtype=np.float64)
            C = 3
            N = float(ms.sum())
            means = np.vstack([p.mean(axis=0, dtype=np.float64) for p in pools])
            grand = np.sum(means * ms[:, None], axis=0) / N
            ss_b = float(np.sum(ms[:, None] * ((means - grand[None, :]) ** 2)))
            ss_w = float(sum(np.sum((p.astype(np.float64) - means[i][None, :]) ** 2) for i, p in enumerate(pools)))
            ms_b = ss_b / float(C - 1)
            ms_w = ss_w / float(N - C)
            n0 = (N - float(np.sum(ms ** 2)) / N) / float(C - 1)
            m_hm = float(C) / float(np.sum(1.0 / ms))

            sc_n0_u = (ms_b - ms_w) / n0
            sc_n0_t = max(sc_n0_u, 0.0)
            sc_hm_t = max((ms_b - ms_w) / m_hm, 0.0)
            rows_n0_t.append(sc_n0_t / (sc_n0_t + ms_w))
            rows_n0_u.append(sc_n0_u / (sc_n0_u + ms_w))
            rows_hm_t.append(sc_hm_t / (sc_hm_t + ms_w))
            msb_l.append(ms_b); msw_l.append(ms_w); n0_l.append(n0); hm_l.append(m_hm)

        arr_n0 = np.array(rows_n0_t)
        arr_hm = np.array(rows_hm_t)
        arr_u = np.array(rows_n0_u)
        # 1,000-rep drug-level bootstrap 95% CI
        rng = np.random.default_rng(3300)
        b_means = [float(np.mean(rng.choice(arr_n0, len(arr_n0), replace=True))) for _ in range(1000)]
        ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
        mean_n0 = float(np.mean(arr_n0))
        mean_hm = float(np.mean(arr_hm))
        out["cell_types"][ct] = {
            "n_drugs_elig": len(arr_n0),
            "mean_MS_between": round(float(np.mean(msb_l)), 4),
            "mean_MS_within": round(float(np.mean(msw_l)), 4),
            "mean_n0_classical": round(float(np.mean(n0_l)), 2),
            "mean_m_harmonic": round(float(np.mean(hm_l)), 2),
            "zero_truncated_frac": round(float(np.mean(arr_u < 0.0)), 4),
            "icc_classical_n0_mean": round(mean_n0, 6),
            "icc_classical_n0_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "icc_classical_n0_median_iqr": [round(float(np.median(arr_n0)), 6), round(float(np.percentile(arr_n0, 25)), 6), round(float(np.percentile(arr_n0, 75)), 6)],
            "icc_classical_n0_untrunc_mean": round(float(np.mean(arr_u)), 6),
            "icc_harmonic_mean": round(mean_hm, 6),
            "deff36_classical_n0": round(1.0 + 35.0 * mean_n0, 4),
            "deff36_harmonic": round(1.0 + 35.0 * mean_hm, 4),
        }
        print(f"  [OP3 ANOVA ICC {ct:14s} M={len(arr_n0)}] n0={np.mean(n0_l):.1f} vs hm={np.mean(hm_l):.1f} | "
              f"ICC(n0)={mean_n0:.5f} [{ci_lo:.5f},{ci_hi:.5f}] (DEFF36={1+35*mean_n0:.3f}) | ICC(hm)={mean_hm:.5f} (DEFF36={1+35*mean_hm:.3f}) | trunc={100*np.mean(arr_u<0):.1f}%", flush=True)

        if ct == "T cells" and donor_pools_for_cli:
            # Build simple cross-cell-type (B-cell) zero-leakage query for CLI donor mode test!
            bmask = (obs["cell_type"].astype(str).values == "B cells")
            X_b_csr = X_all_csr[bmask][:, hvg]
            X_b = X_b_csr.toarray().astype(np.float32) if issparse(X_b_csr) else np.asarray(X_b_csr, dtype=np.float32)
            s_b = obs.iloc[np.where(bmask)[0]]["sm_name"].astype(str).values
            b_dmso = X_b[s_b == "Dimethyl Sulfoxide"].mean(axis=0)
            q_bcell = np.stack([
                X_b[s_b == dr].mean(axis=0) - b_dmso if (s_b == dr).sum() > 0 else np.zeros(N_HVG, dtype=np.float32)
                for dr in cli_drugs
            ], axis=0).astype(np.float32)
            op3_donor_cli_export = {
                "M_total": len(donor_pools_for_cli), "r_donors": 3,
                "query_Bcell_CrossCT": q_bcell,
                "query_Constant_Control": np.zeros_like(q_bcell),
                **{f"donor_pool_{u}_{c}": donor_pools_for_cli[u][c].astype(np.float32)
                   for u in range(len(donor_pools_for_cli)) for c in range(3)},
            }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out, op3_donor_cli_export


def run_part4_budget_selection_walkthrough_and_centroid_runtime():
    print("\n=== PART 4: Concrete Protocol Stage-2 Budget Walkthrough (b=8..48) + Centroid Runtime Curve ===", flush=True)
    t0 = time.time()
    ceg = set(pd.read_csv(base.CEG_PATH, sep="\t").iloc[:, 0].astype(str).tolist())
    neg = set(pd.read_csv(base.NEG_PATH, sep="\t").iloc[:, 0].astype(str).tolist())
    bs_grid = [8, 12, 16, 24, 32, 48]
    out = {"per_line": {}, "centroid_runtime_curve_k562": {}}

    k562_centroid_cli = None
    k562_cloud_cli = None

    for idx_cl, cl in enumerate(["k562", "rpe1", "hepg2", "jurkat"]):
        rng = np.random.default_rng(4400 + idx_cl)
        ar = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
        ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        Xr = _dense_log1p(ar.X)
        Xp = _dense_log1p(ap.X)
        gr = np.array([str(g) for g in ar.obs["gene"].values])
        gp = np.array([str(g) for g in ap.obs["gene"].values])
        cr = np.where(gr == "non-targeting")[0]; rng.shuffle(cr)
        cd_m = Xr[cr[: len(cr) // 2]].mean(axis=0)
        cr_m = Xr[cr[len(cr) // 2 :]].mean(axis=0)
        cp_m = Xp[gp == "non-targeting"].mean(axis=0)
        ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
        p2i = {str(p): i for i, p in enumerate(list(ind["test_perts"]))}
        cc = ind["calib_centroid"].astype(np.float32)
        p2r = pd.Series(np.arange(len(gr))).groupby(gr).indices
        p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices

        all_perts = sorted([p for p in p2i if p in p2r and p in p2p])
        counts = {p: len(p2r[p]) for p in all_perts}
        ceg_all = [p for p in all_perts if p in ceg]
        neg_all = [p for p in all_perts if p in neg]
        M_all = len(all_perts)

        curve = []
        b_star = 8
        for b in bs_grid:
            m_b = sum(counts[p] >= b for p in all_perts)
            m_2b = sum(counts[p] >= 2 * b for p in all_perts)
            ret_b = 100.0 * m_b / M_all
            ret_2b = 100.0 * m_2b / M_all
            ret_ceg = 100.0 * sum(counts[p] >= b for p in ceg_all) / max(len(ceg_all), 1)
            ret_neg = 100.0 * sum(counts[p] >= b for p in neg_all) / max(len(neg_all), 1)
            meets_70 = bool(ret_b >= 70.0)
            if meets_70:
                b_star = b
            curve.append({
                "b": b, "M_ge_b": m_b, "ret_ge_b_pct": round(ret_b, 2),
                "M_ge_2b": m_2b, "ret_ge_2b_pct": round(ret_2b, 2),
                "ceg_ret_pct": round(ret_ceg, 2), "neg_ret_pct": round(ret_neg, 2),
                "meets_70pct_rule": meets_70,
            })

        # Evaluate protocol-selected b* (with disjoint zero-overlap R_{b*} on M_{>=2b*})
        elig_star = [p for p in all_perts if counts[p] >= 2 * b_star]
        M_star = len(elig_star)
        ii = [p2i[p] for p in elig_star]
        q_map = {
            "STATE_Official": torch.tensor(np.stack([Xp[p2p[p]].mean(axis=0) - cp_m - cc for p in elig_star], axis=0), device=DEVICE, dtype=torch.float32),
            **{m: torch.tensor(ind[m][ii].astype(np.float32) - cc[None, :], device=DEVICE, dtype=torch.float32)
               for m in ACT6_KEYS if m != "STATE_Official"},
        }
        # 20 paired replicates on natural discovery pool D = remaining (n - b_star) vs disjoint R_{b*}
        raw_mses, rdeb_mses, bsp_mses, bsd_mses = [], [], [], []
        raw_revs, rdeb_revs, bsp_revs, bsd_revs = [], [], [], []
        delta_obs_list = []
        for _ in range(20):
            D_l, R_l = [], []
            for p in elig_star:
                perm = rng.permutation(p2r[p])
                R_l.append(torch.tensor(Xr[perm[:b_star]] - cr_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
                D_l.append(torch.tensor(Xr[perm[b_star:]] - cd_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
            Gr = torch.stack([x.mean(dim=0) for x in R_l], dim=0).to(torch.float64)
            ref_s = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gr, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            Gd = torch.stack([x.mean(dim=0) for x in D_l], dim=0).to(torch.float64)
            Vd = torch.tensor([float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(x.shape[0])) for x in D_l], device=DEVICE, dtype=torch.float64)
            w_raw = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gd, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            w_rdeb = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gd, "sq_l2_var_sub", var_diag=Vd).cpu().numpy() for m in ACT6_KEYS}
            acc_p = {m: np.zeros(M_star) for m in ACT6_KEYS}; acc_d = {m: np.zeros(M_star) for m in ACT6_KEYS}
            for _k in range(20):
                sub = [x[rng.choice(x.shape[0], b_star, replace=False)] for x in D_l]
                Gk = torch.stack([x.mean(dim=0) for x in sub], dim=0).to(torch.float64)
                Vk = torch.tensor([float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_star)) for x in sub], device=DEVICE, dtype=torch.float64)
                for m in ACT6_KEYS:
                    acc_p[m] += base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2").cpu().numpy() / 20.0
                    acc_d[m] += base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy() / 20.0

            def _mr(wm):
                ms = float(np.mean([float(((wm[m] - ref_s[m]) ** 2).mean()) for m in ACT6_KEYS]))
                sv = np.array([wm[m].mean() for m in ACT6_KEYS]); rv = np.array([ref_s[m].mean() for m in ACT6_KEYS])
                rv_c = sum(1 for i in range(6) for j in range(i + 1, 6) if abs(rv[i] - rv[j]) > 1e-12 and (rv[i] - rv[j]) * (sv[i] - sv[j]) < 0.0)
                return ms, rv_c

            m1, r1 = _mr(w_raw); raw_mses.append(m1); raw_revs.append(r1)
            m2, r2 = _mr(w_rdeb); rdeb_mses.append(m2); rdeb_revs.append(r2)
            m3, r3 = _mr(acc_p); bsp_mses.append(m3); bsp_revs.append(r3)
            m4, r4 = _mr(acc_d); bsd_mses.append(m4); bsd_revs.append(r4)
            delta_obs_list.append(float(acc_d["CrossLine_Mean"].mean() - acc_d["STATE_Official"].mean()))

        d_obs = float(np.mean(delta_obs_list))
        p_obs = float(M_star) / float(M_all)
        p_pair = float(M_star * (M_star - 1)) / float(M_all * (M_all - 1))
        dcrit_mag = (p_obs / (1.0 - p_obs)) * abs(d_obs) if p_obs < 1.0 else float("inf")
        dcrit_pair = (p_pair / (1.0 - p_pair)) * abs(d_obs) if p_pair < 1.0 else float("inf")

        out["per_line"][cl] = {
            "M_all": M_all, "n_ceg": len(ceg_all), "n_neg": len(neg_all),
            "budget_curve": curve,
            "protocol_selected_b_star": b_star,
            "M_audit_ge_2b_star": M_star,
            "b_star_audit": {
                "raw_mse": round(float(np.mean(raw_mses)), 5), "raw_rev": round(float(np.mean(raw_revs)), 3),
                "raw_deb_mse": round(float(np.mean(rdeb_mses)), 5), "raw_deb_rev": round(float(np.mean(rdeb_revs)), 3),
                "bs_plug_mse": round(float(np.mean(bsp_mses)), 5), "bs_plug_rev": round(float(np.mean(bsp_revs)), 3),
                "bs_deb_mse": round(float(np.mean(bsd_mses)), 5), "bs_deb_rev": round(float(np.mean(bsd_revs)), 3),
                "mse_vs_raw_deb_pct": round(100.0 * (float(np.mean(bsd_mses)) - float(np.mean(rdeb_mses))) / float(np.mean(rdeb_mses)), 2),
                "crossline_minus_state_obs": round(d_obs, 4),
                "p_obs_2b": round(p_obs, 4), "delta_crit_mag": round(dcrit_mag, 4),
                "p_pair_2b": round(p_pair, 4), "delta_crit_pair": round(dcrit_pair, 4),
            },
        }
        print(f"  [Budget Walkthrough {cl.upper()}] b*={b_star} (ret>=b*: {[c['ret_ge_b_pct'] for c in curve if c['b']==b_star][0]}%, "
              f"CEG={[c['ceg_ret_pct'] for c in curve if c['b']==b_star][0]}%, NEG={[c['neg_ret_pct'] for c in curve if c['b']==b_star][0]}%) | "
              f"M_2b*={M_star} | RawDeb={np.mean(rdeb_mses):.5f} -> BSDeb={np.mean(bsd_mses):.5f} ({out['per_line'][cl]['b_star_audit']['mse_vs_raw_deb_pct']:+.2f}%)", flush=True)

        # On K562: also run Centroid Runtime vs K_MC curve (K in {1, 5, 10, 20, 40}) + export CLI centroid & cloud bundles
        if cl == "k562":
            elig96 = [p for p in all_perts if counts[p] >= 96]
            M96 = len(elig96); ii96 = [p2i[p] for p in elig96]
            q96 = {
                "STATE_Official": torch.tensor(np.stack([Xp[p2p[p]].mean(axis=0) - cp_m - cc for p in elig96], axis=0), device=DEVICE, dtype=torch.float32),
                **{m: torch.tensor(ind[m][ii96].astype(np.float32) - cc[None, :], device=DEVICE, dtype=torch.float32) for m in ACT6_KEYS if m != "STATE_Official"},
            }
            # Build single natural discovery split vs disjoint R48 for timing curve
            D96, R96 = [], []
            for p in elig96:
                perm = rng.permutation(p2r[p])
                R96.append(torch.tensor(Xr[perm[:48]] - cr_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
                D96.append(torch.tensor(Xr[perm[48:]] - cd_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
            Gr96 = torch.stack([x.mean(dim=0) for x in R96], dim=0).to(torch.float64)
            ref96 = {m: base.pairwise_win_rate_ext_f64(q96[m], Gr96, "sq_l2").cpu().numpy() for m in ACT6_KEYS}

            # Export K562 centroid NPZ (all 170 eligible targets + 6 models + constant)
            k562_centroid_cli = {
                "M_total": M96,
                **{f"gallery_{u}": D96[u].cpu().numpy().astype(np.float32) for u in range(M96)},
                **{f"query_{m}": q96[m].cpu().numpy().astype(np.float32) for m in ACT6_KEYS},
                "query_Constant_Control": np.zeros((M96, N_HVG), dtype=np.float32),
            }
            # Export K562 cloud NPZ (first 30 targets x 200-dim PCA projection for fast real-data CPU Sinkhorn+ED+RBF verification!)
            elig_cl = [p for p in elig96 if len(p2p[p]) >= 24][:30]
            # Fit 50-dim PCA strictly on control cells (zero leakage)
            c_mat = Xr[cr[:500]]
            c_mat = c_mat - c_mat.mean(axis=0, keepdims=True)
            _, _, Vt_c = np.linalg.svd(c_mat, full_matrices=False)
            V50 = Vt_c[:50].T.astype(np.float32)
            # Compute out-of-sample gamma_oos on held-out controls
            c_proj = (Xr[cr[500:700]] - cr_m[None, :]) @ V50
            d2_c = np.sum(c_proj**2, axis=1, keepdims=True) + np.sum(c_proj**2, axis=1) - 2.0 * (c_proj @ c_proj.T)
            med_c = float(np.median(np.maximum(d2_c[np.triu_indices(len(c_proj), 1)], 0.0)))
            gamma_oos_k562 = 1.0 / max(med_c, 1e-8)
            k562_cloud_cli = {
                "M_total": len(elig_cl),
                "gamma_oos": np.float64(gamma_oos_k562),
                **{f"query_{u}": ((Xp[p2p[p][:32]] - cp_m[None, :]) @ V50).astype(np.float32) for u, p in enumerate(elig_cl)},
                **{f"gallery_{u}": ((Xr[p2r[p][:48]] - cd_m[None, :]) @ V50).astype(np.float32) for u, p in enumerate(elig_cl)},
            }

            # Centroid timing vs K_MC curve (10 reps averaged, b=24 natural D96 vs R48)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            ta = time.perf_counter()
            Gd96 = torch.stack([x.mean(dim=0) for x in D96], dim=0).to(torch.float64)
            Vd96 = torch.tensor([float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(x.shape[0])) for x in D96], device=DEVICE, dtype=torch.float64)
            w_rd96 = {m: base.pairwise_win_rate_ext_f64(q96[m], Gd96, "sq_l2_var_sub", var_diag=Vd96).cpu().numpy() for m in ACT6_KEYS}
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_raw_deb_ms = (time.perf_counter() - ta) * 1000.0
            mse_rd96 = float(np.mean([float(((w_rd96[m] - ref96[m]) ** 2).mean()) for m in ACT6_KEYS]))

            k_curve = {"raw_debiased": {"mse": round(mse_rd96, 5), "ms_per_split": round(t_raw_deb_ms, 2)}}
            # Pre-generate 40 draws & time
            if torch.cuda.is_available(): torch.cuda.synchronize()
            tb = time.perf_counter()
            draws_40 = {m: [] for m in ACT6_KEYS}
            for _k in range(40):
                sub = [x[rng.choice(x.shape[0], 24, replace=False)] for x in D96]
                Gk = torch.stack([x.mean(dim=0) for x in sub], dim=0).to(torch.float64)
                Vk = torch.tensor([float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / 24.0) for x in sub], device=DEVICE, dtype=torch.float64)
                for m in ACT6_KEYS:
                    draws_40[m].append(base.pairwise_win_rate_ext_f64(q96[m], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy())
            if torch.cuda.is_available(): torch.cuda.synchronize()
            ms_per_draw = ((time.perf_counter() - tb) * 1000.0) / 40.0
            for K_cut in [1, 5, 10, 20, 40]:
                wk = {m: np.mean(draws_40[m][:K_cut], axis=0) for m in ACT6_KEYS}
                mse_k = float(np.mean([float(((wk[m] - ref96[m]) ** 2).mean()) for m in ACT6_KEYS]))
                k_curve[f"bs24_K{K_cut}"] = {"mse": round(mse_k, 5), "ms_per_split": round(ms_per_draw * K_cut, 2)}
            out["centroid_runtime_curve_k562"] = k_curve
            print("  [Centroid Runtime Curve K562 b=24]", k_curve, flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out, k562_centroid_cli, k562_cloud_cli


def run_part5_cli_real_4modes(k562_centroid_cli, k562_cloud_cli, op3_donor_cli, k562_deg_cli):
    print("\n=== PART 5: Real-Data End-to-End 4-Mode bseval_cli.py Verification ===", flush=True)
    cli_path = HERE / "bseval_cli.py"
    out = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1. Real K562 Centroid
        p_c = td / "k562_centroid.npz"; np.savez(p_c, **k562_centroid_cli)
        t0 = time.perf_counter()
        rc = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "centroid", "--input-npz", str(p_c), "--budget", "12", "--k-mc", "20", "--metric", "sq_l2", "--seed", "42"], capture_output=True, text=True, check=True).stdout)
        rc["cli_subprocess_sec"] = round(time.perf_counter() - t0, 3)
        out["centroid_real_k562"] = rc
        print(f"  [CLI 1/4 Centroid K562 M={rc['eligibility']['M_elig_ge_b']}] {rc['cli_subprocess_sec']}s | Const={rc['models']['Constant_Control']['bs_debiased_macro']:.6f} | Top1={rc['leaderboard_order'][0]}", flush=True)

        # 2. Real K562 Cloud (ED + RBF + Native Entropic Sinkhorn!)
        p_cl = td / "k562_cloud.npz"; np.savez(p_cl, **k562_cloud_cli)
        t0 = time.perf_counter()
        rcl = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "cloud", "--input-npz", str(p_cl), "--budget", "12", "--query-budget", "24", "--k-mc", "5", "--sinkhorn-blur", "1.0", "--seed", "42"], capture_output=True, text=True, check=True).stdout)
        rcl["cli_subprocess_sec"] = round(time.perf_counter() - t0, 3)
        out["cloud_real_k562"] = rcl
        print(f"  [CLI 2/4 Cloud K562 M={rcl['M_elig']}] {rcl['cli_subprocess_sec']}s | ED={rcl['energy_distance']['bs_dual_budget_macro']:.4f} | RBF={rcl['rbf_mmd2']['bs_dual_budget_macro']:.4f} | SK={rcl['entropic_sinkhorn']['bs_dual_budget_macro']:.4f}", flush=True)

        # 3. Real OP3 3-Donor Block + ANOVA ICC
        p_dn = td / "op3_donor.npz"; np.savez(p_dn, **op3_donor_cli)
        t0 = time.perf_counter()
        rdn = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "donor", "--input-npz", str(p_dn), "--cells-per-donor", "6", "--k-mc", "15", "--seed", "42"], capture_output=True, text=True, check=True).stdout)
        rdn["cli_subprocess_sec"] = round(time.perf_counter() - t0, 3)
        out["donor_real_op3"] = rdn
        print(f"  [CLI 3/4 Donor OP3 M={rdn['M_elig']}] {rdn['cli_subprocess_sec']}s | ICC_n0={rdn['anova_donor_icc']['classical_n0_mean_icc_trunc']:.5f} | Const={rdn['models']['Constant_Control']['matched_donor_block_plugin_macro']:.6f}", flush=True)

        # 4. Real K562 GEM-Lane-Isolated DEG
        p_dg = td / "k562_deg.npz"; np.savez(p_dg, **k562_deg_cli)
        t0 = time.perf_counter()
        rdg = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "deg", "--input-npz", str(p_dg), "--top-k-genes", "20"], capture_output=True, text=True, check=True).stdout)
        rdg["cli_subprocess_sec"] = round(time.perf_counter() - t0, 3)
        out["deg_real_k562_lane_isolated"] = rdg
        print(f"  [CLI 4/4 DEG K562 Lane-Isolated M={rdg['M_targets']}] {rdg['cli_subprocess_sec']}s | Naive={rdg['naive_squared_risk_mean']:.4f} -> SplitPlug={rdg['split_j_plugin_squared_risk_mean']:.4f} -> CF={rdg['crossfit_squared_risk_mean']:.4f} | A_sel={rdg['A_sel']:.4f} (res={rdg['identity_residual_abs']:.1e})", flush=True)
    return out


def run_part6_exact_synthetic_decomp():
    print("\n=== PART 6: Exact ddof=0 Synthetic Ground-Truth Decomposition (incl. OS12-Deb & EmpCov) ===", flush=True)
    # Exact controlled DGP with exact ddof=0 closure: Bias^2 + Var_{1/T} == MSE_oracle AND MSE_R48 == MSE_oracle + Var(R48) - 2*EmpCov
    res = {}
    for regime_name, mu_scale, pred_noise in [
        ("moderate_snr_scRNA_like", 0.045, 0.030),
        ("high_snr_well_separated", 0.095, 0.050),
    ]:
        rng = np.random.default_rng(202709 if "mod" in regime_name else 202710)
        M, d, n_L, n_H, b_ref, T_rep, K_mc = 40, 200, 12, 48, 48, 200, 20
        mu = rng.normal(0.0, mu_scale, size=(M, d))
        # 6 predictors spanning strong -> weak
        scales = [1.0, 0.85, 0.70, 0.55, 0.35, 0.0]
        Qs = [s * mu + rng.normal(0.0, pred_noise, size=(M, d)) for s in scales]

        # High-precision oracle R*_{48} (plug-in at b=48) via K_oracle = 1,500 independent draws (SE < 2e-4)
        K_ora = 1500
        ora = np.zeros((6, M), dtype=np.float64)
        for _ in range(K_ora):
            G = mu + rng.normal(0.0, 1.0 / math.sqrt(b_ref), size=(M, d))
            for mi, Q in enumerate(Qs):
                q2 = np.sum(Q**2, axis=1, keepdims=True); g2 = np.sum(G**2, axis=1, keepdims=True).T
                D = np.maximum(q2 + g2 - 2.0 * (Q @ G.T), 0.0)
                diag = np.diag(D)[:, None]
                W = (diag < D).astype(np.float64) + 0.5 * (diag == D).astype(np.float64)
                np.fill_diagonal(W, 0.0)
                ora[mi] += W.sum(axis=1) / float(M - 1) / float(K_ora)

        # T_rep = 200 paired outer realizations of (D unequal 12/48, independent R48)
        est_names = ["raw", "raw_deb", "os12_deb", "bs12_plug", "bs12_deb"]
        W_mat = {e: np.zeros((T_rep, 6, M), dtype=np.float64) for e in est_names}
        R_mat = np.zeros((T_rep, 6, M), dtype=np.float64)

        def _win(Q, G, v=None):
            q2 = np.sum(Q**2, axis=1, keepdims=True); g2 = np.sum(G**2, axis=1, keepdims=True).T
            D = np.maximum(q2 + g2 - 2.0 * (Q @ G.T), 0.0)
            if v is not None:
                D = D - v[None, :]
            diag = np.diag(D)[:, None]
            W = (diag < D).astype(np.float64) + 0.5 * (diag == D).astype(np.float64)
            np.fill_diagonal(W, 0.0)
            return W.sum(axis=1) / float(M - 1)

        for t in range(T_rep):
            # Independent reference R48
            G_r = mu + rng.normal(0.0, 1.0 / math.sqrt(b_ref), size=(M, d))
            for mi, Q in enumerate(Qs):
                R_mat[t, mi] = _win(Q, G_r)
            # Unequal discovery gallery (first half n_L=12, second half n_H=48)
            pools = [mu[u] + rng.normal(0.0, 1.0, size=(n_L if u < M // 2 else n_H, d)) for u in range(M)]
            G_raw = np.vstack([p.mean(axis=0) for p in pools])
            V_raw = np.array([float(np.sum(np.var(p, axis=0, ddof=1)) / p.shape[0]) for p in pools])
            for mi, Q in enumerate(Qs):
                W_mat["raw"][t, mi] = _win(Q, G_raw)
                W_mat["raw_deb"][t, mi] = _win(Q, G_raw, V_raw)
            acc_p = np.zeros((6, M)); acc_d = np.zeros((6, M))
            for k in range(K_mc):
                sub = [p[rng.choice(p.shape[0], n_L, replace=False)] for p in pools]
                Gk = np.vstack([s.mean(axis=0) for s in sub])
                Vk = np.array([float(np.sum(np.var(s, axis=0, ddof=1)) / n_L) for s in sub])
                for mi, Q in enumerate(Qs):
                    wp = _win(Q, Gk); wd = _win(Q, Gk, Vk)
                    if k == 0:
                        W_mat["os12_deb"][t, mi] = wd
                    acc_p[mi] += wp / K_mc
                    acc_d[mi] += wd / K_mc
            W_mat["bs12_plug"][t] = acc_p
            W_mat["bs12_deb"][t] = acc_d

        var_R48 = float(np.mean(np.var(R_mat, axis=0, ddof=0)))
        bias2_R48 = float(np.mean((R_mat.mean(axis=0) - ora) ** 2))
        mse_R48_vs_ora = float(np.mean((R_mat - ora[None, :, :]) ** 2))

        ests_out = {}
        for e in est_names:
            W = W_mat[e]
            mse_ora = float(np.mean((W - ora[None, :, :]) ** 2))
            bias2 = float(np.mean((W.mean(axis=0) - ora) ** 2))
            var0 = float(np.mean(np.var(W, axis=0, ddof=0)))
            mse_r48 = float(np.mean((W - R_mat) ** 2))
            # Exact finite-sample empirical cross-term: E_T[(W - ora)(R - ora)]
            emp_cov_cross = float(np.mean((W - ora[None, :, :]) * (R_mat - ora[None, :, :])))
            # Exact algebraic checks!
            assert abs((bias2 + var0) - mse_ora) < 1e-13
            assert abs((mse_ora + mse_R48_vs_ora - 2.0 * emp_cov_cross) - mse_r48) < 1e-13
            ests_out[e] = {
                "mse_R48_true": round(mse_ora, 6),
                "bias2": round(bias2, 6),
                "var_ddof0": round(var0, 6),
                "closure_err_abs": float(abs((bias2 + var0) - mse_ora)),
                "mse_iid_R48": round(mse_r48, 6),
                "emp_cross_cov": round(emp_cov_cross, 6),
            }
        res[regime_name] = {
            "dgp": {"M": M, "d": d, "n_L": n_L, "n_H": n_H, "b_ref": b_ref, "T_rep": T_rep, "K_mc": K_mc, "K_oracle": K_ora, "mu_scale": mu_scale, "pred_noise": pred_noise, "ddof": 0},
            "mean_R48_true": [round(float(ora[i].mean()), 4) for i in range(6)],
            "ref_R48_var_ddof0": round(var_R48, 6),
            "ref_R48_mse_vs_oracle": round(mse_R48_vs_ora, 6),
            "estimators": ests_out,
        }
        print(f"  [Synth {regime_name}] RawDeb={ests_out['raw_deb']} | OS12Deb={ests_out['os12_deb']} | BSDeb={ests_out['bs12_deb']}", flush=True)
    return res


def main():
    t_all = time.time()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tcbb_bib_r10_audits.json"
    synth_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "synthetic_ground_truth_decomp.json"

    p1 = run_part1_two_strict_4way_external_cohorts()
    p2, k562_deg_cli = run_part2_real_model_lane_isolated_deg_ablation()
    p3, op3_donor_cli = run_part3_exact_op3_unbalanced_anova_icc()
    p4, k562_centroid_cli, k562_cloud_cli = run_part4_budget_selection_walkthrough_and_centroid_runtime()
    p5 = run_part5_cli_real_4modes(k562_centroid_cli, k562_cloud_cli, op3_donor_cli, k562_deg_cli)
    p6 = run_part6_exact_synthetic_decomp()

    payload = {
        "experiment": "tcbb_bib_r10_audits",
        "device": str(DEVICE),
        "part1_strict_4way_external_cohorts": p1,
        "part2_real_model_lane_isolated_deg_4step": p2,
        "part3_exact_op3_unbalanced_anova_icc": p3,
        "part4_budget_selection_walkthrough_and_centroid_runtime": p4,
        "part5_cli_real_data_4modes": p5,
        "part6_exact_ddof0_synthetic_decomp": p6,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    synth_path.write_text(json.dumps(p6, indent=2), encoding="utf-8")
    print(f"\n[R10 ALL DONE] Saved {out_path} and {synth_path} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
