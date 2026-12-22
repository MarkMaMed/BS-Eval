#!/usr/bin/env python3
"""
TCBB Upgrade Experiment Suite (Zero Leakage, Exact Paired Designs):
  Part 1: Track C Complete 2x2 Factorial Ablation (Budget Standardization x Variance Debiasing)
          across 4 STATE lines x {10p, 11p, 6-active, 7-active} x {R48_plug, R48_deb, R12_plug, R12_deb}
          comparing 6 estimators on IDENTICAL 20 paired (12 vs 48) replicates:
            - raw            (Unequal 12/48, Plug-in sq_l2)
            - raw_debiased   (Unequal 12/48, Debiased D_hat^2 -- Distance-Only ablation!)
            - os12           (Equal b=12, K_MC=1 single draw, Plug-in)
            - bs_plugin      (Equal b=12, K_MC=20, Plug-in)
            - bs_debiased    (Equal b=12, K_MC=20, Debiased D_hat^2)
            - emp_bayes      (Unequal 12/48, James-Stein Empirical Bayes shrinkage)
          Includes unified Delta_alloc^cross & Delta_alloc^scaled, score-avg tau_b + 95% target-boot CI,
          per-rep reversals + paired diff 95% CI + Wilcoxon p-value, Top-1 hit rate, Top-3 Jaccard,
          and per-target MSE (STATE, all-model, active-model).
  Part 2: Track A (4 CRISPRi screens, 3 GEM partitions) & Track B (4 screens: OP3, Srivatsan20,
          Norman19, Frangieh21) Complete 2x2 Factorial Ablation on UNIFIED Delta_alloc^cross & Ref MSE
          for raw, raw_debiased (Distance-Only), osL, bs_plugin, bs_debiased, PLUS high-precision
          Track A Confounder-Adjusted HC3 OLS (K_MC=100, 3 GEM partitions) with all 4 estimators.
"""
import os
import sys
import json
import time
import math
import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.stats import kendalltau, wilcoxon

from pathlib import Path
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bs_eval_common import seed_everything, normalize_log1p_cp10k_cellwise
from reb5_baselines import (
    fit_ahlmann_eltze_pca_linear,
    compute_empirical_bayes_shrinkage,
    pairwise_win_rate_ext_f64,
    allocation_gap_ext_paired_f64,
    mc_budget_ustat_ext_paired,
)
from reb6_ols_bootstrap import build_ols_design, fit_hc3_ols

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_ROOT = os.environ.get("BS_EVAL_DATA_ROOT", "./data")
RAW_DIR = os.environ.get("BS_EVAL_RAW_DIR", f"{DATA_ROOT}/replogle_raw")
PB_DIR = os.environ.get("BS_EVAL_PB_DIR", f"{DATA_ROOT}/perturbench")
TOML_DIR = os.environ.get("BS_EVAL_TOML_DIR", f"{DATA_ROOT}/state_replogle")
STATE_DIR = os.environ.get("BS_EVAL_STATE_DIR", f"{DATA_ROOT}/state_models")
PRED_DIR = os.environ.get("BS_EVAL_PRED_DIR", f"{DATA_ROOT}/trained_models")
ALIGN_PATH = os.environ.get("BS_EVAL_ALIGN_PATH", f"{DATA_ROOT}/state_hvg2000_alignment.json")
CEG_PATH = os.environ.get("BS_EVAL_CEG_PATH", f"{DATA_ROOT}/essentiality/CEGv2.txt")
NEG_PATH = os.environ.get("BS_EVAL_NEG_PATH", f"{DATA_ROOT}/essentiality/NEGv1.txt")
N_HVG = 2000
CELL_LINES = ["k562", "rpe1", "hepg2", "jurkat"]

ACTIVE_6 = [
    "STATE_Official",
    "CrossLine_Ridge",
    "CPA_Disentangled_AE",
    "Energy_SetNN",
    "CrossLine_MLP",
    "CrossLine_Mean",
]
ACTIVE_7 = ACTIVE_6 + ["AhlmannEltze_PCA_Linear"]


def _ensure_log1p_norm(X):
    X = np.asarray(X, dtype=np.float32)
    sample = X[: min(200, len(X)), : min(200, X.shape[1])]
    nz = sample[sample > 0]
    if len(nz) > 0 and np.allclose(nz, np.round(nz)) and float(nz.max()) > 20.0:
        return normalize_log1p_cp10k_cellwise(X)
    return X


def strict_reversals(ref_means, est_means, model_names):
    r = np.array([ref_means[m] for m in model_names], dtype=np.float64)
    e = np.array([est_means[m] for m in model_names], dtype=np.float64)
    rev = 0
    K = len(model_names)
    for i in range(K):
        for j in range(i + 1, K):
            dr = r[i] - r[j]
            de = e[i] - e[j]
            if abs(dr) > 1e-11 and abs(de) > 1e-11 and dr * de < 0:
                rev += 1
    return rev


def topk_metrics(ref_means, est_means, model_names):
    r_order = sorted(model_names, key=lambda m: (-ref_means[m], m))
    e_order = sorted(model_names, key=lambda m: (-est_means[m], m))
    top1_hit = 1.0 if r_order[0] == e_order[0] else 0.0
    r3, e3 = set(r_order[:3]), set(e_order[:3])
    top3_jaccard = len(r3 & e3) / float(len(r3 | e3))
    top3_exact = 1.0 if r3 == e3 else 0.0
    return top1_hit, top3_jaccard, top3_exact


def paired_diff_stats(arr_a, arr_b, seed=42, n_boot=4000):
    diff = np.asarray(arr_a, dtype=np.float64) - np.asarray(arr_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.all(np.abs(diff) < 1e-12):
        w_p = 1.0
    else:
        try:
            w_p = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            w_p = 1.0
    return {
        "mean_diff": float(diff.mean()),
        "se_diff": float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "ci95": [float(lo), float(hi)],
        "wilcoxon_p": w_p,
    }


def fast_target_boot_tau_ci(ref_dict, est_dict, model_names, n_boot=1000, seed=100):
    K = len(model_names)
    R_mat = np.vstack([ref_dict[m] for m in model_names])  # (K, M)
    E_mat = np.vstack([est_dict[m] for m in model_names])  # (K, M)
    M = R_mat.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M, size=(n_boot, M))
    R_boot = R_mat[:, idx].mean(axis=2)  # (K, n_boot)
    E_boot = E_mat[:, idx].mean(axis=2)  # (K, n_boot)
    iu, ju = np.triu_indices(K, k=1)
    N0 = float(len(iu))
    Rs = np.round(R_boot / 1e-11) * 1e-11
    Es = np.round(E_boot / 1e-11) * 1e-11
    sr = np.sign(Rs[iu, :] - Rs[ju, :])
    se = np.sign(Es[iu, :] - Es[ju, :])
    S = np.sum(sr * se, axis=0)
    TR = np.sum(sr == 0.0, axis=0)
    TE = np.sum(se == 0.0, axis=0)
    denom = np.sqrt(np.maximum((N0 - TR) * (N0 - TE), 0.0))
    taus = np.where(denom > 0.0, S / np.maximum(denom, 1e-12), 0.0)
    lo, hi = np.percentile(taus, [2.5, 97.5])
    return [float(lo), float(hi)]


def compute_tau_snapped(ref_means, est_means, model_names):
    a = np.round(np.array([ref_means[m] for m in model_names]) / 1e-11) * 1e-11
    b = np.round(np.array([est_means[m] for m in model_names]) / 1e-11) * 1e-11
    t = kendalltau(a, b).statistic
    return 0.0 if np.isnan(t) else float(t)


def eval_trackc_factorial_cell_line(cl, align_info):
    t0 = time.time()
    seed_everything(42)
    rng = np.random.default_rng(42)

    ae_fit = fit_ahlmann_eltze_pca_linear(cl, align_info, RAW_DIR, TOML_DIR, DEVICE, seed=42)
    ae_p2i = {p: i for i, p in enumerate(ae_fit["test_perts"])}

    ar = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_real.h5ad")
    ap = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_pred.h5ad")
    Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
    Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    cr = np.where(gr == "non-targeting")[0]
    cp = np.where(gp == "non-targeting")[0]
    rng.shuffle(cr)
    c_d_idx, c_r_idx = cr[: len(cr) // 2], cr[len(cr) // 2 :]
    cd_m, cr_m, cp_m = Xr[c_d_idx].mean(axis=0), Xr[c_r_idx].mean(axis=0), Xp[cp].mean(axis=0)

    ind = np.load(f"{PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
    p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)

    vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
    common_perts = sorted([p for p in set(gr) & set(gp) & set(p2i) & set(ae_p2i) if p != "non-targeting"])

    Q_st_common_l = []
    for p in common_perts:
        ip = np.where(gp == p)[0]
        p_pure = (Xp[ip] - cp_m).astype(np.float32)
        Q_st_common_l.append(p_pure.mean(axis=0) - cc)
    ii_common = [p2i[p] for p in common_perts]
    ae_ii_common = [ae_p2i[p] for p in common_perts]
    Q_st_common = torch.tensor(np.vstack(Q_st_common_l), device=DEVICE)

    all_models_common = {
        "STATE_Official": Q_st_common,
        "CrossLine_Ridge": torch.tensor(ind["CrossLine_Ridge"][ii_common] - cc[None, :], device=DEVICE),
        "CPA_Disentangled_AE": torch.tensor(ind["CPA_Disentangled_AE"][ii_common] - cc[None, :], device=DEVICE),
        "Energy_SetNN": torch.tensor(ind["Energy_SetNN"][ii_common] - cc[None, :], device=DEVICE),
        "CrossLine_MLP": torch.tensor(ind["CrossLine_MLP"][ii_common] - cc[None, :], device=DEVICE),
        "CrossLine_Mean": torch.tensor(ind["CrossLine_Mean"][ii_common] - cc[None, :], device=DEVICE),
        "GEARS_CoExpr_GNN": torch.tensor(ind["GEARS_CoExpr_GNN"][ii_common] - cc[None, :], device=DEVICE),
        "Linear_Ridge_ZeroShot": torch.tensor(ind["Linear_Ridge_ZeroShot"][ii_common] - cc[None, :], device=DEVICE),
        "AhlmannEltze_PCA_Linear": torch.tensor(ae_fit["preds"][ae_ii_common] - cc[None, :], device=DEVICE),
        "Perturbed_Centroid": torch.zeros_like(Q_st_common),
        "NoPerturb_Control": torch.tensor(-np.tile(cc[None, :], (len(common_perts), 1)), device=DEVICE),
    }

    elig = [p for p in common_perts if vcr[p] >= 96 and vcp[p] >= 48]
    elig_idx_in_common = [common_perts.index(p) for p in elig]
    M = len(elig)
    real_models = {mn: all_models_common[mn][elig_idx_in_common] for mn in all_models_common}
    names_11 = list(real_models.keys())
    names_10 = [mn for mn in names_11 if mn != "AhlmannEltze_PCA_Linear"]

    D48_l, R48_l = [], []
    for p in elig:
        ir = np.where(gr == p)[0]
        rng.shuffle(ir)
        r_idx, d_idx = ir[:48], ir[48:]
        R48_l.append((Xr[r_idx] - cr_m - cc).astype(np.float32))
        D48_l.append((Xr[d_idx[:48]] - cd_m - cc).astype(np.float32))
    D48_t = torch.tensor(np.stack(D48_l, axis=0), device=DEVICE)
    R48_t = torch.tensor(np.stack(R48_l, axis=0), device=DEVICE)
    G_r48 = R48_t.mean(dim=1)
    v_r48 = R48_t.var(dim=1, unbiased=True).sum(dim=1) / 48.0

    # References: R48_plug, R48_deb, R12_plug, R12_deb
    ref48_plug = {mn: pairwise_win_rate_ext_f64(real_models[mn], G_r48, "sq_l2").cpu().numpy() for mn in names_11}
    ref48_deb = {mn: pairwise_win_rate_ext_f64(real_models[mn], G_r48, "sq_l2_var_sub", var_diag=v_r48).cpu().numpy() for mn in names_11}
    ref12_plug = {mn: np.zeros(M, dtype=np.float64) for mn in names_11}
    ref12_deb = {mn: np.zeros(M, dtype=np.float64) for mn in names_11}
    for _ in range(40):
        ri = torch.tensor(np.array([rng.choice(48, 12, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
        sub12 = torch.gather(R48_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG))
        G12 = sub12.mean(dim=1)
        v12 = sub12.var(dim=1, unbiased=True).sum(dim=1) / 12.0
        for mn, Qm in real_models.items():
            ref12_plug[mn] += pairwise_win_rate_ext_f64(Qm, G12, "sq_l2").cpu().numpy() / 40.0
            ref12_deb[mn] += pairwise_win_rate_ext_f64(Qm, G12, "sq_l2_var_sub", var_diag=v12).cpu().numpy() / 40.0

    N_REPS = 20
    ESTS = ["raw", "raw_debiased", "os12", "bs_plugin", "bs_debiased", "emp_bayes"]
    rep_scores = {e: [] for e in ESTS}
    gaps_cross = {e: {mn: [] for mn in names_11} for e in ESTS}
    gaps_scaled = {e: {mn: [] for mn in names_11} for e in ESTS}
    cs = 2.0 * (M - 1) / float(M)

    for rep_i in range(N_REPS):
        pm = rng.permutation(M)
        ih = np.zeros(M, dtype=bool)
        ih[pm[: M // 2]] = True
        ih_t = torch.tensor(ih, device=DEVICE)

        pA, pB = [], []
        GA = torch.empty((M, N_HVG), device=DEVICE)
        GB = torch.empty((M, N_HVG), device=DEVICE)
        vA = torch.empty(M, device=DEVICE, dtype=torch.float64)
        vB = torch.empty(M, device=DEVICE, dtype=torch.float64)
        Gos = torch.empty((M, N_HVG), device=DEVICE)
        Gos_B = torch.empty((M, N_HVG), device=DEVICE)

        for i in range(M):
            pi = rng.permutation(48)
            ia = pi[:48] if ih[i] else pi[:12]
            ib = pi[:12] if ih[i] else pi[:48]
            cA, cB = D48_t[i, ia], D48_t[i, ib]
            pA.append(cA)
            pB.append(cB)
            GA[i] = cA.mean(dim=0)
            GB[i] = cB.mean(dim=0)
            vA[i] = cA.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cA.shape[0])
            vB[i] = cB.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cB.shape[0])
            Gos[i] = D48_t[i, pi[:12]].mean(dim=0)
            pi2 = rng.permutation(48)
            Gos_B[i] = D48_t[i, pi2[:12]].mean(dim=0)

        G_eb_A, _ = compute_empirical_bayes_shrinkage(pA)
        G_eb_B, _ = compute_empirical_bayes_shrinkage(pB)
        bsA = mc_budget_ustat_ext_paired(
            real_models, pA, 12, 20, ["sq_l2"], rng,
            include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t,
        )

        d_rep = {e: {} for e in ESTS}
        for mn, Qm in real_models.items():
            # W vectors
            w_raw_A = pairwise_win_rate_ext_f64(Qm, GA, "sq_l2").cpu().numpy()
            w_raw_B = pairwise_win_rate_ext_f64(Qm, GB, "sq_l2").cpu().numpy()
            w_rdeb_A = pairwise_win_rate_ext_f64(Qm, GA, "sq_l2_var_sub", var_diag=vA).cpu().numpy()
            w_rdeb_B = pairwise_win_rate_ext_f64(Qm, GB, "sq_l2_var_sub", var_diag=vB).cpu().numpy()
            w_os_A = pairwise_win_rate_ext_f64(Qm, Gos, "sq_l2").cpu().numpy()
            w_os_B = pairwise_win_rate_ext_f64(Qm, Gos_B, "sq_l2").cpu().numpy()
            w_eb_A = pairwise_win_rate_ext_f64(Qm, G_eb_A, "sq_l2").cpu().numpy()
            w_eb_B = pairwise_win_rate_ext_f64(Qm, G_eb_B, "sq_l2").cpu().numpy()

            d_rep["raw"][mn] = w_raw_A
            d_rep["raw_debiased"][mn] = w_rdeb_A
            d_rep["os12"][mn] = w_os_A
            d_rep["bs_plugin"][mn] = bsA["sq_l2"][mn]["W"]
            d_rep["bs_debiased"][mn] = bsA["sq_l2_bs_debiased"][mn]["W"]
            d_rep["emp_bayes"][mn] = w_eb_A

            # Unified cross-group Delta_alloc^cross (pp)
            _, _, g_raw = allocation_gap_ext_paired_f64(Qm, GA, GB, ih_t, "sq_l2")
            _, _, g_rdeb = allocation_gap_ext_paired_f64(Qm, GA, GB, ih_t, "sq_l2_var_sub", var_A=vA, var_B=vB)
            _, _, g_os = allocation_gap_ext_paired_f64(Qm, Gos, Gos_B, ih_t, "sq_l2")
            _, _, g_eb = allocation_gap_ext_paired_f64(Qm, G_eb_A, G_eb_B, ih_t, "sq_l2")

            gaps_cross["raw"][mn].append(g_raw)
            gaps_cross["raw_debiased"][mn].append(g_rdeb)
            gaps_cross["os12"][mn].append(g_os)
            gaps_cross["bs_plugin"][mn].append(bsA["sq_l2"][mn]["delta_alloc_cross_pp"])
            gaps_cross["bs_debiased"][mn].append(bsA["sq_l2_bs_debiased"][mn]["delta_alloc_cross_pp"])
            gaps_cross["emp_bayes"][mn].append(g_eb)

            # Scaled Delta_alloc^scaled (pp)
            def _sc(wA_, wB_):
                return 0.5 * (float((wA_[ih] - wB_[ih]).mean()) + float((wB_[~ih] - wA_[~ih]).mean())) * 100.0 * cs

            gaps_scaled["raw"][mn].append(_sc(w_raw_A, w_raw_B))
            gaps_scaled["raw_debiased"][mn].append(_sc(w_rdeb_A, w_rdeb_B))
            gaps_scaled["os12"][mn].append(_sc(w_os_A, w_os_B))
            gaps_scaled["bs_plugin"][mn].append(bsA["sq_l2"][mn]["delta_alloc_cross_pp"])
            gaps_scaled["bs_debiased"][mn].append(bsA["sq_l2_bs_debiased"][mn]["delta_alloc_cross_pp"])
            gaps_scaled["emp_bayes"][mn].append(_sc(w_eb_A, w_eb_B))

        for e in ESTS:
            rep_scores[e].append(d_rep[e])

    refs = {
        "vs_ref48_plugin": ref48_plug,
        "vs_ref48_debiased": ref48_deb,
        "vs_ref12_plugin": ref12_plug,
        "vs_ref12_debiased": ref12_deb,
    }
    model_sets = {
        "10_predictors": names_10,
        "11_predictors": names_11,
        "6_active": ACTIVE_6,
        "7_active": ACTIVE_7,
    }

    out = {"cell_line": cl, "M_elig": M, "n_reps": N_REPS, "delta_alloc_cross_state_pp": {}, "delta_alloc_scaled_state_pp": {}, "delta_alloc_cross_active6_mean_abs_pp": {}, "sets": {}}
    for e in ESTS:
        out["delta_alloc_cross_state_pp"][e] = float(np.mean(gaps_cross[e]["STATE_Official"]))
        out["delta_alloc_scaled_state_pp"][e] = float(np.mean(gaps_scaled[e]["STATE_Official"]))
        out["delta_alloc_cross_active6_mean_abs_pp"][e] = float(np.mean([abs(np.mean(gaps_cross[e][mn])) for mn in ACTIVE_6]))

    for sname, mnames in model_sets.items():
        out["sets"][sname] = {}
        for rname, rdict in refs.items():
            ref_means = {mn: float(rdict[mn].mean()) for mn in mnames}
            est_out = {}
            per_rep_revs_all = {}
            per_rep_mse_all = {}
            for e in ESTS:
                mean_W = {mn: np.mean([r[mn] for r in rep_scores[e]], axis=0) for mn in mnames}
                est_means = {mn: float(mean_W[mn].mean()) for mn in mnames}
                tau_obs = compute_tau_snapped(ref_means, est_means, mnames)
                mean_top1, mean_top3_j, mean_top3_ex = topk_metrics(ref_means, est_means, mnames)

                revs_rep, top1_rep, top3j_rep, mse_state_rep, mse_all_rep = [], [], [], [], []
                for r in rep_scores[e]:
                    rm = {mn: float(r[mn].mean()) for mn in mnames}
                    revs_rep.append(strict_reversals(ref_means, rm, mnames))
                    t1, t3j, _ = topk_metrics(ref_means, rm, mnames)
                    top1_rep.append(t1)
                    top3j_rep.append(t3j)
                    mse_state_rep.append(float(((r["STATE_Official"] - rdict["STATE_Official"]) ** 2).mean()))
                    mse_all_rep.append(float(np.mean([((r[mn] - rdict[mn]) ** 2).mean() for mn in mnames])))

                per_rep_revs_all[e] = np.array(revs_rep, dtype=np.float64)
                per_rep_mse_all[e] = np.array(mse_all_rep, dtype=np.float64)

                tau_ci95 = fast_target_boot_tau_ci(
                    {mn: rdict[mn] for mn in mnames}, mean_W, mnames, n_boot=1000, seed=100
                )
                est_out[e] = {
                    "tau_obs": tau_obs,
                    "tau_ci95": tau_ci95,
                    "rev_mean": float(np.mean(revs_rep)),
                    "rev_sd": float(np.std(revs_rep, ddof=1)),
                    "rev_q90": float(np.percentile(revs_rep, 90)),
                    "rev_per_rep": [int(x) for x in revs_rep],
                    "top1_hit_rep_rate": float(np.mean(top1_rep)),
                    "top1_hit_mean_score": float(mean_top1),
                    "top3_jaccard_rep": float(np.mean(top3j_rep)),
                    "top3_exact_mean_score": float(mean_top3_ex),
                    "state_mse": float(np.mean(mse_state_rep)),
                    "all_model_mse": float(np.mean(mse_all_rep)),
                }
            # Paired differences across the 20 identical replicates
            paired_contrasts = {
                "rev_deb_minus_raw": paired_diff_stats(per_rep_revs_all["bs_debiased"], per_rep_revs_all["raw"], seed=1),
                "rev_deb_minus_raw_deb": paired_diff_stats(per_rep_revs_all["bs_debiased"], per_rep_revs_all["raw_debiased"], seed=2),
                "rev_deb_minus_plug": paired_diff_stats(per_rep_revs_all["bs_debiased"], per_rep_revs_all["bs_plugin"], seed=3),
                "rev_raw_deb_minus_raw": paired_diff_stats(per_rep_revs_all["raw_debiased"], per_rep_revs_all["raw"], seed=4),
                "mse_deb_minus_raw": paired_diff_stats(per_rep_mse_all["bs_debiased"], per_rep_mse_all["raw"], seed=5),
                "mse_deb_minus_raw_deb": paired_diff_stats(per_rep_mse_all["bs_debiased"], per_rep_mse_all["raw_debiased"], seed=6),
                "mse_deb_minus_plug": paired_diff_stats(per_rep_mse_all["bs_debiased"], per_rep_mse_all["bs_plugin"], seed=7),
            }
            out["sets"][sname][rname] = {"estimators": est_out, "paired_contrasts": paired_contrasts}

    out["elapsed_sec"] = round(time.time() - t0, 2)
    s10 = out["sets"]["10_predictors"]["vs_ref48_plugin"]["estimators"]
    print(
        f"[TCBB TrackC {cl.upper()}] {out['elapsed_sec']}s | M={M} | "
        f"Rev(R48,10p): Raw={s10['raw']['rev_mean']:.2f}, RawDeb={s10['raw_debiased']['rev_mean']:.2f}, "
        f"Plug={s10['bs_plugin']['rev_mean']:.2f}, BSDeb={s10['bs_debiased']['rev_mean']:.2f} | "
        f"Delta_cross(STATE): Raw={out['delta_alloc_cross_state_pp']['raw']:+.2f}, "
        f"RawDeb={out['delta_alloc_cross_state_pp']['raw_debiased']:+.2f}, "
        f"Plug={out['delta_alloc_cross_state_pp']['bs_plugin']:+.2f}, "
        f"BSDeb={out['delta_alloc_cross_state_pp']['bs_debiased']:+.2f}",
        flush=True,
    )
    return out


def eval_track_a_factorial_and_ols_k100(ceg_set, neg_set):
    """Track A 4 CRISPRi screens: unified Delta_alloc^cross & Ref MSE for 2x2 factorial
    (raw, raw_debiased, osL, bs_plugin, bs_debiased) + unified K_MC=100 HC3 OLS."""
    results = {}
    for cl in CELL_LINES:
        t0 = time.time()
        seed_everything(42)
        ar = ad.read_h5ad(f"{RAW_DIR}/{cl}.h5ad")
        X = ar.X.toarray() if hasattr(ar.X, "toarray") else np.asarray(ar.X)
        X = np.asarray(X, dtype=np.float32)
        umi_tot = X.sum(axis=1).astype(np.float64)
        vnames = np.array([str(v) for v in ar.var["gene_name"].values]) if "gene_name" in ar.var.columns else np.array([str(v) for v in ar.var_names])
        mito_mask = np.array([v.upper().startswith("MT-") for v in vnames])
        mito_frac = (X[:, mito_mask].sum(axis=1) / np.maximum(umi_tot, 1.0)).astype(np.float64) if mito_mask.any() else np.zeros(len(X), dtype=np.float64)
        X_norm = normalize_log1p_cp10k_cellwise(X)
        del X
        genes = np.array([str(g) for g in ar.obs["gene"].values])
        gems = np.array([str(g) for g in ar.obs["gem_group"].values])
        uniq_gems = sorted(list(set(gems)))

        part_res = []
        for pseed in [42, 142, 242]:
            rng = np.random.default_rng(pseed)
            gp = list(rng.permutation(uniq_gems))
            ng = len(gp)
            i1 = max(1, int(round(0.18 * ng)))
            i2 = max(i1 + 1, int(round(0.38 * ng)))
            i3 = max(i2 + 1, int(round(0.69 * ng)))
            in_f = np.isin(gems, gp[:i1])
            in_q = np.isin(gems, gp[i1:i2])
            in_d = np.isin(gems, gp[i2:i3])
            in_r = np.isin(gems, gp[i3:])

            cf = np.where((genes == "non-targeting") & in_f)[0]
            cq = np.where((genes == "non-targeting") & in_q)[0]
            cd = np.where((genes == "non-targeting") & in_d)[0]
            cr = np.where((genes == "non-targeting") & in_r)[0]

            hvg = np.argsort(X_norm[cf].var(axis=0))[-N_HVG:]
            hvg.sort()
            cfm = X_norm[cf][:, hvg].mean(axis=0)
            cqm = X_norm[cq][:, hvg].mean(axis=0)
            cdm = X_norm[cd][:, hvg].mean(axis=0)
            crm = X_norm[cr][:, hvg].mean(axis=0)

            p2i = pd.Series(np.arange(len(genes))).groupby(genes).indices
            elig_all = []
            non_elig_f = []
            for p, idx in sorted(p2i.items()):
                if p == "non-targeting":
                    continue
                iq = idx[in_q[idx]]
                id_ = idx[in_d[idx]]
                ir = idx[in_r[idx]]
                if len(iq) >= 16 and len(id_) >= 48 and len(ir) >= 48:
                    elig_all.append((p, len(id_), iq, id_, ir))
                else:
                    if_ = idx[in_f[idx]]
                    if len(idx) >= 20 and len(if_) >= 8:
                        non_elig_f.append(X_norm[if_][:, hvg].mean(axis=0) - cfm)
            sys_cent = np.vstack(non_elig_f).mean(axis=0).astype(np.float32)

            # Quantile-spaced M=220 panel (exact Track A convention)
            elig_all.sort(key=lambda t: (t[1], t[0]))
            if len(elig_all) > 220:
                sel_idx = np.linspace(0, len(elig_all) - 1, 220, dtype=int)
                panel = [elig_all[j] for j in sel_idx]
            else:
                panel = elig_all
            M = len(panel)

            Q_l, D48_l, R48_l, Dnat_t = [], [], [], []
            n_nat, eff_n, tr_s, umi_l, mito_l, ceg_f, neg_f = [], [], [], [], [], [], []
            for p, nd_cnt, iq, id_, ir in panel:
                q_sub = X_norm[rng.permutation(iq)[:16]][:, hvg] - cqm - sys_cent
                r_sub = X_norm[rng.permutation(ir)[:48]][:, hvg] - crm - sys_cent
                d_all = (X_norm[id_][:, hvg] - cdm - sys_cent).astype(np.float32)
                d_perm = rng.permutation(len(d_all))
                Q_l.append(q_sub.mean(axis=0).astype(np.float32))
                R48_l.append(r_sub.astype(np.float32))
                D48_l.append(d_all[d_perm[:48]])
                Dnat_t.append(torch.tensor(d_all, device=DEVICE))
                n_nat.append(int(nd_cnt))
                eff_n.append(float(np.linalg.norm(r_sub.mean(axis=0))))
                tr_s.append(float(r_sub.var(axis=0, ddof=1).sum()))
                umi_l.append(float(np.log1p(umi_tot[id_].mean())))
                mito_l.append(float(mito_frac[id_].mean()))
                ceg_f.append(1 if p in ceg_set else 0)
                neg_f.append(1 if p in neg_set else 0)

            Qt = torch.tensor(np.vstack(Q_l), device=DEVICE)
            D48_t = torch.tensor(np.stack(D48_l, axis=0), device=DEVICE)
            R48_t = torch.tensor(np.stack(R48_l, axis=0), device=DEVICE)
            G_r48 = R48_t.mean(dim=1)
            w_r48 = pairwise_win_rate_ext_f64(Qt, G_r48, "sq_l2").cpu().numpy()

            # R16 reference
            w_r16 = np.zeros(M, dtype=np.float64)
            for _ in range(30):
                ri = torch.tensor(np.array([rng.choice(48, 16, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
                G16 = torch.gather(R48_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
                w_r16 += pairwise_win_rate_ext_f64(Qt, G16, "sq_l2").cpu().numpy() / 30.0

            # --- 2x2 Factorial on Mixed (16 vs 48), 12 reps, K_MC=30 ---
            m_list = ["raw", "raw_debiased", "os16", "bs_plugin", "bs_debiased"]
            g_cross = {k: [] for k in m_list}
            mse48 = {k: [] for k in m_list}
            mse16 = {k: [] for k in m_list}
            mix_ols_slopes = {k: [] for k in ["raw", "raw_debiased", "bs_plugin", "bs_debiased"]}

            for _rep in range(12):
                pm = rng.permutation(M)
                ih = np.zeros(M, dtype=bool)
                ih[pm[: M // 2]] = True
                ih_t = torch.tensor(ih, device=DEVICE)
                pA, pB = [], []
                GA = torch.empty((M, N_HVG), device=DEVICE)
                GB = torch.empty((M, N_HVG), device=DEVICE)
                vA = torch.empty(M, device=DEVICE, dtype=torch.float64)
                vB = torch.empty(M, device=DEVICE, dtype=torch.float64)
                GosA = torch.empty((M, N_HVG), device=DEVICE)
                GosB = torch.empty((M, N_HVG), device=DEVICE)
                for i in range(M):
                    pi = rng.permutation(48)
                    ia = pi[:48] if ih[i] else pi[:16]
                    ib = pi[:16] if ih[i] else pi[:48]
                    cA, cB = D48_t[i, ia], D48_t[i, ib]
                    pA.append(cA); pB.append(cB)
                    GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0)
                    vA[i] = cA.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cA.shape[0])
                    vB[i] = cB.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cB.shape[0])
                    GosA[i] = D48_t[i, pi[:16]].mean(dim=0)
                    pi2 = rng.permutation(48)
                    GosB[i] = D48_t[i, pi2[:16]].mean(dim=0)

                bs_out = mc_budget_ustat_ext_paired({"Q": Qt}, pA, 16, 30, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t)
                w_raw = pairwise_win_rate_ext_f64(Qt, GA, "sq_l2").cpu().numpy()
                w_rdeb = pairwise_win_rate_ext_f64(Qt, GA, "sq_l2_var_sub", var_diag=vA).cpu().numpy()
                w_os = pairwise_win_rate_ext_f64(Qt, GosA, "sq_l2").cpu().numpy()
                w_plug = bs_out["sq_l2"]["Q"]["W"]
                w_deb = bs_out["sq_l2_bs_debiased"]["Q"]["W"]

                _, _, gr_c = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2")
                _, _, grd_c = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2_var_sub", var_A=vA, var_B=vB)
                _, _, gos_c = allocation_gap_ext_paired_f64(Qt, GosA, GosB, ih_t, "sq_l2")
                g_cross["raw"].append(gr_c)
                g_cross["raw_debiased"].append(grd_c)
                g_cross["os16"].append(gos_c)
                g_cross["bs_plugin"].append(bs_out["sq_l2"]["Q"]["delta_alloc_cross_pp"])
                g_cross["bs_debiased"].append(bs_out["sq_l2_bs_debiased"]["Q"]["delta_alloc_cross_pp"])

                for k, wk in [("raw", w_raw), ("raw_debiased", w_rdeb), ("os16", w_os), ("bs_plugin", w_plug), ("bs_debiased", w_deb)]:
                    mse48[k].append(float(((wk - w_r48) ** 2).mean()))
                    mse16[k].append(float(((wk - w_r16) ** 2).mean()))

                n_mix = np.where(ih, 48, 16)
                X_mix = build_ols_design(n_mix, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l)
                for k, wk in [("raw", w_raw), ("raw_debiased", w_rdeb), ("bs_plugin", w_plug), ("bs_debiased", w_deb)]:
                    fit_m = fit_hc3_ols((wk - w_r48) * 100.0, X_mix, ceg_f, neg_f)
                    mix_ols_slopes[k].append(fit_m["beta_log_n_pp"])

            # --- High-Precision Natural-Pool OLS (b=32, K_MC=100) ---
            G_nat = torch.stack([t.mean(dim=0) for t in Dnat_t], dim=0)
            v_nat = torch.tensor([float(t.to(torch.float64).var(dim=0, unbiased=True).sum().item()) / float(t.shape[0]) for t in Dnat_t], device=DEVICE, dtype=torch.float64)
            w_nat_raw = pairwise_win_rate_ext_f64(Qt, G_nat, "sq_l2").cpu().numpy()
            w_nat_rdeb = pairwise_win_rate_ext_f64(Qt, G_nat, "sq_l2_var_sub", var_diag=v_nat).cpu().numpy()
            bs_nat = mc_budget_ustat_ext_paired({"Q": Qt}, Dnat_t, 32, 100, ["sq_l2"], rng, include_debiased_sq_l2=True)
            w_nat_plug = bs_nat["sq_l2"]["Q"]["W"]
            w_nat_deb = bs_nat["sq_l2_bs_debiased"]["Q"]["W"]

            X_nat = build_ols_design(n_nat, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l)
            nat_ols = {}
            for k, wk in [("raw", w_nat_raw), ("raw_debiased", w_nat_rdeb), ("bs_plugin", w_nat_plug), ("bs_debiased", w_nat_deb)]:
                nat_ols[k] = fit_hc3_ols((wk - w_r48) * 100.0, X_nat, ceg_f, neg_f)

            part_res.append({
                "seed": pseed, "M": M,
                "delta_alloc_cross_pp": {k: float(np.mean(v)) for k, v in g_cross.items()},
                "mse_vs_r48": {k: float(np.mean(v)) for k, v in mse48.items()},
                "mse_vs_r16": {k: float(np.mean(v)) for k, v in mse16.items()},
                "nat_ols_k100": nat_ols,
                "mix_ols_mean_beta": {k: float(np.mean(v)) for k, v in mix_ols_slopes.items()},
            })

        # Aggregate across 3 GEM partitions
        agg_cross = {k: float(np.mean([p["delta_alloc_cross_pp"][k] for p in part_res])) for k in ["raw", "raw_debiased", "os16", "bs_plugin", "bs_debiased"]}
        agg_mse48 = {k: float(np.mean([p["mse_vs_r48"][k] for p in part_res])) for k in ["raw", "raw_debiased", "os16", "bs_plugin", "bs_debiased"]}
        agg_mse16 = {k: float(np.mean([p["mse_vs_r16"][k] for p in part_res])) for k in ["raw", "raw_debiased", "os16", "bs_plugin", "bs_debiased"]}
        agg_nat_ols = {}
        for k in ["raw", "raw_debiased", "bs_plugin", "bs_debiased"]:
            betas = [p["nat_ols_k100"][k]["beta_log_n_pp"] for p in part_res]
            ses = [p["nat_ols_k100"][k]["se_log_n_hc3"] for p in part_res]
            ps = [p["nat_ols_k100"][k]["p_log_n_hc3"] for p in part_res]
            se_sens = math.sqrt(float(np.mean([s * s for s in ses])) + float(np.var(betas, ddof=1)))
            mean_b = float(np.mean(betas))
            z = abs(mean_b) / max(se_sens, 1e-12)
            p_sens = float(math.erfc(z / math.sqrt(2.0)))
            agg_nat_ols[k] = {
                "mean_beta_log_n_pp": mean_b,
                "per_part_beta": betas,
                "mean_se_hc3": float(np.mean(ses)),
                "se_sens_nested": se_sens,
                "ci95_sens": [mean_b - 1.96 * se_sens, mean_b + 1.96 * se_sens],
                "p_sens": p_sens,
                "per_part_p_hc3": ps,
            }
        agg_mix_beta = {k: float(np.mean([p["mix_ols_mean_beta"][k] for p in part_res])) for k in ["raw", "raw_debiased", "bs_plugin", "bs_debiased"]}

        results[cl] = {
            "elapsed_sec": round(time.time() - t0, 2),
            "M_per_partition": [p["M"] for p in part_res],
            "delta_alloc_cross_pp": agg_cross,
            "mse_vs_r48": agg_mse48,
            "mse_vs_r16": agg_mse16,
            "nat_ols_k100": agg_nat_ols,
            "mix_ols_mean_beta": agg_mix_beta,
        }
        print(
            f"[TCBB TrackA {cl.upper()}] {results[cl]['elapsed_sec']}s | "
            f"Delta_cross: Raw={agg_cross['raw']:+.2f}, RawDeb={agg_cross['raw_debiased']:+.2f}, Plug={agg_cross['bs_plugin']:+.2f}, BSDeb={agg_cross['bs_debiased']:+.2f} | "
            f"NatOLS(K100): Raw={agg_nat_ols['raw']['mean_beta_log_n_pp']:+.2f}, RawDeb={agg_nat_ols['raw_debiased']['mean_beta_log_n_pp']:+.2f}, "
            f"Plug={agg_nat_ols['bs_plugin']['mean_beta_log_n_pp']:+.2f}, BSDeb={agg_nat_ols['bs_debiased']['mean_beta_log_n_pp']:+.2f}",
            flush=True,
        )
    return results


def eval_track_b_factorial():
    """Track B 4 screens: unified Delta_alloc^cross & Ref MSE for 2x2 factorial
    (raw, raw_debiased, os12, bs_plugin, bs_debiased)."""
    out = {}
    # 1. OP3 PBMC T-cells (6 donor permutations)
    t0 = time.time()
    seed_everything(42); rng = np.random.default_rng(42)
    ad_op = ad.read_h5ad(f"{PB_DIR}/op3_processed.h5ad")
    obs = ad_op.obs
    t_mask = (obs["cell_type"].astype(str).values == "T cells")
    X_t = _ensure_log1p_norm(ad_op.X[t_mask].toarray() if hasattr(ad_op.X[t_mask], "toarray") else ad_op.X[t_mask])
    donors = obs["donor_id"].astype(str).values[t_mask]
    perts = obs["sm_name"].astype(str).values[t_mask]
    p_by_d = {}
    for d in ["Donor 1", "Donor 2", "Donor 3"]:
        dm_idx = np.where(donors == d)[0]
        loc = pd.Series(np.arange(len(dm_idx))).groupby(perts[dm_idx]).indices
        p_by_d[d] = {k: dm_idx[v] for k, v in loc.items()}
    perms_6 = [
        ("Donor 1", "Donor 2", "Donor 3"), ("Donor 1", "Donor 3", "Donor 2"),
        ("Donor 2", "Donor 1", "Donor 3"), ("Donor 2", "Donor 3", "Donor 1"),
        ("Donor 3", "Donor 1", "Donor 2"), ("Donor 3", "Donor 2", "Donor 1"),
    ]
    n_L, n_H = 12, 36
    m_list = ["raw", "raw_debiased", "os12", "bs_plugin", "bs_debiased"]
    gc_p, mH_p, mL_p, ms = {k: [] for k in m_list}, {k: [] for k in m_list}, {k: [] for k in m_list}, []
    for dq, dd, dr in perms_6:
        c_q, c_d, c_r = p_by_d[dq]["Dimethyl Sulfoxide"], p_by_d[dd]["Dimethyl Sulfoxide"], p_by_d[dr]["Dimethyl Sulfoxide"]
        hvg = np.argsort(X_t[c_q].var(axis=0))[-N_HVG:]; hvg.sort()
        cqm, cdm, crm = X_t[c_q][:, hvg].mean(axis=0), X_t[c_d][:, hvg].mean(axis=0), X_t[c_r][:, hvg].mean(axis=0)
        elig = sorted([p for p in set(perts) - {"Dimethyl Sulfoxide"} if p in p_by_d[dq] and p in p_by_d[dd] and p in p_by_d[dr] and len(p_by_d[dq][p]) >= 16 and len(p_by_d[dd][p]) >= n_H and len(p_by_d[dr][p]) >= n_H])
        M = len(elig); ms.append(M)
        Qt = torch.tensor(np.vstack([(X_t[rng.permutation(p_by_d[dq][p])[:16]][:, hvg].mean(axis=0) - cqm).astype(np.float32) for p in elig]), device=DEVICE)
        Dt = torch.tensor(np.stack([(X_t[rng.permutation(p_by_d[dd][p])[:n_H]][:, hvg] - cdm).astype(np.float32) for p in elig], axis=0), device=DEVICE)
        Rt = torch.tensor(np.stack([(X_t[rng.permutation(p_by_d[dr][p])[:n_H]][:, hvg] - crm).astype(np.float32) for p in elig], axis=0), device=DEVICE)
        w_rH = pairwise_win_rate_ext_f64(Qt, Rt.mean(dim=1), "sq_l2").cpu().numpy()
        w_rL = np.zeros(M, dtype=np.float64)
        for _ in range(30):
            ri = torch.tensor(np.array([rng.choice(n_H, n_L, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
            GL = torch.gather(Rt, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
            w_rL += pairwise_win_rate_ext_f64(Qt, GL, "sq_l2").cpu().numpy() / 30.0
        for _rep in range(10):
            pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
            pA, pB = [], []
            GA = torch.empty((M, N_HVG), device=DEVICE); GB = torch.empty((M, N_HVG), device=DEVICE)
            vA = torch.empty(M, device=DEVICE, dtype=torch.float64); vB = torch.empty(M, device=DEVICE, dtype=torch.float64)
            GosA = torch.empty((M, N_HVG), device=DEVICE); GosB = torch.empty((M, N_HVG), device=DEVICE)
            for i in range(M):
                pi = rng.permutation(n_H)
                cA = Dt[i, pi[:n_H]] if ih[i] else Dt[i, pi[:n_L]]
                cB = Dt[i, pi[:n_L]] if ih[i] else Dt[i, pi[:n_H]]
                pA.append(cA); pB.append(cB)
                GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0)
                vA[i] = cA.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cA.shape[0])
                vB[i] = cB.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cB.shape[0])
                GosA[i] = Dt[i, pi[:n_L]].mean(dim=0); GosB[i] = Dt[i, rng.permutation(n_H)[:n_L]].mean(dim=0)
            bs_o = mc_budget_ustat_ext_paired({"Q": Qt}, pA, n_L, 30, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t)
            ws = {
                "raw": pairwise_win_rate_ext_f64(Qt, GA, "sq_l2").cpu().numpy(),
                "raw_debiased": pairwise_win_rate_ext_f64(Qt, GA, "sq_l2_var_sub", var_diag=vA).cpu().numpy(),
                "os12": pairwise_win_rate_ext_f64(Qt, GosA, "sq_l2").cpu().numpy(),
                "bs_plugin": bs_o["sq_l2"]["Q"]["W"],
                "bs_debiased": bs_o["sq_l2_bs_debiased"]["Q"]["W"],
            }
            _, _, g0 = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2")
            _, _, g1 = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2_var_sub", var_A=vA, var_B=vB)
            _, _, g2 = allocation_gap_ext_paired_f64(Qt, GosA, GosB, ih_t, "sq_l2")
            gc_p["raw"].append(g0); gc_p["raw_debiased"].append(g1); gc_p["os12"].append(g2)
            gc_p["bs_plugin"].append(bs_o["sq_l2"]["Q"]["delta_alloc_cross_pp"])
            gc_p["bs_debiased"].append(bs_o["sq_l2_bs_debiased"]["Q"]["delta_alloc_cross_pp"])
            for k in m_list:
                mH_p[k].append(float(((ws[k] - w_rH) ** 2).mean()))
                mL_p[k].append(float(((ws[k] - w_rL) ** 2).mean()))
    out["OP3_PBMC"] = {
        "M_mean": float(np.mean(ms)), "elapsed_sec": round(time.time() - t0, 2),
        "delta_alloc_cross_pp": {k: float(np.mean(v)) for k, v in gc_p.items()},
        "mse_vs_rH": {k: float(np.mean(v)) for k, v in mH_p.items()},
        "mse_vs_rL": {k: float(np.mean(v)) for k, v in mL_p.items()},
    }
    print(f"[TCBB TrackB OP3] {out['OP3_PBMC']['elapsed_sec']}s | Delta_cross: Raw={out['OP3_PBMC']['delta_alloc_cross_pp']['raw']:+.2f}, RawDeb={out['OP3_PBMC']['delta_alloc_cross_pp']['raw_debiased']:+.2f}, Plug={out['OP3_PBMC']['delta_alloc_cross_pp']['bs_plugin']:+.2f}, BSDeb={out['OP3_PBMC']['delta_alloc_cross_pp']['bs_debiased']:+.2f}", flush=True)

    # 2-4. Srivatsan20 MCF7, Norman19, Frangieh21
    specs = [
        ("Srivatsan20_MCF7", "srivatsan20_highest_dose_processed.h5ad", "perturbation", "control", "replicate"),
        ("Norman19_CRISPRa", "norman19_processed.h5ad", "perturbation", "control", "gemgroup"),
        ("Frangieh21_Melanoma", "frangieh21_processed.h5ad", "perturbation", "control", "perturbation_2"),
    ]
    for sname, fn, pert_col, ctrl_val, split_col in specs:
        t0 = time.time()
        seed_everything(42); rng = np.random.default_rng(42)
        adata = ad.read_h5ad(f"{PB_DIR}/{fn}")
        obs = adata.obs
        # Find exact column names robustly
        pcol = pert_col if pert_col in obs.columns else ("perturbation" if "perturbation" in obs.columns else obs.columns[0])
        scol = split_col
        if scol not in obs.columns:
            for cand in ["replicate", "gem_group", "context", "perturbation_type", "cov_merged", "cell_type"]:
                if cand in obs.columns:
                    scol = cand
                    break
        mask = (obs["cell_line"].astype(str).values == "MCF7") if sname == "Srivatsan20_MCF7" else np.ones(len(obs), dtype=bool)
        X = _ensure_log1p_norm(adata.X[mask].toarray() if hasattr(adata.X[mask], "toarray") else adata.X[mask])
        perts = obs[pcol].astype(str).values[mask]
        groups = obs[scol].astype(str).values[mask]
        cval = ctrl_val if ctrl_val in set(perts) else ("control" if "control" in set(perts) else "DMSO")
        is_ctrl = (perts == cval)

        split_specs = []
        if sname == "Srivatsan20_MCF7":
            for d_rep, qr_rep in [("rep1", "rep2"), ("rep2", "rep1")]:
                in_d_ = (groups == d_rep)
                qr_idx = np.where(groups == qr_rep)[0]; rng.shuffle(qr_idx)
                in_q_ = np.zeros(len(perts), dtype=bool); in_q_[qr_idx[: len(qr_idx) // 2]] = True
                in_r_ = np.zeros(len(perts), dtype=bool); in_r_[qr_idx[len(qr_idx) // 2 :]] = True
                split_specs.append((in_q_, in_d_, in_r_))
        elif sname == "Frangieh21_Melanoma":
            u_ctx = sorted(list(set(groups)))
            c_c = [g for g in u_ctx if "Control" in g or g == "Control"][0]
            c_co = [g for g in u_ctx if "Co" in g][0]
            c_if = [g for g in u_ctx if "IFN" in g][0]
            split_specs.append((groups == c_c, groups == c_co, groups == c_if))
        else:
            ug = sorted(list(set(groups))); gp = list(rng.permutation(ug))
            k1 = max(1, len(gp) // 3); k2 = max(k1 + 1, 2 * len(gp) // 3)
            split_specs.append((np.isin(groups, gp[:k1]), np.isin(groups, gp[k1:k2]), np.isin(groups, gp[k2:])))

        p2i = pd.Series(np.arange(len(perts))).groupby(perts).indices
        gc_s, mH_s, mL_s, ms_s = {k: [] for k in m_list}, {k: [] for k in m_list}, {k: [] for k in m_list}, []
        for in_q, in_d, in_r in split_specs:
            c_q, c_d, c_r = np.where(is_ctrl & in_q)[0], np.where(is_ctrl & in_d)[0], np.where(is_ctrl & in_r)[0]
            hvg = np.argsort(X[c_q].var(axis=0))[-N_HVG:]; hvg.sort()
            cqm, cdm, crm = X[c_q][:, hvg].mean(axis=0), X[c_d][:, hvg].mean(axis=0), X[c_r][:, hvg].mean(axis=0)
            elig = [(p, idx_p[in_q[idx_p]], idx_p[in_d[idx_p]], idx_p[in_r[idx_p]]) for p, idx_p in sorted(p2i.items()) if p != cval and len(idx_p[in_q[idx_p]]) >= 12 and len(idx_p[in_d[idx_p]]) >= n_H and len(idx_p[in_r[idx_p]]) >= n_H]
            M = len(elig); ms_s.append(M)
            Qt = torch.tensor(np.vstack([(X[rng.permutation(iq)[:12]][:, hvg].mean(axis=0) - cqm).astype(np.float32) for _, iq, _, _ in elig]), device=DEVICE)
            Dt = torch.tensor(np.stack([(X[rng.permutation(id_)[:n_H]][:, hvg] - cdm).astype(np.float32) for _, _, id_, _ in elig], axis=0), device=DEVICE)
            Rt = torch.tensor(np.stack([(X[rng.permutation(ir)[:n_H]][:, hvg] - crm).astype(np.float32) for _, _, _, ir in elig], axis=0), device=DEVICE)
            w_rH = pairwise_win_rate_ext_f64(Qt, Rt.mean(dim=1), "sq_l2").cpu().numpy()
            w_rL = np.zeros(M, dtype=np.float64)
            for _ in range(30):
                ri = torch.tensor(np.array([rng.choice(n_H, n_L, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
                GL = torch.gather(Rt, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
                w_rL += pairwise_win_rate_ext_f64(Qt, GL, "sq_l2").cpu().numpy() / 30.0
            for _rep in range(12):
                pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
                pA, pB = [], []
                GA = torch.empty((M, N_HVG), device=DEVICE); GB = torch.empty((M, N_HVG), device=DEVICE)
                vA = torch.empty(M, device=DEVICE, dtype=torch.float64); vB = torch.empty(M, device=DEVICE, dtype=torch.float64)
                GosA = torch.empty((M, N_HVG), device=DEVICE); GosB = torch.empty((M, N_HVG), device=DEVICE)
                for i in range(M):
                    pi = rng.permutation(n_H)
                    cA = Dt[i, pi[:n_H]] if ih[i] else Dt[i, pi[:n_L]]
                    cB = Dt[i, pi[:n_L]] if ih[i] else Dt[i, pi[:n_H]]
                    pA.append(cA); pB.append(cB)
                    GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0)
                    vA[i] = cA.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cA.shape[0])
                    vB[i] = cB.to(torch.float64).var(dim=0, unbiased=True).sum() / float(cB.shape[0])
                    GosA[i] = Dt[i, pi[:n_L]].mean(dim=0); GosB[i] = Dt[i, rng.permutation(n_H)[:n_L]].mean(dim=0)
                bs_o = mc_budget_ustat_ext_paired({"Q": Qt}, pA, n_L, 30, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t)
                ws = {
                    "raw": pairwise_win_rate_ext_f64(Qt, GA, "sq_l2").cpu().numpy(),
                    "raw_debiased": pairwise_win_rate_ext_f64(Qt, GA, "sq_l2_var_sub", var_diag=vA).cpu().numpy(),
                    "os12": pairwise_win_rate_ext_f64(Qt, GosA, "sq_l2").cpu().numpy(),
                    "bs_plugin": bs_o["sq_l2"]["Q"]["W"],
                    "bs_debiased": bs_o["sq_l2_bs_debiased"]["Q"]["W"],
                }
                _, _, g0 = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2")
                _, _, g1 = allocation_gap_ext_paired_f64(Qt, GA, GB, ih_t, "sq_l2_var_sub", var_A=vA, var_B=vB)
                _, _, g2 = allocation_gap_ext_paired_f64(Qt, GosA, GosB, ih_t, "sq_l2")
                gc_s["raw"].append(g0); gc_s["raw_debiased"].append(g1); gc_s["os12"].append(g2)
                gc_s["bs_plugin"].append(bs_o["sq_l2"]["Q"]["delta_alloc_cross_pp"])
                gc_s["bs_debiased"].append(bs_o["sq_l2_bs_debiased"]["Q"]["delta_alloc_cross_pp"])
                for k in m_list:
                    mH_s[k].append(float(((ws[k] - w_rH) ** 2).mean()))
                    mL_s[k].append(float(((ws[k] - w_rL) ** 2).mean()))
        out[sname] = {
            "M_mean": float(np.mean(ms_s)), "elapsed_sec": round(time.time() - t0, 2),
            "delta_alloc_cross_pp": {k: float(np.mean(v)) for k, v in gc_s.items()},
            "mse_vs_rH": {k: float(np.mean(v)) for k, v in mH_s.items()},
            "mse_vs_rL": {k: float(np.mean(v)) for k, v in mL_s.items()},
        }
        print(f"[TCBB TrackB {sname}] {out[sname]['elapsed_sec']}s | M={out[sname]['M_mean']:.0f} | Delta_cross: Raw={out[sname]['delta_alloc_cross_pp']['raw']:+.2f}, RawDeb={out[sname]['delta_alloc_cross_pp']['raw_debiased']:+.2f}, Plug={out[sname]['delta_alloc_cross_pp']['bs_plugin']:+.2f}, BSDeb={out[sname]['delta_alloc_cross_pp']['bs_debiased']:+.2f}", flush=True)
    return out


def main():
    t_all = time.time()
    out_path = sys.argv[1]
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    with open(ALIGN_PATH) as f:
        align_info = json.load(f)
    ceg_set = set(pd.read_csv(CEG_PATH, sep="\t")["GENE"].astype(str))
    neg_set = set(pd.read_csv(NEG_PATH, sep="\t")["GENE"].astype(str))

    out = {"experiment": f"tcbb_factorial_{part}", "device": str(DEVICE)}
    if part in ("all", "trackc"):
        trackc = {cl: eval_trackc_factorial_cell_line(cl, align_info) for cl in CELL_LINES}
        trackc_agg = {}
        for sname in ["10_predictors", "11_predictors", "6_active", "7_active"]:
            trackc_agg[sname] = {}
            for rname in ["vs_ref48_plugin", "vs_ref48_debiased", "vs_ref12_plugin", "vs_ref12_debiased"]:
                trackc_agg[sname][rname] = {}
                for e in ["raw", "raw_debiased", "os12", "bs_plugin", "bs_debiased", "emp_bayes"]:
                    rows = [trackc[cl]["sets"][sname][rname]["estimators"][e] for cl in CELL_LINES]
                    trackc_agg[sname][rname][e] = {
                        "mean_tau": float(np.mean([r["tau_obs"] for r in rows])),
                        "mean_rev": float(np.mean([r["rev_mean"] for r in rows])),
                        "mean_q90": float(np.mean([r["rev_q90"] for r in rows])),
                        "mean_top1_rep": float(np.mean([r["top1_hit_rep_rate"] for r in rows])),
                        "mean_top1_score": float(np.mean([r["top1_hit_mean_score"] for r in rows])),
                        "mean_top3_jaccard": float(np.mean([r["top3_jaccard_rep"] for r in rows])),
                        "mean_state_mse": float(np.mean([r["state_mse"] for r in rows])),
                        "mean_all_model_mse": float(np.mean([r["all_model_mse"] for r in rows])),
                    }
                revs_80 = {
                    e: np.concatenate([trackc[cl]["sets"][sname][rname]["estimators"][e]["rev_per_rep"] for cl in CELL_LINES])
                    for e in ["raw", "raw_debiased", "bs_plugin", "bs_debiased"]
                }
                trackc_agg[sname][rname]["pooled_80rep_paired_rev_contrasts"] = {
                    "deb_minus_raw": paired_diff_stats(revs_80["bs_debiased"], revs_80["raw"], seed=11),
                    "deb_minus_raw_deb": paired_diff_stats(revs_80["bs_debiased"], revs_80["raw_debiased"], seed=12),
                    "deb_minus_plug": paired_diff_stats(revs_80["bs_debiased"], revs_80["bs_plugin"], seed=13),
                    "raw_deb_minus_raw": paired_diff_stats(revs_80["raw_debiased"], revs_80["raw"], seed=14),
                }
        out["track_c_4line_agg"] = trackc_agg
        out["track_c_per_line"] = trackc

    if part in ("all", "trackab"):
        out["track_a_factorial_ols_k100"] = eval_track_a_factorial_and_ols_k100(ceg_set, neg_set)
        out["track_b_factorial"] = eval_track_b_factorial()

    out["total_elapsed_sec"] = round(time.time() - t_all, 2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ALL TCBB {part.upper()} DONE] {out['total_elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
