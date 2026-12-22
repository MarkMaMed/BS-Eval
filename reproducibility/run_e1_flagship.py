#!/usr/bin/env python3
"""
BS-Eval Benchmark Runner: e1_bs_eval_flagship (modes: subset | full_ab | full_c)
Full evaluation pipeline across Tracks A, B, and C:
  Track A (4 Genome-Scale CRISPRi Screens: K562, RPE1, HepG2, Jurkat):
    - Strictly GEM-group-disjoint (isna==0, chained i1<i2<i3<n_gems, all 6 pairwise empty asserts),
      out-of-sample HVG (g_feat controls), doubly-disjoint sys_cent.
    - BS-PlugIn & BS-Debiased (L11) with exact cross-group 2*(M-1)/M scaling, strictly per-rep MSE vs
      both b=16 and b=48 disjoint references, and explicitly recorded algorithmic MC variance s_K^2/K.
    - HC3-robust confounder OLS (non-degeneracy rank guards) comparing raw vs BS-Debiased log(n) bias,
      plus CEGv2 vs NEGv1 MNAR coverage profiles across b in {8,12,16,24,32,48,64,128,400}.
    - Exact 0-tolerance finite-pool Cantelli audit (Theorem 4a-b) with top-level tightness & Q1-Q4 strata.
    - Cost-accounted allocation (Theorem 4c, Prop 4.1, Cor 4.1): Natural_Pooled, Uniform_Raw,
      Uniform_Debiased, KKT_DualRole_Debiased (exact unbiased tr(Sigma^2) U-stat), Oracle_KKT_Debiased,
      and strictly zero-pilot-reuse DisjointFresh (n_min=4) with paired bootstrap 95% CIs.
    - Equal-control disjoint-truth K-fold DEG risk (Theorem 5a-c, Prop 5.1) with BOTH n_c=32 and
      equal-total-control n_c=128 shared-control audits + exact I_+ Theorem 5(c) A_sel = A_mag + A_flip.
  Track B (4 Biological Donor / Replicate / Context Screens):
    - OP3 PBMC T cells: global-indexed 6 human-donor permutations (runtime donor/pert/empty asserts),
      true donor_ICC & DEFF@36, AND Proposition 2b Bias-Variance Phase Transition across BOTH
      (i) skewed per-donor cell count m_D2 in {3, 6, 9, 12} (pool=24, b=6) and (ii) cross-target donor-count imbalance
      (C_u=1 [24 D1] vs C_u=2 [12 D1 + 12 D2] at equal total cells n=24), with strictly disjoint D/R DMSO controls!
    - Srivatsan20 MCF7: BOTH biological replicate directions (D replicate-disjoint from cell-disjoint {Q,R}).
    - Norman19 CRISPRa (3-way GEM-group disjoint) & Frangieh21 Melanoma (3-way microenvironment disjoint),
      all with exact cross-group 2*(M-1)/M bs_G_alloc_pp scaling.
  Track C (4 Official Arc STATE Cell Lines x 10 Independently Trained Real Models):
    - Strict var_names, training_manifest.json, >=500 disjoint controls, and outside-loop common galleries.
    - Strictly per-rep MSE accumulation (zero Jensen error!), explicit alg_var_macro, per-realization
      reversal distribution across 20 reps, Holm-Bonferroni adjusted paired p-values & MCS summary.
    - Real trained-model Top-20 DEG cross-fitted evaluation (STATE_Official, CrossLine_Ridge,
      CPA_Disentangled_AE, Energy_SetNN) with exact Theorem 5(c) I_+ Winner's Curse decomposition.
    - Dual-Budget Distributional Energy Distance R_{48,12} with exact paired-swap pi=rng.permutation(48).
"""
import os, sys, json, time, math
import numpy as np
import pandas as pd
import torch
import anndata as ad
import statsmodels.api as sm
from scipy.stats import spearmanr

from bs_eval_common import (
    seed_everything, normalize_log1p_cp10k_cellwise, pairwise_win_rate_f64,
    allocation_gap_paired_f64, compare_models_paired_unrounded
)
from bs_eval_methods import (
    mc_budget_ustat_single_predictor, mc_budget_ustat_paired_models,
    fast_energy_distance_matrix_equal_size, win_rate_from_dist_matrix,
    run_matched_law_cantelli_audit, solve_convex_kkt_waterfilling
)
from test_invariances import run_all_tests, theorem5c_Iplus_decomp, unbiased_tr_sigma2_ustat

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_ROOT = os.environ.get("BS_EVAL_DATA_ROOT", "./data")
RAW_DIR = os.environ.get("BS_EVAL_RAW_DIR", os.path.join(DATA_ROOT, "replogle_raw"))
PB_DIR = os.environ.get("BS_EVAL_PB_DIR", os.path.join(DATA_ROOT, "perturbench"))
STATE_DIR = os.environ.get("BS_EVAL_STATE_DIR", os.path.join(DATA_ROOT, "state_models"))
PRED_DIR = os.environ.get("BS_EVAL_PRED_DIR", os.path.join(DATA_ROOT, "trained_models"))
CEG_PATH = os.environ.get("BS_EVAL_CEG_PATH", os.path.join(DATA_ROOT, "essentiality", "CEGv2.txt"))
NEG_PATH = os.environ.get("BS_EVAL_NEG_PATH", os.path.join(DATA_ROOT, "essentiality", "NEGv1.txt"))
N_HVG = 2000


def _ensure_log1p_norm(X):
    X = np.asarray(X, dtype=np.float32)
    sample = X[: min(200, len(X)), : min(200, X.shape[1])]
    nz = sample[sample > 0]
    if len(nz) > 0 and np.allclose(nz, np.round(nz)) and float(nz.max()) > 20.0:
        return normalize_log1p_cp10k_cellwise(X)
    return X


def paired_boot_ci(diff_arr, n_boot=1000, seed=42):
    a = np.asarray(diff_arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    boots = np.array([a[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return {"mean": float(a.mean()), "ci95_lo": float(np.percentile(boots, 2.5)), "ci95_hi": float(np.percentile(boots, 97.5))}


def holm_bonferroni_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def run_hc3_confounder_ols(bias_pp, nat_n, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l):
    cols = {
        "log_n": np.log(np.asarray(nat_n, dtype=np.float64)),
        "eff_norm": np.asarray(eff_n, dtype=np.float64),
        "tr_Sigma": np.asarray(tr_s, dtype=np.float64),
        "log_umi": np.asarray(umi_l, dtype=np.float64),
        "mito": np.asarray(mito_l, dtype=np.float64),
    }
    if 3 <= sum(ceg_f) <= len(ceg_f) - 3:
        cols["CEGv2"] = np.asarray(ceg_f, dtype=np.float64)
    if 3 <= sum(neg_f) <= len(neg_f) - 3:
        # Guard against exact collinearity CEGv2 + NEGv1 == 1
        if "CEGv2" not in cols or not np.all((np.array(ceg_f) + np.array(neg_f)) == 1):
            cols["NEGv1"] = np.asarray(neg_f, dtype=np.float64)
    X_df = pd.DataFrame(cols)
    X_mat = sm.add_constant(X_df)
    assert np.linalg.matrix_rank(X_mat.values) == X_mat.shape[1], "Rank-deficient OLS design!"
    fit = sm.OLS(np.asarray(bias_pp, dtype=np.float64), X_mat).fit(cov_type="HC3")
    return {
        "n_CEGv2": int(sum(ceg_f)), "n_NEGv1": int(sum(neg_f)),
        "beta_log_n_pp": float(fit.params["log_n"]), "p_log_n_hc3": float(fit.pvalues["log_n"]),
        "beta_CEGv2_pp": float(fit.params["CEGv2"]) if "CEGv2" in fit.params else None,
        "p_CEGv2_hc3": float(fit.pvalues["CEGv2"]) if "CEGv2" in fit.pvalues else None,
        "beta_NEGv1_pp": float(fit.params["NEGv1"]) if "NEGv1" in fit.params else None,
        "p_NEGv1_hc3": float(fit.pvalues["NEGv1"]) if "NEGv1" in fit.pvalues else None,
        "r2": float(fit.rsquared),
    }


def run_alloc_suite(Q_t, D_pools_t, R_ref_t, nat_counts, ceg_flags, n_bar=24, n_pilot=8, n_reps=16, seed=42):
    rng = np.random.default_rng(seed)
    M, N_pool, G = D_pools_t.shape
    dev = Q_t.device
    B_total = M * n_bar
    B_fresh = M * (n_bar - n_pilot)

    nat_w = np.asarray(nat_counts, dtype=np.float64)
    nat_cont = nat_w / nat_w.sum() * B_total
    n_nat = np.clip(np.floor(nat_cont).astype(int), 4, N_pool)
    while n_nat.sum() < B_total:
        cand = np.where(n_nat < N_pool)[0]
        n_nat[cand[np.argmax(nat_cont[cand] - n_nat[cand])]] += 1
    while n_nat.sum() > B_total:
        cand = np.where(n_nat > 4)[0]
        n_nat[cand[np.argmin(nat_cont[cand] - n_nat[cand])]] -= 1
    assert int(n_nat.sum()) == B_total

    q1_mask = (nat_w <= np.percentile(nat_w, 25))
    ceg_mask = (np.asarray(ceg_flags) == 1)

    G_ref = R_ref_t.mean(dim=1)
    v_ref = R_ref_t.var(dim=1, unbiased=True).sum(dim=1) / float(R_ref_t.shape[1])
    ref_w_deb = pairwise_win_rate_f64(Q_t, G_ref, "sq_l2_var_sub", var_diag=v_ref).cpu().numpy()

    Q64 = Q_t.to(torch.float64)
    D_ref = torch.cdist(Q64, G_ref.to(torch.float64), p=2.0).pow(2) - v_ref.to(torch.float64).unsqueeze(0)
    gaps_ref = D_ref - D_ref.diag().unsqueeze(1)
    gaps_ref.fill_diagonal_(-1.0)
    pos_ref = (gaps_ref > 1e-9)
    pos_vals_ref = gaps_ref[pos_ref]
    g_floor_ref = float(torch.median(pos_vals_ref).item() * 0.25 + 1e-3) if pos_vals_ref.numel() > 0 else 1e-3
    inv_g2_ref = torch.where(pos_ref, 1.0 / (torch.clamp(gaps_ref, min=g_floor_ref) ** 2), torch.zeros_like(gaps_ref))
    tr_s2_ref = np.array([unbiased_tr_sigma2_ustat(R_ref_t[i]) for i in range(M)])
    ell_oracle = 4
    omega_oracle = np.zeros(M, dtype=np.float64)
    for u in range(M):
        Xc = R_ref_t[u].to(torch.float64) - G_ref[u].to(torch.float64).unsqueeze(0)
        # Strictly positive-margin E_+ pairs only (Theorem 4(c)(ii)-(iv))!
        row_g = torch.where(pos_ref[u], gaps_ref[u], torch.full_like(gaps_ref[u], 1e9))
        col_g = torch.where(pos_ref[:, u], gaps_ref[:, u], torch.full_like(gaps_ref[:, u], 1e9))
        nn_row = torch.topk(row_g, k=min(5, M), largest=False).indices
        nn_col = torch.topk(col_g, k=min(5, M), largest=False).indices
        a_self = float(((Xc @ (Q64[u] - G_ref[u].to(torch.float64))) ** 2).sum().item()) / float(R_ref_t.shape[1] - 1)
        row_t = float((4.0 * a_self + 2.0 * tr_s2_ref[u] / float(ell_oracle - 1)) * inv_g2_ref[u, nn_row].sum().item())
        a_col = ((Xc @ (Q64[nn_col] - G_ref[u].to(torch.float64).unsqueeze(0)).T) ** 2).sum(dim=0) / float(R_ref_t.shape[1] - 1)
        col_t = float(((4.0 * a_col + 2.0 * tr_s2_ref[u] / float(ell_oracle - 1)) * inv_g2_ref[nn_col, u]).sum().item())
        omega_oracle[u] = max(row_t + col_t, 1e-12)
    n_oracle = solve_convex_kkt_waterfilling(omega_oracle, B_total, n_min=4, n_max_arr=np.full(M, N_pool))
    n_oracle_fresh = solve_convex_kkt_waterfilling(omega_oracle, B_fresh, n_min=4, n_max_arr=np.full(M, N_pool - n_pilot))

    policies = [
        "Natural_Pooled_Raw", "Uniform_Raw", "Uniform_Debiased",
        "KKT_DualRole_Debiased", "Oracle_KKT_Debiased",
        "DisjointFresh_Uniform_Debiased", "DisjointFresh_KKT_Debiased", "DisjointFresh_Oracle_Debiased",
    ]
    acc_all = {p: [] for p in policies}
    acc_q1 = {p: [] for p in policies}
    acc_ceg = {p: [] for p in policies}
    mse_all = {p: [] for p in policies}

    for _ in range(n_reps):
        perms = [rng.permutation(N_pool) for _ in range(M)]
        G_p = torch.empty((M, G), device=dev, dtype=torch.float64)
        tr_sig = np.empty(M, dtype=np.float64)
        tr_sig2 = np.empty(M, dtype=np.float64)
        Xc_list = []
        for i in range(M):
            sub_p = D_pools_t[i, perms[i][:n_pilot]].to(torch.float64)
            G_p[i] = sub_p.mean(dim=0)
            Xc = sub_p - G_p[i].unsqueeze(0)
            Xc_list.append(Xc)
            tr_sig[i] = max(float((Xc * Xc).sum().item()) / float(n_pilot - 1), 1e-6)
            tr_sig2[i] = unbiased_tr_sigma2_ustat(sub_p)

        D_p = torch.cdist(Q64, G_p, p=2.0).pow(2) - torch.tensor(tr_sig / n_pilot, device=dev).unsqueeze(0)
        gaps_p = D_p - D_p.diag().unsqueeze(1)
        gaps_p.fill_diagonal_(-1.0)
        pos_p = (gaps_p > 1e-9)
        pos_vals_p = gaps_p[pos_p]
        g_floor = float(torch.median(pos_vals_p).item() * 0.25 + 1e-3) if pos_vals_p.numel() > 0 else 1e-3
        inv_g2_p = torch.where(pos_p, 1.0 / (torch.clamp(gaps_p, min=g_floor) ** 2), torch.zeros_like(gaps_p))

        omega_kkt = np.zeros(M, dtype=np.float64)
        for u in range(M):
            Xc = Xc_list[u]
            row_g = torch.where(pos_p[u], gaps_p[u], torch.full_like(gaps_p[u], 1e9))
            col_g = torch.where(pos_p[:, u], gaps_p[:, u], torch.full_like(gaps_p[:, u], 1e9))
            nn_row = torch.topk(row_g, k=min(5, M), largest=False).indices
            nn_col = torch.topk(col_g, k=min(5, M), largest=False).indices
            a_self = float(((Xc @ (Q64[u] - G_p[u])) ** 2).sum().item()) / float(n_pilot - 1)
            row_t = float((4.0 * a_self + 2.0 * tr_sig2[u] / max(n_pilot - 1, 1)) * inv_g2_p[u, nn_row].sum().item())
            a_col = ((Xc @ (Q64[nn_col] - G_p[u].unsqueeze(0)).T) ** 2).sum(dim=0) / float(n_pilot - 1)
            col_t = float(((4.0 * a_col + 2.0 * tr_sig2[u] / max(n_pilot - 1, 1)) * inv_g2_p[nn_col, u]).sum().item())
            omega_kkt[u] = max(row_t + col_t, 1e-12)
        omega_kkt = 0.5 * omega_kkt + 0.5 * float(np.median(omega_kkt))

        n_kkt = solve_convex_kkt_waterfilling(omega_kkt, B_total, n_min=n_pilot, n_max_arr=np.full(M, N_pool))
        n_unif = np.full(M, n_bar, dtype=int)
        n_unif_fresh = np.full(M, n_bar - n_pilot, dtype=int)
        n_kkt_fresh = solve_convex_kkt_waterfilling(omega_kkt, B_fresh, n_min=4, n_max_arr=np.full(M, N_pool - n_pilot))

        def eval_alloc(n_vec, debiased=False, start_offset=0):
            G_a = torch.empty((M, G), device=dev, dtype=torch.float32)
            v_a = torch.empty(M, device=dev, dtype=torch.float32)
            for i in range(M):
                ni = int(n_vec[i])
                sub = D_pools_t[i, perms[i][start_offset : start_offset + ni]]
                G_a[i] = sub.mean(dim=0)
                v_a[i] = sub.var(dim=0, unbiased=True).sum() / float(sub.shape[0])
            if debiased:
                return pairwise_win_rate_f64(Q_t, G_a, "sq_l2_var_sub", var_diag=v_a).cpu().numpy()
            return pairwise_win_rate_f64(Q_t, G_a, "sq_l2").cpu().numpy()

        res_map = {
            "Natural_Pooled_Raw": eval_alloc(n_nat, False, 0),
            "Uniform_Raw": eval_alloc(n_unif, False, 0),
            "Uniform_Debiased": eval_alloc(n_unif, True, 0),
            "KKT_DualRole_Debiased": eval_alloc(n_kkt, True, 0),
            "Oracle_KKT_Debiased": eval_alloc(n_oracle, True, 0),
            "DisjointFresh_Uniform_Debiased": eval_alloc(n_unif_fresh, True, n_pilot),
            "DisjointFresh_KKT_Debiased": eval_alloc(n_kkt_fresh, True, n_pilot),
            "DisjointFresh_Oracle_Debiased": eval_alloc(n_oracle_fresh, True, n_pilot),
        }
        for p, w in res_map.items():
            acc_all[p].append(float(w.mean()))
            acc_q1[p].append(float(w[q1_mask].mean()))
            if ceg_mask.sum() > 0:
                acc_ceg[p].append(float(w[ceg_mask].mean()))
            mse_all[p].append(float(((w - ref_w_deb) ** 2).mean()))

    summary = {
        p: {
            "overall_win_rate": float(np.mean(acc_all[p])),
            "q1_low_count_win_rate": float(np.mean(acc_q1[p])),
            "cegv2_essential_win_rate": float(np.mean(acc_ceg[p])) if acc_ceg[p] else None,
            "mse_vs_bal_ref_deb": float(np.mean(mse_all[p])),
        }
        for p in policies
    }
    cis = {
        "UniformDeb_minus_Natural_Q1": paired_boot_ci(np.array(acc_q1["Uniform_Debiased"]) - np.array(acc_q1["Natural_Pooled_Raw"]), seed=seed),
        "DisjointFresh_KKT_minus_Uniform_All": paired_boot_ci(np.array(acc_all["DisjointFresh_KKT_Debiased"]) - np.array(acc_all["DisjointFresh_Uniform_Debiased"]), seed=seed + 1),
        "KKT_minus_Uniform_Pooled_All": paired_boot_ci(np.array(acc_all["KKT_DualRole_Debiased"]) - np.array(acc_all["Uniform_Debiased"]), seed=seed + 2),
    }
    return {"B_total": B_total, "n_bar": n_bar, "n_pilot": n_pilot, "policies": summary, "paired_cis": cis}


def run_deg_suite(D_pure_np, R_raw_np, ctrl_r_pool, K_folds=4, seed=42):
    rng = np.random.default_rng(seed)
    M, N, G = D_pure_np.shape
    n_c_fold = 32
    assert len(ctrl_r_pool) >= K_folds * n_c_fold + 200
    n_trials = 30
    n_score_per_fold = max(4, (N // 2) // K_folds)
    n_score_total = n_score_per_fold * K_folds
    # Stratified 80-target selection across full natural-count range (not just lowest 80!)
    aud_idx = np.linspace(0, M - 1, min(80, M)).round().astype(int)

    errs = {k: [] for k in ["naive_plugin", "split2_indep_ctrl", "kfold_indep_ctrl", "kfold_shared32_ctrl", "kfold_shared128_eq_budget_ctrl"]}
    sh32_e, sh32_t, sh128_e, sh128_t = [], [], [], []
    D_cat, E_cat = [], []

    for _ in range(n_trials):
        c_idx = rng.choice(len(ctrl_r_pool), size=K_folds * n_c_fold + 200, replace=False)
        c_folds = [ctrl_r_pool[c_idx[k * n_c_fold : (k + 1) * n_c_fold]].mean(axis=0) for k in range(K_folds)]
        c_sh32 = ctrl_r_pool[c_idx[:n_c_fold]].mean(axis=0)
        c_sh128 = ctrl_r_pool[c_idx[: K_folds * n_c_fold]].mean(axis=0)
        c_truth = ctrl_r_pool[c_idx[K_folds * n_c_fold :]]
        c_true_m = c_truth.mean(axis=0)
        c_var32 = ctrl_r_pool.var(axis=0, ddof=1) / float(n_c_fold)
        c_var128 = ctrl_r_pool.var(axis=0, ddof=1) / float(K_folds * n_c_fold)

        for i in aud_idx:
            d_m = D_pure_np[i, :16].mean(axis=0)
            top20 = np.argsort(np.abs(d_m))[-20:]
            d_sel = d_m[top20].astype(np.float64)
            mu_hat = 0.5 * d_sel

            perm = rng.permutation(N)
            s_idx, t_idx = perm[:n_score_total], perm[n_score_total:]
            mu_true = (R_raw_np[i, t_idx][:, top20].mean(axis=0) - c_true_m[top20]).astype(np.float64)
            v_tp = float(R_raw_np[i, t_idx][:, top20].var(axis=0, ddof=1).sum() / float(len(t_idx)))
            v_tc = float(c_truth[:, top20].var(axis=0, ddof=1).sum() / float(len(c_truth)))
            true_risk = float(((mu_hat - mu_true) ** 2).sum() - v_tp - v_tc)
            D_cat.append(d_sel); E_cat.append(mu_true)

            f_in, f_32, f_128 = [], [], []
            for k in range(K_folds):
                fk = R_raw_np[i, s_idx[k * n_score_per_fold : (k + 1) * n_score_per_fold]][:, top20].mean(axis=0).astype(np.float64)
                f_in.append(fk - c_folds[k][top20])
                f_32.append(fk - c_sh32[top20])
                f_128.append(fk - c_sh128[top20])

            r_naive = float(((mu_hat - np.mean(f_in, axis=0)) ** 2).sum())
            A2, B2 = 0.5 * (f_in[0] + f_in[1]), 0.5 * (f_in[2] + f_in[3])
            r_s2 = float(((mu_hat - A2) * (mu_hat - B2)).sum())
            r_kf = sum(float(((mu_hat - f_in[a]) * (mu_hat - f_in[b_])).sum()) for a in range(K_folds) for b_ in range(a + 1, K_folds)) / (K_folds * (K_folds - 1) / 2.0)
            r_32 = sum(float(((mu_hat - f_32[a]) * (mu_hat - f_32[b_])).sum()) for a in range(K_folds) for b_ in range(a + 1, K_folds)) / (K_folds * (K_folds - 1) / 2.0)
            r_128 = sum(float(((mu_hat - f_128[a]) * (mu_hat - f_128[b_])).sum()) for a in range(K_folds) for b_ in range(a + 1, K_folds)) / (K_folds * (K_folds - 1) / 2.0)

            errs["naive_plugin"].append(r_naive - true_risk)
            errs["split2_indep_ctrl"].append(r_s2 - true_risk)
            errs["kfold_indep_ctrl"].append(r_kf - true_risk)
            errs["kfold_shared32_ctrl"].append(r_32 - true_risk)
            errs["kfold_shared128_eq_budget_ctrl"].append(r_128 - true_risk)
            sh32_e.append(r_32 - r_kf); sh32_t.append(float(c_var32[top20].sum()))
            sh128_e.append(r_128 - r_kf); sh128_t.append(float(c_var128[top20].sum()))

    a_sel, a_mag, a_flip = theorem5c_Iplus_decomp(np.concatenate(D_cat), np.concatenate(E_cat))
    assert abs(a_sel - (a_mag + a_flip)) < 1e-12
    def st(v):
        a = np.asarray(v, dtype=np.float64)
        return {"mean_bias": float(a.mean()), "mse": float((a * a).mean()), "rmse": float(np.sqrt((a * a).mean()))}
    return {
        "K_folds": K_folds, "n_c_fold": n_c_fold, "n_score_total": n_score_total, "n_truth_disjoint": N - n_score_total,
        **{k: st(v) for k, v in errs.items()},
        "shared32_excess_bias_emp": float(np.mean(sh32_e)), "shared32_excess_bias_theory": float(np.mean(sh32_t)),
        "shared128_excess_bias_emp": float(np.mean(sh128_e)), "shared128_excess_bias_theory": float(np.mean(sh128_t)),
        "winners_curse_thm5c_Iplus": {"A_sel": a_sel, "A_mag": a_mag, "A_flip": a_flip, "identity_err": abs(a_sel - (a_mag + a_flip))},
    }


def eval_track_a_screen(cl, ceg_set, neg_set, seeds):
    t0 = time.time()
    raw = ad.read_h5ad(f"{RAW_DIR}/{cl}.h5ad")
    assert int(raw.obs["gem_group"].isna().sum()) == 0
    X_raw = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    X_norm = normalize_log1p_cp10k_cellwise(X_raw)
    del X_raw

    genes = np.array([str(g) for g in raw.obs["gene"].values])
    gems = np.array([str(g) for g in raw.obs["gem_group"].values])
    uniq_gems = sorted(list(set(gems)))
    n_gems = len(uniq_gems)
    p2i = pd.Series(np.arange(len(genes))).groupby(genes).indices
    umi_all = np.asarray(raw.obs["UMI_count"].values, dtype=np.float64)
    mito_all = np.asarray(raw.obs["mitopercent"].values, dtype=np.float64)

    # Full-screen MNAR coverage curve across b in {8,12,16,24,32,48,64,128,400}
    all_perts = sorted([p for p in p2i if p != "non-targeting"])
    cnts = np.array([len(p2i[p]) for p in all_perts])
    is_ceg_all = np.array([p in ceg_set for p in all_perts])
    is_neg_all = np.array([p in neg_set for p in all_perts])
    mnar_curve = {}
    for b_c in [8, 12, 16, 24, 32, 48, 64, 128, 400]:
        mnar_curve[f"b{b_c}"] = {
            "overall_retained_frac": float((cnts >= b_c).mean()),
            "cegv2_retained_frac": float((cnts[is_ceg_all] >= b_c).mean()) if is_ceg_all.sum() > 0 else None,
            "negv1_retained_frac": float((cnts[is_neg_all] >= b_c).mean()) if is_neg_all.sum() > 0 else None,
        }

    parts = []
    for p_seed in seeds:
        seed_everything(p_seed)
        rng = np.random.default_rng(p_seed)
        gp = list(rng.permutation(uniq_gems))
        i1 = max(2, int(0.18 * n_gems)); i2 = max(i1 + 2, int(0.38 * n_gems)); i3 = max(i2 + 2, int(0.69 * n_gems))
        assert 0 < i1 < i2 < i3 < n_gems
        g_f, g_q, g_d, g_r = set(gp[:i1]), set(gp[i1:i2]), set(gp[i2:i3]), set(gp[i3:])
        assert len(g_f & g_q) == 0 and len(g_f & g_d) == 0 and len(g_f & g_r) == 0
        assert len(g_q & g_d) == 0 and len(g_q & g_r) == 0 and len(g_d & g_r) == 0
        in_f, in_q, in_d, in_r = np.isin(gems, list(g_f)), np.isin(gems, list(g_q)), np.isin(gems, list(g_d)), np.isin(gems, list(g_r))
        is_c = (genes == "non-targeting")
        cf, cq, cd, cr = np.where(is_c & in_f)[0], np.where(is_c & in_q)[0], np.where(is_c & in_d)[0], np.where(is_c & in_r)[0]

        hvg = np.argsort(X_norm[cf].var(axis=0))[-N_HVG:]; hvg.sort()
        cqm, cdm, crm, cfm = X_norm[cq][:, hvg].mean(axis=0), X_norm[cd][:, hvg].mean(axis=0), X_norm[cr][:, hvg].mean(axis=0), X_norm[cf][:, hvg].mean(axis=0)

        elig, non_el = [], []
        for p, idx_p in sorted(p2i.items()):
            if p == "non-targeting": continue
            iq, id_, ir = idx_p[in_q[idx_p]], idx_p[in_d[idx_p]], idx_p[in_r[idx_p]]
            if len(iq) >= 16 and len(id_) >= 48 and len(ir) >= 48:
                elig.append((p, iq, id_, ir, len(id_)))
            elif len(idx_p) >= 20:
                if_ = idx_p[in_f[idx_p]]
                if len(if_) >= 8: non_el.append((p, if_))
        elig.sort(key=lambda x: x[4])
        M = min(220, len(elig))
        elig_sel = [elig[i] for i in np.linspace(0, len(elig) - 1, M).round().astype(int)]
        sys_cent = np.mean([X_norm[if_][:, hvg].mean(axis=0) - cfm for _, if_ in non_el], axis=0).astype(np.float32)

        Q_l, D_l, R_l, R_raw_l, D_full_t, G_nat_l = [], [], [], [], [], []
        nat_n, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l = [], [], [], [], [], [], []
        for p, iq, id_, ir, _ in elig_sel:
            iq_p, id_p, ir_p = rng.permutation(iq), rng.permutation(id_), rng.permutation(ir)
            Q_l.append((X_norm[iq_p[:16]][:, hvg].mean(axis=0) - cqm - sys_cent).astype(np.float32))
            d_all = (X_norm[id_p][:, hvg] - cdm - sys_cent).astype(np.float32)
            r_all = (X_norm[ir_p[:48]][:, hvg] - crm - sys_cent).astype(np.float32)
            D_l.append(d_all[:48]); R_l.append(r_all)
            D_full_t.append(torch.tensor(d_all, device=DEVICE))
            G_nat_l.append(d_all.mean(axis=0))
            R_raw_l.append(X_norm[ir_p[:48]][:, hvg].astype(np.float32))
            nat_n.append(int(len(id_)))
            ceg_f.append(1 if p in ceg_set else 0); neg_f.append(1 if p in neg_set else 0)
            eff_n.append(float(np.linalg.norm(r_all.mean(axis=0))))
            tr_s.append(float(r_all.var(axis=0, ddof=1).sum()))
            umi_l.append(float(np.log1p(umi_all[id_p].mean()))); mito_l.append(float(mito_all[id_p].mean()))

        Q_t = torch.tensor(np.vstack(Q_l), device=DEVICE)
        D_t = torch.tensor(np.stack(D_l, axis=0), device=DEVICE)
        R_t = torch.tensor(np.stack(R_l, axis=0), device=DEVICE)
        G_nat_t = torch.tensor(np.vstack(G_nat_l), device=DEVICE)

        ref_b16 = {m: torch.zeros(M, device=DEVICE, dtype=torch.float64) for m in ["sq_l2", "cosine", "l1"]}
        for _ in range(30):
            ri = torch.tensor(np.array([rng.choice(48, 16, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
            G16 = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
            for m in ["sq_l2", "cosine", "l1"]:
                ref_b16[m] += pairwise_win_rate_f64(Q_t, G16, m) / 30.0
        ref_b48 = {m: pairwise_win_rate_f64(Q_t, R_t.mean(dim=1), m) for m in ["sq_l2", "cosine", "l1"]}

        # Confounder OLS: Natural Raw vs BS-Debiased (b=32) on natural discovery pools!
        w_nat_raw = pairwise_win_rate_f64(Q_t, G_nat_t, "sq_l2").cpu().numpy()
        w_nat_deb, _, _ = mc_budget_ustat_single_predictor(Q_t, D_full_t, 32, 25, "sq_l2", rng, debiased_sq_l2=True)
        w_ref48_np = ref_b48["sq_l2"].cpu().numpy()
        ols_raw = run_hc3_confounder_ols((w_nat_raw - w_ref48_np) * 100.0, nat_n, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l)
        ols_deb = run_hc3_confounder_ols((w_nat_deb.cpu().numpy() - w_ref48_np) * 100.0, nat_n, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l)

        cross_scale = 2.0 * (M - 1) / float(M)
        raw_gaps = {m: [] for m in ["sq_l2", "cosine", "l1"]}
        bs_gaps = {m: [] for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
        alg_vars = {m: [] for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
        r16 = {m: {"raw": [], "os16": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}
        r48 = {m: {"raw": [], "os16": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}
        r16["sq_l2"]["var_sub"] = []; r16["sq_l2"]["bs_debiased"] = []
        r48["sq_l2"]["var_sub"] = []; r48["sq_l2"]["bs_debiased"] = []

        for _ in range(12):
            pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True
            ih_t = torch.tensor(ih, device=DEVICE)
            pA, pB = [], []
            GA = torch.empty((M, N_HVG), device=DEVICE, dtype=torch.float32)
            GB = torch.empty((M, N_HVG), device=DEVICE, dtype=torch.float32)
            Gos = torch.empty((M, N_HVG), device=DEVICE, dtype=torch.float32)
            vA = torch.empty(M, device=DEVICE, dtype=torch.float32)
            for i in range(M):
                pi = rng.permutation(48)
                cA = D_t[i, pi[:48]] if ih[i] else D_t[i, pi[:16]]
                cB = D_t[i, pi[:16]] if ih[i] else D_t[i, pi[:48]]
                pA.append(cA); pB.append(cB)
                GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0); Gos[i] = D_t[i, pi[:16]].mean(dim=0)
                vA[i] = cA.var(dim=0, unbiased=True).sum() / float(cA.shape[0])
            for m in ["sq_l2", "cosine", "l1"]:
                _, _, g_raw = allocation_gap_paired_f64(Q_t, GA, GB, ih_t, m)
                raw_gaps[m].append(g_raw)
                w_raw = pairwise_win_rate_f64(Q_t, GA, m)
                w_os = pairwise_win_rate_f64(Q_t, Gos, m)
                wA, _, avA = mc_budget_ustat_single_predictor(Q_t, pA, 16, 30, m, rng, debiased_sq_l2=False)
                wB, _, _ = mc_budget_ustat_single_predictor(Q_t, pB, 16, 30, m, rng, debiased_sq_l2=False)
                alg_vars[m].append(avA)
                bs_gaps[m].append(0.5 * (float((wA[ih] - wB[ih]).mean().item()) + float((wB[~ih] - wA[~ih]).mean().item())) * 100.0 * cross_scale)
                r16[m]["raw"].append(float(((w_raw - ref_b16[m]) ** 2).mean().item()))
                r16[m]["os16"].append(float(((w_os - ref_b16[m]) ** 2).mean().item()))
                r16[m]["bs_plugin"].append(float(((wA - ref_b16[m]) ** 2).mean().item()))
                r48[m]["raw"].append(float(((w_raw - ref_b48[m]) ** 2).mean().item()))
                r48[m]["os16"].append(float(((w_os - ref_b48[m]) ** 2).mean().item()))
                r48[m]["bs_plugin"].append(float(((wA - ref_b48[m]) ** 2).mean().item()))
                if m == "sq_l2":
                    w_vs = pairwise_win_rate_f64(Q_t, GA, "sq_l2_var_sub", var_diag=vA)
                    wDA, _, avDA = mc_budget_ustat_single_predictor(Q_t, pA, 16, 30, "sq_l2", rng, debiased_sq_l2=True)
                    wDB, _, _ = mc_budget_ustat_single_predictor(Q_t, pB, 16, 30, "sq_l2", rng, debiased_sq_l2=True)
                    alg_vars["sq_l2_bs_debiased"].append(avDA)
                    bs_gaps["sq_l2_bs_debiased"].append(0.5 * (float((wDA[ih] - wDB[ih]).mean().item()) + float((wDB[~ih] - wDA[~ih]).mean().item())) * 100.0 * cross_scale)
                    r16["sq_l2"]["var_sub"].append(float(((w_vs - ref_b16["sq_l2"]) ** 2).mean().item()))
                    r16["sq_l2"]["bs_debiased"].append(float(((wDA - ref_b16["sq_l2"]) ** 2).mean().item()))
                    r48["sq_l2"]["var_sub"].append(float(((w_vs - ref_b48["sq_l2"]) ** 2).mean().item()))
                    r48["sq_l2"]["bs_debiased"].append(float(((wDA - ref_b48["sq_l2"]) ** 2).mean().item()))

        cant = run_matched_law_cantelli_audit(Q_t.cpu().numpy(), D_t.cpu().numpy(), b=16, n_mc_emp=500, seed=p_seed)
        alloc = run_alloc_suite(Q_t, D_t, R_t, np.array(nat_n), ceg_f, n_bar=24, n_pilot=8, n_reps=16, seed=p_seed)
        ctrl_r_hvg = X_norm[cr][:, hvg].astype(np.float32)
        D_pure = D_t.cpu().numpy() + sys_cent[None, None, :]
        deg = run_deg_suite(D_pure, np.stack(R_raw_l, axis=0), ctrl_r_hvg, K_folds=4, seed=p_seed)

        parts.append({
            "seed": p_seed, "M": M, "ols_raw_hc3": ols_raw, "ols_bs_debiased_hc3": ols_deb,
            "raw_G_alloc_pp": {m: float(np.mean(raw_gaps[m])) for m in raw_gaps},
            "bs_G_alloc_pp": {k: float(np.mean(v)) for k, v in bs_gaps.items()},
            "alg_var_macro": {k: float(np.mean(v)) for k, v in alg_vars.items()},
            "risk_b16": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in r16.items()},
            "risk_b48": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in r48.items()},
            "cantelli": cant, "allocation": alloc, "deg_kfold": deg,
        })

    res = {
        "screen": cl, "elapsed_sec": round(time.time() - t0, 2), "mnar_coverage_curve": mnar_curve,
        "mean_raw_G_alloc_pp": {m: float(np.mean([p["raw_G_alloc_pp"][m] for p in parts])) for m in ["sq_l2", "cosine", "l1"]},
        "mean_bs_G_alloc_pp": {k: float(np.mean([p["bs_G_alloc_pp"][k] for p in parts])) for k in parts[0]["bs_G_alloc_pp"]},
        "mean_alg_var_macro": {k: float(np.mean([p["alg_var_macro"][k] for p in parts])) for k in parts[0]["alg_var_macro"]},
        "mean_risk_b16": {m: {k: float(np.mean([p["risk_b16"][m][k] for p in parts])) for k in parts[0]["risk_b16"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "mean_risk_b48": {m: {k: float(np.mean([p["risk_b48"][m][k] for p in parts])) for k in parts[0]["risk_b48"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "mean_ols_raw_logn_pp": float(np.mean([p["ols_raw_hc3"]["beta_log_n_pp"] for p in parts])),
        "mean_ols_deb_logn_pp": float(np.mean([p["ols_bs_debiased_hc3"]["beta_log_n_pp"] for p in parts])),
        "mean_cantelli_0tol_cov": float(np.mean([p["cantelli"]["zero_tolerance_coverage"] for p in parts])),
        "mean_cantelli_emp": float(np.mean([p["cantelli"]["mean_emp_misrank_rate"] for p in parts])),
        "mean_cantelli_bound": float(np.mean([p["cantelli"]["mean_cantelli_bound"] for p in parts])),
        "mean_alloc_overall": {k: float(np.mean([p["allocation"]["policies"][k]["overall_win_rate"] for p in parts])) for k in parts[0]["allocation"]["policies"]},
        "mean_alloc_q1": {k: float(np.mean([p["allocation"]["policies"][k]["q1_low_count_win_rate"] for p in parts])) for k in parts[0]["allocation"]["policies"]},
        "mean_alloc_cegv2": {k: float(np.mean([p["allocation"]["policies"][k]["cegv2_essential_win_rate"] for p in parts if p["allocation"]["policies"][k]["cegv2_essential_win_rate"] is not None])) for k in parts[0]["allocation"]["policies"]},
        "mean_deg_rmse": {k: float(np.mean([p["deg_kfold"][k]["rmse"] for p in parts])) for k in ["naive_plugin", "split2_indep_ctrl", "kfold_indep_ctrl", "kfold_shared32_ctrl", "kfold_shared128_eq_budget_ctrl"]},
        "mean_deg_bias": {k: float(np.mean([p["deg_kfold"][k]["mean_bias"] for p in parts])) for k in ["naive_plugin", "split2_indep_ctrl", "kfold_indep_ctrl", "kfold_shared32_ctrl", "kfold_shared128_eq_budget_ctrl"]},
        "mean_shared32_emp_vs_th": [float(np.mean([p["deg_kfold"]["shared32_excess_bias_emp"] for p in parts])), float(np.mean([p["deg_kfold"]["shared32_excess_bias_theory"] for p in parts]))],
        "mean_shared128_emp_vs_th": [float(np.mean([p["deg_kfold"]["shared128_excess_bias_emp"] for p in parts])), float(np.mean([p["deg_kfold"]["shared128_excess_bias_theory"] for p in parts]))],
        "mean_thm5c_Iplus": {k: float(np.mean([p["deg_kfold"]["winners_curse_thm5c_Iplus"][k] for p in parts])) for k in ["A_sel", "A_mag", "A_flip"]},
        "partitions": parts,
    }
    print(f"[E1 TrackA {cl}] {res['elapsed_sec']}s | raw_G={res['mean_raw_G_alloc_pp']['sq_l2']:.1f}->{res['mean_bs_G_alloc_pp']['sq_l2_bs_debiased']:.2f}pp | OLS log_n: {res['mean_ols_raw_logn_pp']:+.2f}->{res['mean_ols_deb_logn_pp']:+.2f}pp | b48 sq_l2: raw={res['mean_risk_b48']['sq_l2']['raw']:.5f}, BS-Deb={res['mean_risk_b48']['sq_l2']['bs_debiased']:.5f} | Cantelli={res['mean_cantelli_0tol_cov']:.4f} | Alloc Q1: Nat={res['mean_alloc_q1']['Natural_Pooled_Raw']:.4f}->UnifDeb={res['mean_alloc_q1']['Uniform_Debiased']:.4f} | DEG RMSE: {res['mean_deg_rmse']['naive_plugin']:.4f}->{res['mean_deg_rmse']['kfold_indep_ctrl']:.4f} | Thm5c: A_sel={res['mean_thm5c_Iplus']['A_sel']:.3f} (mag={res['mean_thm5c_Iplus']['A_mag']:.3f}+flip={res['mean_thm5c_Iplus']['A_flip']:.3f})", flush=True)
    return res


def eval_track_b_op3():
    t0 = time.time()
    seed_everything(42); rng = np.random.default_rng(42)
    ad_op = ad.read_h5ad(f"{PB_DIR}/op3_processed.h5ad")
    obs = ad_op.obs
    assert int(obs["donor_id"].isna().sum()) == 0 and int(obs["sm_name"].isna().sum()) == 0
    t_mask = (obs["cell_type"].astype(str).values == "T cells")
    X_t = _ensure_log1p_norm(ad_op.X[t_mask].toarray() if hasattr(ad_op.X[t_mask], "toarray") else ad_op.X[t_mask])
    donors = obs["donor_id"].astype(str).values[t_mask]
    perts = obs["sm_name"].astype(str).values[t_mask]
    donor_list = ["Donor 1", "Donor 2", "Donor 3"]

    # GLOBAL index mapping with strict runtime identity assertions!
    p_by_d = {}
    for d in donor_list:
        dm_idx = np.where(donors == d)[0]
        loc = pd.Series(np.arange(len(dm_idx))).groupby(perts[dm_idx]).indices
        p_by_d[d] = {k: dm_idx[v] for k, v in loc.items()}
        for k_chk, idx_chk in list(p_by_d[d].items())[:15]:
            assert np.all(donors[idx_chk] == d) and np.all(perts[idx_chk] == k_chk)

    common_all3 = sorted([p for p in set(perts) - {"Dimethyl Sulfoxide"} if all((p in p_by_d[d] and len(p_by_d[d][p]) >= 24) for d in donor_list)])
    ctrl_var = X_t[perts == "Dimethyl Sulfoxide"].var(axis=0)
    hvg_icc = np.argsort(ctrl_var)[-N_HVG:]
    icc_vals = []
    for p in common_all3[:80]:
        dm_l, wv_l = [], []
        for d in donor_list:
            sub = X_t[p_by_d[d][p]][:, hvg_icc] - X_t[p_by_d[d]["Dimethyl Sulfoxide"]][:, hvg_icc].mean(axis=0)
            dm_l.append(sub.mean(axis=0)); wv_l.append(float(sub.var(axis=0, ddof=1).sum()))
        bv = float(np.var(np.vstack(dm_l), axis=0, ddof=1).sum())
        mw = float(np.mean(wv_l))
        # Exact ANOVA harmonic mean of donor cell counts!
        m_harm = float(len(donor_list) / sum(1.0 / float(len(p_by_d[d][p])) for d in donor_list))
        vd = max(0.0, bv - mw / m_harm)
        icc_vals.append(vd / max(vd + mw, 1e-12))
    mean_rho = float(np.mean(icc_vals))

    perms_6 = [
        ("Donor 1", "Donor 2", "Donor 3"), ("Donor 1", "Donor 3", "Donor 2"),
        ("Donor 2", "Donor 1", "Donor 3"), ("Donor 2", "Donor 3", "Donor 1"),
        ("Donor 3", "Donor 1", "Donor 2"), ("Donor 3", "Donor 2", "Donor 1"),
    ]
    perm_res = []
    n_L, n_H = 12, 36
    for dq, dd, dr in perms_6:
        c_q, c_d, c_r = p_by_d[dq]["Dimethyl Sulfoxide"], p_by_d[dd]["Dimethyl Sulfoxide"], p_by_d[dr]["Dimethyl Sulfoxide"]
        assert np.all(donors[c_q] == dq) and np.all(donors[c_d] == dd) and np.all(donors[c_r] == dr)
        assert len(set(c_q) & set(c_d)) == 0 and len(set(c_q) & set(c_r)) == 0 and len(set(c_d) & set(c_r)) == 0
        hvg = np.argsort(X_t[c_q].var(axis=0))[-N_HVG:]; hvg.sort()
        cqm, cdm, crm = X_t[c_q][:, hvg].mean(axis=0), X_t[c_d][:, hvg].mean(axis=0), X_t[c_r][:, hvg].mean(axis=0)
        elig = sorted([p for p in set(perts) - {"Dimethyl Sulfoxide"} if p in p_by_d[dq] and p in p_by_d[dd] and p in p_by_d[dr] and len(p_by_d[dq][p]) >= 16 and len(p_by_d[dd][p]) >= n_H and len(p_by_d[dr][p]) >= n_H])
        M = len(elig)
        Q_l, D_l, R_l = [], [], []
        for p in elig:
            iq, id_, ir = rng.permutation(p_by_d[dq][p])[:16], rng.permutation(p_by_d[dd][p])[:n_H], rng.permutation(p_by_d[dr][p])[:n_H]
            assert np.all(donors[iq] == dq) and np.all(donors[id_] == dd) and np.all(donors[ir] == dr)
            assert np.all(perts[iq] == p) and np.all(perts[id_] == p) and np.all(perts[ir] == p)
            Q_l.append((X_t[iq][:, hvg].mean(axis=0) - cqm).astype(np.float32))
            D_l.append((X_t[id_][:, hvg] - cdm).astype(np.float32))
            R_l.append((X_t[ir][:, hvg] - crm).astype(np.float32))
        Qt, Dt, Rt = torch.tensor(np.vstack(Q_l), device=DEVICE), torch.tensor(np.stack(D_l, axis=0), device=DEVICE), torch.tensor(np.stack(R_l, axis=0), device=DEVICE)

        ref12 = {m: torch.zeros(M, device=DEVICE, dtype=torch.float64) for m in ["sq_l2", "cosine", "l1"]}
        for _ in range(30):
            ri = torch.tensor(np.array([rng.choice(n_H, n_L, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
            G12 = torch.gather(Rt, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
            for m in ["sq_l2", "cosine", "l1"]: ref12[m] += pairwise_win_rate_f64(Qt, G12, m) / 30.0
        ref36 = {m: pairwise_win_rate_f64(Qt, Rt.mean(dim=1), m) for m in ["sq_l2", "cosine", "l1"]}

        cs = 2.0 * (M - 1) / float(M)
        rg = {m: [] for m in ["sq_l2", "cosine", "l1"]}
        bg = {m: [] for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
        r12 = {m: {"raw": [], "os12": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}; r12["sq_l2"]["bs_debiased"] = []
        r36 = {m: {"raw": [], "os12": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}; r36["sq_l2"]["bs_debiased"] = []
        for _ in range(10):
            pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
            pA, pB = [], []
            GA, GB, Gos = torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE)
            for i in range(M):
                pi = rng.permutation(n_H)
                cA = Dt[i, pi[:n_H]] if ih[i] else Dt[i, pi[:n_L]]
                cB = Dt[i, pi[:n_L]] if ih[i] else Dt[i, pi[:n_H]]
                pA.append(cA); pB.append(cB); GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0); Gos[i] = Dt[i, pi[:n_L]].mean(dim=0)
            for m in ["sq_l2", "cosine", "l1"]:
                _, _, gp_ = allocation_gap_paired_f64(Qt, GA, GB, ih_t, m); rg[m].append(gp_)
                wr, wos = pairwise_win_rate_f64(Qt, GA, m), pairwise_win_rate_f64(Qt, Gos, m)
                wA, _, _ = mc_budget_ustat_single_predictor(Qt, pA, n_L, 30, m, rng, debiased_sq_l2=False)
                wB, _, _ = mc_budget_ustat_single_predictor(Qt, pB, n_L, 30, m, rng, debiased_sq_l2=False)
                bg[m].append(0.5 * (float((wA[ih] - wB[ih]).mean().item()) + float((wB[~ih] - wA[~ih]).mean().item())) * 100.0 * cs)
                r12[m]["raw"].append(float(((wr - ref12[m]) ** 2).mean().item())); r12[m]["os12"].append(float(((wos - ref12[m]) ** 2).mean().item())); r12[m]["bs_plugin"].append(float(((wA - ref12[m]) ** 2).mean().item()))
                r36[m]["raw"].append(float(((wr - ref36[m]) ** 2).mean().item())); r36[m]["os12"].append(float(((wos - ref36[m]) ** 2).mean().item())); r36[m]["bs_plugin"].append(float(((wA - ref36[m]) ** 2).mean().item()))
                if m == "sq_l2":
                    wDA, _, _ = mc_budget_ustat_single_predictor(Qt, pA, n_L, 30, "sq_l2", rng, debiased_sq_l2=True)
                    wDB, _, _ = mc_budget_ustat_single_predictor(Qt, pB, n_L, 30, "sq_l2", rng, debiased_sq_l2=True)
                    bg["sq_l2_bs_debiased"].append(0.5 * (float((wDA[ih] - wDB[ih]).mean().item()) + float((wDB[~ih] - wDA[~ih]).mean().item())) * 100.0 * cs)
                    r12["sq_l2"]["bs_debiased"].append(float(((wDA - ref12["sq_l2"]) ** 2).mean().item()))
                    r36["sq_l2"]["bs_debiased"].append(float(((wDA - ref36["sq_l2"]) ** 2).mean().item()))
        perm_res.append({"perm": f"{dq}->{dd}->{dr}", "M": M, "raw_G_alloc_pp": {m: float(np.mean(rg[m])) for m in rg}, "bs_G_alloc_pp": {k: float(np.mean(v)) for k, v in bg.items()}, "risk_b12": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in r12.items()}, "risk_b36": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in r36.items()}})

    # Prop 2b Phase Transition (strictly disjoint Discovery vs Reference DMSO controls!):
    # (A) Skewed per-donor count m_D2 in {3, 6, 9, 12} with total pool = 24 cells -> block budget b=6 (3+3) vs naive pooled b=6
    # (B) Cross-target donor-count imbalance at EQUAL total cells n=24 (half targets have 24 D1 cells [C_u=1], half have 12 D1 + 12 D2 [C_u=2])!
    dq_b, d1_b, d2_b = "Donor 3", "Donor 1", "Donor 2"
    cq_b = p_by_d[dq_b]["Dimethyl Sulfoxide"]
    c1_p = rng.permutation(p_by_d[d1_b]["Dimethyl Sulfoxide"]); c2_p = rng.permutation(p_by_d[d2_b]["Dimethyl Sulfoxide"])
    c1_d, c1_r = c1_p[: len(c1_p) // 2], c1_p[len(c1_p) // 2 :]
    c2_d, c2_r = c2_p[: len(c2_p) // 2], c2_p[len(c2_p) // 2 :]
    assert len(set(c1_d) & set(c1_r)) == 0 and len(set(c2_d) & set(c2_r)) == 0
    hvg_b = np.argsort(X_t[cq_b].var(axis=0))[-N_HVG:]; hvg_b.sort()
    cqm_b = X_t[cq_b][:, hvg_b].mean(axis=0)
    c1m_d, c1m_r = X_t[c1_d][:, hvg_b].mean(axis=0), X_t[c1_r][:, hvg_b].mean(axis=0)
    c2m_d, c2m_r = X_t[c2_d][:, hvg_b].mean(axis=0), X_t[c2_r][:, hvg_b].mean(axis=0)
    elig_b = sorted([p for p in common_all3 if len(p_by_d[dq_b][p]) >= 16 and len(p_by_d[d1_b][p]) >= 36 and len(p_by_d[d2_b][p]) >= 36])
    Mb = len(elig_b)
    Qb_l, D1_all, D2_all, Rbal_l = [], [], [], []
    for p in elig_b:
        iq = rng.permutation(p_by_d[dq_b][p])[:16]
        i1 = rng.permutation(p_by_d[d1_b][p]); i2 = rng.permutation(p_by_d[d2_b][p])
        assert len(set(i1[:24]) & set(i1[24:36])) == 0 and len(set(i2[:24]) & set(i2[24:36])) == 0
        Qb_l.append((X_t[iq][:, hvg_b].mean(axis=0) - cqm_b).astype(np.float32))
        D1_all.append((X_t[i1[:24]][:, hvg_b] - c1m_d).astype(np.float32))
        D2_all.append((X_t[i2[:24]][:, hvg_b] - c2m_d).astype(np.float32))
        Rbal_l.append(np.vstack([X_t[i1[24:36]][:, hvg_b] - c1m_r, X_t[i2[24:36]][:, hvg_b] - c2m_r]).astype(np.float32))
    Qb_t = torch.tensor(np.vstack(Qb_l), device=DEVICE)
    Rbal_t = torch.tensor(np.stack(Rbal_l, axis=0), device=DEVICE)
    w_ref_bal = pairwise_win_rate_f64(Qb_t, Rbal_t.mean(dim=1), "sq_l2").cpu().numpy()

    phase_trans = {}
    for m_d2 in [3, 6, 9, 12]:
        m_d1 = 24 - m_d2
        D_pool = [torch.tensor(np.vstack([D1_all[i][:m_d1], D2_all[i][:m_d2]]), device=DEVICE) for i in range(Mb)]
        D1_t = torch.tensor(np.stack([D1_all[i][:m_d1] for i in range(Mb)], axis=0), device=DEVICE)
        D2_t = torch.tensor(np.stack([D2_all[i][:m_d2] for i in range(Mb)], axis=0), device=DEVICE)
        b_tot, b_each = 6, 3
        w_iid, _, _ = mc_budget_ustat_single_predictor(Qb_t, D_pool, b_tot, 40, "sq_l2", rng, debiased_sq_l2=False)
        w_blk = torch.zeros(Mb, device=DEVICE, dtype=torch.float64)
        for _ in range(40):
            idx1 = torch.tensor(np.array([rng.choice(m_d1, b_each, replace=False) for _ in range(Mb)]), device=DEVICE, dtype=torch.long)
            idx2 = torch.tensor(np.array([rng.choice(m_d2, b_each, replace=False) for _ in range(Mb)]), device=DEVICE, dtype=torch.long)
            s1 = torch.gather(D1_t, 1, idx1.unsqueeze(-1).expand(-1, -1, N_HVG))
            s2 = torch.gather(D2_t, 1, idx2.unsqueeze(-1).expand(-1, -1, N_HVG))
            w_blk += pairwise_win_rate_f64(Qb_t, 0.5 * (s1.mean(dim=1) + s2.mean(dim=1)), "sq_l2") / 40.0
        phase_trans[f"mD2_{m_d2}_vs_mD1_{m_d1}_b6"] = {
            "naive_iid_mse": float(((w_iid.cpu().numpy() - w_ref_bal) ** 2).mean()),
            "block_ustat_mse": float(((w_blk.cpu().numpy() - w_ref_bal) ** 2).mean()),
        }

    # Symmetrized cross-target donor-count imbalance at STRICTLY EQUAL TOTAL CELLS n=24:
    # averages BOTH (C2 [12 D1+12 D2] vs C1 [24 D1]) AND (C2 [12 D1+12 D2] vs C1 [24 D2]) to eliminate any D1/D2 distance asymmetry!
    donor_imb_gaps_d1, donor_imb_gaps_d2 = [], []
    for _ in range(15):
        pm = rng.permutation(Mb); ih = np.zeros(Mb, dtype=bool); ih[pm[: Mb // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
        for src_single, rec_list in [(D1_all, donor_imb_gaps_d1), (D2_all, donor_imb_gaps_d2)]:
            GA = torch.stack([torch.tensor(np.vstack([D1_all[i][:12], D2_all[i][:12]]) if ih[i] else src_single[i][:24], device=DEVICE).mean(dim=0) for i in range(Mb)])
            GB = torch.stack([torch.tensor(src_single[i][:24] if ih[i] else np.vstack([D1_all[i][:12], D2_all[i][:12]]), device=DEVICE).mean(dim=0) for i in range(Mb)])
            _, _, g_c = allocation_gap_paired_f64(Qb_t, GA, GB, ih_t, "sq_l2")
            rec_list.append(g_c)
    donor_imb_sym = 0.5 * (float(np.mean(donor_imb_gaps_d1)) + float(np.mean(donor_imb_gaps_d2)))

    agg = {
        "screen": "OP3_PBMC_Tcells_DonorDisjoint", "elapsed_sec": round(time.time() - t0, 2),
        "M_mean": float(np.mean([p["M"] for p in perm_res])), "Mb_phase_transition": Mb,
        "biological_donor_icc": {"mean_rho": mean_rho, "median_rho": float(np.median(icc_vals)), "implied_DEFF_at_m36": 1.0 + 35.0 * mean_rho},
        "prop2b_phase_transition": phase_trans,
        "prop2b_equal_cell_donor_count_imbalance_C2_vs_C1_gap_pp": donor_imb_sym,
        "prop2b_C2_vs_C1_D1_only_pp": float(np.mean(donor_imb_gaps_d1)),
        "prop2b_C2_vs_C1_D2_only_pp": float(np.mean(donor_imb_gaps_d2)),
        "mean_raw_G_alloc_pp": {m: float(np.mean([p["raw_G_alloc_pp"][m] for p in perm_res])) for m in ["sq_l2", "cosine", "l1"]},
        "mean_bs_G_alloc_pp": {k: float(np.mean([p["bs_G_alloc_pp"][k] for p in perm_res])) for k in perm_res[0]["bs_G_alloc_pp"]},
        "mean_risk_b12": {m: {k: float(np.mean([p["risk_b12"][m][k] for p in perm_res])) for k in perm_res[0]["risk_b12"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "mean_risk_b36": {m: {k: float(np.mean([p["risk_b36"][m][k] for p in perm_res])) for k in perm_res[0]["risk_b36"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "permutations": perm_res,
    }
    print(f"[E1 TrackB OP3] {agg['elapsed_sec']}s | M={agg['M_mean']:.0f} | ICC={mean_rho:.4f} (DEFF@36={1+35*mean_rho:.2f}x) | C2vsC1_gap={agg['prop2b_equal_cell_donor_count_imbalance_C2_vs_C1_gap_pp']:+.2f}pp | raw_G={agg['mean_raw_G_alloc_pp']['sq_l2']:.1f}->{agg['mean_bs_G_alloc_pp']['sq_l2_bs_debiased']:.2f}pp | PhaseTrans={phase_trans}", flush=True)
    return agg


def eval_track_b_generic(name, fn, pert_col, ctrl_val, split_col, n_L=12, n_H=36):
    t0 = time.time()
    seed_everything(42); rng = np.random.default_rng(42)
    adata = ad.read_h5ad(f"{PB_DIR}/{fn}")
    obs = adata.obs
    assert int(obs[split_col].isna().sum()) == 0
    mask = (obs["cell_line"].astype(str).values == "MCF7") if name == "Srivatsan20_MCF7_RepDisjoint" else np.ones(len(obs), dtype=bool)
    X = _ensure_log1p_norm(adata.X[mask].toarray() if hasattr(adata.X[mask], "toarray") else adata.X[mask])
    perts = obs[pert_col].astype(str).values[mask]
    groups = obs[split_col].astype(str).values[mask]
    is_ctrl = (perts == ctrl_val)

    split_specs = []
    if name == "Srivatsan20_MCF7_RepDisjoint":
        for d_rep, qr_rep in [("rep1", "rep2"), ("rep2", "rep1")]:
            in_d_ = (groups == d_rep)
            qr_idx = np.where(groups == qr_rep)[0]; rng.shuffle(qr_idx)
            in_q_ = np.zeros(len(perts), dtype=bool); in_q_[qr_idx[: len(qr_idx) // 2]] = True
            in_r_ = np.zeros(len(perts), dtype=bool); in_r_[qr_idx[len(qr_idx) // 2 :]] = True
            split_specs.append((f"D_{d_rep}_vs_QR_celldisjoint_{qr_rep}", in_q_, in_d_, in_r_))
        split_type = "D_replicate_disjoint_from_cell_disjoint_QR_both_directions"
    elif name == "Frangieh21_ContextDisjoint":
        split_specs.append(("Control_CoCulture_IFNg", groups == "Control", groups == "Co-culture", groups == "IFNγ"))
        split_type = "microenvironment_3way_disjoint_Control_CoCulture_IFNg"
    else:
        ug = sorted(list(set(groups))); gp = list(rng.permutation(ug))
        k1 = max(1, len(gp) // 3); k2 = max(k1 + 1, 2 * len(gp) // 3)
        split_specs.append((f"gemgroup_3way_{len(ug)}lanes", np.isin(groups, gp[:k1]), np.isin(groups, gp[k1:k2]), np.isin(groups, gp[k2:])))
        split_type = f"gemgroup_3way_disjoint_{len(ug)}_lanes"

    p2i = pd.Series(np.arange(len(perts))).groupby(perts).indices
    dir_res = []
    for sp_lbl, in_q, in_d, in_r in split_specs:
        assert not np.any(in_q & in_d) and not np.any(in_q & in_r) and not np.any(in_d & in_r)
        c_q, c_d, c_r = np.where(is_ctrl & in_q)[0], np.where(is_ctrl & in_d)[0], np.where(is_ctrl & in_r)[0]
        hvg = np.argsort(X[c_q].var(axis=0))[-N_HVG:]; hvg.sort()
        cqm, cdm, crm = X[c_q][:, hvg].mean(axis=0), X[c_d][:, hvg].mean(axis=0), X[c_r][:, hvg].mean(axis=0)
        elig = [(p, idx_p[in_q[idx_p]], idx_p[in_d[idx_p]], idx_p[in_r[idx_p]]) for p, idx_p in sorted(p2i.items()) if p != ctrl_val and len(idx_p[in_q[idx_p]]) >= 12 and len(idx_p[in_d[idx_p]]) >= n_H and len(idx_p[in_r[idx_p]]) >= n_H]
        M = len(elig)
        Qt = torch.tensor(np.vstack([(X[rng.permutation(iq)[:12]][:, hvg].mean(axis=0) - cqm).astype(np.float32) for _, iq, _, _ in elig]), device=DEVICE)
        Dt = torch.tensor(np.stack([(X[rng.permutation(id_)[:n_H]][:, hvg] - cdm).astype(np.float32) for _, _, id_, _ in elig], axis=0), device=DEVICE)
        Rt = torch.tensor(np.stack([(X[rng.permutation(ir)[:n_H]][:, hvg] - crm).astype(np.float32) for _, _, _, ir in elig], axis=0), device=DEVICE)

        refL = {m: torch.zeros(M, device=DEVICE, dtype=torch.float64) for m in ["sq_l2", "cosine", "l1"]}
        for _ in range(30):
            ri = torch.tensor(np.array([rng.choice(n_H, n_L, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
            Gr = torch.gather(Rt, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
            for m in ["sq_l2", "cosine", "l1"]: refL[m] += pairwise_win_rate_f64(Qt, Gr, m) / 30.0
        refH = {m: pairwise_win_rate_f64(Qt, Rt.mean(dim=1), m) for m in ["sq_l2", "cosine", "l1"]}

        cs = 2.0 * (M - 1) / float(M)
        rg = {m: [] for m in ["sq_l2", "cosine", "l1"]}
        bg = {m: [] for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
        rL = {m: {"raw": [], "osL": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}; rL["sq_l2"]["bs_debiased"] = []
        rH = {m: {"raw": [], "osL": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}; rH["sq_l2"]["bs_debiased"] = []
        for _ in range(15):
            pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
            pA, pB = [], []
            GA, GB, Gos = torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE)
            for i in range(M):
                pi = rng.permutation(n_H)
                cA = Dt[i, pi[:n_H]] if ih[i] else Dt[i, pi[:n_L]]
                cB = Dt[i, pi[:n_L]] if ih[i] else Dt[i, pi[:n_H]]
                pA.append(cA); pB.append(cB); GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0); Gos[i] = Dt[i, pi[:n_L]].mean(dim=0)
            for m in ["sq_l2", "cosine", "l1"]:
                _, _, gp_ = allocation_gap_paired_f64(Qt, GA, GB, ih_t, m); rg[m].append(gp_)
                wr, wos = pairwise_win_rate_f64(Qt, GA, m), pairwise_win_rate_f64(Qt, Gos, m)
                wA, _, _ = mc_budget_ustat_single_predictor(Qt, pA, n_L, 30, m, rng, debiased_sq_l2=False)
                wB, _, _ = mc_budget_ustat_single_predictor(Qt, pB, n_L, 30, m, rng, debiased_sq_l2=False)
                bg[m].append(0.5 * (float((wA[ih] - wB[ih]).mean().item()) + float((wB[~ih] - wA[~ih]).mean().item())) * 100.0 * cs)
                rL[m]["raw"].append(float(((wr - refL[m]) ** 2).mean().item())); rL[m]["osL"].append(float(((wos - refL[m]) ** 2).mean().item())); rL[m]["bs_plugin"].append(float(((wA - refL[m]) ** 2).mean().item()))
                rH[m]["raw"].append(float(((wr - refH[m]) ** 2).mean().item())); rH[m]["osL"].append(float(((wos - refH[m]) ** 2).mean().item())); rH[m]["bs_plugin"].append(float(((wA - refH[m]) ** 2).mean().item()))
                if m == "sq_l2":
                    wDA, _, _ = mc_budget_ustat_single_predictor(Qt, pA, n_L, 30, "sq_l2", rng, debiased_sq_l2=True)
                    wDB, _, _ = mc_budget_ustat_single_predictor(Qt, pB, n_L, 30, "sq_l2", rng, debiased_sq_l2=True)
                    bg["sq_l2_bs_debiased"].append(0.5 * (float((wDA[ih] - wDB[ih]).mean().item()) + float((wDB[~ih] - wDA[~ih]).mean().item())) * 100.0 * cs)
                    rL["sq_l2"]["bs_debiased"].append(float(((wDA - refL["sq_l2"]) ** 2).mean().item()))
                    rH["sq_l2"]["bs_debiased"].append(float(((wDA - refH["sq_l2"]) ** 2).mean().item()))
        dir_res.append({"split_label": sp_lbl, "M": M, "raw_G_alloc_pp": {m: float(np.mean(rg[m])) for m in rg}, "bs_G_alloc_pp": {k: float(np.mean(v)) for k, v in bg.items()}, "risk_bL": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in rL.items()}, "risk_bH": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in rH.items()}})

    res = {
        "screen": name, "split_type": split_type, "M": float(np.mean([d["M"] for d in dir_res])), "elapsed_sec": round(time.time() - t0, 2),
        "raw_G_alloc_pp": {m: float(np.mean([d["raw_G_alloc_pp"][m] for d in dir_res])) for m in ["sq_l2", "cosine", "l1"]},
        "bs_G_alloc_pp": {k: float(np.mean([d["bs_G_alloc_pp"][k] for d in dir_res])) for k in dir_res[0]["bs_G_alloc_pp"]},
        "risk_bL": {m: {k: float(np.mean([d["risk_bL"][m][k] for d in dir_res])) for k in dir_res[0]["risk_bL"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "risk_bH": {m: {k: float(np.mean([d["risk_bH"][m][k] for d in dir_res])) for k in dir_res[0]["risk_bH"][m]} for m in ["sq_l2", "cosine", "l1"]},
        "directions": dir_res,
    }
    print(f"[E1 TrackB {name}] {res['elapsed_sec']}s | M={res['M']:.0f} | raw_G={res['raw_G_alloc_pp']['sq_l2']:.1f}->{res['bs_G_alloc_pp']['sq_l2_bs_debiased']:.2f}pp | bH sq_l2: raw={res['risk_bH']['sq_l2']['raw']:.5f}, BS-Deb={res['risk_bH']['sq_l2']['bs_debiased']:.5f}", flush=True)
    return res


def eval_track_c_state_line(cl, run_profile=True):
    t0 = time.time()
    seed_everything(42); rng = np.random.default_rng(42)
    ar = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_real.h5ad")
    ap = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_pred.h5ad")
    assert list(ar.var_names) == list(ap.var_names) and ar.shape[1] == N_HVG
    Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
    Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    cr = np.where(gr == "non-targeting")[0]; cp = np.where(gp == "non-targeting")[0]
    assert len(cr) >= 500 and len(cp) >= 500
    rng.shuffle(cr)
    c_d_idx, c_r_idx = cr[: len(cr) // 2], cr[len(cr) // 2 :]
    cd_m, cr_m, cp_m = Xr[c_d_idx].mean(axis=0), Xr[c_r_idx].mean(axis=0), Xp[cp].mean(axis=0)

    ind = np.load(f"{PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
    with open(f"{PRED_DIR}/training_manifest.json") as mf:
        t_man = json.load(mf)
    assert cl in t_man["cell_lines"] and t_man["cell_lines"][cl]["n_train_perts"] > 0 and t_man["cell_lines"][cl]["n_ctrl_calib"] > 0
    if "hvg_names" in ind:
        assert list(ind["hvg_names"]) == list(ar.var_names)
    p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)

    vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
    elig = sorted([p for p in set(gr) & set(gp) & set(p2i) if p != "non-targeting" and vcr[p] >= 96 and vcp[p] >= 48])
    M = len(elig)

    D_full_t, D48_l, R48_l, R48_raw_l, P_clouds_t, Q_st_l, Q_st_pure_l = [], [], [], [], [], [], []
    for p in elig:
        ir = np.where(gr == p)[0]; rng.shuffle(ir)
        r_idx, d_idx = ir[:48], ir[48:]
        R48_raw_l.append(Xr[r_idx].astype(np.float32))
        R48_l.append((Xr[r_idx] - cr_m - cc).astype(np.float32))
        d_all = (Xr[d_idx] - cd_m - cc).astype(np.float32)
        D_full_t.append(torch.tensor(d_all, device=DEVICE))
        D48_l.append(d_all[:48])
        ip = np.where(gp == p)[0]; rng.shuffle(ip)
        p_pure = (Xp[ip] - cp_m).astype(np.float32)
        P_clouds_t.append(torch.tensor(p_pure[:48] - cc[None, :], device=DEVICE))
        Q_st_pure_l.append(p_pure.mean(axis=0))
        Q_st_l.append(p_pure.mean(axis=0) - cc)

    D48_t = torch.tensor(np.stack(D48_l, axis=0), device=DEVICE)
    R48_t = torch.tensor(np.stack(R48_l, axis=0), device=DEVICE)
    G_r48 = R48_t.mean(dim=1)
    G_nat = torch.stack([p.mean(dim=0) for p in D_full_t], dim=0)

    ii = [p2i[p] for p in elig]
    Q_st = torch.tensor(np.vstack(Q_st_l), device=DEVICE)
    real_models = {
        "STATE_Official": Q_st,
        "CrossLine_Ridge": torch.tensor(ind["CrossLine_Ridge"][ii] - cc[None, :], device=DEVICE),
        "CPA_Disentangled_AE": torch.tensor(ind["CPA_Disentangled_AE"][ii] - cc[None, :], device=DEVICE),
        "Energy_SetNN": torch.tensor(ind["Energy_SetNN"][ii] - cc[None, :], device=DEVICE),
        "CrossLine_MLP": torch.tensor(ind["CrossLine_MLP"][ii] - cc[None, :], device=DEVICE),
        "CrossLine_Mean": torch.tensor(ind["CrossLine_Mean"][ii] - cc[None, :], device=DEVICE),
        "GEARS_CoExpr_GNN": torch.tensor(ind["GEARS_CoExpr_GNN"][ii] - cc[None, :], device=DEVICE),
        "Linear_Ridge_ZeroShot": torch.tensor(ind["Linear_Ridge_ZeroShot"][ii] - cc[None, :], device=DEVICE),
        "Perturbed_Centroid": torch.zeros_like(Q_st),
        "NoPerturb_Control": torch.tensor(-np.tile(cc[None, :], (M, 1)), device=DEVICE),
    }
    names = list(real_models.keys())

    # 1. Shared references (b=12 & b=48) strictly outside model loop!
    ref12 = {m: {mn: np.zeros(M, dtype=np.float64) for mn in names} for m in ["sq_l2", "cosine", "l1"]}
    for _ in range(40):
        ri = torch.tensor(np.array([rng.choice(48, 12, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
        G12 = torch.gather(R48_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
        for m in ["sq_l2", "cosine", "l1"]:
            for mn, Qm in real_models.items(): ref12[m][mn] += pairwise_win_rate_f64(Qm, G12, m).cpu().numpy() / 40.0
    ref48 = {m: {mn: pairwise_win_rate_f64(real_models[mn], G_r48, m).cpu().numpy() for mn in names} for m in ["sq_l2", "cosine", "l1"]}

    # 2. Multi-rep unequal (12 vs 48) with STRICT PER-REP MSE + per-realization reversal distributions + alg_var_macro!
    N_REPS = 20
    cs = 2.0 * (M - 1) / float(M)
    raw_acc = {m: {mn: np.zeros(M) for mn in names} for m in ["sq_l2", "cosine", "l1"]}
    bs_acc = {m: {mn: np.zeros(M) for mn in names} for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
    raw_g = {m: {mn: [] for mn in names} for m in ["sq_l2", "cosine", "l1"]}
    bs_g = {m: {mn: [] for mn in names} for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
    alg_v = {m: {mn: [] for mn in names} for m in ["sq_l2", "cosine", "l1", "sq_l2_bs_debiased"]}
    mse12 = {m: {mn: {"raw": [], "os12": [], "bs_plugin": []} for mn in names} for m in ["sq_l2", "cosine", "l1"]}
    mse48 = {m: {mn: {"raw": [], "os12": [], "bs_plugin": []} for mn in names} for m in ["sq_l2", "cosine", "l1"]}
    for mn in names:
        mse12["sq_l2"][mn]["bs_debiased"] = []; mse48["sq_l2"][mn]["bs_debiased"] = []
    per_rep_revs = {m: {"raw": [], "bs_plugin": []} for m in ["sq_l2", "cosine", "l1"]}
    per_rep_revs["sq_l2"]["bs_debiased"] = []

    for _ in range(N_REPS):
        pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
        pA, pB = [], []
        GA, GB, Gos = torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE), torch.empty((M, N_HVG), device=DEVICE)
        for i in range(M):
            pi = rng.permutation(48)
            cA = D48_t[i, pi[:48]] if ih[i] else D48_t[i, pi[:12]]
            cB = D48_t[i, pi[:12]] if ih[i] else D48_t[i, pi[:48]]
            pA.append(cA); pB.append(cB); GA[i] = cA.mean(dim=0); GB[i] = cB.mean(dim=0); Gos[i] = D48_t[i, pi[:12]].mean(dim=0)
        bsA = mc_budget_ustat_paired_models(real_models, pA, 12, 20, ["sq_l2", "cosine", "l1"], rng, include_debiased_sq_l2=True)
        bsB = mc_budget_ustat_paired_models(real_models, pB, 12, 20, ["sq_l2", "cosine", "l1"], rng, include_debiased_sq_l2=True)

        for m in ["sq_l2", "cosine", "l1"]:
            rep_raw_dict, rep_bs_dict, rep_deb_dict = {}, {}, {}
            for mn, Qm in real_models.items():
                _, _, gp_ = allocation_gap_paired_f64(Qm, GA, GB, ih_t, m); raw_g[m][mn].append(gp_)
                wr = pairwise_win_rate_f64(Qm, GA, m).cpu().numpy()
                wos = pairwise_win_rate_f64(Qm, Gos, m).cpu().numpy()
                wA, wB = bsA[m][mn]["W"], bsB[m][mn]["W"]
                alg_v[m][mn].append(bsA[m][mn]["alg_var_macro"])
                bs_g[m][mn].append(0.5 * (float((wA[ih] - wB[ih]).mean()) + float((wB[~ih] - wA[~ih]).mean())) * 100.0 * cs)
                raw_acc[m][mn] += wr / N_REPS; bs_acc[m][mn] += wA / N_REPS
                rep_raw_dict[mn] = wr; rep_bs_dict[mn] = wA
                mse12[m][mn]["raw"].append(float(((wr - ref12[m][mn]) ** 2).mean()))
                mse12[m][mn]["os12"].append(float(((wos - ref12[m][mn]) ** 2).mean()))
                mse12[m][mn]["bs_plugin"].append(float(((wA - ref12[m][mn]) ** 2).mean()))
                mse48[m][mn]["raw"].append(float(((wr - ref48[m][mn]) ** 2).mean()))
                mse48[m][mn]["os12"].append(float(((wos - ref48[m][mn]) ** 2).mean()))
                mse48[m][mn]["bs_plugin"].append(float(((wA - ref48[m][mn]) ** 2).mean()))
                if m == "sq_l2":
                    wDA, wDB = bsA["sq_l2_bs_debiased"][mn]["W"], bsB["sq_l2_bs_debiased"][mn]["W"]
                    alg_v["sq_l2_bs_debiased"][mn].append(bsA["sq_l2_bs_debiased"][mn]["alg_var_macro"])
                    bs_g["sq_l2_bs_debiased"][mn].append(0.5 * (float((wDA[ih] - wDB[ih]).mean()) + float((wDB[~ih] - wDA[~ih]).mean())) * 100.0 * cs)
                    bs_acc["sq_l2_bs_debiased"][mn] += wDA / N_REPS; rep_deb_dict[mn] = wDA
                    mse12["sq_l2"][mn]["bs_debiased"].append(float(((wDA - ref12["sq_l2"][mn]) ** 2).mean()))
                    mse48["sq_l2"][mn]["bs_debiased"].append(float(((wDA - ref48["sq_l2"][mn]) ** 2).mean()))
            # Per-realization reversal counts!
            def count_rev(est_d):
                rev = 0
                for a in range(len(names)):
                    for b_ in range(a + 1, len(names)):
                        dr_ = ref48[m][names[a]].mean() - ref48[m][names[b_]].mean()
                        de_ = est_d[names[a]].mean() - est_d[names[b_]].mean()
                        if abs(dr_) > 1e-11 and abs(de_) > 1e-11 and (dr_ * de_ < 0):
                            rev += 1
                return rev
            per_rep_revs[m]["raw"].append(count_rev(rep_raw_dict))
            per_rep_revs[m]["bs_plugin"].append(count_rev(rep_bs_dict))
            if m == "sq_l2":
                per_rep_revs["sq_l2"]["bs_debiased"].append(count_rev(rep_deb_dict))

    bs_nat = mc_budget_ustat_paired_models(real_models, D_full_t, 32, 30, ["sq_l2", "cosine", "l1"], rng, include_debiased_sq_l2=True)
    profile = {}
    if run_profile:
        for bp in [8, 12, 16, 24, 32, 48]:
            po = mc_budget_ustat_paired_models(real_models, D_full_t, bp, 15, ["sq_l2", "cosine", "l1"], rng, include_debiased_sq_l2=True)
            profile[f"b{bp}"] = {mk: {mn: float(po[mk][mn]["W"].mean()) for mn in names} for mk in ["sq_l2", "sq_l2_bs_debiased", "cosine", "l1"]}

    metrics_out = {}
    for m in ["sq_l2", "cosine", "l1"]:
        nat_W = {mn: pairwise_win_rate_f64(real_models[mn], G_nat, m).cpu().numpy() for mn in names}
        bs_nat_W = {mn: bs_nat[m][mn]["W"] for mn in names}
        c_raw_un = compare_models_paired_unrounded(ref48[m], raw_acc[m], names, n_boot=1000, seed=42)
        c_bs_un = compare_models_paired_unrounded(ref48[m], bs_acc[m], names, n_boot=1000, seed=142)
        c_nat = compare_models_paired_unrounded(ref48[m], nat_W, names, n_boot=1000, seed=242)
        c_bs_nat = compare_models_paired_unrounded(ref48[m], bs_nat_W, names, n_boot=1000, seed=342)

        # Holm-Bonferroni & Model Confidence Set (MCS) vs #1 balanced-48 model!
        def holm_mcs(w_dict):
            means = {mn: float(w_dict[mn].mean()) for mn in names}
            top_m = max(means, key=means.get)
            p_list, peers = [], [mn for mn in names if mn != top_m]
            for peer in peers:
                diff = w_dict[top_m] - w_dict[peer]
                se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
                z = float(diff.mean() / max(se, 1e-12))
                # Two-sided normal p-value via erfc
                p_list.append(float(math.erfc(abs(z) / math.sqrt(2.0))))
            padj = holm_bonferroni_adjust(p_list)
            mcs = [top_m] + [peers[i] for i in range(len(peers)) if padj[i] >= 0.05]
            return {"top_model": top_m, "mcs_alpha05": mcs, "n_sig_separated_from_top": int(np.sum(padj < 0.05))}

        per_m = {}
        for mn in names:
            per_m[mn] = {
                "bal48_macro": float(ref48[m][mn].mean()), "bal12_macro": float(ref12[m][mn].mean()),
                "raw_un_macro": float(raw_acc[m][mn].mean()), "bs_un_macro": float(bs_acc[m][mn].mean()),
                "nat_macro": float(nat_W[mn].mean()), "bs_nat32_macro": float(bs_nat_W[mn].mean()),
                "raw_G_alloc_pp": float(np.mean(raw_g[m][mn])), "bs_G_alloc_pp": float(np.mean(bs_g[m][mn])),
                "bs_alg_var_macro": float(np.mean(alg_v[m][mn])),
                "mse_b12": {k: float(np.mean(v)) for k, v in mse12[m][mn].items()},
                "mse_b48": {k: float(np.mean(v)) for k, v in mse48[m][mn].items()},
            }
            if m == "sq_l2":
                per_m[mn]["bs_debiased_un_macro"] = float(bs_acc["sq_l2_bs_debiased"][mn].mean())
                per_m[mn]["bs_debiased_G_alloc_pp"] = float(np.mean(bs_g["sq_l2_bs_debiased"][mn]))
                per_m[mn]["bs_debiased_alg_var_macro"] = float(np.mean(alg_v["sq_l2_bs_debiased"][mn]))

        entry = {
            "models": per_m,
            "per_rep_reversals_mean": {k: float(np.mean(v)) for k, v in per_rep_revs[m].items()},
            "per_rep_reversals_q90": {k: float(np.percentile(v, 90)) for k, v in per_rep_revs[m].items()},
            "mcs_bal48_wald": holm_mcs(ref48[m]), "mcs_raw_un_wald": holm_mcs(raw_acc[m]), "mcs_bs_plugin_wald": holm_mcs(bs_acc[m]),
            "mcs_nat_single_gallery_wald": holm_mcs(nat_W), "mcs_bs_nat32_single_gallery_wald": holm_mcs(bs_nat_W),
            "raw_un_vs_bal48": {k: v for k, v in c_raw_un.items() if k != "pairs"},
            "raw_un_reversed_pairs": [[p["model_A"], p["model_B"]] for p in c_raw_un["pairs"] if p["strict_reversal"]],
            "bs_plugin_un_vs_bal48": {k: v for k, v in c_bs_un.items() if k != "pairs"},
            "bs_plugin_un_reversed_pairs": [[p["model_A"], p["model_B"]] for p in c_bs_un["pairs"] if p["strict_reversal"]],
            "raw_nat_vs_bal48": {k: v for k, v in c_nat.items() if k != "pairs"},
            "raw_nat_reversed_pairs": [[p["model_A"], p["model_B"]] for p in c_nat["pairs"] if p["strict_reversal"]],
            "bs_nat32_vs_bal48": {k: v for k, v in c_bs_nat.items() if k != "pairs"},
            "bs_nat32_reversed_pairs": [[p["model_A"], p["model_B"]] for p in c_bs_nat["pairs"] if p["strict_reversal"]],
        }
        if m == "sq_l2":
            bs_deb_nat_W = {mn: bs_nat["sq_l2_bs_debiased"][mn]["W"] for mn in names}
            c_deb_un = compare_models_paired_unrounded(ref48[m], bs_acc["sq_l2_bs_debiased"], names, n_boot=1000, seed=442)
            c_deb_nat = compare_models_paired_unrounded(ref48[m], bs_deb_nat_W, names, n_boot=1000, seed=542)
            entry["bs_debiased_un_vs_bal48"] = {k: v for k, v in c_deb_un.items() if k != "pairs"}
            entry["bs_debiased_un_reversed_pairs"] = [[p["model_A"], p["model_B"]] for p in c_deb_un["pairs"] if p["strict_reversal"]]
            entry["bs_debiased_nat32_vs_bal48"] = {k: v for k, v in c_deb_nat.items() if k != "pairs"}
            entry["bs_debiased_nat32_reversed_pairs"] = [[p["model_A"], p["model_B"]] for p in c_deb_nat["pairs"] if p["strict_reversal"]]
            entry["mcs_bs_debiased_wald"] = holm_mcs(bs_acc["sq_l2_bs_debiased"])
            entry["mcs_bs_debiased_nat32_single_gallery_wald"] = holm_mcs(bs_deb_nat_W)
        metrics_out[m] = entry

    # 3. Paired Common-Draw Real Trained-Model Top-20 DEG Cross-Fitted Evaluation (hoisted 40-trial loop across all M targets)!
    R48_raw_np = np.stack(R48_raw_l, axis=0)
    D48_pure_np = np.stack([D48_l[i] + cc[None, :] for i in range(M)], axis=0)
    ctrl_r_pool = Xr[c_r_idx].astype(np.float32)
    real_deg_preds = {
        "STATE_Official": np.vstack(Q_st_pure_l),
        "CrossLine_Ridge": ind["CrossLine_Ridge"][ii],
        "CPA_Disentangled_AE": ind["CPA_Disentangled_AE"][ii],
        "Energy_SetNN": ind["Energy_SetNN"][ii],
    }
    real_deg_res = {}
    if len(ctrl_r_pool) >= 4 * 32 + 120:
        N_DEG_TRIALS = 40
        trial_naive = {mn: [] for mn in real_deg_preds}
        trial_kfold = {mn: [] for mn in real_deg_preds}
        D_cat, E_cat = [], []
        for _ in range(N_DEG_TRIALS):
            ci = rng.choice(len(ctrl_r_pool), size=4 * 32 + 120, replace=False)
            cf = [ctrl_r_pool[ci[k * 32 : (k + 1) * 32]].mean(axis=0) for k in range(4)]
            ct = ctrl_r_pool[ci[128:]]
            ctm = ct.mean(axis=0)
            per_m_n = {mn: [] for mn in real_deg_preds}
            per_m_k = {mn: [] for mn in real_deg_preds}
            for i in range(M):
                d_m = D48_pure_np[i, :16].mean(axis=0)
                top20 = np.argsort(np.abs(d_m))[-20:]
                perm = rng.permutation(48)
                si, ti = perm[:24], perm[24:]
                mu_tr = (R48_raw_np[i, ti][:, top20].mean(axis=0) - ctm[top20]).astype(np.float64)
                v_tp = float(R48_raw_np[i, ti][:, top20].var(axis=0, ddof=1).sum() / 24.0)
                v_tc = float(ct[:, top20].var(axis=0, ddof=1).sum() / float(len(ct)))
                D_cat.append(d_m[top20].astype(np.float64)); E_cat.append(mu_tr)
                folds = [R48_raw_np[i, si[k * 6 : (k + 1) * 6]][:, top20].mean(axis=0).astype(np.float64) - cf[k][top20] for k in range(4)]
                y_mean = np.mean(folds, axis=0)
                for mn, P_mat in real_deg_preds.items():
                    mu_hat = P_mat[i, top20].astype(np.float64)
                    tr_r = float(((mu_hat - mu_tr) ** 2).sum() - v_tp - v_tc)
                    rn = float(((mu_hat - y_mean) ** 2).sum())
                    rk = sum(float(((mu_hat - folds[a]) * (mu_hat - folds[b_])).sum()) for a in range(4) for b_ in range(a + 1, 4)) / 6.0
                    per_m_n[mn].append(rn - tr_r); per_m_k[mn].append(rk - tr_r)
            for mn in real_deg_preds:
                trial_naive[mn].append(per_m_n[mn]); trial_kfold[mn].append(per_m_k[mn])
        a_s, a_m, a_f = theorem5c_Iplus_decomp(np.concatenate(D_cat), np.concatenate(E_cat))
        for mn in real_deg_preds:
            na = np.asarray(trial_naive[mn], dtype=np.float64)  # (N_DEG_TRIALS, M)
            ka = np.asarray(trial_kfold[mn], dtype=np.float64)
            na_tr_means = na.mean(axis=1); ka_tr_means = ka.mean(axis=1)
            real_deg_res[mn] = {
                "n_trials": N_DEG_TRIALS, "M_targets": M,
                "naive_bias": float(na.mean()), "naive_bias_se": float(na_tr_means.std(ddof=1) / math.sqrt(N_DEG_TRIALS)),
                "naive_rmse": float(np.sqrt((na * na).mean())),
                "kfold_bias": float(ka.mean()), "kfold_bias_se": float(ka_tr_means.std(ddof=1) / math.sqrt(N_DEG_TRIALS)),
                "kfold_rmse": float(np.sqrt((ka * ka).mean())),
                "thm5c_A_sel": a_s, "thm5c_A_mag": a_m, "thm5c_A_flip": a_f,
            }

    # 4. Dual-Budget Distributional Energy Distance R_{48,12} with symmetrized A/B swap + V-stat Corollary 2c check!
    M_ed = min(100, M)
    P_ed = torch.stack(P_clouds_t[:M_ed], dim=0)
    D_ed = D48_t[:M_ed]; R_ed = R48_t[:M_ed]
    w_ref_ed = win_rate_from_dist_matrix(fast_energy_distance_matrix_equal_size(P_ed, R_ed))
    ed_cs = 2.0 * (M_ed - 1) / float(M_ed)
    ed_cg, ed_vg, ed_dg, ed_bg = [], [], [], []
    ed_cm, ed_vm, ed_dm, ed_bm = [], [], [], []
    for _ in range(15):
        pm = rng.permutation(M_ed); ih = np.zeros(M_ed, dtype=bool); ih[pm[: M_ed // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
        D_perm = torch.stack([D_ed[i, rng.permutation(48)] for i in range(M_ed)], dim=0)

        def eval_ed_once(mask_h, couple_mq, vstat=False):
            mt = torch.tensor(mask_h, device=DEVICE)
            hi, li = np.where(mask_h)[0], np.where(~mask_h)[0]
            Yh = D_perm[hi, :48].to(torch.float64); Yl = D_perm[li, :12].to(torch.float64)
            Xh = P_ed[hi, :48].to(torch.float64); Xl = (P_ed[li, :12] if couple_mq else P_ed[li, :48]).to(torch.float64)
            dh_div = (48.0 * 48.0) if vstat else (48.0 * 47.0)
            dl_div = float(Xl.shape[1] * Xl.shape[1]) if vstat else float(Xl.shape[1] * (Xl.shape[1] - 1))
            yl_div = (12.0 * 12.0) if vstat else (12.0 * 11.0)
            wxh = torch.cdist(Xh, Xh).sum(dim=(1, 2)) / dh_div
            wxl = torch.cdist(Xl, Xl).sum(dim=(1, 2)) / dl_div
            wyh = torch.cdist(Yh, Yh).sum(dim=(1, 2)) / dh_div
            wyl = torch.cdist(Yl, Yl).sum(dim=(1, 2)) / yl_div
            def bc(Xa, Yb):
                na, ba, d = Xa.shape; nb, bb, _ = Yb.shape
                return torch.cdist(Xa.reshape(na * ba, d), Yb.reshape(nb * bb, d)).reshape(na, ba, nb, bb).mean(dim=(1, 3))
            dist = torch.empty((M_ed, M_ed), device=DEVICE, dtype=torch.float64)
            ht, lt = torch.tensor(hi, device=DEVICE), torch.tensor(li, device=DEVICE)
            dist[ht[:, None], ht[None, :]] = 2.0 * bc(Xh, Yh) - wxh[:, None] - wyh[None, :]
            dist[ht[:, None], lt[None, :]] = 2.0 * bc(Xh, Yl) - wxh[:, None] - wyl[None, :]
            dist[lt[:, None], ht[None, :]] = 2.0 * bc(Xl, Yh) - wxl[:, None] - wyh[None, :]
            dist[lt[:, None], lt[None, :]] = 2.0 * bc(Xl, Yl) - wxl[:, None] - wyl[None, :]
            diag = dist.diag().unsqueeze(1)
            wins = (dist - diag > 1e-12).to(torch.float64) + 0.5 * ((dist - diag).abs() <= 1e-12).to(torch.float64)
            gap = (wins[mt.unsqueeze(1) & (~mt).unsqueeze(0)].mean().item() - wins[(~mt).unsqueeze(1) & mt.unsqueeze(0)].mean().item()) * 100.0
            return gap, win_rate_from_dist_matrix(dist)

        gcA, wcA = eval_ed_once(ih, True, False); gcB, _ = eval_ed_once(~ih, True, False)
        gvA, wvA = eval_ed_once(ih, True, True); gvB, _ = eval_ed_once(~ih, True, True)
        gdA, wdA = eval_ed_once(ih, False, False); gdB, _ = eval_ed_once(~ih, False, False)
        wA = torch.zeros(M_ed, device=DEVICE, dtype=torch.float64)
        wB = torch.zeros(M_ed, device=DEVICE, dtype=torch.float64)
        for _ in range(15):
            YA = torch.stack([D_perm[i, rng.choice(48 if ih[i] else 12, size=12, replace=False)] for i in range(M_ed)], dim=0)
            YB = torch.stack([D_perm[i, rng.choice(12 if ih[i] else 48, size=12, replace=False)] for i in range(M_ed)], dim=0)
            wA += win_rate_from_dist_matrix(fast_energy_distance_matrix_equal_size(P_ed, YA)) / 15.0
            wB += win_rate_from_dist_matrix(fast_energy_distance_matrix_equal_size(P_ed, YB)) / 15.0
        ed_cg.append(0.5 * (gcA + gcB)); ed_vg.append(0.5 * (gvA + gvB)); ed_dg.append(0.5 * (gdA + gdB))
        ed_bg.append(0.5 * (float((wA[ih_t] - wB[ih_t]).mean().item()) + float((wB[~ih_t] - wA[~ih_t]).mean().item())) * 100.0 * ed_cs)
        ed_cm.append(float(((wcA - w_ref_ed) ** 2).mean().item()))
        ed_vm.append(float(((wvA - w_ref_ed) ** 2).mean().item()))
        ed_dm.append(float(((wdA - w_ref_ed) ** 2).mean().item()))
        ed_bm.append(float(((wA - w_ref_ed) ** 2).mean().item()))

    ed_res = {
        "M_ed": M_ed, "ref_R48_48_macro": float(w_ref_ed.mean().item()),
        "coupled_G_alloc_pp": float(np.mean(ed_cg)), "vstat_coupled_G_alloc_pp": float(np.mean(ed_vg)),
        "decoupled_G_alloc_pp": float(np.mean(ed_dg)),
        "dual_budget_BS_G_alloc_pp": float(np.mean(ed_bg)),
        "dual_budget_BS_G_alloc_se_pp": float(np.std(ed_bg, ddof=1) / math.sqrt(len(ed_bg))),
        "mse_coupled": float(np.mean(ed_cm)), "mse_vstat_coupled": float(np.mean(ed_vm)),
        "mse_decoupled": float(np.mean(ed_dm)), "mse_dual_budget_BS": float(np.mean(ed_bm)),
    }
    el = round(time.time() - t0, 2)
    print(f"[E1 TrackC STATE {cl.upper()}] {el}s | M={M} | sq_l2 tau: raw={metrics_out['sq_l2']['raw_un_vs_bal48']['kendall_tau']:.3f} -> BS-Deb={metrics_out['sq_l2']['bs_debiased_un_vs_bal48']['kendall_tau']:.3f} | per-rep rev: raw={metrics_out['sq_l2']['per_rep_reversals_mean']['raw']:.2f} -> BS-Deb={metrics_out['sq_l2']['per_rep_reversals_mean']['bs_debiased']:.2f} | STATE mse_b48: raw={metrics_out['sq_l2']['models']['STATE_Official']['mse_b48']['raw']:.5f} -> BS-Deb={metrics_out['sq_l2']['models']['STATE_Official']['mse_b48']['bs_debiased']:.5f} | ED mse: {ed_res['mse_coupled']:.5f}->{ed_res['mse_dual_budget_BS']:.5f} (BS_G={ed_res['dual_budget_BS_G_alloc_pp']:+.2f}+/-{ed_res['dual_budget_BS_G_alloc_se_pp']:.2f}pp)", flush=True)
    return {"cell_line": cl, "M_eligible": M, "elapsed_sec": el, "metrics": metrics_out, "budget_profile": profile, "real_model_deg": real_deg_res, "dual_budget_energy_distance": ed_res}


def main():
    mode = sys.argv[1]  # "subset", "full_ab", or "full_c"
    out_path = sys.argv[2]
    t0 = time.time()
    ut = run_all_tests()
    ceg_set = set(pd.read_csv(CEG_PATH, sep="\t")["GENE"].astype(str))
    neg_set = set(pd.read_csv(NEG_PATH, sep="\t")["GENE"].astype(str))

    payload = {"candidate_id": "e1_bs_eval_flagship", "mode": mode, "device": str(DEVICE), "unit_tests": ut}
    if mode == "subset":
        payload["track_a_subset"] = {cl: eval_track_a_screen(cl, ceg_set, neg_set, [42, 142]) for cl in ["k562", "rpe1"]}
        payload["track_c_subset"] = {"k562": eval_track_c_state_line("k562", run_profile=False)}
    elif mode == "full_ab":
        payload["track_a_crispri_4screens"] = {cl: eval_track_a_screen(cl, ceg_set, neg_set, [42, 142, 242]) for cl in ["k562", "rpe1", "hepg2", "jurkat"]}
        payload["track_b_donor_rep_context_4screens"] = {
            "op3_pbmc_donors": eval_track_b_op3(),
            "srivatsan20_sciplex3": eval_track_b_generic("Srivatsan20_MCF7_RepDisjoint", "srivatsan20_highest_dose_processed.h5ad", "perturbation", "control", "replicate", 12, 36),
            "norman19_crispra": eval_track_b_generic("Norman19_CRISPRa_GEMDisjoint", "norman19_processed.h5ad", "perturbation", "control", "gemgroup", 12, 36),
            "frangieh21_melanoma": eval_track_b_generic("Frangieh21_ContextDisjoint", "frangieh21_processed.h5ad", "perturbation", "control", "perturbation_2", 12, 36),
        }
    elif mode == "full_c":
        payload["track_c_state_4lines_10models"] = {cl: eval_track_c_state_line(cl, run_profile=True) for cl in ["k562", "rpe1", "hepg2", "jurkat"]}
    else:
        raise ValueError(f"Unknown mode: {mode}")

    payload["total_elapsed_sec"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[E1 {mode.upper()} DONE] {payload['total_elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
