#!/usr/bin/env python3
"""
Valid Track A OLS Inference & Target-Cluster Gallery Bootstrap for Ticket 157:
  - Confounder-adjusted HC3 OLS
  - Single-partition pairs & shared-gallery target-cluster bootstrap (eliminating 1/sqrt(3) cross-partition shrinkage)
  - Coupled multi-rep shared-gallery target-cluster bootstrap for Mixed 16/48 within a single partition
  - Nested partition-target variance: SE_valid = sqrt(mean_s Var_gal^(s) + Var_part(beta_hat^(s)))
"""
import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch


def build_ols_design(n_cells, ceg_f, neg_f, eff_n, tr_s, umi_l, mito_l):
    """Exact match to reb2_ols_bootstrap.py / run_e1_flagship.py design matrix."""
    cols = {
        "log_n": np.log(np.asarray(n_cells, dtype=np.float64)),
        "eff_norm": np.asarray(eff_n, dtype=np.float64),
        "tr_Sigma": np.asarray(tr_s, dtype=np.float64),
        "log_umi": np.asarray(umi_l, dtype=np.float64),
        "mito": np.asarray(mito_l, dtype=np.float64),
    }
    if 3 <= sum(ceg_f) <= len(ceg_f) - 3:
        cols["CEGv2"] = np.asarray(ceg_f, dtype=np.float64)
    if 3 <= sum(neg_f) <= len(neg_f) - 3:
        if "CEGv2" not in cols or not np.all((np.array(ceg_f) + np.array(neg_f)) == 1):
            cols["NEGv1"] = np.asarray(neg_f, dtype=np.float64)
    X_df = pd.DataFrame(cols)
    X_mat = sm.add_constant(X_df, has_constant="add")
    assert np.linalg.matrix_rank(X_mat.values) == X_mat.shape[1], "Rank-deficient OLS design!"
    return X_mat


def fit_hc3_ols(bias_pp, X_mat, ceg_f, neg_f):
    y = np.asarray(bias_pp, dtype=np.float64)
    fit = sm.OLS(y, X_mat).fit(cov_type="HC3")
    cov_tbl = {}
    for col in X_mat.columns:
        cov_tbl[col] = {
            "beta": float(fit.params[col]),
            "se_hc3": float(fit.bse[col]),
            "t_hc3": float(fit.tvalues[col]),
            "p_hc3": float(fit.pvalues[col]),
        }
    return {
        "n_M": int(len(y)),
        "n_CEGv2": int(sum(ceg_f)),
        "n_NEGv1": int(sum(neg_f)),
        "beta_log_n_pp": float(fit.params["log_n"]),
        "se_log_n_hc3": float(fit.bse["log_n"]),
        "t_log_n_hc3": float(fit.tvalues["log_n"]),
        "p_log_n_hc3": float(fit.pvalues["log_n"]),
        "beta_CEGv2_pp": float(fit.params["CEGv2"]) if "CEGv2" in fit.params else None,
        "p_CEGv2_hc3": float(fit.pvalues["CEGv2"]) if "CEGv2" in fit.pvalues else None,
        "beta_NEGv1_pp": float(fit.params["NEGv1"]) if "NEGv1" in fit.params else None,
        "p_NEGv1_hc3": float(fit.pvalues["NEGv1"]) if "NEGv1" in fit.pvalues else None,
        "r2": float(fit.rsquared),
        "covariates": cov_tbl,
    }


def _summarize_boot(beta_obs, boot_arr):
    lo, hi = np.percentile(boot_arr, [2.5, 97.5])
    se = float(boot_arr.std(ddof=1))
    p_two = float((1.0 + np.sum(np.abs(boot_arr - beta_obs) >= abs(beta_obs) - 1e-12)) / float(len(boot_arr) + 1))
    return {
        "se_boot": se,
        "ci95_boot": [float(lo), float(hi)],
        "p_boot_two_sided": p_two,
        "mean_boot": float(boot_arr.mean()),
    }


@torch.no_grad()
def _gallery_boot_betas_gpu(X_t, dist_est_kmm, dist_ref_mm, idx_t, logn_col):
    """Computes shared-gallery target-cluster bootstrap OLS slopes for a given idx_t (n_boot, M)."""
    dev = dist_ref_mm.device
    n_boot, M = idx_t.shape
    if dist_est_kmm.ndim == 2:
        dist_est_kmm = dist_est_kmm.unsqueeze(0)
    mask_off = ~torch.eye(M, dtype=torch.bool, device=dev)

    Xb = X_t[idx_t]  # (n_boot, M, p)
    Xt = Xb.transpose(1, 2)
    XtX = Xt @ Xb

    boot_gal = np.empty(n_boot, dtype=np.float64)
    chunk = 40 if dist_est_kmm.shape[0] > 1 else 250
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        ic = idx_t[s:e]
        D_ref_c = dist_ref_mm[ic[:, :, None], ic[:, None, :]]
        diff_r = D_ref_c - D_ref_c.diagonal(dim1=1, dim2=2).unsqueeze(2)
        wins_r = 0.5 * ((diff_r > 1e-12).to(torch.float64) + (diff_r >= -1e-12).to(torch.float64))
        w_ref_c = (wins_r * mask_off[None, :, :]).sum(dim=2) / float(M - 1)
        del D_ref_c, diff_r, wins_r

        D_est_c = dist_est_kmm[:, ic[:, :, None], ic[:, None, :]]
        diff_e = D_est_c - D_est_c.diagonal(dim1=2, dim2=3).unsqueeze(3)
        wins_e = 0.5 * ((diff_e > 1e-12).to(torch.float64) + (diff_e >= -1e-12).to(torch.float64))
        w_est_c = (wins_e * mask_off[None, None, :, :]).sum(dim=3).mean(dim=0) / float(M - 1)
        del D_est_c, diff_e, wins_e

        y_gal_c = (w_est_c - w_ref_c) * 100.0
        sol_c = torch.linalg.solve(XtX[s:e], Xt[s:e] @ y_gal_c.unsqueeze(-1))
        boot_gal[s:e] = sol_c[:, logn_col, 0].cpu().numpy()
    return boot_gal


@torch.no_grad()
def bootstrap_ols_pairs_and_gallery(
    bias_pp,
    X_mat,
    dist_est_kmm,
    dist_ref_mm,
    n_boot=2000,
    seed=42,
):
    dev = dist_ref_mm.device
    M, _ = X_mat.shape
    logn_col = list(X_mat.columns).index("log_n")
    X_t = torch.tensor(X_mat.values, device=dev, dtype=torch.float64)
    y_t = torch.tensor(np.asarray(bias_pp, dtype=np.float64), device=dev, dtype=torch.float64)

    beta_gpu = float(torch.linalg.lstsq(X_t, y_t.unsqueeze(-1)).solution[logn_col, 0].item())
    beta_obs = float(np.linalg.lstsq(X_mat.values, np.asarray(bias_pp, dtype=np.float64), rcond=None)[0][logn_col])
    assert abs(beta_gpu - beta_obs) < 1e-8, f"GPU lstsq mismatch: {beta_gpu} vs {beta_obs}"

    rng = np.random.default_rng(seed)
    idx_np = rng.integers(0, M, size=(n_boot, M))
    idx_t = torch.tensor(idx_np, device=dev, dtype=torch.long)

    Xb = X_t[idx_t]
    yb = y_t[idx_t].unsqueeze(-1)
    Xt = Xb.transpose(1, 2)
    boot_pairs = torch.linalg.solve(Xt @ Xb, Xt @ yb)[:, logn_col, 0].cpu().numpy()
    boot_gal = _gallery_boot_betas_gpu(X_t, dist_est_kmm, dist_ref_mm, idx_t, logn_col)

    summary = {
        "n_boot": int(n_boot),
        "pairs_bootstrap": _summarize_boot(beta_obs, boot_pairs),
        "shared_gallery_bootstrap": _summarize_boot(beta_obs, boot_gal),
    }
    return summary, boot_pairs, boot_gal


@torch.no_grad()
def bootstrap_ols_coupled_mixed(
    X_mat_list,
    dist_est_list,
    dist_ref_mm,
    obs_betas,
    n_boot=2000,
    seed=42,
):
    """
    Coupled single-partition target-cluster gallery bootstrap for Mixed 16/48:
    uses ONE shared idx_t (n_boot, M) across all R=12 allocation realizations on partition s,
    averaging beta_r^(b) over r=0..R-1 inside each bootstrap draw b so there is zero 1/sqrt(R) shrinkage.
    """
    dev = dist_ref_mm.device
    R = len(X_mat_list)
    M = X_mat_list[0].shape[0]
    logn_col = list(X_mat_list[0].columns).index("log_n")
    rng = np.random.default_rng(seed)
    idx_t = torch.tensor(rng.integers(0, M, size=(n_boot, M)), device=dev, dtype=torch.long)

    rep_boot_gal = np.zeros((R, n_boot), dtype=np.float64)
    for r in range(R):
        X_t = torch.tensor(X_mat_list[r].values, device=dev, dtype=torch.float64)
        rep_boot_gal[r] = _gallery_boot_betas_gpu(X_t, dist_est_list[r], dist_ref_mm, idx_t, logn_col)

    coupled_boot = rep_boot_gal.mean(axis=0)
    beta_mean = float(np.mean(obs_betas))
    summary = _summarize_boot(beta_mean, coupled_boot)
    summary["n_boot"] = int(n_boot)
    summary["n_reps_coupled"] = int(R)
    return summary, coupled_boot


def compute_nested_partition_variance(part_betas, part_ses_gal, part_ses_hc3=None):
    """
    Nested partition-target variance:
      SE_valid = sqrt(mean_s Var_gal^(s) + Var_part(beta_hat^(s)))
    """
    b = np.asarray(part_betas, dtype=np.float64)
    se_g = np.asarray(part_ses_gal, dtype=np.float64)
    mean_b = float(np.mean(b))
    within_var_gal = float(np.mean(se_g ** 2))
    between_var_part = float(np.var(b, ddof=1)) if len(b) > 1 else 0.0
    se_valid_gal = float(math.sqrt(within_var_gal + between_var_part))
    z_gal = float(mean_b / max(se_valid_gal, 1e-12))
    p_valid_gal = float(math.erfc(abs(z_gal) / math.sqrt(2.0)))

    out = {
        "mean_beta_log_n_pp": mean_b,
        "within_var_gal": within_var_gal,
        "between_var_part": between_var_part,
        "se_valid_gal": se_valid_gal,
        "z_valid_gal": z_gal,
        "p_valid_gal": p_valid_gal,
        "ci95_valid_gal": [float(mean_b - 1.959963984540054 * se_valid_gal), float(mean_b + 1.959963984540054 * se_valid_gal)],
    }
    if part_ses_hc3 is not None:
        se_h = np.asarray(part_ses_hc3, dtype=np.float64)
        within_var_hc3 = float(np.mean(se_h ** 2))
        se_valid_hc3 = float(math.sqrt(within_var_hc3 + between_var_part))
        z_hc3 = float(mean_b / max(se_valid_hc3, 1e-12))
        p_valid_hc3 = float(math.erfc(abs(z_hc3) / math.sqrt(2.0)))
        out.update({
            "within_var_hc3": within_var_hc3,
            "se_valid_hc3": se_valid_hc3,
            "z_valid_hc3": z_hc3,
            "p_valid_hc3": p_valid_hc3,
        })
    return out
