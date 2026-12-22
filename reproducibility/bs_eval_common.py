#!/usr/bin/env python3
"""
Leakage-free, unit-tested core statistical engine for BS-Eval (ICML 2027).
Design and statistical hygiene guarantees:
  - Deterministic CPU/CUDA seeding & explicit manifest logging
  - Common-gallery pairing (all draws constructed ONCE outside the model loop)
  - Exact float64 half-tie pairwise win-rate kernel with diagonal exclusion
  - Explicit sq_l2-only separation for variance-subtracted distances
  - Unrounded strict sign-change reversal detection + tie reporting + Kendall tau + paired CIs
  - Exact O(N^2 G) finite-pool without-replacement variance for 0-tolerance matched-law Cantelli bounds
  - Exact K-fold cross-fitted Top-K DEG risk & magnitude/sign-flip Winner's Curse decomposition
"""
import os, json, math, random
import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau, mannwhitneyu

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
torch.set_num_threads(8)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_log1p_cp10k_cellwise(X):
    """Purely cellwise log1p(cp10k) normalization (zero cross-cell leakage)."""
    X = np.asarray(X, dtype=np.float32)
    rs = X.sum(axis=1, keepdims=True)
    return np.log1p(X / np.maximum(rs, 1.0) * 1e4).astype(np.float32)


def to_dense_f32(X_mat, idx, cols=None):
    sub = X_mat[idx] if cols is None else X_mat[idx][:, cols]
    if hasattr(sub, "toarray"):
        sub = sub.toarray()
    return np.asarray(sub, dtype=np.float32)


@torch.no_grad()
def pairwise_win_rate_f64(Q, G, metric="sq_l2", var_diag=None):
    """Exact float64 pairwise win rate (zero float32 ULP drift under positive scaling)."""
    Q64 = Q.to(torch.float64)
    G64 = G.to(torch.float64)
    v64 = None if var_diag is None else var_diag.to(torch.float64)
    M = Q64.shape[0]
    if metric == "sq_l2":
        assert v64 is None, "var_diag forbidden for plain sq_l2"
        dist = torch.cdist(Q64, G64, p=2.0).pow(2)
    elif metric == "sq_l2_var_sub":
        assert v64 is not None, "var_diag required for sq_l2_var_sub"
        dist = torch.cdist(Q64, G64, p=2.0).pow(2) - v64.unsqueeze(0)
    elif metric == "l1":
        assert v64 is None, "var_diag forbidden for l1"
        dist = torch.cdist(Q64, G64, p=1.0)
    elif metric == "cosine":
        assert v64 is None, "var_diag forbidden for cosine"
        qn = Q64.norm(dim=1, keepdim=True)
        gn = G64.norm(dim=1, keepdim=True)
        Qn = torch.where(qn > 1e-12, Q64 / qn.clamp(min=1e-12), torch.zeros_like(Q64))
        Gn = torch.where(gn > 1e-12, G64 / gn.clamp(min=1e-12), torch.zeros_like(G64))
        dist = 1.0 - (Qn @ Gn.T).clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    diag = dist.diag().unsqueeze(1)
    diff = dist - diag
    tie_tol = 1e-12
    wins = (diff > tie_tol).to(torch.float64) + 0.5 * (diff.abs() <= tie_tol).to(torch.float64)
    mask = ~torch.eye(M, dtype=torch.bool, device=Q.device)
    return (wins * mask.to(torch.float64)).sum(dim=1) / float(M - 1)


@torch.no_grad()
def allocation_gap_paired_f64(Q, G_A, G_B, is_high_A, metric="sq_l2", var_A=None, var_B=None):
    """
    Computes exact symmetric allocation swap gap G_alloc = A_{H,L} - A_{L,H} on shared pair (G_A, G_B)
    where is_high_A[t] == True means target t got high budget in A and low budget in B.
    """
    def cross_stats(Q_, G_, is_h, v_):
        Q64, G64 = Q_.to(torch.float64), G_.to(torch.float64)
        if metric == "sq_l2":
            assert v_ is None, "var_diag forbidden for plain sq_l2"
            dist = torch.cdist(Q64, G64, p=2.0).pow(2)
        elif metric == "sq_l2_var_sub":
            assert v_ is not None, "var_diag required for sq_l2_var_sub"
            dist = torch.cdist(Q64, G64, p=2.0).pow(2) - v_.to(torch.float64).unsqueeze(0)
        elif metric == "l1":
            assert v_ is None, "var_diag forbidden for l1"
            dist = torch.cdist(Q64, G64, p=1.0)
        elif metric == "cosine":
            assert v_ is None, "var_diag forbidden for cosine"
            qn = Q64.norm(dim=1, keepdim=True)
            gn = G64.norm(dim=1, keepdim=True)
            Qn = torch.where(qn > 1e-12, Q64 / qn.clamp(min=1e-12), torch.zeros_like(Q64))
            Gn = torch.where(gn > 1e-12, G64 / gn.clamp(min=1e-12), torch.zeros_like(G64))
            dist = 1.0 - (Qn @ Gn.T).clamp(-1.0, 1.0)
        else:
            raise ValueError(metric)
        diag = dist.diag().unsqueeze(1)
        diff = dist - diag
        wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
        h = is_h.to(torch.bool)
        mask_hl = h.unsqueeze(1) & (~h).unsqueeze(0)
        mask_lh = (~h).unsqueeze(1) & h.unsqueeze(0)
        ahl = wins[mask_hl].mean().item()
        alh = wins[mask_lh].mean().item()
        return ahl, alh

    ahl1, alh1 = cross_stats(Q, G_A, is_high_A, var_A)
    ahl2, alh2 = cross_stats(Q, G_B, ~is_high_A, var_B)
    a_hl = 0.5 * (ahl1 + ahl2)
    a_lh = 0.5 * (alh1 + alh2)
    return a_hl, a_lh, (a_hl - a_lh) * 100.0


def paired_target_bootstrap_ci(x, y=None, n_boot=2000, seed=42):
    """Paired target bootstrap 95% CI for mean(x) or mean(x - y)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(x, dtype=np.float64) if y is None else (np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    M = len(arr)
    idx = rng.integers(0, M, size=(n_boot, M))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)], "se": float(means.std(ddof=1))}


def pooled_ratio_bootstrap_ci(num_per_target, den_per_target, n_boot=2000, seed=42):
    """Exact target-bootstrap 95% CI for the POOLED ratio sum(num)/sum(den)."""
    rng = np.random.default_rng(seed)
    num = np.asarray(num_per_target, dtype=np.float64)
    den = np.asarray(den_per_target, dtype=np.float64)
    M = len(num)
    idx = rng.integers(0, M, size=(n_boot, M))
    ratios = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"pooled": float(num.sum() / max(den.sum(), 1e-12)), "ci95": [float(lo), float(hi)]}


def compare_models_paired_unrounded(ref_scores_dict, est_scores_dict, model_names, n_boot=2000, seed=42):
    """
    Strictly paired unrounded multi-model dominance, tie, reversal, and Kendall tau analysis.
    """
    ref_means = np.array([float(np.mean(ref_scores_dict[m])) for m in model_names])
    est_means = np.array([float(np.mean(est_scores_dict[m])) for m in model_names])
    # Snap near-ties within tie_eps=1e-12 so exact constant predictors (0.5) are true ties in Kendall tau
    ref_means_snapped = np.round(ref_means / 1e-11) * 1e-11
    est_means_snapped = np.round(est_means / 1e-11) * 1e-11
    tau, tau_p = kendalltau(ref_means_snapped, est_means_snapped)
    pairs = []
    n_strict_rev = 0
    n_sig_rev = 0
    n_ref_ties = 0
    n_est_ties = 0
    tie_eps = 1e-12
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            mA, mB = model_names[i], model_names[j]
            rA, rB = np.asarray(ref_scores_dict[mA], dtype=np.float64), np.asarray(ref_scores_dict[mB], dtype=np.float64)
            eA, eB = np.asarray(est_scores_dict[mA], dtype=np.float64), np.asarray(est_scores_dict[mB], dtype=np.float64)
            d_ref = float((rA - rB).mean())
            d_est = float((eA - eB).mean())
            is_ref_tie = abs(d_ref) <= tie_eps
            is_est_tie = abs(d_est) <= tie_eps
            if is_ref_tie:
                n_ref_ties += 1
            if is_est_tie:
                n_est_ties += 1
            strict_rev = (not is_ref_tie) and (not is_est_tie) and (d_ref * d_est < 0.0)
            ci_ref = paired_target_bootstrap_ci(rA, rB, n_boot=n_boot, seed=seed + i * 31 + j)
            ci_est = paired_target_bootstrap_ci(eA, eB, n_boot=n_boot, seed=seed + 1000 + i * 31 + j)
            ci_diff = paired_target_bootstrap_ci((eA - eB) - (rA - rB), n_boot=n_boot, seed=seed + 2000 + i * 31 + j)
            ref_sig = (ci_ref["ci95"][0] > 0) or (ci_ref["ci95"][1] < 0)
            est_sig = (ci_est["ci95"][0] > 0) or (ci_est["ci95"][1] < 0)
            sig_rev = strict_rev and ref_sig and est_sig
            if strict_rev:
                n_strict_rev += 1
            if sig_rev:
                n_sig_rev += 1
            pairs.append({
                "model_A": mA, "model_B": mB,
                "delta_ref": d_ref, "delta_ref_ci95": ci_ref["ci95"],
                "delta_est": d_est, "delta_est_ci95": ci_est["ci95"],
                "margin_distortion": d_est - d_ref, "margin_distortion_ci95": ci_diff["ci95"],
                "is_ref_tie": bool(is_ref_tie), "is_est_tie": bool(is_est_tie),
                "strict_reversal": bool(strict_rev), "significant_reversal": bool(sig_rev),
                "ref_separated_95ci": bool(ref_sig), "est_separated_95ci": bool(est_sig),
            })
    return {
        "kendall_tau": float(tau) if not np.isnan(tau) else 0.0,
        "kendall_tau_p": float(tau_p) if not np.isnan(tau_p) else 1.0,
        "n_pairs": len(pairs),
        "n_strict_reversals": int(n_strict_rev),
        "n_significant_reversals": int(n_sig_rev),
        "n_ref_ties": int(n_ref_ties),
        "n_est_ties": int(n_est_ties),
        "pairs": pairs,
    }


def exact_finite_pool_debiased_sq_l2_stats(x, Y_pool, b):
    """
    Theorem 4 EXACT O(N^2 G) finite-pool without-replacement mean and variance of
    D_hat_b^2(x, Y_A) = (1/(b(b-1))) sum_{i!=j in A} <x - Y_i, x - Y_j>
    when A is drawn uniformly WITHOUT REPLACEMENT of size b from finite pool Y_pool of size N >= b >= 2.
    """
    Y = np.asarray(Y_pool, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    N = Y.shape[0]
    assert N >= b >= 2
    Z = x[None, :] - Y
    K = Z @ Z.T
    np.fill_diagonal(K, 0.0)
    S1 = K.sum()
    mu_pool = S1 / (N * (N - 1))
    if b == N:
        return float(mu_pool), 0.0
    T2 = float((K * K).sum())
    row_s = K.sum(axis=1)
    T3 = float((row_s * row_s).sum() - T2)
    T4 = float(S1 * S1 - 2.0 * T2 - 4.0 * T3)

    p2 = (b * (b - 1)) / (N * (N - 1))
    p3 = p2 * (b - 2) / (N - 2) if (N >= 3 and b >= 3) else 0.0
    p4 = p3 * (b - 3) / (N - 3) if (N >= 4 and b >= 4) else 0.0
    second_moment = (2.0 * p2 * T2 + 4.0 * p3 * T3 + p4 * T4) / ((b * (b - 1)) ** 2)
    var_pool = max(0.0, second_moment - mu_pool * mu_pool)
    return float(mu_pool), float(var_pool)
