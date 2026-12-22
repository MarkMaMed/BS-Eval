#!/usr/bin/env python3
"""
Automated invariance & mathematical exactness unit tests for BS-Eval:
  1. Positive-scaling invariance of cosine pairwise win rate (0.0 error).
  2. Constant predictor sanity check: macro win rate == 0.5 exactly (0.0 error).
  3. Double-swap involution symmetry: G_alloc(A,B) + G_alloc(B,A) == 0.0 (0.0 error).
  4. Equal-budget null symmetry: |G_alloc| < 3.0 pp across 30 random draws under homogeneous pools.
  5. Exact finite-pool U-stat mean/variance vs brute-force enumeration (< 1e-12 error).
  6. Theorem 5(c) I_+ Winner's Curse decomposition factor-of-2 guard on D=[1,0,-2], E=[-1,1,2]
     (must yield A_sel=2.0, A_mag=0.0, A_flip=2.0, catching any 0.5x A_flip misallocation!).
  7. Unbiased tr(Sigma^2) U-statistic exact equality vs brute-force 4-tuple enumeration (< 1e-12 error).
"""
import itertools
import numpy as np
import torch
from bs_eval_common import (
    seed_everything, pairwise_win_rate_f64, allocation_gap_paired_f64,
    exact_finite_pool_debiased_sq_l2_stats
)


def theorem5c_Iplus_decomp(D_arr, E_arr):
    """Exact Theorem 5(c) I_+ masked decomposition (eqs. 1000-1002): returns (A_sel, A_mag, A_flip)."""
    D = np.asarray(D_arr, dtype=np.float64)
    E = np.asarray(E_arr, dtype=np.float64)
    mask = np.abs(D) > 1e-12
    Dv, Ev = D[mask], E[mask]
    denom = float(np.sum(np.abs(Dv)))
    if denom <= 1e-15:
        return 0.0, 0.0, 0.0
    a_sel = float(np.sum(np.abs(Dv) - np.sign(Dv) * Ev)) / denom
    a_mag = float(np.sum(np.abs(Dv) - np.abs(Ev))) / denom
    a_flip = float(np.sum(np.where(Dv * Ev < 0.0, 2.0 * np.abs(Ev), 0.0))) / denom
    return a_sel, a_mag, a_flip


def unbiased_tr_sigma2_ustat(X_sub):
    """Exact unbiased U-statistic estimator of tr(Sigma^2) for n >= 4 i.i.d. vectors (Chen et al., 2010)."""
    X = X_sub.to(torch.float64)
    n = X.shape[0]
    if n < 4:
        Xc = X - X.mean(dim=0, keepdim=True)
        Gm = (Xc @ Xc.T) / float(max(n - 1, 1))
        return max(float((Gm * Gm).sum().item()), 1e-8)
    # Pre-centering leaves the shift-invariant U-stat algebraically identical and improves conditioning!
    Xc = X - X.mean(dim=0, keepdim=True)
    G = Xc @ Xc.T
    G0 = G.clone()
    G0.fill_diagonal_(0.0)
    t1 = float((G0 * G0).sum().item()) / float(n * (n - 1))
    row_sum = G0.sum(dim=1)
    sum_ijk = float((row_sum * row_sum - (G0 * G0).sum(dim=1)).sum().item())
    t2 = -2.0 * sum_ijk / float(n * (n - 1) * (n - 2))
    S_all = float(G0.sum().item())
    sum_ijkl = S_all * S_all - 4.0 * sum_ijk - 2.0 * float((G0 * G0).sum().item())
    t3 = sum_ijkl / float(n * (n - 1) * (n - 2) * (n - 3))
    return max(t1 + t2 + t3, 1e-8)


def run_all_tests():
    seed_everything(12345)
    rng = np.random.default_rng(12345)
    dev = torch.device("cpu")
    M, G = 40, 64
    Q = torch.tensor(rng.normal(size=(M, G)), dtype=torch.float32, device=dev)
    Y = torch.tensor(rng.normal(size=(M, G)), dtype=torch.float32, device=dev)

    # Test 1: Cosine positive-scaling invariance
    w_base = pairwise_win_rate_f64(Q, Y, "cosine")
    max_cos_diff = 0.0
    for s in [0.05, 0.25, 3.7, 100.0]:
        w_s = pairwise_win_rate_f64(Q * s, Y, "cosine")
        max_cos_diff = max(max_cos_diff, float((w_base - w_s).abs().max().item()))
    assert max_cos_diff < 1e-12, f"Cosine scale invariance failed: {max_cos_diff}"

    # Test 2: Constant predictor macro == 0.5
    Q_const = torch.ones((M, G), dtype=torch.float32, device=dev) * 2.5
    const_err = 0.0
    for m in ["sq_l2", "cosine", "l1"]:
        err = abs(float(pairwise_win_rate_f64(Q_const, Y, m).mean().item()) - 0.5)
        const_err = max(const_err, err)
    assert const_err < 1e-12, f"Constant predictor check failed: {const_err}"

    # Test 3: Double-swap involution symmetry
    ih = torch.zeros(M, dtype=torch.bool, device=dev); ih[: M // 2] = True
    Y2 = torch.tensor(rng.normal(size=(M, G)), dtype=torch.float32, device=dev)
    inv_err = 0.0
    for m in ["sq_l2", "cosine", "l1"]:
        _, _, g1 = allocation_gap_paired_f64(Q, Y, Y2, ih, m)
        _, _, g2 = allocation_gap_paired_f64(Q, Y2, Y, ih, m)
        inv_err = max(inv_err, abs(g1 + g2))
    assert inv_err < 1e-12, f"Double swap involution failed: {inv_err}"

    # Test 4: Equal-budget null symmetry
    gaps = []
    for _ in range(30):
        A = torch.tensor(rng.normal(size=(M, G)), dtype=torch.float32, device=dev)
        B = torch.tensor(rng.normal(size=(M, G)), dtype=torch.float32, device=dev)
        _, _, g = allocation_gap_paired_f64(Q, A, B, ih, "sq_l2")
        gaps.append(g)
    null_gap = float(np.mean(gaps))
    assert abs(null_gap) < 3.0, f"Equal-budget null gap too large: {null_gap}"

    # Test 5: Exact finite-pool U-stat mean & variance vs brute-force enumeration
    N_sm, b_sm = 7, 3
    x_sm = rng.normal(size=12)
    P_sm = rng.normal(size=(N_sm, 12)) + 0.5
    mu_ex, var_ex = exact_finite_pool_debiased_sq_l2_stats(x_sm, P_sm, b_sm)
    vals = []
    for comb in itertools.combinations(range(N_sm), b_sm):
        sub = P_sm[list(comb)]
        yb = sub.mean(axis=0)
        v = ((sub - yb[None, :]) ** 2).sum() / float(b_sm * (b_sm - 1))
        vals.append(float(((x_sm - yb) ** 2).sum() - v))
    vals = np.array(vals)
    mu_err = abs(mu_ex - float(vals.mean()))
    var_err = abs(var_ex - float(vals.var(ddof=0)))
    assert mu_err < 1e-12 and var_err < 1e-12, f"Exact finite-pool stats err: {mu_err}, {var_err}"

    # Test 6: Theorem 5(c) I_+ factor-of-2 guard on D=[1.0, 0.0, -2.0], E=[-1.0, 1.0, 2.0]
    a_sel, a_mag, a_flip = theorem5c_Iplus_decomp([1.0, 0.0, -2.0], [-1.0, 1.0, 2.0])
    thm5c_err = max(abs(a_sel - 2.0), abs(a_mag - 0.0), abs(a_flip - 2.0), abs(a_sel - (a_mag + a_flip)))
    assert thm5c_err < 1e-14, f"Theorem 5(c) I_+ check failed: {(a_sel, a_mag, a_flip)}"

    # Test 7: Unbiased tr(Sigma^2) U-stat exact equality vs brute-force 4-tuple sum on n=6 non-zero-mean vectors
    X6 = rng.normal(size=(6, 10)) + 3.5
    u_fast = unbiased_tr_sigma2_ustat(torch.tensor(X6, dtype=torch.float64))
    bf_sum, cnt = 0.0, 0
    for i, j, k, l in itertools.permutations(range(6), 4):
        bf_sum += 0.25 * float(np.dot(X6[i] - X6[j], X6[k] - X6[l]) ** 2)
        cnt += 1
    u_bf = bf_sum / float(cnt)
    tr_s2_err = abs(u_fast - u_bf)
    assert tr_s2_err < 1e-11, f"Unbiased tr(Sigma^2) U-stat mismatch: {tr_s2_err}"

    report = {
        "test1_cosine_scale_invariance_max_diff": max_cos_diff,
        "test2_constant_predictor_macro_err": const_err,
        "test3_double_swap_involution_err": inv_err,
        "test4_equal_budget_null_gap_pp": null_gap,
        "test5_exact_finite_pool_mu_err": mu_err,
        "test5_exact_finite_pool_var_err": var_err,
        "test6_thm5c_Iplus_factor2_err": thm5c_err,
        "test7_unbiased_tr_sigma2_ustat_err": tr_s2_err,
        "all_passed": True,
    }
    print("[UNIT TESTS PASS]", report, flush=True)
    return report


if __name__ == "__main__":
    run_all_tests()
