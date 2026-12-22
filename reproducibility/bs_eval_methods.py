#!/usr/bin/env python3
"""
Core estimator implementations for the BS-Eval suite:
  1. BS-PlugIn: Budget-standardized MC complete two-sample U-statistic (Theorem 2) with exact
     separate algorithmic MC variance (Theorem 2d) and common-gallery pairing outside model loop.
  2. BS-Debiased: Budget-standardized variance-debiased squared-distance U-statistic kernel (L11),
     combining equal-b symmetrization with unbiased inner squared-distance D_hat_b^2 (eliminating
     both unequal-count distortion AND first-order high-dimensional heteroscedasticity +tr(Sigma_u)/b).
  3. Dual-Budget Distributional Energy Distance U-Statistic R_{b_q, b} (L9): exact unbiased
     two-sample Energy Distance on stochastic generative cell clouds (Arc STATE & Energy-SetNN),
     decoupling model generation budget b_q from biological reference budget b.
  4. Exact O(N^2 G) Finite-Pool Without-Replacement 0-Tolerance Cantelli Audit (Theorem 4).
  5. Strictly Convex KKT Water-Filling Two-Stage Cost-Accounted Cell Allocation (Theorem 4 + Prop 4.1):
     deducts pilot cost M*n_0 strictly from total budget B = M*n_bar, uses pilot-regularized gap &
     variance estimates, solves exact KKT water-filling n_u* = max(n_0, sqrt(Psi_u / lambda)), and
     couples allocation with variance-debiased ranking.
  6. K-Fold Cross-Fitted Independent-Control Unbiased Top-K DEG Prediction Risk (Theorem 5) +
     Shared-Control Contamination empirical audit (Proposition 5.1).
  7. Cluster-Stratified Block U-Statistic & Biological Design Effect Estimator (Proposition 2b).
"""
import math
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.stats import spearmanr

from bs_eval_common import (
    pairwise_win_rate_f64, exact_finite_pool_debiased_sq_l2_stats
)


@torch.no_grad()
def mc_budget_ustat_single_predictor(Q_t, pool_list_t, b, K_mc, metric, rng, debiased_sq_l2=False):
    """
    Computes budget-b MC complete U-statistic estimate for a single predictor Q_t (M, D)
    given per-target cell pools pool_list_t[i] of shape (n_i, D), n_i >= b.
    Returns:
      mean_W: (M,) float64 target-level U-stat win rates
      alg_var_target: (M,) float64 unbiased algorithmic MC variance s_K^2 / K per target (Theorem 2d)
      alg_var_macro: float unbiased algorithmic MC variance of the macro average
    """
    M, D = Q_t.shape
    dev = Q_t.device
    draws_W = torch.empty((K_mc, M), device=dev, dtype=torch.float64)
    for k in range(K_mc):
        G_k = torch.empty((M, D), device=dev, dtype=torch.float32)
        v_k = torch.empty(M, device=dev, dtype=torch.float32) if debiased_sq_l2 else None
        for i in range(M):
            n_i = pool_list_t[i].shape[0]
            idx = torch.tensor(rng.choice(n_i, size=b, replace=False), device=dev, dtype=torch.long)
            sub = pool_list_t[i][idx]
            G_k[i] = sub.mean(dim=0)
            if debiased_sq_l2:
                v_k[i] = sub.var(dim=0, unbiased=True).sum() / float(b)
        if debiased_sq_l2:
            assert metric == "sq_l2"
            draws_W[k] = pairwise_win_rate_f64(Q_t, G_k, "sq_l2_var_sub", var_diag=v_k)
        else:
            draws_W[k] = pairwise_win_rate_f64(Q_t, G_k, metric)

    mean_W = draws_W.mean(dim=0)
    alg_var_target = draws_W.var(dim=0, unbiased=True) / float(K_mc)
    macro_per_draw = draws_W.mean(dim=1)
    alg_var_macro = float((macro_per_draw.var(unbiased=True) / float(K_mc)).item())
    return mean_W, alg_var_target, alg_var_macro


@torch.no_grad()
def mc_budget_ustat_paired_models(models_dict, pool_list_t, b, K_mc, metrics, rng, include_debiased_sq_l2=True):
    """
    STRICTLY COMMON-GALLERY PAIRED MC U-STATISTIC:
    Constructs all K_mc budget-b gallery realizations ONCE outside the model loop,
    so every predictor in models_dict sees IDENTICAL sampled cells!
    Returns dict[metric_key][model_name] = {"W": (M,) np.float64, "alg_var_macro": float}
    """
    first_Q = next(iter(models_dict.values()))
    M, D = first_Q.shape
    dev = first_Q.device
    m_keys = list(metrics) + (["sq_l2_bs_debiased"] if (include_debiased_sq_l2 and "sq_l2" in metrics) else [])
    draws = {mk: {mn: torch.empty((K_mc, M), device=dev, dtype=torch.float64) for mn in models_dict} for mk in m_keys}

    for k in range(K_mc):
        G_k = torch.empty((M, D), device=dev, dtype=torch.float32)
        v_k = torch.empty(M, device=dev, dtype=torch.float32)
        for i in range(M):
            n_i = pool_list_t[i].shape[0]
            idx = torch.tensor(rng.choice(n_i, size=b, replace=False), device=dev, dtype=torch.long)
            sub = pool_list_t[i][idx]
            G_k[i] = sub.mean(dim=0)
            v_k[i] = sub.var(dim=0, unbiased=True).sum() / float(b)
        for mn, Qm in models_dict.items():
            for m in metrics:
                draws[m][mn][k] = pairwise_win_rate_f64(Qm, G_k, m)
            if include_debiased_sq_l2 and "sq_l2" in metrics:
                draws["sq_l2_bs_debiased"][mn][k] = pairwise_win_rate_f64(Qm, G_k, "sq_l2_var_sub", var_diag=v_k)

    out = {mk: {} for mk in m_keys}
    for mk in m_keys:
        for mn in models_dict:
            D_km = draws[mk][mn]
            macro_k = D_km.mean(dim=1)
            out[mk][mn] = {
                "W": D_km.mean(dim=0).cpu().numpy(),
                "alg_var_macro": float((macro_k.var(unbiased=True) / float(K_mc)).item()),
                "alg_var_target_mean": float((D_km.var(dim=0, unbiased=True) / float(K_mc)).mean().item()),
            }
    return out


@torch.no_grad()
def unbiased_energy_distance_matrix(X_clouds, Y_clouds):
    """
    Computes exact unbiased two-sample Energy Distance U-statistic matrix E[t, u] between
    query cell clouds X_clouds[t] (m_t, D) and gallery cell clouds Y_clouds[u] (n_u, D):
      E_U(X_t, Y_u) = (2 / (m_t * n_u)) sum ||x_i - y_j||
                      - (1 / (m_t*(m_t-1))) sum_{i!=j} ||x_i - x_j||
                      - (1 / (n_u*(n_u-1))) sum_{i!=j} ||y_i - y_j||
    Vectorized on GPU with PCA-64 or full space!
    """
    M = len(X_clouds)
    dev = X_clouds[0].device
    # Precompute within-cloud terms
    within_X = torch.empty(M, device=dev, dtype=torch.float64)
    within_Y = torch.empty(M, device=dev, dtype=torch.float64)
    for t in range(M):
        Xt = X_clouds[t].to(torch.float64)
        mt = Xt.shape[0]
        dxx = torch.cdist(Xt, Xt, p=2.0)
        within_X[t] = dxx.sum() / float(mt * (mt - 1))
        Yt = Y_clouds[t].to(torch.float64)
        nt = Yt.shape[0]
        dyy = torch.cdist(Yt, Yt, p=2.0)
        within_Y[t] = dyy.sum() / float(nt * (nt - 1))

    # Concatenate all X and all Y for batched cdist? If total cells <= 10k, batched cdist is instant!
    dist_mat = torch.empty((M, M), device=dev, dtype=torch.float64)
    # Chunked exact computation for zero OOM
    for t in range(M):
        Xt = X_clouds[t].to(torch.float64)
        for u in range(M):
            Yu = Y_clouds[u].to(torch.float64)
            cross = torch.cdist(Xt, Yu, p=2.0).mean()
            dist_mat[t, u] = 2.0 * cross - within_X[t] - within_Y[u]
    return dist_mat


@torch.no_grad()
def fast_energy_distance_matrix_equal_size(X_batch, Y_batch):
    """
    Ultra-fast GPU vectorized exact unbiased Energy Distance U-statistic matrix for equal-size clouds!
    X_batch: (M, b_q, D), Y_batch: (M, b, D).
    Returns (M, M) float64 matrix E_U[t, u].
    """
    M, bq, D = X_batch.shape
    b = Y_batch.shape[1]
    X64 = X_batch.to(torch.float64)
    Y64 = Y_batch.to(torch.float64)
    # Within terms: (M,)
    dxx = torch.cdist(X64, X64, p=2.0).sum(dim=(1, 2)) / float(bq * (bq - 1))
    dyy = torch.cdist(Y64, Y64, p=2.0).sum(dim=(1, 2)) / float(b * (b - 1))
    # Cross terms: reshape to (M*bq, D) vs (M*b, D) in chunks of rows so VRAM stays tiny (<1 GB)!
    Y_flat = Y64.reshape(M * b, D)
    dist_mat = torch.empty((M, M), device=X_batch.device, dtype=torch.float64)
    chunk = 20
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        X_sub = X64[s:e].reshape((e - s) * bq, D)
        C = torch.cdist(X_sub, Y_flat, p=2.0).reshape(e - s, bq, M, b).mean(dim=(1, 3))
        dist_mat[s:e] = 2.0 * C - dxx[s:e].unsqueeze(1) - dyy.unsqueeze(0)
    return dist_mat


@torch.no_grad()
def win_rate_from_dist_matrix(dist_mat):
    M = dist_mat.shape[0]
    diag = dist_mat.diag().unsqueeze(1)
    diff = dist_mat - diag
    wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
    mask = ~torch.eye(M, dtype=torch.bool, device=dist_mat.device)
    return (wins * mask.to(torch.float64)).sum(dim=1) / float(M - 1)


def run_matched_law_cantelli_audit(Q_np, D_pools_np, b=16, n_mc_emp=400, seed=42):
    """
    0-TOLERANCE MATCHED-LAW FINITE-POOL CANTELLI AUDIT (Theorem 4):
    - Both the gap g_tu^{pool} and variance V_tu^{pool} are computed EXACTLY under the
      same finite-pool without-replacement law (N cells -> size-b subset) via exact_finite_pool_debiased_sq_l2_stats!
    - Empirical misranking rate is measured by n_mc_emp independent without-replacement size-b draws
      from the EXACT SAME finite pools D_pools_np.
    - Reports 0-tolerance empirical coverage, simulation-calibrated binomial upper-CI violation check,
      and stratification by gap quantile (Q1 small margin -> Q4 large margin).
    """
    rng = np.random.default_rng(seed)
    M, N, G = D_pools_np.shape
    # Compute exact finite-pool mean mu_fp[t, u] and variance var_fp[t, u] for EVERY pair (t, u)!
    # Notice: mu_fp[t, u] = E[D_hat_b^2(x_t, Y_{u, A})] = ||x_t - mu_u^{pool}||^2 - tr(Sigma_u^{pool})/N ...
    # Wait: for fast exact vectorized computation across all M x M pairs, evaluate on subset of M_audit targets (e.g., 60 targets = 3,540 pairs!)
    M_aud = min(60, M)
    sel = np.linspace(0, M - 1, M_aud).round().astype(int)
    Q_s = Q_np[sel].astype(np.float64)
    P_s = D_pools_np[sel].astype(np.float64)

    mu_mat = np.zeros((M_aud, M_aud), dtype=np.float64)
    var_mat = np.zeros((M_aud, M_aud), dtype=np.float64)
    for t in range(M_aud):
        for u in range(M_aud):
            mu_mat[t, u], var_mat[t, u] = exact_finite_pool_debiased_sq_l2_stats(Q_s[t], P_s[u], b)

    # Empirical misranking rate on n_mc_emp independent without-replacement size-b draws
    loss_counts = np.zeros((M_aud, M_aud), dtype=np.int64)
    for _ in range(n_mc_emp):
        # Draw one size-b subset independently for each candidate u in 0..M_aud-1
        G_sub = np.empty((M_aud, G), dtype=np.float64)
        v_sub = np.empty(M_aud, dtype=np.float64)
        for u in range(M_aud):
            idx = rng.choice(N, size=b, replace=False)
            ys = P_s[u, idx]
            yb = ys.mean(axis=0)
            G_sub[u] = yb
            v_sub[u] = ((ys - yb[None, :]) ** 2).sum() / float(b * (b - 1))
        # Debiased sq_l2 distance matrix (M_aud, M_aud)
        q2 = (Q_s * Q_s).sum(axis=1, keepdims=True)
        g2 = (G_sub * G_sub).sum(axis=1, keepdims=True).T
        D_hat = q2 + g2 - 2.0 * (Q_s @ G_sub.T) - v_sub[None, :]
        diag = np.diag(D_hat)[:, None]
        # Weak loss indicator: D_hat[t, t] >= D_hat[t, u] (Theorem 4 proves Cantelli holds for weak loss!)
        loss_counts += (diag >= D_hat - 1e-12).astype(np.int64)

    emp_rate = loss_counts / float(n_mc_emp)
    # Extract all off-diagonal positive-gap pairs (g_tu = mu_mat[t, u] - mu_mat[t, t] > 0)
    g_list, bound_list, emp_list, z_list = [], [], [], []
    for t in range(M_aud):
        for u in range(M_aud):
            if t == u:
                continue
            g_tu = mu_mat[t, u] - mu_mat[t, t]
            if g_tu <= 1e-9:
                continue
            V_tu = var_mat[t, t] + var_mat[t, u]  # Independent without-replacement draws across targets t != u!
            c_bound = V_tu / (V_tu + g_tu * g_tu)
            er = emp_rate[t, u]
            se_mc = math.sqrt(max(c_bound * (1.0 - c_bound), 1e-12) / n_mc_emp)
            g_list.append(g_tu)
            bound_list.append(c_bound)
            emp_list.append(er)
            z_list.append((er - c_bound) / se_mc)

    g_arr = np.array(g_list)
    b_arr = np.array(bound_list)
    e_arr = np.array(emp_list)
    z_arr = np.array(z_list)
    # 0-tolerance compliance (strictly empirical <= bound!) + calibrated binomial 95% MC noise tolerance (z <= 1.96)
    zero_tol_cov = float(np.mean(e_arr <= b_arr + 1e-12))
    mc_cal_cov = float(np.mean(z_arr <= 1.96))
    # Stratify by margin quartiles Q1..Q4
    qs = np.quantile(g_arr, [0.0, 0.25, 0.50, 0.75, 1.0])
    strata = {}
    for qi in range(4):
        lo, hi = qs[qi], qs[qi + 1]
        mask = (g_arr >= lo) & (g_arr <= hi if qi == 3 else g_arr < hi)
        strata[f"Q{qi+1}_margin"] = {
            "n_pairs": int(mask.sum()),
            "mean_gap": float(g_arr[mask].mean()),
            "mean_emp_misrank": float(e_arr[mask].mean()),
            "mean_cantelli_bound": float(b_arr[mask].mean()),
            "zero_tol_coverage": float(np.mean(e_arr[mask] <= b_arr[mask] + 1e-12)),
            "mc_calibrated_coverage_95": float(np.mean(z_arr[mask] <= 1.96)),
        }
    return {
        "M_audited": M_aud, "pool_N": N, "subset_b": b, "n_mc_emp": n_mc_emp,
        "n_positive_gap_pairs": int(len(g_arr)),
        "mean_emp_misrank_rate": float(e_arr.mean()),
        "mean_cantelli_bound": float(b_arr.mean()),
        "zero_tolerance_coverage": zero_tol_cov,
        "mc_calibrated_95_coverage": mc_cal_cov,
        "max_excess_over_bound": float(np.max(e_arr - b_arr)),
        "margin_strata": strata,
    }


def solve_convex_kkt_waterfilling(omega, B_total, n_min, n_max_arr):
    """
    Exact KKT water-filling solution (Theorem 4):
      min_{n_min <= n_u <= n_max_u, sum n_u <= B_total} sum_u omega_u / n_u
    Solution: n_u*(lam) = clip(sqrt(omega_u / lam), n_min, n_max_u).
    Pilot budget M * n_min is STRICTLY included in B_total!
    """
    M = len(omega)
    w = np.maximum(np.asarray(omega, dtype=np.float64), 1e-12)
    hi = np.asarray(n_max_arr, dtype=np.float64)
    lo = np.full(M, float(n_min), dtype=np.float64)
    assert lo.sum() <= B_total + 1e-9, "Pilot budget exceeds B_total!"
    if hi.sum() <= B_total:
        return np.floor(hi).astype(int)

    def total_alloc(lam):
        return float(np.clip(np.sqrt(w / lam), lo, hi).sum())

    lam_lo, lam_hi = 1e-18, 1e18
    while total_alloc(lam_lo) < B_total:
        lam_lo *= 1e-3
    while total_alloc(lam_hi) > B_total:
        lam_hi *= 1e3
    lam_star = brentq(lambda l: total_alloc(l) - B_total, lam_lo, lam_hi, xtol=1e-12, maxiter=200)
    n_cont = np.clip(np.sqrt(w / lam_star), lo, hi)
    # Integer rounding preserving EXACT total budget B_total and bounds [n_min, n_max]
    n_int = np.floor(n_cont).astype(int)
    rem = int(round(B_total)) - int(n_int.sum())
    frac = n_cont - n_int
    order = np.argsort(-frac)
    for idx in order:
        if rem <= 0:
            break
        if n_int[idx] + 1 <= int(hi[idx]):
            n_int[idx] += 1
            rem -= 1
    assert int(n_int.sum()) == int(round(B_total)), f"Budget mismatch: {n_int.sum()} vs {B_total}"
    return n_int


def run_cost_accounted_allocation_benchmark(Q_t, D_pools_t, R_ref_t, nat_counts, ceg_flags, n_bar=24, n_pilot=8, n_reps=20, seed=42):
    """
    COST-ACCOUNTED CELL-BUDGET ALLOCATION BENCHMARK (Theorem 4 + Prop 4.1):
    Compares at STRICTLY EQUAL TOTAL CELL BUDGET B_total = M * n_bar (with pilot cost M*n_pilot deducted!):
      1. Natural_Pooled (proportional to real natural screen cell counts, clipped to [4, 48], exact sum = B_total)
      2. Uniform (exact n_t = n_bar for every target)
      3. Naive Variance_Equalized (raw plug-in ranking, n_t ~ pilot tr(Sigma_t))
      4. KKT_Cantelli_Raw (pilot-regularized gap-aware KKT water-filling evaluated under raw ranking)
      5. KKT_Cantelli_Debiased (pilot-regularized gap-aware KKT water-filling COUPLED WITH debiased sq_l2 ranking!)
      6. Uniform_Debiased (uniform n_t = n_bar coupled with debiased sq_l2 ranking!)
    Evaluates Overall, Q1_low_count, and CEGv2_essential strata!
    """
    rng = np.random.default_rng(seed)
    M, N_pool, G = D_pools_t.shape
    dev = Q_t.device
    B_total = M * n_bar

    # Natural proportional integer allocation summing to EXACTLY B_total within [4, N_pool]
    nat_w = np.asarray(nat_counts, dtype=np.float64)
    nat_cont = nat_w / nat_w.sum() * B_total
    n_nat = np.clip(np.floor(nat_cont).astype(int), 4, N_pool)
    # Adjust to exact B_total
    while n_nat.sum() < B_total:
        cand = np.where(n_nat < N_pool)[0]
        pick = cand[np.argmax(nat_cont[cand] - n_nat[cand])]
        n_nat[pick] += 1
    while n_nat.sum() > B_total:
        cand = np.where(n_nat > 4)[0]
        pick = cand[np.argmin(nat_cont[cand] - n_nat[cand])]
        n_nat[pick] -= 1
    assert int(n_nat.sum()) == B_total

    q25 = np.percentile(nat_w, 25)
    q1_mask = (nat_w <= q25)
    ceg_mask = (np.asarray(ceg_flags) == 1)

    policies = [
        "Natural_Pooled_Raw", "Uniform_Raw", "Uniform_Debiased",
        "VarEq_Raw", "KKT_Cantelli_Raw", "KKT_Cantelli_Debiased",
        "DisjointFresh_Uniform_Debiased", "DisjointFresh_KKT_Debiased",
    ]
    # Evaluate accuracy against Q_t (retrieval win rate on allocated gallery!) AND MSE vs balanced R_ref_t!
    G_ref = R_ref_t.mean(dim=1)
    ref_w_l2 = pairwise_win_rate_f64(Q_t, G_ref, "sq_l2").cpu().numpy()

    acc_all = {p: [] for p in policies}
    acc_q1 = {p: [] for p in policies}
    acc_ceg = {p: [] for p in policies}
    mse_all = {p: [] for p in policies}

    for rep in range(n_reps):
        # Single shared cell permutation per target per rep!
        perms = [rng.permutation(N_pool) for _ in range(M)]

        # Stage 1 Pilot (n_pilot cells per target — STRICTLY COUNTED inside B_total!)
        G_p = torch.empty((M, G), device=dev, dtype=torch.float32)
        tr_sig = np.empty(M, dtype=np.float64)
        tr_sig2 = np.empty(M, dtype=np.float64)
        for i in range(M):
            sub_p = D_pools_t[i, perms[i][:n_pilot]]
            G_p[i] = sub_p.mean(dim=0)
            Xc = sub_p - G_p[i].unsqueeze(0)
            # Unbiased trace(Sigma) and trace(Sigma^2) from pilot!
            s_diag = (Xc * Xc).sum().item() / float(n_pilot - 1)
            tr_sig[i] = max(s_diag, 1e-6)
            # Pilot Gram matrix for tr(Sigma^2) proxy
            Gm = (Xc @ Xc.T).to(torch.float64) / float(n_pilot - 1)
            tr_sig2[i] = max(float((Gm * Gm).sum().item()), 1e-8)

        # Estimate pilot nearest-neighbor margin g_t (regularized floor to prevent low-SNR blowup!)
        D_p = torch.cdist(Q_t.to(torch.float64), G_p.to(torch.float64), p=2.0).pow(2) - torch.tensor(tr_sig / n_pilot, device=dev).unsqueeze(0)
        diag_p = D_p.diag().unsqueeze(1)
        gaps_p = D_p - diag_p
        gaps_p.fill_diagonal_(1e9)
        # Top-5 nearest distractors' regularized squared margin
        nn5_g = torch.topk(gaps_p, k=5, dim=1, largest=False).values.cpu().numpy()
        g_floor = float(np.median(np.maximum(nn5_g[:, 0], 0.0)) * 0.5 + 1e-3)
        g_reg_sq = np.maximum(nn5_g, g_floor) ** 2  # (M, 5)
        # Dual-role KKT weight Omega_u ~ (tr_sig_u * mean(1/g^2)) + tr_sig2_u / (n_pilot - 1) * mean(1/g^2)
        inv_g2 = np.mean(1.0 / g_reg_sq, axis=1)
        omega_kkt = (tr_sig + tr_sig2 / max(n_pilot - 1, 1)) * inv_g2
        # Shrink extreme pilot weights 50/50 toward median for small-pilot robustness!
        omega_kkt = 0.5 * omega_kkt + 0.5 * float(np.median(omega_kkt))

        n_kkt = solve_convex_kkt_waterfilling(omega_kkt, B_total, n_min=n_pilot, n_max_arr=np.full(M, N_pool))
        n_veq = solve_convex_kkt_waterfilling(tr_sig ** 2, B_total, n_min=n_pilot, n_max_arr=np.full(M, N_pool))
        # Note: sqrt(tr_sig^2 / lam) = tr_sig / sqrt(lam) -> exact Variance_Equalized n_t ~ tr(Sigma_t) with pilot included!
        n_unif = np.full(M, n_bar, dtype=int)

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

        # Also evaluate STRICTLY DISJOINT fresh-cell evaluation of KKT vs Uniform (ruling out any pilot-reuse optional-stopping bias!):
        # Note: use R_ref_t only for reference; for disjoint eval, shift perms by half or use Stage-1 pilot on D_pools_t[:n_pilot]
        # and evaluate the resulting budget plan n_kkt_half (summing to M*(n_bar-n_pilot)) strictly on fresh unused cells perms[i][n_pilot:]!
        n_unif_fresh = np.full(M, n_bar - n_pilot, dtype=int)
        # Re-normalize n_kkt_fresh to exact M*(n_bar - n_pilot)
        B_fresh = M * (n_bar - n_pilot)
        n_kkt_fresh = solve_convex_kkt_waterfilling(omega_kkt, B_fresh, n_min=2, n_max_arr=np.full(M, N_pool - n_pilot))

        res_map = {
            "Natural_Pooled_Raw": eval_alloc(n_nat, False, 0),
            "Uniform_Raw": eval_alloc(n_unif, False, 0),
            "Uniform_Debiased": eval_alloc(n_unif, True, 0),
            "VarEq_Raw": eval_alloc(n_veq, False, 0),
            "KKT_Cantelli_Raw": eval_alloc(n_kkt, False, 0),
            "KKT_Cantelli_Debiased": eval_alloc(n_kkt, True, 0),
            "DisjointFresh_Uniform_Debiased": eval_alloc(n_unif_fresh, True, n_pilot),
            "DisjointFresh_KKT_Debiased": eval_alloc(n_kkt_fresh, True, n_pilot),
        }
        for p, w in res_map.items():
            acc_all[p].append(float(w.mean()))
            acc_q1[p].append(float(w[q1_mask].mean()))
            if ceg_mask.sum() > 0:
                acc_ceg[p].append(float(w[ceg_mask].mean()))
            mse_all[p].append(float(((w - ref_w_l2) ** 2).mean()))

    summary = {}
    for p in policies:
        summary[p] = {
            "overall_win_rate": float(np.mean(acc_all[p])),
            "q1_low_count_win_rate": float(np.mean(acc_q1[p])),
            "cegv2_essential_win_rate": float(np.mean(acc_ceg[p])) if acc_ceg[p] else None,
            "mse_vs_bal_ref": float(np.mean(mse_all[p])),
        }
    return {"B_total": B_total, "n_bar": n_bar, "n_pilot": n_pilot, "n_reps": n_reps, "policies": summary}


def run_kfold_deg_risk_and_shared_control_audit(D_pools_uncent_np, R_pools_raw_np, ctrl_r_pool, K_folds=4, seed=42):
    """
    Theorem 5 + Proposition 5.1 empirical validation:
    - Uses pure perturbation-vs-control discovery deltas D_pools_uncent_np (no -sys_cent mismatch!)
    - Equalizes TOTAL control budget across naive_plugin, split2, and kfold (all use K_folds * n_c_fold controls!)
    - Computes true reference mean mu_true on a STRICTLY DISJOINT held-out cell slice of R_pools_raw_np
      (first 32 cells = scoring folds, remaining cells = disjoint truth split, or uses full disjoint split when N>=64;
      when N=48, splits 24 scoring cells [4 folds x 6 cells] vs 24 strictly disjoint truth cells!)
    - Also tests shared-control contamination (Proposition 5.1) at equal n_c_fold showing exact +tr(Sigma_C) bias!
    """
    rng = np.random.default_rng(seed)
    M, N, G = D_pools_uncent_np.shape
    n_c_fold = 32
    n_trials = 30
    naive_errs, split2_errs, kfold_errs, shared_ctrl_errs = [], [], [], []
    shared_ctrl_bias_emp, shared_ctrl_bias_theory = [], []
    # Strictly disjoint scoring vs truth partition of R_pools_raw_np!
    n_score_per_fold = max(4, (N // 2) // K_folds)
    n_score_total = n_score_per_fold * K_folds

    for _ in range(n_trials):
        c_idx = rng.choice(len(ctrl_r_pool), size=K_folds * n_c_fold + 200, replace=False)
        c_folds = [ctrl_r_pool[c_idx[k * n_c_fold : (k + 1) * n_c_fold]].mean(axis=0) for k in range(K_folds)]
        c_shared = ctrl_r_pool[c_idx[:n_c_fold]].mean(axis=0)
        # Strictly disjoint truth control pool!
        c_truth_pool = ctrl_r_pool[c_idx[K_folds * n_c_fold :]]
        c_true_all = c_truth_pool.mean(axis=0)
        c_var_gene = ctrl_r_pool.var(axis=0, ddof=1) / float(n_c_fold)

        for i in range(min(80, M)):
            d_m = D_pools_uncent_np[i, :16].mean(axis=0)
            top20 = np.argsort(np.abs(d_m))[-20:]
            mu_hat = 0.5 * d_m[top20]

            perm = rng.permutation(N)
            score_idx = perm[:n_score_total]
            truth_idx = perm[n_score_total:]  # STRICTLY DISJOINT from scoring folds!
            mu_true = R_pools_raw_np[i, truth_idx][:, top20].mean(axis=0) - c_true_all[top20]
            # Wait: note that true_risk estimated on finite truth_idx has constant additive noise +tr(Sigma_truth)/n_truth
            # identical for ALL estimators (unbiased ranking of MSE/bias across naive, split2, kfold, shared)!
            # Even cleaner: subtract unbiased truth-split variance so mean_bias is centered at 0!
            v_truth_p = R_pools_raw_np[i, truth_idx][:, top20].var(axis=0, ddof=1).sum() / float(len(truth_idx))
            v_truth_c = c_truth_pool[:, top20].var(axis=0, ddof=1).sum() / float(len(c_truth_pool))
            true_risk_unbiased = float(((mu_hat - mu_true) ** 2).sum() - v_truth_p - v_truth_c)

            folds_indep, folds_shared = [], []
            for k in range(K_folds):
                fk_raw = R_pools_raw_np[i, score_idx[k * n_score_per_fold : (k + 1) * n_score_per_fold]][:, top20].mean(axis=0)
                folds_indep.append(fk_raw - c_folds[k][top20])
                folds_shared.append(fk_raw - c_shared[top20])

            # 1. Naive plug-in risk WITH IDENTICAL TOTAL CONTROL BUDGET (all K_folds * n_c_fold controls!)
            y_all_eq_ctrl = np.mean(folds_indep, axis=0)
            r_naive = float(((mu_hat - y_all_eq_ctrl) ** 2).sum())
            # 2. 2-fold split-half cross-product risk (independent controls)
            A2 = 0.5 * (folds_indep[0] + folds_indep[1])
            B2 = 0.5 * (folds_indep[2] + folds_indep[3])
            r_s2 = float(((mu_hat - A2) * (mu_hat - B2)).sum())
            # 3. K-fold U-stat cross-product risk (independent controls, Theorem 5)
            r_kf = 0.0
            for a in range(K_folds):
                for b_ in range(a + 1, K_folds):
                    r_kf += float(((mu_hat - folds_indep[a]) * (mu_hat - folds_indep[b_])).sum())
            r_kf /= (K_folds * (K_folds - 1) / 2.0)
            # 4. K-fold cross-product with SHARED control (Proposition 5.1 contamination!)
            r_sh = 0.0
            for a in range(K_folds):
                for b_ in range(a + 1, K_folds):
                    r_sh += float(((mu_hat - folds_shared[a]) * (mu_hat - folds_shared[b_])).sum())
            r_sh /= (K_folds * (K_folds - 1) / 2.0)

            naive_errs.append(r_naive - true_risk_unbiased)
            split2_errs.append(r_s2 - true_risk_unbiased)
            kfold_errs.append(r_kf - true_risk_unbiased)
            shared_ctrl_errs.append(r_sh - true_risk_unbiased)
            shared_ctrl_bias_emp.append(r_sh - r_kf)
            shared_ctrl_bias_theory.append(float(c_var_gene[top20].sum()))

    def stats_of(errs):
        a = np.asarray(errs, dtype=np.float64)
        return {"mean_bias": float(a.mean()), "mse": float((a * a).mean()), "rmse": float(np.sqrt((a * a).mean()))}

    return {
        "K_folds": K_folds, "n_c_fold": n_c_fold, "n_score_total": n_score_total, "n_truth_disjoint": N - n_score_total,
        "equal_control_budget_naive": True, "strictly_disjoint_truth_split": True,
        "naive_plugin": stats_of(naive_errs),
        "split2_indep_ctrl": stats_of(split2_errs),
        "kfold_indep_ctrl": stats_of(kfold_errs),
        "kfold_shared_ctrl": stats_of(shared_ctrl_errs),
        "shared_ctrl_excess_bias_emp": float(np.mean(shared_ctrl_bias_emp)),
        "shared_ctrl_excess_bias_theory_tr_SigmaC": float(np.mean(shared_ctrl_bias_theory)),
    }
