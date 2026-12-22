"""
Numerical & Exact-Enumeration Verification Suite (v3)
for ICML 2027 Paper (Candidate #1 Track A3: Finite-Sample Limits of Unbiased
Estimation for Virtual Cell Perturbation Leaderboards & Cell-Budget-Standardized
Evaluation).

Checks selected finite-sample identities, counterexamples, and exact
mathematical regression tests across Theorems 1-5 and Propositions 1.1-5.1
(analytical results such as Lemma 2.1 completeness and Thm 2(b) UMVUE are
established purely analytically in theorems_and_proofs_v3.tex; assertion
thresholds below are pass tolerances, distinct from tighter observed residuals):
  - Theorem 1, Prop 1.1, Corollaries 1a & 1b (both L2^2 and exact-convention
    cosine; sharpened paired macro contrast jump = 2 / minimax bias = 1).
  - Theorem 2 (Chebyshev LP w/ extremal nodes + degree-(n+1) cancellation +
    Bernstein polynomial reconstruction + macro minimax LP 2^{-(2n+1)}/M;
    shared-subset scalar macro AND paired-contrast MC variance decompositions;
    Prop 2b cluster DEFF + informative-size cluster-stratified U-stat vs exact
    analytical normal-CDF R^+_{2,2} = 0.36072655; Cor 2a query-budget AND
    gallery-budget MMD_U witnesses; Cor 2c exact 3-sample complete U-statistic
    enumeration (n_q>b_q, n_t,n_u>b) + V-stat Energy Distance bias).
  - Theorem 3, Prop 3.1 (exact analytical Poisson-Gamma raw variance 392.6995),
    Prop 3.2 (shared-control retrieval margin variance), & Thm 3(b) two-gallery
    discrete 1 - 2 p_0 asymptotic limit.
  - Theorem 4 (exact enumeration ALL b=2..N for N in {2,3,12} unclipped;
    exact Cantelli equality witness 1/3; 100 adversarial pairs across all 3
    losses; G=2 nonconvexity witness; Hessian incl. zero cases; SLSQP KKT with
    convergence & feasibility; Prop 4.1 permutation minimax + oracle & plug-in
    ratios with explicit floor ell5=2.0; Prop 4.2 pilot-reuse regression;
    Cor 4.1 cost-accounted DisjointFresh p=2, B_total=9, B_eval=5 + exact 1/8).
  - Theorem 5 (top-K_gene discovery printing J_idx + heteroscedastic 3-fold;
    3-fold Rademacher regression 0 & 1/3; Prop 5.1 shared-control exact bias
    0.865 assertion & exact var 5.5475471354; zero-discovery regression AND
    nonzero sign-flip regression D=(1,-2,0,3), E=(-1,-1,4,0); independent
    numerator unbiasedness + random-ratio witness -1/3).
"""

import itertools
import math
import numpy as np
from scipy import optimize

RNG = np.random.default_rng(20270202)


def sep(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def exact_cos_dist(x: np.ndarray, y: np.ndarray) -> float:
    """Exact manuscript cosine dissimilarity with zero-norm convention d_cos = 1."""
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        return 1.0
    val = float(np.dot(x, y)) / (nx * ny)
    # Clamp tiny floating-point rounding past [-1, 1] only
    val = max(-1.0, min(1.0, val))
    return 1.0 - val


def half_tie_exact(a: float, b: float) -> float:
    """Exact mathematical half-tie kernel (no tolerance)."""
    if a < b:
        return 1.0
    if a == b:
        return 0.5
    return 0.0


def half_tie_tol(a: float, b: float, tol: float = 1e-13) -> float:
    """Tolerance-guarded numerical half-tie for irrational floating-point comparisons."""
    if a < b - tol:
        return 1.0
    if abs(a - b) <= tol:
        return 0.5
    return 0.0


# ==============================================================================
# 1. THEOREM 1 & COROLLARIES 1a, 1b (BOTH L2^2 AND COSINE + SHARPENED JUMP = 2)
# ==============================================================================
def verify_theorem_1():
    sep("1. THEOREM 1 & COROLLARIES 1a, 1b (L2^2 & COSINE, SHARPENED JUMP = 2)")

    # Corollary 1a: Exact two-point counterexample
    outcomes = list(itertools.product([0.0, 2.0], repeat=2))
    d1_vals, wins = [], []
    for y1, y2 in outcomes:
        ybar = 0.5 * (y1 + y2)
        vhat = 0.5 * ((y1 - ybar) ** 2 + (y2 - ybar) ** 2)
        d1_sub = (1.0 - ybar) ** 2 - vhat
        d1_ustat = (1.0 - y1) * (1.0 - y2)
        assert d1_sub == d1_ustat
        d1_vals.append(d1_sub)
        wins.append(half_tie_exact(d1_sub, (1.0 - 1.5) ** 2))
    assert np.mean(d1_vals) == 0.0
    assert np.mean(wins) == 0.5
    print(f"[Cor 1a] Exact enumeration: E[D1_hat^2]={np.mean(d1_vals):.6f}, P(win)={np.mean(wins):.6f}, E[Rank]={2.0 - np.mean(wins):.6f}")

    # Verify exact_cos_dist zero-norm convention explicitly
    assert exact_cos_dist(np.zeros(2), np.array([1.0, 2.0])) == 1.0
    assert exact_cos_dist(np.array([1.0, 0.0]), np.zeros(2)) == 1.0

    # Corollary 1b (Sharpened §7.2): BOTH L2^2 (G=1) AND cosine (G=2)
    # Jump of Delta_inf from +1 to -1 (magnitude 2 => minimax bias = 1)
    # and Omega_inf from 1 to 0 (magnitude 1 => minimax bias = 1/2)
    for p in [0.1, 0.499, 0.5, 0.501, 0.9]:
        # Case (i): Squared Euclidean (G=1)
        mu1_l2, mu2_l2 = p, 0.5
        x1A_l2, x2A_l2 = 0.0, 1.0
        x1B_l2, x2B_l2 = 1.0, 0.0
        rA_l2 = 0.5 * (half_tie_exact((x1A_l2 - mu1_l2) ** 2, (x1A_l2 - mu2_l2) ** 2) +
                       half_tie_exact((x2A_l2 - mu2_l2) ** 2, (x2A_l2 - mu1_l2) ** 2))
        rB_l2 = 0.5 * (half_tie_exact((x1B_l2 - mu1_l2) ** 2, (x1B_l2 - mu2_l2) ** 2) +
                       half_tie_exact((x2B_l2 - mu2_l2) ** 2, (x2B_l2 - mu1_l2) ** 2))

        # Case (ii): Cosine (G=2), using tol-guarded comparison for sqrt(2)
        mu1_c = np.array([1.0 - p, p])
        mu2_c = np.array([0.5, 0.5])
        x1A_c, x2A_c = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        x1B_c, x2B_c = np.array([0.0, 1.0]), np.array([1.0, 0.0])
        rA_c = 0.5 * (half_tie_tol(exact_cos_dist(x1A_c, mu1_c), exact_cos_dist(x1A_c, mu2_c)) +
                      half_tie_tol(exact_cos_dist(x2A_c, mu2_c), exact_cos_dist(x2A_c, mu1_c)))
        rB_c = 0.5 * (half_tie_tol(exact_cos_dist(x1B_c, mu1_c), exact_cos_dist(x1B_c, mu2_c)) +
                      half_tie_tol(exact_cos_dist(x2B_c, mu2_c), exact_cos_dist(x2B_c, mu1_c)))

        expected_delta = 1.0 if p < 0.5 else (-1.0 if p > 0.5 else 0.0)
        assert abs((rA_l2 - rB_l2) - expected_delta) < 1e-15
        assert abs((rA_c - rB_c) - expected_delta) < 1e-15
    print("[Cor 1b] Verified BOTH L2^2 (exact) and cosine (zero-norm convention, tol=1e-13): Delta_inf jumps +1 -> 0 -> -1 (minimax bias = 1).")

    # Proposition 1.1: Population tie counterexample where lim_{b->inf} R_b = 1 != 1/2 = R_inf
    # x = 0, P_t = delta_0, P_u = Unif[-1, 1], squared Euclidean
    for b_tie in [1, 5, 50]:
        yu = RNG.uniform(-1.0, 1.0, size=(10_000, b_tie)).mean(axis=1)
        rb_emp = float(np.mean(0.0 < yu ** 2))
        assert rb_emp == 1.0
    print("[Prop 1.1] Verified population-tie counterexample: P_t=delta_0, P_u=Unif[-1,1] => R_b=1.0 for b in {1,5,50}, while R_inf=0.5.")


# ==============================================================================
# 2. THEOREM 2, PROPOSITION 2b, COROLLARY 2c (DUAL-BUDGET DISTRIBUTIONAL)
# ==============================================================================
def verify_theorem_2():
    sep("2. THEOREM 2 (U-STAT, CHEBYSHEV MACRO, SHARED-SUBSET MC), PROP 2b, COR 2c")

    # (a) Chebyshev minimax bias 2^{-(2n+1)}, degree-(n+1) cancellation, Bernstein
    # reconstruction, AND macro minimax LP 2^{-(2n+1)}/M (macro minimax LP)!
    # Include ALL Chebyshev extremal points u_k = cos(k*pi/(n+1)) explicitly in grid!
    for n in [1, 2, 3, 4]:
        b_test = n + 1
        cheb_extrema = 0.5 * (1.0 + np.cos(np.pi * np.arange(b_test + 1) / b_test))
        grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 4001), cheb_extrema]))
        y_target = (1.0 - grid) ** b_test
        V = np.vander(grid, N=n + 1, increasing=True)
        A_ub = np.vstack([
            np.hstack([V, -np.ones((len(grid), 1))]),
            np.hstack([-V, -np.ones((len(grid), 1))]),
        ])
        b_ub = np.concatenate([y_target, -y_target])
        c_obj = np.zeros(n + 2)
        c_obj[-1] = 1.0
        res = optimize.linprog(
            c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        assert res.success, f"LP failed for n={n}: {res.message}"
        exact_cheb = 2.0 ** (-(2 * n + 1))
        err = abs(res.fun - exact_cheb)

        # Explicitly construct polynomial coefficients of R_{n+1}(p) and T_{n+1}(2p-1),
        # verify exact degree-(n+1) leading cancellation, and reconstruct degree-n Bernstein estimator!
        R_poly = np.polynomial.polynomial.polypow([1.0, -1.0], b_test)  # (1-p)^{n+1}
        T_u = np.polynomial.chebyshev.cheb2poly([0.0] * b_test + [1.0])  # T_{n+1}(u)
        # Compose T_{n+1}(2p - 1): u(p) = -1 + 2p
        T_p = np.zeros(b_test + 1)
        for deg_j, coeff_j in enumerate(T_u):
            if coeff_j != 0.0:
                T_p[:deg_j + 1] += coeff_j * np.polynomial.polynomial.polypow([-1.0, 2.0], deg_j)
        g_star_poly = R_poly - ((-1.0) ** b_test) * exact_cheb * T_p
        lead_cancel = abs(float(g_star_poly[b_test]))
        assert lead_cancel < 1e-13, f"Degree-(n+1) did not cancel: {lead_cancel}"
        # Convert degree-n polynomial a_0 + ... + a_n p^n to exact Bernstein weights c_k:
        # c_k = sum_{j=0}^k [C(k, j) / C(n, j)] * a_j
        a_deg_n = g_star_poly[:n + 1]
        c_bern = np.array([
            sum((math.comb(k, j) / math.comb(n, j)) * a_deg_n[j] for j in range(k + 1))
            for k in range(n + 1)
        ])
        # Evaluate exact binomial expectation E_p[T*(D_1)] = sum_k c_k C(n,k) p^k (1-p)^{n-k}
        bern_expect = sum(
            c_bern[k] * math.comb(n, k) * (grid ** k) * ((1.0 - grid) ** (n - k))
            for k in range(n + 1)
        )
        bern_bias = float(np.max(np.abs(bern_expect - y_target)))
        bern_err = abs(bern_bias - exact_cheb)
        assert err < 1e-8 and bern_err < 1e-13, f"Unexpected Chebyshev error: LP={err}, bern={bern_err}"
        print(f"[Thm 2c Cheb] n={n}, b={b_test}: LP={res.fun:.12f} vs 2^(-(2n+1))={exact_cheb:.12f} "
              f"(LP_err={err:.2e}, lead_cancel={lead_cancel:.2e}, bern_err={bern_err:.2e})")

    # Independent macro minimax LP check for M in {2, 5}, n in {1, 2, 3} (macro minimax LP)
    max_mac_lp_err = 0.0
    for M_lp in [2, 5]:
        for n_lp in [1, 2, 3]:
            b_lp = n_lp + 1
            cheb_ext = 0.5 * (1.0 + np.cos(np.pi * np.arange(b_lp + 1) / b_lp))
            grid_m = np.unique(np.concatenate([np.linspace(0.0, 1.0, 2001), cheb_ext]))
            V_m = np.vander(grid_m, N=n_lp + 1, increasing=True)
            A_m = np.vstack([
                np.hstack([V_m, -np.ones((len(grid_m), 1))]),
                np.hstack([-V_m, -np.ones((len(grid_m), 1))]),
            ])
            c_m = np.zeros(n_lp + 2)
            c_m[-1] = 1.0
            for target_m in [0.5 + ((1.0 - grid_m) ** b_lp) / M_lp, ((1.0 - grid_m) ** b_lp) / M_lp]:
                res_m = optimize.linprog(
                    c_m, A_ub=A_m, b_ub=np.concatenate([target_m, -target_m]),
                    bounds=(None, None), method="highs",
                    options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
                )
                assert res_m.success, f"Macro LP failed for M={M_lp}, n={n_lp}"
                exact_mac_cheb = (2.0 ** (-(2 * n_lp + 1))) / M_lp
                max_mac_lp_err = max(max_mac_lp_err, abs(res_m.fun - exact_mac_cheb))
    assert max_mac_lp_err < 1e-9
    print(f"[Thm 2c Macro LP (macro LP)] M in {{2,5}}, n in {{1,2,3}}: max |LP - 2^(-(2n+1))/M| = {max_mac_lp_err:.2e}")

    # Verify macro paired transfer (§7.1): R_b(f_A) = 1/2 + (1-p)^b / M, R_b(f_B) = 1/2
    for M_mac in [2, 5]:
        b_mac = 3
        for p_mac in [0.2, 0.6]:
            # Exact enumeration over all 2^b outcomes of target 1 (B_{1,1..b})
            # Both L2^2 and cosine!
            for metric in ["sq_l2", "cos"]:
                rA_exp, rB_exp = 0.0, 0.0
                for bits in itertools.product([0, 1], repeat=b_mac):
                    prob = (p_mac ** sum(bits)) * ((1.0 - p_mac) ** (b_mac - sum(bits)))
                    s_bar = sum(bits) / b_mac
                    if metric == "sq_l2":
                        y1 = np.array([s_bar])
                        yd = np.array([1.0 / (2.0 * b_mac)])
                        x1_star = np.array([0.0])
                        dist_fn = lambda a, b_v: float(np.sum((a - b_v) ** 2))
                        ht_fn = half_tie_exact
                    else:
                        y1 = np.array([1.0 - s_bar, s_bar])
                        yd = np.array([1.0 - 1.0 / (2.0 * b_mac), 1.0 / (2.0 * b_mac)])
                        x1_star = np.array([1.0, 0.0])
                        dist_fn = exact_cos_dist
                        ht_fn = half_tie_tol
                    Y_gal = [y1] + [yd for _ in range(M_mac - 1)]
                    X_A = [x1_star] + [yd for _ in range(M_mac - 1)]
                    X_B = [x1_star for _ in range(M_mac)]
                    wA = np.mean([
                        ht_fn(dist_fn(X_A[t], Y_gal[t]), dist_fn(X_A[t], Y_gal[u]))
                        for t in range(M_mac) for u in range(M_mac) if u != t
                    ])
                    wB = np.mean([
                        ht_fn(dist_fn(X_B[t], Y_gal[t]), dist_fn(X_B[t], Y_gal[u]))
                        for t in range(M_mac) for u in range(M_mac) if u != t
                    ])
                    rA_exp += prob * wA
                    rB_exp += prob * wB
                exact_rA = 0.5 + ((1.0 - p_mac) ** b_mac) / M_mac
                assert abs(rA_exp - exact_rA) < 1e-14
                assert abs(rB_exp - 0.5) < 1e-14
                assert abs((rA_exp - rB_exp) - ((1.0 - p_mac) ** b_mac) / M_mac) < 1e-14
    print("[Thm 2c Macro §7.1] Exact enumeration verified R_b(f_A)=1/2+(1-p)^b/M, R_b(f_B)=1/2 for M=2,5 (L2^2 & cosine).")

    # (b) Theorem 2(d): Shared-subset scalar MACRO & PAIRED-CONTRAST MC variance decomposition
    # M = 3 targets, n = (5, 4, 4), b = 2, K_MC = 12, two distinct predictors f_A and f_B
    M_u, G_u, b_u, K_mc = 3, 2, 2, 12
    n_vec = [5, 4, 4]
    X_A = np.array([[0.3, -0.2], [-0.4, 0.5], [0.2, 0.4]])
    X_B = np.array([[0.1, 0.0], [-0.1, 0.2], [0.0, 0.1]])
    mus = np.array([[0.25, -0.15], [-0.35, 0.4], [0.15, 0.3]])

    # MC reference (400,000 independent draws) for Delta_b(f_A, f_B) and R_b(f_A)
    N_ref = 400_000
    # Draw M_u independent b_u-cell centroids per trial
    Y_ref = np.stack([
        mus[u] + (RNG.exponential(1.0, size=(N_ref, b_u, G_u)).mean(axis=1) - 1.0) * 0.6
        for u in range(M_u)
    ], axis=1)  # (N_ref, M_u, G_u)

    def batch_macro_score(X_pred, Y_cent):
        # X_pred: (M, G), Y_cent: (N, M, G)
        # dist[n, t, u] = ||X_pred[t] - Y_cent[n, u]||^2
        diff = X_pred[None, :, None, :] - Y_cent[:, None, :, :]
        dist = np.sum(diff ** 2, axis=-1)  # (N, M, M)
        diag = np.diagonal(dist, axis1=1, axis2=2)[:, :, None]
        wins = (diag < dist).astype(float) + 0.5 * (diag == dist).astype(float)
        mask = ~np.eye(M_u, dtype=bool)
        return wins[:, mask].mean(axis=1)

    rA_ref = float(batch_macro_score(X_A, Y_ref).mean())
    rB_ref = float(batch_macro_score(X_B, Y_ref).mean())
    delta_ref = rA_ref - rB_ref

    # Outer trials: compute EXACT complete U-statistic macro & paired contrast, and K_MC shared-subset draws
    n_outer = 10_000
    u_rA = np.empty(n_outer)
    u_delta = np.empty(n_outer)
    mc_rA = np.empty(n_outer)
    mc_delta = np.empty(n_outer)
    os_rA = np.empty(n_outer)
    os_delta = np.empty(n_outer)
    valg_rA_hats = np.empty(n_outer)
    valg_delta_hats = np.empty(n_outer)
    exact_cvar_rA = np.empty(n_outer)
    exact_cvar_delta = np.empty(n_outer)

    # Precompute combination index lists
    comb_lists = [list(itertools.combinations(range(n_vec[u]), b_u)) for u in range(M_u)]
    n_combos = [len(cl) for cl in comb_lists]  # [10, 6, 6] => 360 joint tuples (fast exact enumeration!)

    for r in range(n_outer):
        pools = [mus[u] + (RNG.exponential(1.0, size=(n_vec[u], G_u)) - 1.0) * 0.6 for u in range(M_u)]
        sub_means = [np.array([pools[u][list(c)].mean(axis=0) for c in comb_lists[u]]) for u in range(M_u)]

        # Exact conditional distribution of shared-subset draw (all 10*6*6 = 360 outcomes!)
        grid_idx = np.array(list(itertools.product(range(n_combos[0]), range(n_combos[1]), range(n_combos[2]))))
        Y_all = np.stack([sub_means[0][grid_idx[:, 0]], sub_means[1][grid_idx[:, 1]], sub_means[2][grid_idx[:, 2]]], axis=1)
        sA_all = batch_macro_score(X_A, Y_all)
        sB_all = batch_macro_score(X_B, Y_all)
        d_all = sA_all - sB_all
        u_rA[r] = float(sA_all.mean())
        u_delta[r] = float(d_all.mean())
        exact_cvar_rA[r] = float(sA_all.var(ddof=0))
        exact_cvar_delta[r] = float(d_all.var(ddof=0))

        # K_MC shared-subset draws (sharing S_u^{(k)} across all pairs and across f_A, f_B)
        k_idx = np.column_stack([RNG.integers(0, n_combos[u], size=K_mc) for u in range(M_u)])
        Y_k = np.stack([sub_means[0][k_idx[:, 0]], sub_means[1][k_idx[:, 1]], sub_means[2][k_idx[:, 2]]], axis=1)
        sA_k = batch_macro_score(X_A, Y_k)
        sB_k = batch_macro_score(X_B, Y_k)
        d_k = sA_k - sB_k
        mc_rA[r] = float(sA_k.mean())
        mc_delta[r] = float(d_k.mean())
        os_rA[r] = float(sA_k[0])
        os_delta[r] = float(d_k[0])
        valg_rA_hats[r] = float(sA_k.var(ddof=1)) / K_mc
        valg_delta_hats[r] = float(d_k.var(ddof=1)) / K_mc

    var_U_rA = float(u_rA.var(ddof=1))
    var_MC_rA = float(mc_rA.var(ddof=1))
    var_1_rA = float(os_rA.var(ddof=1))
    exp_cvar_rA = float(exact_cvar_rA.mean())
    exp_valg_rA = float(valg_rA_hats.mean())
    mc_ref_var_MC_rA = var_U_rA + exp_cvar_rA / K_mc

    var_U_d = float(u_delta.var(ddof=1))
    var_MC_d = float(mc_delta.var(ddof=1))
    var_1_d = float(os_delta.var(ddof=1))
    exp_cvar_d = float(exact_cvar_delta.mean())
    exp_valg_d = float(valg_delta_hats.mean())
    mc_ref_var_MC_d = var_U_d + exp_cvar_d / K_mc

    print(f"[Thm 2d Shared-Subset Macro & Paired Contrast (10k outer, 400k MC ref)]")
    print(f"   Macro R_b(f_A): E[U_rA]={u_rA.mean():.5f} vs MC ref={rA_ref:.5f}; "
          f"Var(R_b,K)={var_MC_rA:.6f} vs MC-est Var(U)+E[Var(Z|D)]/K={mc_ref_var_MC_rA:.6f} (rel={abs(var_MC_rA-mc_ref_var_MC_rA)/mc_ref_var_MC_rA:.4f})")
    print(f"   Macro E[V_alg_hat]={exp_valg_rA:.6f} vs MC-est E[Var(Z|D)]/K={exp_cvar_rA/K_mc:.6f} (rel={abs(exp_valg_rA-exp_cvar_rA/K_mc)/(exp_cvar_rA/K_mc):.4f}); "
          f"Var(K=1)={var_1_rA:.6f} > Var(K={K_mc})={var_MC_rA:.6f} > Var(U)={var_U_rA:.6f}")
    print(f"   Paired Delta_b: E[U_delta]={u_delta.mean():.5f} vs MC ref={delta_ref:.5f}; "
          f"Var(Delta_b,K)={var_MC_d:.6f} vs MC-est Var(U)+E[Var(Z|D)]/K={mc_ref_var_MC_d:.6f} (rel={abs(var_MC_d-mc_ref_var_MC_d)/mc_ref_var_MC_d:.4f})")
    print(f"   Paired E[V_alg_hat]={exp_valg_d:.6f} vs MC-est E[Var(Z|D)]/K={exp_cvar_d/K_mc:.6f} (rel={abs(exp_valg_d-exp_cvar_d/K_mc)/(exp_cvar_d/K_mc):.4f}); "
          f"Var(K=1)={var_1_d:.6f} > Var(K={K_mc})={var_MC_d:.6f} > Var(U)={var_U_d:.6f}")
    assert abs(u_rA.mean() - rA_ref) < 0.006
    assert abs(var_MC_rA - mc_ref_var_MC_rA) / mc_ref_var_MC_rA < 0.025
    assert abs(exp_valg_rA - exp_cvar_rA / K_mc) / (exp_cvar_rA / K_mc) < 0.02
    assert var_1_rA > var_MC_rA > var_U_rA
    assert abs(u_delta.mean() - delta_ref) < 0.006
    assert abs(var_MC_d - mc_ref_var_MC_d) / mc_ref_var_MC_d < 0.025
    assert abs(exp_valg_d - exp_cvar_d / K_mc) / (exp_cvar_d / K_mc) < 0.02
    assert var_1_d > var_MC_d > var_U_d

    # (c) Proposition 2b(a): Cluster DEFF (200k trials)
    m_sizes = np.array([2, 5, 8, 15, 20])
    n_tot = int(m_sizes.sum())
    sig_cl_diag = np.array([1.2, 0.5, 2.0, 0.8, 1.5])
    sig_in_diag = np.array([0.8, 1.5, 1.0, 1.2, 0.5])
    sig_tech_diag = np.array([0.4, 0.6, 0.3, 0.7, 0.5])
    tr_cl, tr_bio, tr_tech = sig_cl_diag.sum(), (sig_cl_diag + sig_in_diag).sum(), sig_tech_diag.sum()
    rho_bio = tr_cl / tr_bio
    deff_bio = 1.0 + rho_bio * (np.sum(m_sizes ** 2) / n_tot - 1.0)
    theory_mse_ybar = (tr_bio / n_tot) * deff_bio + tr_tech / n_tot

    n_sim = 200_000
    sum_cells = np.zeros((n_sim, 5))
    for m_c in m_sizes:
        alpha_c = (RNG.exponential(1.0, size=(n_sim, 5)) - 1.0) * np.sqrt(sig_cl_diag)
        eps_in_sum = (2 * RNG.binomial(m_c, 0.5, size=(n_sim, 5)) - m_c) * np.sqrt(sig_in_diag)
        eps_tech_sum = RNG.poisson(lam=m_c * sig_tech_diag, size=(n_sim, 5)) - m_c * sig_tech_diag
        sum_cells += m_c * alpha_c + eps_in_sum + eps_tech_sum
    emp_mse_ybar = float(np.mean(np.sum((sum_cells / n_tot) ** 2, axis=1)))
    print(f"[Prop 2b-a DEFF (200k MC)] DEFF_bio={deff_bio:.4f}, E[||Ybar-mu||^2] emp={emp_mse_ybar:.6f} vs exact={theory_mse_ybar:.6f} (rel err={abs(emp_mse_ybar-theory_mse_ybar)/theory_mse_ybar:.5f})")
    assert abs(emp_mse_ybar - theory_mse_ybar) / theory_mse_ybar < 0.008

    # (d) Proposition 2b(b): INFORMATIVE cluster sizes vs EXACT analytical normal-CDF R^+_{2,2}!
    # State theta in {0, 1} with P(theta=1)=0.5; size m depends on theta:
    # if theta=0: m in {1, 2, 3} w.p. {0.5, 0.3, 0.2}; if theta=1: m in {1, 2, 4} w.p. {0.1, 0.3, 0.6}.
    # Eligibility m >= m0 = 2 => P(theta=1 | m>=2) = 0.9 / (0.5 + 0.9) = 9/14.
    # Cell Y_{c,i} | theta ~ N(theta, 0.5^2); distractor deterministic at 0.5, query x = 0, r = 2, m0 = 2.
    # S = theta_1 + theta_2 ~ Binomial(2, 9/14); Ybar^{(2,2)} | S=s ~ N(s/2, 1/16) (sd = 1/4).
    # Exact analytical R^+_{2,2} = P(-1/2 < Ybar^{(2,2)} < 1/2):
    # = (25/196)[Phi(2)-Phi(-2)] + (90/196)[Phi(0)-Phi(-4)] + (81/196)[Phi(-2)-Phi(-6)] = 0.36072655...
    Phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    R_plus_exact = (
        (25.0 / 196.0) * (Phi(2.0) - Phi(-2.0))
        + (90.0 / 196.0) * (Phi(0.0) - Phi(-4.0))
        + (81.0 / 196.0) * (Phi(-2.0) - Phi(-6.0))
    )
    assert abs(R_plus_exact - 0.36072655) < 1e-8

    # Simulate C_t = 3 retained clusters sampled i.i.d. from conditional joint law (theta, m) | m >= 2
    n_inf_rep = 20_000
    u_inf_vals = np.empty(n_inf_rep)
    for rep in range(n_inf_rep):
        clusters = []
        while len(clusters) < 3:
            th = int(RNG.integers(0, 2))
            if th == 0:
                m_c = int(RNG.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
            else:
                m_c = int(RNG.choice([1, 2, 4], p=[0.1, 0.3, 0.6]))
            if m_c >= 2:
                clusters.append(th + RNG.normal(0.0, 0.5, size=m_c))
        # Exact cluster-stratified block U-statistic (r=2, m0=2)
        block_sum = 0.0
        for c1, c2 in itertools.combinations(range(3), 2):
            m1 = np.array([clusters[c1][list(A)].mean() for A in itertools.combinations(range(len(clusters[c1])), 2)])
            m2 = np.array([clusters[c2][list(B)].mean() for B in itertools.combinations(range(len(clusters[c2])), 2)])
            avg = 0.5 * (m1[:, None] + m2[None, :])
            block_sum += float(np.mean((avg ** 2 < 0.25) + 0.5 * (avg ** 2 == 0.25)))
        u_inf_vals[rep] = block_sum / 3.0
    print(f"[Prop 2b-b Informative Sizes (20k MC vs exact analytical CDF)] E[R_hat_clust]={u_inf_vals.mean():.5f} "
          f"vs exact R^+_{{2,2}}={R_plus_exact:.8f} (5-dec 0.36073, diff={abs(u_inf_vals.mean()-R_plus_exact):.5f})")
    assert abs(u_inf_vals.mean() - R_plus_exact) < 0.008

    # (d2) REGRESSION Remark 4: Clustered-donor residual (m0-1)/(r*m0-1)*tr(Sigma_cl), within/cross-donor distances,
    # and exchangeable-non-i.i.d. shared-latent counterexample!
    rng_r4 = np.random.default_rng(20270505)
    r_d, m0_d, N_rem4 = 2, 3, 200_000
    n_tot_d = r_d * m0_d
    mu_d = np.array([0.4, -0.3])
    x_d = np.array([1.2, 0.5])
    sig_cl = np.array([0.8, 0.6])    # diag(Sigma_cl) = [0.64, 0.36], tr = 1.0
    sig_tech = np.array([0.5, 0.7])  # diag(Sigma_tech) = [0.25, 0.49], tr = 0.74
    tr_cl = float(np.sum(sig_cl ** 2))
    b_cl = rng_r4.normal(0.0, sig_cl[None, None, :], size=(N_rem4, r_d, 2))
    eps_t = rng_r4.normal(0.0, sig_tech[None, None, None, :], size=(N_rem4, r_d, m0_d, 2))
    Y_cl = mu_d[None, None, None, :] + b_cl[:, :, None, :] + eps_t  # (N, r, m0, 2)
    Y_flat = Y_cl.reshape(N_rem4, n_tot_d, 2)
    ybar_all = Y_flat.mean(axis=1)
    v_cell = np.sum((Y_flat - ybar_all[:, None, :]) ** 2, axis=(1, 2)) / (n_tot_d * (n_tot_d - 1))
    d_cell_deb = np.sum((x_d[None, :] - ybar_all) ** 2, axis=1) - v_cell
    true_pop_d2 = float(np.sum((x_d - mu_d) ** 2))
    exact_cell_bias = ((m0_d - 1.0) / (r_d * m0_d - 1.0)) * tr_cl  # (3-1)/(6-1) = 2/5, NOT 1/5!
    # Within-donor debiased distance targeting realized donor mean mu_bar^(r) (requires m0 >= 2)
    mu_bar_r = mu_d[None, :] + b_cl.mean(axis=1)
    true_realized_d2 = np.sum((x_d[None, :] - mu_bar_r) ** 2, axis=1)
    ybar_c = Y_cl.mean(axis=2)  # (N, r, 2)
    v_within_c = np.sum((Y_cl - ybar_c[:, :, None, :]) ** 2, axis=(2, 3)) / (m0_d * (m0_d - 1))  # (N, r)
    d_within_deb = np.sum((x_d[None, :] - ybar_c.mean(axis=1)) ** 2, axis=1) - np.sum(v_within_c, axis=1) / (r_d ** 2)
    # Cross-donor U-statistic targeting population mean mu (requires r >= 2)
    diff_c0 = ybar_c[:, 0, :] - x_d[None, :]
    diff_c1 = ybar_c[:, 1, :] - x_d[None, :]
    d_cross_u = np.sum(diff_c0 * diff_c1, axis=1)  # exact for r=2
    assert abs((d_cell_deb.mean() - true_pop_d2) - exact_cell_bias) < 0.01
    assert abs(d_within_deb.mean() - true_realized_d2.mean()) < 0.01
    assert abs(d_cross_u.mean() - true_pop_d2) < 0.01
    # Exchangeable non-i.i.d. counterexample: shared latent Z ~ Bern(1/2), r=2, distractor=0.75, x=0
    # Actual exchangeable win rate: (Z=0 -> 0 < 0.75^2 win; Z=1 -> 1 > 0.75^2 lose) => 1/2
    # Independent product law (Pi^+)^2: (Z1,Z2) in {0,1}^2 => averages {0, 0.5, 0.5, 1}, squared {0, 0.25, 0.25, 1} < 0.5625 in 3/4 cases => 3/4!
    win_exch = float(np.mean([(0.0 - z) ** 2 < 0.75 ** 2 for z in [0.0, 1.0]]))
    win_prod = float(np.mean([(0.0 - 0.5 * (z1 + z2)) ** 2 < 0.75 ** 2 for z1 in [0.0, 1.0] for z2 in [0.0, 1.0]]))
    assert abs(win_exch - 0.5) < 1e-15 and abs(win_prod - 0.75) < 1e-15
    # 3-donor parity-check counterexample showing full i.i.d. is sufficient (NOT strictly necessary!):
    # C=3, r=2, donor states uniform on {(0,0,0),(0,1,1),(1,0,1),(1,1,0)} (globally dependent, yet every 2-donor subset is iid Bern(1/2)^2!)
    parity_states = [(0.0, 0.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)]
    win_parity = float(np.mean([
        float(np.mean([(0.0 - 0.5 * (st[i] + st[j])) ** 2 < 0.75 ** 2 for i, j in itertools.combinations(range(3), 2)]))
        for st in parity_states
    ]))
    assert abs(win_parity - win_prod) < 1e-15
    # Non-exchangeable 3-donor witness where uniform 2-subset mixture equals Bern(1/2)^2 even though individual pairs are NOT product!
    # Z1 = Z2 ~ Bern(1/2); given (Z1,Z2), Z3 = Z1 w.p. 1/4 and 1-Z1 w.p. 3/4.
    # Pair equal probabilities: P(Z1=Z2)=1, P(Z1=Z3)=1/4, P(Z2=Z3)=1/4 => average (1+1/4+1/4)/3 = 1/2, each marginal Bern(1/2)!
    nonexch_states = [
        ((0.0, 0.0, 0.0), 0.125), ((0.0, 0.0, 1.0), 0.375),
        ((1.0, 1.0, 1.0), 0.125), ((1.0, 1.0, 0.0), 0.375),
    ]
    win_nonexch_mix = sum(
        prob * float(np.mean([(0.0 - 0.5 * (st[i] + st[j])) ** 2 < 0.75 ** 2 for i, j in itertools.combinations(range(3), 2)]))
        for st, prob in nonexch_states
    )
    win_pair_12 = sum(prob * float((0.0 - 0.5 * (st[0] + st[1])) ** 2 < 0.75 ** 2) for st, prob in nonexch_states)
    assert abs(win_nonexch_mix - win_prod) < 1e-15 and abs(win_pair_12 - 0.5) < 1e-15
    print(f"[REGRESSION Remark 4 Donor Residual & Exch/Parity/Mix] cell_bias emp={d_cell_deb.mean()-true_pop_d2:.5f} vs exact 2/5={exact_cell_bias:.5f} | "
          f"within err={abs(d_within_deb.mean()-true_realized_d2.mean()):.5f} | cross err={abs(d_cross_u.mean()-true_pop_d2):.5f} | exch={win_exch:.2f} != prod={win_prod:.2f} == parity={win_parity:.2f} == nonexch_mix={win_nonexch_mix:.2f} (pair12={win_pair_12:.2f})")

    # (e) Corollary 2a & Corollary 2c: Dual-budget distributional retrieval R_{b_q, b}
    # Part 1: Exact V-stat Energy Distance bias = E[||X-X'||]/n_q + E[||Y-Y'||]/n_u
    nq_e, nu_e = 4, 3
    N_ed = 200_000
    Xe = RNG.exponential(1.0, size=(N_ed, nq_e))
    Ye = RNG.exponential(0.5, size=(N_ed, nu_e))
    cross = 2.0 * np.mean(np.abs(Xe[:, :, None] - Ye[:, None, :]), axis=(1, 2))
    xx_v = np.mean(np.abs(Xe[:, :, None] - Xe[:, None, :]), axis=(1, 2))
    yy_v = np.mean(np.abs(Ye[:, :, None] - Ye[:, None, :]), axis=(1, 2))
    ed_v = cross - xx_v - yy_v
    exact_ed_true = 1.0 / 6.0
    exact_ed_v_mean = exact_ed_true + 1.0 / nq_e + 0.5 / nu_e
    print(f"[Cor 2c V-stat Energy Dist (200k MC)] E[E_V]={ed_v.mean():.5f} vs exact={exact_ed_v_mean:.5f} (true={exact_ed_true:.5f}, bias={1/nq_e+0.5/nu_e:.5f})")
    assert abs(ed_v.mean() - exact_ed_v_mean) < 0.005

    # Part 2: Cor 2a — BOTH query-budget AND gallery-budget MMD_U witnesses!
    # (i) Query-budget witness: Q_t = Unif({0, 2}), P_t = delta_1, P_u = delta_{1.5}, b = 2 fixed => R_{2,2}=3/4, R_{3,2}=1/2, R_{4,2}=11/16
    for bq, exact_R in [(2, 0.75), (3, 0.5), (4, 11.0 / 16.0)]:
        outcomes_q = list(itertools.product([0.0, 2.0], repeat=bq))
        wins_q = []
        for o in outcomes_q:
            arr = np.array(o)
            q_self = (float(np.sum(arr) ** 2) - float(np.sum(arr ** 2))) / (bq * (bq - 1))
            mmd_t = q_self + 1.0 - 2.0 * float(arr.mean()) * 1.0
            mmd_u = q_self + 2.25 - 2.0 * float(arr.mean()) * 1.5
            wins_q.append(half_tie_exact(mmd_t, mmd_u))
        assert abs(np.mean(wins_q) - exact_R) < 1e-15
    # (ii) Gallery-budget witness: Q_t = delta_0, P_t = Bern(1/2), P_u = delta_{1/2} => R_{b_q,2}=3/4, R_{b_q,3}=1/2
    for b_g, exact_Rg in [(2, 0.75), (3, 0.5)]:
        outcomes_g = list(itertools.product([0.0, 1.0], repeat=b_g))
        wins_g = []
        for o in outcomes_g:
            arr = np.array(o)
            mmd_t_g = (float(np.sum(arr) ** 2) - float(np.sum(arr ** 2))) / (b_g * (b_g - 1))
            mmd_u_g = 0.25  # (1/2)^2
            wins_g.append(half_tie_exact(mmd_t_g, mmd_u_g))
        assert abs(np.mean(wins_g) - exact_Rg) < 1e-15
    print("[Cor 2a MMD_U Witnesses (Query & Gallery)] Exact enum: query R_{2,2}=0.75, R_{3,2}=0.50, R_{4,2}=0.6875 | gallery R_{b_q,2}=0.75, R_{b_q,3}=0.50.")

    # Part 3: Cor 2c(a) — Exact finite-support enumeration of complete 3-sample U-statistic (n_q=3>b_q=2, n_t=3>b=2, n_u=3>b=2)!
    def mmd_u2_lin(q_sub, y_sub):
        # b_q = b = 2 => single off-diagonal pair each
        return q_sub[0] * q_sub[1] + y_sub[0] * y_sub[1] - 0.5 * (q_sub[0] + q_sub[1]) * (y_sub[0] + y_sub[1])

    def ker_3s(q2, t2, u2):
        return half_tie_exact(mmd_u2_lin(q2, t2), mmd_u2_lin(q2, u2))

    # Binary laws: Q on {0,2} w.p. (0.6, 0.4); P_t on {0,1} w.p. (0.3, 0.7); P_u on {0,2} w.p. (0.4, 0.6)
    supp_q, prob_q = [0.0, 2.0], [0.6, 0.4]
    supp_t, prob_t = [0.0, 1.0], [0.3, 0.7]
    supp_u, prob_u = [0.0, 2.0], [0.4, 0.6]

    def enum_dist(supp, probs, m):
        out = []
        for idx in itertools.product([0, 1], repeat=m):
            p_prod = 1.0
            for ii in idx:
                p_prod *= probs[ii]
            out.append(([supp[ii] for ii in idx], p_prod))
        return out

    # Exact population target R_{2,2}(t, u) over 4 * 4 * 4 = 64 outcomes
    R22_pop_exact = 0.0
    for q2, pq in enum_dist(supp_q, prob_q, 2):
        for t2, pt in enum_dist(supp_t, prob_t, 2):
            for u2, pu in enum_dist(supp_u, prob_u, 2):
                R22_pop_exact += pq * pt * pu * ker_3s(q2, t2, u2)

    # Exact expectation of complete 3-sample U-statistic at (n_q, n_t, n_u) = (3, 3, 3) over 8 * 8 * 8 = 512 outcomes
    c32 = list(itertools.combinations(range(3), 2))
    E_U3_exact = 0.0
    for q3, pq in enum_dist(supp_q, prob_q, 3):
        q_subs = [[q3[i], q3[j]] for i, j in c32]
        for t3, pt in enum_dist(supp_t, prob_t, 3):
            t_subs = [[t3[i], t3[j]] for i, j in c32]
            for u3, pu in enum_dist(supp_u, prob_u, 3):
                u_subs = [[u3[i], u3[j]] for i, j in c32]
                u_val = sum(ker_3s(qs, ts, us) for qs in q_subs for ts in t_subs for us in u_subs) / 27.0
                E_U3_exact += pq * pt * pu * u_val
    err_u3 = abs(E_U3_exact - R22_pop_exact)
    assert err_u3 < 1e-15
    print(f"[Cor 2c-a 3-Sample U-Stat Enum (n=(3,3,3)>b=(2,2,2))] E[R_hat_{{2,2}}]={E_U3_exact:.12f} vs exact R_{{2,2}}={R22_pop_exact:.12f} (err={err_u3:.2e})")


# ==============================================================================
# 3. THEOREM 3, PROPOSITION 3.1, PROPOSITION 3.2 (SHARED-CONTROL MARGIN VAR)
# ==============================================================================
def verify_theorem_3():
    sep("3. THEOREM 3, PROP 3.1 (RAW VAR), PROP 3.2 (SHARED-CTRL MARGIN), & DISCRETE 1-2p0")

    G, n, N_MC = 6, 5, 1_000_000
    x = np.array([1.2, -0.7, 0.5, 2.0, -1.1, 0.3])
    A = np.array([
        [1.0, 0.5, -0.3, 0.2, 0.0, 0.1],
        [0.4, 1.2, 0.3, -0.4, 0.2, 0.0],
        [-0.2, 0.6, 0.9, 0.5, -0.3, 0.2],
        [0.3, -0.2, 0.4, 1.1, 0.6, -0.2],
        [0.1, 0.3, -0.5, 0.2, 0.8, 0.7],
        [-0.3, 0.1, 0.2, -0.3, 0.4, 1.0],
    ])

    def test_dist(name, sample_fn, mu_true, Sigma_true):
        delta = x - mu_true
        var_th = (4.0 / n) * float(delta @ Sigma_true @ delta) + (2.0 / (n * (n - 1))) * float(np.trace(Sigma_true @ Sigma_true))
        chunk = 50_000
        dhat_all = np.empty(N_MC)
        draw_all = np.empty(N_MC)
        for s in range(0, N_MC, chunk):
            m = min(chunk, N_MC - s)
            Y = sample_fn(m, n)
            Ybar = Y.mean(axis=1)
            vhat = np.sum((Y - Ybar[:, None, :]) ** 2, axis=(1, 2)) / (n * (n - 1))
            raw_sq = np.sum((x[None, :] - Ybar) ** 2, axis=1)
            dhat_all[s:s + m] = raw_sq - vhat
            draw_all[s:s + m] = raw_sq
        emp_var = float(dhat_all.var(ddof=1))
        rel_err = abs(emp_var - var_th) / var_th
        emp_raw = float(draw_all.var(ddof=1))
        gauss_raw = (4.0 / n) * float(delta @ Sigma_true @ delta) + (2.0 * (n - 1) / (n ** 3)) * float(np.trace(Sigma_true @ Sigma_true))
        # Note: Gaussian raw variance has 2/n^2 * tr(Sigma^2) = 2(n-1)/n^3 + 2/n^3!
        gauss_raw_full = (4.0 / n) * float(delta @ Sigma_true @ delta) + (2.0 / (n ** 2)) * float(np.trace(Sigma_true @ Sigma_true))
        print(f"[Thm 3a {name:24s} (1M MC)] Var(Dhat^2) emp={emp_var:.5f} vs exact={var_th:.5f} (rel={rel_err:.5f}) | Raw emp={emp_raw:.4f} vs Gauss={gauss_raw_full:.4f}")
        assert rel_err < 0.008
        return emp_var, emp_raw, gauss_raw_full

    # 1. Mixed Rademacher innovations (innovation kurtosis -2)
    mu_rad = np.array([0.2, -0.3, 0.1, 0.5, -0.2, 0.0])
    test_dist("Mixed Rademacher innov.", lambda m, nn: mu_rad + (2.0 * RNG.integers(0, 2, size=(m, nn, G)) - 1.0) @ A.T, mu_rad, A @ A.T)

    # 2. Mixed Exponential innovations (innovation skewness 2, kurtosis 6)
    mu_exp = np.array([0.5, 0.2, -0.4, 0.8, 0.1, -0.3])
    test_dist("Mixed Exponential innov.", lambda m, nn: mu_exp + (RNG.exponential(1.0, size=(m, nn, G)) - 1.0) @ A.T, mu_exp, A @ A.T)

    # 3. Overdispersed Poisson-Gamma scRNA counts
    lam = np.array([0.5, 1.2, 2.5, 0.8, 3.0, 1.5])
    k_shape = 1.5
    Sigma_pg = np.outer(lam, lam) / k_shape + np.diag(lam)
    _, emp_raw_pg, gauss_raw_pg = test_dist(
        "Poisson-Gamma scRNA",
        lambda m, nn: RNG.poisson(lam=RNG.gamma(k_shape, 1.0 / k_shape, size=(m, nn, 1)) * lam[None, None, :]).astype(float),
        lam,
        Sigma_pg,
    )
    # Verify exact analytical Poisson-Gamma raw variance (exact: 392.6994617 vs Gauss 290.2112853)
    # Using Prop 3.1: E[||e||^4] and E[(delta^T e)||e||^2] via Gamma moments!
    # E[Z] = 1, E[Z^2] = 1 + 1/k, E[Z^3] = (1+1/k)(1+2/k), E[Z^4] = (1+1/k)(1+2/k)(1+3/k)
    # Compute exact moments of e = lam - Y analytically by conditioning on Z:
    S1 = float(np.sum(lam))
    S2 = float(np.sum(lam ** 2))
    S3 = float(np.sum(lam ** 3))
    S4 = float(np.sum(lam ** 4))
    delta_pg = x - lam
    D1 = float(np.sum(delta_pg * lam))
    D2 = float(np.sum(delta_pg * (lam ** 2)))
    D3 = float(np.sum(delta_pg * (lam ** 3)))
    # Let u = Z - 1: E[u]=0, E[u^2]=1/k, E[u^3]=2/k^2, E[u^4]=3/k^2 + 6/k^3
    u2 = 1.0 / k_shape
    u3 = 2.0 / (k_shape ** 2)
    u4 = 3.0 / (k_shape ** 2) + 6.0 / (k_shape ** 3)
    # Write Y_g - lam_g = lam_g u + w_g where w_g | Z indep centered Poisson(lam_g Z)
    # So e_g = -(lam_g u + w_g).
    # ||e||^2 = S2 u^2 + 2 u sum(lam_g w_g) + sum w_g^2
    # Wait: compute E[||e||^4] and E[(delta^T e)||e||^2] via exact conditional Poisson central moments:
    # For W ~ Pois(L) - L: E[W]=0, E[W^2]=L, E[W^3]=L, E[W^4]=L + 3L^2
    # Conditional on Z (with L_g = lam_g Z):
    # E[sum w_g^2 | Z] = S1 Z
    # E[(sum w_g^2)^2 | Z] = sum (L_g + 3 L_g^2) + sum_{g!=h} L_g L_h = S1 Z + (2 S2 + S1^2) Z^2
    # E[(sum lam_g w_g)^2 | Z] = sum lam_g^2 L_g = S3 Z
    # E[(sum lam_g w_g)(sum w_h^2) | Z] = sum lam_g E[w_g^3 | Z] = S2 Z
    # Thus E[||e||^4 | Z] = S2^2 u^4 + 4 u^2 (S3 Z) + (S1 Z + (2 S2 + S1^2) Z^2) + 4 S2 u^3 (0) + 2 S2 u^2 (S1 Z) + 4 u (S2 Z)
    EZ = 1.0
    EZ2 = 1.0 + u2
    EuZ = u2
    Eu2Z = u2 + u3
    Eu3Z = u3 + u4
    E_e4 = (S2 ** 2) * u4 + 4.0 * S3 * Eu2Z + S1 * EZ + (2.0 * S2 + S1 ** 2) * EZ2 + 2.0 * S2 * S1 * Eu2Z + 4.0 * S2 * EuZ
    Var_e2 = E_e4 - (float(np.trace(Sigma_pg)) ** 2)
    # E[(delta^T e) ||e||^2] = - E[(D1 u + sum delta_g w_g)(S2 u^2 + 2 u sum lam_h w_h + sum w_h^2)]
    # = -(D1 S2 u^3 + 0 + D1 S1 EuZ + 2 D2 EuZ + D1_w3) where sum delta_g E[w_g^3|Z] = D1 Z!
    E_de_e2 = -(D1 * S2 * u3 + D1 * S1 * EuZ + 2.0 * D2 * EuZ + D1 * EZ)
    exact_raw_pg = ((4.0 / n) * float(delta_pg @ Sigma_pg @ delta_pg)
                    + (2.0 * (n - 1) / (n ** 3)) * float(np.trace(Sigma_pg @ Sigma_pg))
                    + (1.0 / (n ** 3)) * Var_e2 + (4.0 / (n ** 2)) * E_de_e2)
    pct_vs_gauss = 100.0 * (exact_raw_pg - gauss_raw_pg) / gauss_raw_pg
    pct_vs_exact = 100.0 * (gauss_raw_pg - exact_raw_pg) / exact_raw_pg
    print(f"[Prop 3.1 Poisson-Gamma Exact Raw] exact={exact_raw_pg:.7f}, emp={emp_raw_pg:.4f}, Gauss={gauss_raw_pg:.7f} "
          f"(+{pct_vs_gauss:.1f}% vs Gauss; {pct_vs_exact:.1f}% vs exact)")
    assert abs(exact_raw_pg - 392.6994617) < 1e-4
    assert abs(emp_raw_pg - exact_raw_pg) / exact_raw_pg < 0.01

    # 4. 1D Exponential raw vs debiased (1M MC)
    Y1 = RNG.exponential(1.0, size=(N_MC, 4))
    raw1 = (2.5 - Y1.mean(axis=1)) ** 2
    dhat1 = raw1 - Y1.var(axis=1, ddof=1) / 4.0
    print(f"[Prop 3.1 1D Exp (1M MC)] Raw emp={raw1.var(ddof=1):.5f} (exact 1.71875) | Deb emp={dhat1.var(ddof=1):.5f} (exact 2.41667)")
    assert abs(raw1.var(ddof=1) - 1.71875) / 1.71875 < 0.006
    assert abs(dhat1.var(ddof=1) - 2.4166667) / 2.4166667 < 0.006

    # 5. Proposition 3.2: Exact shared-control retrieval margin variance (non-Gaussian, 500k MC)
    N_sh = 500_000
    nt_s, nu_s, nc_s = 5, 4, 6
    x_s = np.array([0.8, -0.5, 1.1])
    nu_t = np.array([1.0, -0.2, 0.7])
    nu_u = np.array([0.2, 0.6, -0.3])
    mu_0 = np.array([0.3, 0.1, -0.2])
    L_t = np.array([[0.7, 0.2, 0.0], [0.1, 0.6, -0.2], [0.0, 0.2, 0.8]])
    L_u = np.array([[0.5, -0.3, 0.1], [0.2, 0.8, 0.2], [-0.1, 0.1, 0.6]])
    L_c = np.array([[0.6, 0.1, -0.2], [0.1, 0.5, 0.2], [-0.2, 0.2, 0.7]])
    Sig_t, Sig_u, Sig_0 = L_t @ L_t.T, L_u @ L_u.T, L_c @ L_c.T
    Sig_C = Sig_0 / nc_s

    dt_vec = x_s - (nu_t - mu_0)
    du_vec = x_s - (nu_u - mu_0)
    var_H0 = ((4.0 / nt_s) * float(dt_vec @ Sig_t @ dt_vec) + (2.0 / (nt_s * (nt_s - 1))) * float(np.trace(Sig_t @ Sig_t))
              + (4.0 / nu_s) * float(du_vec @ Sig_u @ du_vec) + (2.0 / (nu_s * (nu_s - 1))) * float(np.trace(Sig_u @ Sig_u)))
    var_Hsh_exact = (var_H0 + 4.0 * float((nu_t - nu_u) @ Sig_C @ (nu_t - nu_u))
                     + 4.0 * float(np.trace(Sig_C @ (Sig_t / nt_s + Sig_u / nu_s))))

    Zt = nu_t + (RNG.exponential(1.0, size=(N_sh, nt_s, 3)) - 1.0) @ L_t.T
    Zu = nu_u + (2.0 * RNG.integers(0, 2, size=(N_sh, nu_s, 3)) - 1.0) @ L_u.T
    C0 = mu_0 + (RNG.exponential(1.0, size=(N_sh, nc_s, 3)) - 1.0) @ L_c.T
    Cbar = C0.mean(axis=1)
    Yt_sh = Zt - Cbar[:, None, :]
    Yu_sh = Zu - Cbar[:, None, :]
    yt_m, yu_m = Yt_sh.mean(axis=1), Yu_sh.mean(axis=1)
    vt_sh = np.sum((Yt_sh - yt_m[:, None, :]) ** 2, axis=(1, 2)) / (nt_s * (nt_s - 1))
    vu_sh = np.sum((Yu_sh - yu_m[:, None, :]) ** 2, axis=(1, 2)) / (nu_s * (nu_s - 1))
    H_sh = (np.sum((x_s - yu_m) ** 2, axis=1) - vu_sh) - (np.sum((x_s - yt_m) ** 2, axis=1) - vt_sh)
    true_g = float(np.sum(du_vec ** 2) - np.sum(dt_vec ** 2))
    print(f"[Prop 3.2 Shared-Ctrl Margin (500k MC)] E[H_sh]={H_sh.mean():.5f} (exact {true_g:.5f}) | "
          f"Var(H_sh) emp={H_sh.var(ddof=1):.5f} vs exact={var_Hsh_exact:.5f} (rel={abs(H_sh.var(ddof=1)-var_Hsh_exact)/var_Hsh_exact:.5f})")
    assert abs(H_sh.mean() - true_g) < 0.015
    assert abs(H_sh.var(ddof=1) - var_Hsh_exact) / var_Hsh_exact < 0.008

    # 5b. REGRESSION Random-Query Margin Variance Identity (Section S5 Remark / b_Q sweep, 400k MC)
    rng_rq = np.random.default_rng(20270506)
    N_rq, bQ_r = 400_000, 4
    mu_q = np.array([0.8, -0.5, 1.1])
    L_q = np.array([[0.5, 0.2, -0.1], [0.0, 0.7, 0.2], [0.1, -0.2, 0.6]])
    Sig_q = L_q @ L_q.T
    mu_t_r, mu_u_r = nu_t - mu_0, nu_u - mu_0
    var_cond_r = ((4.0 / nt_s) * float((mu_q - mu_t_r) @ Sig_t @ (mu_q - mu_t_r))
                  + (2.0 / (nt_s * (nt_s - 1))) * float(np.trace(Sig_t @ Sig_t))
                  + (4.0 / nu_s) * float((mu_q - mu_u_r) @ Sig_u @ (mu_q - mu_u_r))
                  + (2.0 / (nu_s * (nu_s - 1))) * float(np.trace(Sig_u @ Sig_u)))
    var_qlin_r = (4.0 / bQ_r) * float((mu_t_r - mu_u_r) @ Sig_q @ (mu_t_r - mu_u_r))
    var_qcross_r = (4.0 / bQ_r) * float(np.trace(Sig_q @ (Sig_t / nt_s + Sig_u / nu_s)))
    var_rq_exact = var_cond_r + var_qlin_r + var_qcross_r
    Q_samp = mu_q + (rng_rq.exponential(1.0, size=(N_rq, bQ_r, 3)) - 1.0) @ L_q.T
    X_q = Q_samp.mean(axis=1)
    Yt_r = mu_t_r + (rng_rq.exponential(1.0, size=(N_rq, nt_s, 3)) - 1.0) @ L_t.T
    Yu_r = mu_u_r + (2.0 * rng_rq.integers(0, 2, size=(N_rq, nu_s, 3)) - 1.0) @ L_u.T
    yt_rm, yu_rm = Yt_r.mean(axis=1), Yu_r.mean(axis=1)
    vt_r = np.sum((Yt_r - yt_rm[:, None, :]) ** 2, axis=(1, 2)) / (nt_s * (nt_s - 1))
    vu_r = np.sum((Yu_r - yu_rm[:, None, :]) ** 2, axis=(1, 2)) / (nu_s * (nu_s - 1))
    H_rq = (np.sum((X_q - yu_rm) ** 2, axis=1) - vu_r) - (np.sum((X_q - yt_rm) ** 2, axis=1) - vt_r)
    rel_rq = abs(H_rq.var(ddof=1) - var_rq_exact) / var_rq_exact
    print(f"[REGRESSION Random-Query Margin Var (400k MC)] emp={H_rq.var(ddof=1):.5f} vs exact={var_rq_exact:.5f} (rel={rel_rq:.5f})")
    assert rel_rq < 0.008

    # 6. Theorem 3(b): Complementary TWO-GALLERY paired contrast AND discrete 1 - 2 p_0 limit!
    M_c, half = 30, 15
    n_L = 4
    # Discrete 1D Rademacher Y in {-1, +1}, mu = 0: for n_L = 4, p_0 = P(Ybar^{(4)} = 0) = C(4,2)/16 = 6/16 = 0.375
    # Exact limit of E[G_alloc] as n_H -> inf is 1 - 2 * 0.375 = 0.25!
    p0_exact = math.comb(n_L, n_L // 2) / (2.0 ** n_L)
    limit_disc = 1.0 - 2.0 * p0_exact
    n_rep_c = 500
    g_alloc_vals = np.empty(n_rep_c)
    for rep in range(n_rep_c):
        n_H_d = 4000
        # Gallery 1: first half H, second half L; Gallery 2: swapped (first half L, second half H)
        y1_H = (2 * RNG.binomial(n_H_d, 0.5, size=half) - n_H_d) / n_H_d
        y1_L = (2 * RNG.binomial(n_L, 0.5, size=half) - n_L) / n_L
        G1 = np.concatenate([y1_H, y1_L]) ** 2
        y2_L = (2 * RNG.binomial(n_L, 0.5, size=half) - n_L) / n_L
        y2_H = (2 * RNG.binomial(n_H_d, 0.5, size=half) - n_H_d) / n_H_d
        G2 = np.concatenate([y2_L, y2_H]) ** 2

        W1 = (G1[:, None] < G1[None, :]).astype(float) + 0.5 * (G1[:, None] == G1[None, :]).astype(float)
        W2 = (G2[:, None] < G2[None, :]).astype(float) + 0.5 * (G2[:, None] == G2[None, :]).astype(float)
        mask = ~np.eye(M_c, dtype=bool)
        assert abs(W1[mask].mean() - 0.5) < 1e-15 and abs(W2[mask].mean() - 0.5) < 1e-15
        A_HL = 0.5 * (W1[:half, half:].mean() + W2[half:, :half].mean())
        A_LH = 0.5 * (W1[half:, :half].mean() + W2[:half, half:].mean())
        assert abs(A_HL + A_LH - 1.0) < 1e-15
        g_alloc_vals[rep] = A_HL - A_LH
    print(f"[Thm 3b Two-Gallery Discrete] p_0={p0_exact:.4f}, E[G_alloc]={g_alloc_vals.mean():.4f} vs exact 1-2p_0={limit_disc:.4f} (W_bar===0.5)")
    assert abs(g_alloc_vals.mean() - limit_disc) < 0.015


# ==============================================================================
# 4. THEOREM 4, COROLLARY 4.1, PROPOSITION 4.1, PROPOSITION 4.2 (PILOT REUSE!)
# ==============================================================================
def exact_finite_pool_mean_var_unclipped(x: np.ndarray, pool: np.ndarray, b: int):
    """Exact finite-pool without-replacement mean & UNCLIPPED variances (T-form and ANOVA-form)."""
    N, _ = pool.shape
    Z = x[None, :] - pool
    s = Z.sum(axis=0)
    q = np.sum(Z ** 2, axis=1)
    r = Z @ s - q
    T1 = float(r.sum())
    Kbar = T1 / (N * (N - 1))
    Gram = Z @ Z.T
    T2 = float(np.sum(Gram ** 2) - np.sum(q ** 2))
    T3 = float(np.sum(r ** 2) - T2)
    T4 = T1 ** 2 - 2.0 * T2 - 4.0 * T3

    def falling(m, k):
        out = 1.0
        for j in range(k):
            out *= (m - j)
        return out

    # Explicit piecewise definition: p_r = 0 for r > b (no 0/0 for N = 2, 3!)
    p2 = falling(b, 2) / falling(N, 2) if 2 <= b else 0.0
    p3 = falling(b, 3) / falling(N, 3) if 3 <= b else 0.0
    p4 = falling(b, 4) / falling(N, 4) if 4 <= b else 0.0

    ex2 = (2.0 * p2 * T2 + 4.0 * p3 * T3 + p4 * T4) / ((b * (b - 1)) ** 2)
    var_T_unclipped = ex2 - Kbar ** 2  # NO clipping!

    var_hoeff = None
    if N >= 4:
        g1 = r / (N - 1) - Kbar
        Ktilde = Gram - Kbar
        np.fill_diagonal(Ktilde, 0.0)
        g2 = Ktilde - ((N - 1.0) / (N - 2.0)) * (g1[:, None] + g1[None, :])
        np.fill_diagonal(g2, 0.0)
        S1 = float(np.sum(g1 ** 2))
        S2 = float(np.sum(g2 ** 2))
        v1 = (4.0 * (N - 1) * (N - b) / (N * ((N - 2) ** 2) * b)) * S1
        v2 = (2.0 * (N - b) * (N - b - 1) / (b * (b - 1) * N * (N - 1) * (N - 2) * (N - 3))) * S2
        var_hoeff = v1 + v2
    elif N == 3:
        g1 = r / (N - 1) - Kbar
        var_hoeff = (4.0 * (N - 1) * (N - b) / (N * ((N - 2) ** 2) * b)) * float(np.sum(g1 ** 2))
    else:
        var_hoeff = 0.0
    return Kbar, var_T_unclipped, var_hoeff


def verify_theorem_4():
    sep("4. THEOREM 4, REGRESSION TESTS (CANTELLI EQUALITY, PILOT REUSE), & PROP 4.1")

    # (a) Exact enumeration for N=2, N=3, AND ALL b = 2..12 for N=12 (UNCLIPPED var_T!)
    max_err_all = 0.0
    for N_test in [2, 3, 12]:
        pool = RNG.exponential(1.5, size=(N_test, 5)) - 0.5 + RNG.poisson(1.0, size=(N_test, 5))
        x = np.array([0.8, -0.4, 1.1, 0.2, 1.7])
        for b in range(2, N_test + 1):
            kb, vT, vH = exact_finite_pool_mean_var_unclipped(x, pool, b)
            vals = np.array([
                float(np.sum((x - pool[list(c)].mean(0)) ** 2) - np.sum((pool[list(c)] - pool[list(c)].mean(0)) ** 2) / (b * (b - 1)))
                for c in itertools.combinations(range(N_test), b)
            ])
            err_m = abs(vals.mean() - kb)
            err_T = abs(vals.var(ddof=0) - vT)
            err_H = abs(vals.var(ddof=0) - vH)
            max_err_all = max(max_err_all, err_m, err_T, err_H)
            assert err_m < 1e-12 and err_T < 1e-11 and err_H < 1e-11
    print(f"[Thm 4a Exact Enum N in {{2,3,12}}, ALL b=2..N (unclipped)] max |err| = {max_err_all:.2e}")

    # (b) MANDATORY REGRESSION TEST #4: Exact Cantelli Equality Witness!
    # x = 0, D_t = (0, 1, 2), D_u = (1, 2), b_t = b_u = 2
    # Exact strict loss = 0, half-tie loss = 1/6, weak loss = 1/3, Cantelli UB = 1/3!
    xt_w = np.array([0.0])
    Dt_w = np.array([[0.0], [1.0], [2.0]])
    Du_w = np.array([[1.0], [2.0]])
    mt_w, vt_w, vh_t_w = exact_finite_pool_mean_var_unclipped(xt_w, Dt_w, 2)
    mu_w, vu_w, vh_u_w = exact_finite_pool_mean_var_unclipped(xt_w, Du_w, 2)
    g_w = mu_w - mt_w
    V_w = vh_t_w + vh_u_w
    ub_w = V_w / (V_w + g_w ** 2)
    # Enumerate all 3 x 1 = 3 pairs
    dt_vals_w = np.array([(0.0 - Dt_w[i, 0]) * (0.0 - Dt_w[j, 0]) for i, j in itertools.combinations(range(3), 2)])
    du_val_w = (0.0 - 1.0) * (0.0 - 2.0)
    strict_w = float(np.mean(dt_vals_w > du_val_w))
    halftie_w = float(np.mean((dt_vals_w > du_val_w) + 0.5 * (dt_vals_w == du_val_w)))
    weak_w = float(np.mean(dt_vals_w >= du_val_w))
    print(f"[REGRESSION Cantelli Equality] g={g_w:.6f} (4/3), V={V_w:.6f} (8/9), "
          f"strict={strict_w:.6f} (0), half-tie={halftie_w:.6f} (1/6), weak={weak_w:.6f} (1/3) == UB={ub_w:.6f} (1/3)")
    assert abs(strict_w - 0.0) < 1e-15
    assert abs(halftie_w - 1.0 / 6.0) < 1e-15
    assert abs(weak_w - 1.0 / 3.0) < 1e-15
    assert abs(ub_w - 1.0 / 3.0) < 1e-15

    # (c) 100 exact-enumerated adversarial pairs: report exact tested count, ALL 3 losses, and 1e-12 floating-point tolerance
    tested = 0
    viol_strict = viol_ht = viol_weak = 0
    max_ratio_weak = 0.0
    while tested < 100:
        pt = np.exp(RNG.normal(0.0, 0.8, size=(7, 3)))
        pu = np.exp(RNG.normal(0.15, 0.8, size=(7, 3)))
        xq = RNG.normal(1.0, 0.5, size=3)
        mt, _, vt = exact_finite_pool_mean_var_unclipped(xq, pt, 3)
        mu, _, vu = exact_finite_pool_mean_var_unclipped(xq, pu, 3)
        if mu <= mt + 1e-9:
            pt, pu = pu, pt
            mt, mu, vt, vu = mu, mt, vu, vt
        g_ex = mu - mt
        if g_ex <= 1e-9:
            continue
        tested += 1
        V_ex = vt + vu
        ub = V_ex / (V_ex + g_ex ** 2)
        dt_list = np.array([
            np.sum((xq - pt[list(A)].mean(0)) ** 2) - np.sum((pt[list(A)] - pt[list(A)].mean(0)) ** 2) / 6.0
            for A in itertools.combinations(range(7), 3)
        ])
        du_list = np.array([
            np.sum((xq - pu[list(B)].mean(0)) ** 2) - np.sum((pu[list(B)] - pu[list(B)].mean(0)) ** 2) / 6.0
            for B in itertools.combinations(range(7), 3)
        ])
        p_strict = float(np.mean(dt_list[:, None] > du_list[None, :]))
        p_ht = float(np.mean((dt_list[:, None] > du_list[None, :]) + 0.5 * (dt_list[:, None] == du_list[None, :])))
        p_weak = float(np.mean(dt_list[:, None] >= du_list[None, :]))
        assert p_strict <= p_ht + 1e-15 and p_ht <= p_weak + 1e-15
        if p_strict > ub + 1e-12:
            viol_strict += 1
        if p_ht > ub + 1e-12:
            viol_ht += 1
        if p_weak > ub + 1e-12:
            viol_weak += 1
        max_ratio_weak = max(max_ratio_weak, p_weak / ub)
    print(f"[Thm 4b 0-tol Cantelli (exact {tested}/100 pairs, fp_tol=1e-12)] viol(strict/ht/weak)={viol_strict}/{viol_ht}/{viol_weak}, max(weak/UB)={max_ratio_weak:.4f}")
    assert viol_strict == viol_ht == viol_weak == 0

    # (d) Constructive G=2 nonconvexity witness & Hessian check INCLUDING zero-coefficient / degenerate cases!
    # G=2: x_t = mu_t = (0,0), Sigma_t = 0, mu_u = (sqrt(g), 0), Sigma_u = diag(0, sqrt(tau_u))
    g_nc, tau_nc = 0.1, 50.0  # 2*tau_nc = 100
    mu_u_nc = np.array([math.sqrt(g_nc), 0.0])
    Sig_u_nc = np.diag([0.0, math.sqrt(tau_nc)])
    assert abs(float(mu_u_nc @ Sig_u_nc @ mu_u_nc)) < 1e-15  # a_tu = 0
    assert abs(float(np.trace(Sig_u_nc @ Sig_u_nc)) - tau_nc) < 1e-12  # tr(Sigma_u^2) = tau_nc
    assert abs(float(np.sum(mu_u_nc ** 2)) - g_nc) < 1e-15  # g_tu = g_nc
    n_nc = 2.5
    d2_analytic = 4.0 * tau_nc * (g_nc ** 2) * ((g_nc ** 2) * (3 * n_nc ** 2 - 3 * n_nc + 1) - 2 * tau_nc) / ((2 * tau_nc + (g_nc ** 2) * n_nc * (n_nc - 1)) ** 3)
    assert d2_analytic < 0.0
    print(f"[Thm 4c-i Constructive G=2 Nonconvexity] phi''(2.5) = {d2_analytic:.6e} < 0")

    # Relaxed Hessian check INCLUDING zero-coefficient cases (c1=0, c2=0, both=0)
    min_eig_all = np.inf
    test_cases = [(0.0, 0.0), (0.0, 3.5), (4.2, 0.0)] + [(float(a), float(b)) for a, b in RNG.uniform(0.01, 10.0, size=(500, 2))]
    for c1, c2 in test_cases:
        g2 = float(RNG.uniform(0.05, 5.0))
        nt_v, nu_v = float(RNG.uniform(2.0, 100.0)), float(RNG.uniform(2.0, 100.0))
        s = c1 / nt_v + c2 / nu_v + g2
        Hxx = 2 * g2 * c1 * (nt_v ** -3) * (s ** -3) * (c2 / nu_v + g2)
        Hyy = 2 * g2 * c2 * (nu_v ** -3) * (s ** -3) * (c1 / nt_v + g2)
        Hxy = -2 * g2 * c1 * c2 * (nt_v ** -2) * (nu_v ** -2) * (s ** -3)
        H = np.array([[Hxx, Hxy], [Hxy, Hyy]])
        # Verify simplified determinant formula 4 g^6 c1 c2 / (x^3 y^3 s^5)
        det_exact = 4.0 * (g2 ** 3) * c1 * c2 / ((nt_v ** 3) * (nu_v ** 3) * (s ** 5))
        assert abs(float(np.linalg.det(H)) - det_exact) < 1e-12 * (1.0 + det_exact)
        min_eig_all = min(min_eig_all, float(np.linalg.eigvalsh(H).min()))
    print(f"[Thm 4c-ii Hessian (incl. zero/degenerate cases)] min eig = {min_eig_all:.3e} >= 0, det formula matched to <1e-12.")
    assert min_eig_all >= -1e-15

    # (e) KKT checks WITH explicit res.success & feasibility assertions + Prop 4.1 permutation minimax & plug-in ratio > 1!
    M_p, ell, B_eval = 6, 8.0, 120.0
    Omega_p = np.array([0.05, 0.4, 2.0, 5.0, 0.01, 3.0])

    # High-SNR water-filling vs SLSQP (verify Slater point, res.success, feasibility)
    m_slater = np.full(M_p, 0.5 * (ell + B_eval / M_p))
    assert np.all(m_slater > ell) and float(m_slater.sum()) < B_eval
    lam_star = optimize.brentq(lambda lam: float(np.sum(np.maximum(ell, np.sqrt(Omega_p / lam)))) - B_eval, 1e-12, 1e6)
    m_kkt = np.maximum(ell, np.sqrt(Omega_p / lam_star))
    res_add = optimize.minimize(
        lambda mv: float(np.sum(Omega_p / mv)), x0=m_slater,
        jac=lambda mv: -Omega_p / (mv ** 2),
        bounds=[(ell, B_eval)] * M_p,
        constraints={"type": "eq", "fun": lambda mv: float(np.sum(mv) - B_eval), "jac": lambda mv: np.ones(M_p)},
        method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res_add.success, f"SLSQP failed: {res_add.message}"
    assert np.all(res_add.x >= ell - 1e-9) and abs(float(res_add.x.sum()) - B_eval) < 1e-8
    assert float(np.max(np.abs(m_kkt - res_add.x))) < 1e-6

    # Full convex Cantelli KKT vs SLSQP (with exact analytical gradient + res_c.success & feasibility)
    c_mat = RNG.uniform(0.5, 8.0, size=(M_p, M_p))
    g2_mat = RNG.uniform(0.2, 3.0, size=(M_p, M_p))
    np.fill_diagonal(g2_mat, 0.0)
    mask_off = ~np.eye(M_p, dtype=bool)

    def J_convex(mv):
        V_tilde = np.diag(c_mat)[:, None] / mv[:, None] + c_mat / mv[None, :]
        return float((V_tilde / (V_tilde + g2_mat))[mask_off].mean())

    def Psi_vec(mv):
        V_tilde = np.diag(c_mat)[:, None] / mv[:, None] + c_mat / mv[None, :]
        denom2 = (V_tilde + g2_mat) ** 2
        w_mat = np.where(mask_off, g2_mat / np.where(mask_off, denom2, 1.0), 0.0)
        return (np.diag(c_mat) * np.sum(w_mat, axis=1) + np.sum(w_mat * c_mat, axis=0)) / (M_p * (M_p - 1))

    # Cross-check analytical gradient -Psi(m)/m^2 against finite differences!
    grad_an = -Psi_vec(m_slater) / (m_slater ** 2)
    grad_fd = optimize.approx_fprime(m_slater, J_convex, 1e-7)
    assert float(np.max(np.abs(grad_an - grad_fd))) < 1e-7

    scale_opt = 1e4
    res_c = optimize.minimize(
        lambda mv: scale_opt * J_convex(mv), x0=m_slater,
        jac=lambda mv: -scale_opt * Psi_vec(mv) / (mv ** 2),
        bounds=[(ell, B_eval)] * M_p,
        constraints={"type": "eq", "fun": lambda mv: float(np.sum(mv) - B_eval), "jac": lambda mv: np.ones(M_p)},
        method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert res_c.success, f"Convex Cantelli SLSQP failed: {res_c.message}"
    assert np.all(res_c.x >= ell - 1e-9) and abs(float(res_c.x.sum()) - B_eval) < 1e-8
    psi_s = Psi_vec(res_c.x)

    # (e2) REGRESSION: Box-constrained KKT regimes (zero-weight, saturation lambda=0, fixed n_max=ell,
    # relative-interior Slater witness, mixed finite/infinite capacities, and capped largest-remainder rounding)
    def solve_box_additive_kkt(Omega_v, ell_v, nmax_v, B_v):
        """Exact box-constrained minimizer of sum_u Omega_u / m_u over ell <= m_u <= nmax_u, sum m_u <= B."""
        M_k = len(Omega_v)
        S_pos = Omega_v > 0.0
        B_sat = float(np.sum(nmax_v[S_pos]) + np.sum(np.full(int(np.sum(~S_pos)), ell_v)))
        if B_v <= M_k * ell_v + 1e-12:
            return np.full(M_k, float(ell_v)), 0.0, "lower_boundary"
        if B_v >= B_sat - 1e-12:
            # Regime 1 (lambda = 0): saturate all u in S_pos; zero-sensitivity coords take any feasible slack
            m_sol = np.where(S_pos, nmax_v, float(ell_v))
            return m_sol, 0.0, "saturated_lambda0"
        # Regime 2 (strictly budget-binding, lambda* > 0): verify relative-interior Slater point first!
        free = nmax_v > ell_v + 1e-12
        U = np.minimum(nmax_v, B_v - (M_k - 1) * ell_v + 1.0)
        denom = float(np.sum(U[free] - ell_v))
        assert denom > B_v - M_k * ell_v > 0.0
        theta = (B_v - M_k * ell_v) / (2.0 * denom)
        m_rel = np.where(free, ell_v + theta * (U - ell_v), float(ell_v))
        assert np.all(m_rel[~free] == ell_v)
        assert np.all((m_rel[free] > ell_v) & (m_rel[free] < nmax_v[free]))
        assert float(np.sum(m_rel)) < B_v
        hi_lam = float(np.max(Omega_v / (ell_v ** 2))) * 2.0 + 1.0
        lo_lam = 1e-15
        while float(np.sum(np.minimum(nmax_v, np.maximum(ell_v, np.sqrt(Omega_v / lo_lam))))) < B_v:
            lo_lam *= 0.1
        lam_s = optimize.brentq(
            lambda l: float(np.sum(np.minimum(nmax_v, np.maximum(ell_v, np.sqrt(Omega_v / l))))) - B_v,
            lo_lam, hi_lam, xtol=1e-14,
        )
        m_sol = np.minimum(nmax_v, np.maximum(ell_v, np.sqrt(Omega_v / lam_s)))
        return m_sol, float(lam_s), "interior_lambda_pos"

    def capped_largest_remainder(m_cont, ell_v, nmax_v, B_int, Omega_v):
        S_pos = Omega_v > 0.0
        B_sat = float(np.sum(nmax_v[S_pos]) + np.sum(np.full(int(np.sum(~S_pos)), ell_v)))
        if B_int >= B_sat - 1e-12:
            m_int = np.where(S_pos, nmax_v, ell_v).astype(int)
            # Optional slack fill on ~S_pos up to min(nmax, B_int) preserves exact global optimality
            rem = int(B_int - m_int.sum())
            for u in np.where(~S_pos)[0]:
                add = min(rem, int(nmax_v[u] - m_int[u]))
                m_int[u] += add
                rem -= add
            return m_int
        m_fl = np.floor(m_cont).astype(int)
        r = int(B_int - m_fl.sum())
        elig = np.where(m_fl < nmax_v)[0]
        assert r <= len(elig), f"r={r} > len(elig)={len(elig)}"
        fracs = m_cont[elig] - m_fl[elig]
        order = elig[np.argsort(-fracs)]
        m_int = m_fl.copy()
        if r > 0:
            m_int[order[:r]] += 1
        assert int(m_int.sum()) == int(B_int)
        assert np.all((m_int >= ell_v) & (m_int <= nmax_v))
        return m_int

    # Counterexample 1 (Astra/Sol): M=2, ell=2, nmax=(3,12), B=10, Omega=(1,0) -> Regime 1 (lambda=0), m1=3, any m2 in [2,7] optimal!
    m1, lam1, reg1 = solve_box_additive_kkt(np.array([1.0, 0.0]), 2.0, np.array([3.0, 12.0]), 10.0)
    assert reg1 == "saturated_lambda0" and lam1 == 0.0 and abs(m1[0] - 3.0) < 1e-12
    assert abs((1.0 / 3.0) - (1.0 / 3.0 + 0.0 / 7.0)) < 1e-15
    mi1 = capped_largest_remainder(m1, 2, np.array([3, 12]), 10, np.array([1.0, 0.0]))
    assert mi1[0] == 3 and 2 <= mi1[1] <= 7 and mi1.sum() == 10

    # Counterexample 2: Upper total capacity B = sum(n_max) = 15 (under sum<=B, (2,2) is still feasible, NOT unique feasible point!)
    m2, lam2, reg2 = solve_box_additive_kkt(np.array([1.0, 2.0]), 2.0, np.array([3.0, 12.0]), 15.0)
    assert reg2 == "saturated_lambda0" and lam2 == 0.0 and np.allclose(m2, [3.0, 12.0])

    # Counterexample 3: Fixed coordinate n_max_0 == ell == 2, mixed finite/infinite caps, zero-weight coord in Regime 2 (lambda > 0)
    om3 = np.array([4.0, 9.0, 1.0, 0.0])
    nm3 = np.array([2.0, 4.0, np.inf, 10.0])  # B_sat = inf -> Regime 2 for B=11 > 4*2=8
    m3, lam3, reg3 = solve_box_additive_kkt(om3, 2.0, nm3, 11.0)
    assert reg3 == "interior_lambda_pos" and lam3 > 0.0
    assert abs(m3[0] - 2.0) < 1e-12 and abs(m3[3] - 2.0) < 1e-12 and abs(m3.sum() - 11.0) < 1e-10
    # Cross-check against SLSQP on finite cap equivalent (replace inf with 20)
    nm3_f = np.array([2.0, 4.0, 20.0, 10.0])
    res_b3 = optimize.minimize(
        lambda mv: float(np.sum(om3 / mv)), x0=np.array([2.0, 3.0, 4.0, 2.0]),
        jac=lambda mv: -om3 / (mv ** 2),
        bounds=[(2.0, float(u)) for u in nm3_f],
        constraints={"type": "ineq", "fun": lambda mv: 11.0 - float(np.sum(mv)), "jac": lambda mv: -np.ones(4)},
        method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res_b3.success and float(np.max(np.abs(m3 - res_b3.x))) < 1e-6
    mi3 = capped_largest_remainder(m3, 2, np.array([2, 4, 20, 10]), 11, om3)
    assert mi3[0] == 2 and mi3[1] <= 4 and mi3[3] == 2 and mi3.sum() == 11

    # Counterexample 4 (Astra/Sol): Clamped plateau where optimal dual multiplier lambda* is an interval [1/4, 1],
    # while the primal minimizer m* = (3, 2) is STILL unique!
    om4 = np.array([9.0, 1.0])
    nm4 = np.array([3.0, 12.0])
    B4 = 5.0  # M*ell = 4 < 5 < B_sat = 15 (strictly budget-binding Regime iii!)
    for lam_test in [0.25, 0.4, 0.75, 1.0]:
        m_clamped = np.minimum(nm4, np.maximum(2.0, np.sqrt(om4 / lam_test)))
        assert np.allclose(m_clamped, [3.0, 2.0]) and abs(m_clamped.sum() - B4) < 1e-15
    res_b4 = optimize.minimize(
        lambda mv: float(np.sum(om4 / mv)), x0=np.array([2.5, 2.5]),
        jac=lambda mv: -om4 / (mv ** 2),
        bounds=[(2.0, 3.0), (2.0, 12.0)],
        constraints={"type": "ineq", "fun": lambda mv: B4 - float(np.sum(mv)), "jac": lambda mv: -np.ones(2)},
        method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res_b4.success and float(np.max(np.abs(res_b4.x - np.array([3.0, 2.0])))) < 1e-9
    print(f"[REGRESSION Thm 4c Box-KKT] Saturated lambda=0 ({mi1.tolist()}), Fixed+Mixed+ZeroWeight lambda={lam3:.4f} (SLSQP err={np.max(np.abs(m3-res_b3.x)):.2e}, int={mi3.tolist()}), Plateau lambda in [0.25,1.0] -> unique m*=(3,2) (err={np.max(np.abs(res_b4.x-np.array([3.0,2.0]))):.2e}) PASS")
    ratios_s = psi_s / (res_c.x ** 2)
    inactive = res_c.x > ell + 1e-4
    lam_c = float(np.mean(ratios_s[inactive]))
    fp_err = float(np.max(np.abs(res_c.x - np.maximum(ell, np.sqrt(psi_s / lam_c)))))
    assert fp_err < 1e-6, f"fp_err={fp_err}"
    print(f"[Thm 4c-iii/iv KKT] SLSQP converged=True, feasibility verified, high-SNR err={np.max(np.abs(m_kkt-res_add.x)):.2e}, Cantelli KKT fp_err={fp_err:.2e}")

    # Proposition 4.1: Direct permutation enumeration (M=5, 120 perms) + oracle ratio + plug-in ratio > 1!
    # Explicit floor declaration ell5 = 2.0 so inactive-floor conditions hold rigorously!
    Om5 = np.array([1.0, 2.0, 4.0, 9.0, 16.0])
    B5, ell5 = 100.0, 2.0
    m_unif5 = np.full(5, B5 / 5.0)
    assert np.all(m_unif5 > ell5)
    worst_unif = max(float(np.sum(np.array(perm) / m_unif5)) for perm in itertools.permutations(Om5))
    exact_minimax = (5.0 / B5) * float(Om5.sum())
    assert abs(worst_unif - exact_minimax) < 1e-14
    # Any nonuniform allocation strictly worsens worst-case permutation risk!
    m_nonunif = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    assert np.all(m_nonunif > ell5) and abs(float(m_nonunif.sum()) - B5) < 1e-12
    worst_nonunif = max(float(np.sum(np.array(perm) / m_nonunif)) for perm in itertools.permutations(Om5))
    assert worst_nonunif > worst_unif + 1e-6

    # Oracle ratio (inactive floors strictly verified against ell5 = 2.0)
    m_oracle5 = B5 * np.sqrt(Om5) / float(np.sum(np.sqrt(Om5)))
    assert np.all(m_oracle5 > ell5)
    oracle_ratio = float(np.sum(Om5 / m_oracle5)) / float(np.sum(Om5 / m_unif5))
    exact_oracle_ratio = (float(np.mean(np.sqrt(Om5))) ** 2) / float(np.mean(Om5))
    assert abs(oracle_ratio - exact_oracle_ratio) < 1e-14 and oracle_ratio < 1.0

    # Plug-in ratio > 1 when true weights are equal (inactive floors strictly verified against ell5 = 2.0)
    Om_eq = np.ones(5)
    Om_hat_bad = np.array([0.2, 0.5, 1.0, 2.0, 5.0])
    m_plug = B5 * np.sqrt(Om_hat_bad) / float(np.sum(np.sqrt(Om_hat_bad)))
    assert np.all(m_plug > ell5)  # min component ~ 7.705 > 2.0
    plug_ratio = float(np.sum(Om_eq / m_plug)) / float(np.sum(Om_eq / m_unif5))
    exact_plug_ratio = float(np.sum(np.sqrt(Om_hat_bad))) * float(np.sum(Om_eq / np.sqrt(Om_hat_bad))) / (5.0 * float(np.sum(Om_eq)))
    assert abs(plug_ratio - exact_plug_ratio) < 1e-14 and plug_ratio > 1.0
    print(f"[Prop 4.1 Perm/Oracle/Plug-in (ell5={ell5})] minimax={worst_unif:.4f} < nonunif={worst_nonunif:.4f} | oracle_ratio={oracle_ratio:.4f} < 1 | plug-in ratio={plug_ratio:.4f} > 1 (min m_plug={m_plug.min():.3f} > ell5)")

    # (f) MANDATORY REGRESSION TEST #1 (Prop 4.2): Exact Pilot-Reuse Counterexample!
    # M=2, p=2, B_total=5, Y_{1,i} ~ Bern(1/2), Y_{2,j} === sqrt(3)/2, x_1 = 0
    # Rule: assign 5th cell to target 1 iff Y_{1,1}=Y_{1,2}=1; reuse all cells!
    # Enumerate ALL possible trajectories (y1, y2, y3) in {0,1}^3 (8 equiprobable paths, prob 1/8 each)
    d1_reuse_vals, r1_reuse_vals, cond_misrank_n3 = [], [], []
    for y1, y2, y3 in itertools.product([0.0, 1.0], repeat=3):
        if y1 == 1.0 and y2 == 1.0:
            cells = np.array([y1, y2, y3])  # N1 = 3
        else:
            cells = np.array([y1, y2])      # N1 = 2
        N1 = len(cells)
        yb = cells.mean()
        d1_hat = (0.0 - yb) ** 2 - float(np.sum((cells - yb) ** 2)) / (N1 * (N1 - 1))
        # Standardized b=1 U-statistic against distractor sqrt(3)/2 (d^2 = 0.75):
        # y_i = 0 => d^2 = 0 < 0.75 (win=1); y_i = 1 => d^2 = 1 > 0.75 (win=0)
        r1_hat = float(np.mean(cells == 0.0))
        d1_reuse_vals.append(d1_hat)
        r1_reuse_vals.append(r1_hat)
        if N1 == 3:
            cond_misrank_n3.append(1.0 if d1_hat > 0.75 else 0.0)
    E_d1_reuse = float(np.mean(d1_reuse_vals))
    E_r1_reuse = float(np.mean(r1_reuse_vals))
    P_mis_n3 = float(np.mean(cond_misrank_n3))
    V_fixed_3 = (4.0 / 3.0) * (0.25 * 0.25) + (2.0 / 6.0) * (0.25 ** 2)  # 5/48
    cant_fixed_3 = V_fixed_3 / (V_fixed_3 + 0.5 ** 2)  # 5/17
    print(f"[REGRESSION Pilot Reuse (Prop 4.2)] E[D1^2]={E_d1_reuse:.6f} (1/6 != 1/4), "
          f"E[R1]={E_r1_reuse:.6f} (13/24 != 1/2), P(mis|N1=3)={P_mis_n3:.6f} (1/2) > fixed Cantelli={cant_fixed_3:.6f} (5/17)")
    assert abs(E_d1_reuse - 1.0 / 6.0) < 1e-15
    assert abs(E_r1_reuse - 13.0 / 24.0) < 1e-15
    assert abs(P_mis_n3 - 0.5) < 1e-15 and abs(cant_fixed_3 - 5.0 / 17.0) < 1e-15 and P_mis_n3 > cant_fixed_3

    # (g) Corollary 4.1: Explicitly cost-accounted Two-Stage Sample-Split Adaptive Allocation (DisjointFresh)
    # Explicit total budget: M=2, pilot p=2/candidate (cost 4), B_total=9 => B_eval = 9 - 4 = 5, floor ell=2, m2 = 5 - m1!
    # (Not an equal-total-cost comparison against the 5-cell reuse example; demonstrates exact conditional guarantees under Cor 4.1.)
    M_sp, p_sp, ell_sp, B_total_sp = 2, 2, 2, 9
    B_eval_sp = B_total_sp - M_sp * p_sp  # 5
    N_sp = 200_000
    pilot_y = RNG.integers(0, 2, size=(N_sp, p_sp))
    m1_chosen = np.where((pilot_y[:, 0] == 1) & (pilot_y[:, 1] == 1), 3, 2)
    m2_chosen = B_eval_sp - m1_chosen  # in {2, 3}
    assert np.all(m1_chosen >= ell_sp) and np.all(m2_chosen >= ell_sp)
    assert np.all(m1_chosen + m2_chosen == B_eval_sp) and (M_sp * p_sp + B_eval_sp == B_total_sp)

    eval_y3 = RNG.integers(0, 2, size=(N_sp, 3)).astype(float)
    d1_fresh = np.empty(N_sp)
    r1_fresh = np.empty(N_sp)
    for idx_m, m_val in [(m1_chosen == 2, 2), (m1_chosen == 3, 3)]:
        sub = eval_y3[idx_m, :m_val]
        yb = sub.mean(axis=1)
        d1_fresh[idx_m] = yb ** 2 - np.sum((sub - yb[:, None]) ** 2, axis=1) / (m_val * (m_val - 1))
        r1_fresh[idx_m] = np.mean(sub == 0.0, axis=1)
    p_mis_fresh_n3 = float(np.mean(d1_fresh[m1_chosen == 3] > 0.75))
    exact_mis_fresh_n3 = 1.0 / 8.0  # D1^2 > 3/4 iff all 3 fresh Bernoulli(1/2) cells equal 1 => (1/2)^3 = 1/8
    print(f"[Cor 4.1 DisjointFresh (p={p_sp}, B_total={B_total_sp}, B_eval={B_eval_sp}, 200k MC)] "
          f"E[D1^2]={d1_fresh.mean():.5f} (exact 0.25), E[R1]={r1_fresh.mean():.5f} (exact 0.50), "
          f"P(mis|m1=3)={p_mis_fresh_n3:.5f} (exact 1/8={exact_mis_fresh_n3:.5f} <= Cantelli 5/17={cant_fixed_3:.5f})")
    assert abs(d1_fresh.mean() - 0.25) < 0.005
    assert abs(r1_fresh.mean() - 0.50) < 0.005
    assert abs(p_mis_fresh_n3 - exact_mis_fresh_n3) < 0.006
    assert p_mis_fresh_n3 <= cant_fixed_3


# ==============================================================================
# 5. THEOREM 5, PROPOSITION 5.1, & MANDATORY REGRESSION TESTS (#2 & #3)
# ==============================================================================
def verify_theorem_5():
    sep("5. THEOREM 5 (TOP-K DISCOVERY, K-FOLD, A_sel MASKED) & PROP 5.1")

    # (a) MANDATORY REGRESSION TEST #3: 3-fold independent scalar Rademacher risk, delta=0 => mean 0, var 1/3!
    r_3fold = []
    for s1, s2, s3 in itertools.product([-1.0, 1.0], repeat=3):
        # R_hat^{(3)} = (1/(3*2)) * 2 * (s1*s2 + s1*s3 + s2*s3) = (s1*s2 + s1*s3 + s2*s3)/3
        r_3fold.append((s1 * s2 + s1 * s3 + s2 * s3) / 3.0)
    mean_3f = float(np.mean(r_3fold))
    var_3f = float(np.var(r_3fold, ddof=0))
    print(f"[REGRESSION 3-fold Rademacher] exact mean={mean_3f:.12f} (0), exact var={var_3f:.12f} (1/3)")
    assert abs(mean_3f - 0.0) < 1e-15 and abs(var_3f - 1.0 / 3.0) < 1e-15

    # (b) Data-dependent top-K_gene discovery + K_fold = 3 heteroscedastic non-Gaussian scoring folds!
    G_tot, K_gene, K_fold = 15, 5, 3
    mu_full = np.linspace(-1.2, 1.5, G_tot)
    mu_hat_full = 0.6 * mu_full + np.sin(np.arange(G_tot)) * 0.4
    delta_full = mu_hat_full - mu_full

    # Draw ONE discovery split to select top-K_gene by |D_g| (deterministic tie-breaking by increasing gene index)
    D_disc = mu_full + RNG.normal(0.0, 0.7, size=G_tot)
    # Deterministic tie-break: lexsort by (gene_index, -|D_g|) -> stable argsort
    J_idx = np.argsort(-np.abs(D_disc), kind="mergesort")[:K_gene]
    delta_J = delta_full[J_idx]
    true_risk_J = float(np.sum(delta_J ** 2))

    # Three heteroscedastic independent non-Gaussian folds (Exponential, Rademacher, Poisson-centered)
    scale_f = [np.linspace(0.3, 0.6, K_gene), np.linspace(0.4, 0.25, K_gene), np.linspace(0.5, 0.35, K_gene)]
    Sig_folds = [np.diag(s ** 2) for s in scale_f]
    # Exact heteroscedastic formula (Theorem 5(b)):
    th_var_kf = ((4.0 / (K_fold ** 2)) * sum(float(delta_J @ Sk @ delta_J) for Sk in Sig_folds)
                 + (2.0 / ((K_fold ** 2) * ((K_fold - 1) ** 2))) * sum(
                     float(np.trace(Sig_folds[k] @ Sig_folds[l])) for k in range(K_fold) for l in range(K_fold) if k != l))

    N_kf = 400_000
    e1 = (RNG.exponential(1.0, size=(N_kf, K_gene)) - 1.0) * scale_f[0]
    e2 = (2.0 * RNG.integers(0, 2, size=(N_kf, K_gene)) - 1.0) * scale_f[1]
    lam3 = scale_f[2] ** 2  # Poisson(lam) has var = lam = scale^2
    e3 = RNG.poisson(lam=lam3, size=(N_kf, K_gene)) - lam3
    errs = [delta_J - e1, delta_J - e2, delta_J - e3]
    R_kf = (np.sum(errs[0] * errs[1], axis=1) + np.sum(errs[0] * errs[2], axis=1) + np.sum(errs[1] * errs[2], axis=1)) / 3.0
    print(f"[Thm 5a-b Realized Discovery J_idx={J_idx.tolist()} + Hetero 3-Fold (400k MC)] "
          f"E[R|J]={R_kf.mean():.5f} (cond. exact {true_risk_J:.5f}) | "
          f"Var emp={R_kf.var(ddof=1):.5f} vs cond. exact={th_var_kf:.5f} (rel={abs(R_kf.var(ddof=1)-th_var_kf)/th_var_kf:.5f})")
    assert abs(R_kf.mean() - true_risk_J) < 0.008
    assert abs(R_kf.var(ddof=1) - th_var_kf) / th_var_kf < 0.008

    # (c) Original correlated 2-split & Proposition 5.1 shared-control exact check (1M MC, exact 5.5475471354!)
    K_sel, N_MC = 6, 1_000_000
    mu = np.array([1.5, -0.8, 0.4, -1.2, 0.9, -0.3])
    mu_hat = np.array([0.8, -0.2, 1.0, -0.5, 0.1, 0.4])
    delta = mu_hat - mu
    L_A = np.array([
        [0.6, 0.2, 0.0, -0.1, 0.1, 0.0],
        [0.2, 0.5, 0.2, 0.0, -0.1, 0.1],
        [0.0, 0.1, 0.7, 0.3, 0.0, -0.2],
        [-0.1, 0.0, 0.2, 0.4, 0.2, 0.1],
        [0.1, -0.2, 0.0, 0.1, 0.5, 0.2],
        [0.0, 0.1, -0.1, 0.2, 0.1, 0.6],
    ])
    Sigma_A = L_A @ L_A.T
    lam_B, k_B = np.array([1.2, 0.7, 2.0, 0.9, 1.5, 0.6]), 1.2
    Sigma_B = (np.outer(lam_B, lam_B) / k_B + np.diag(lam_B)) * (0.25 ** 2)
    s_C = np.array([0.4, 0.3, 0.5, 0.2, 0.45, 0.35])
    Sigma_C = np.diag(s_C ** 2)

    th_var_indep = float(delta @ (Sigma_A + Sigma_B) @ delta + np.trace(Sigma_A @ Sigma_B))
    var_TC = 4.0 * float(delta @ Sigma_C @ delta) + float(np.sum(8.0 * (s_C ** 4))) + 4.0 * float(np.sum(2.0 * delta * (s_C ** 3)))
    th_var_sh = th_var_indep + var_TC + float(np.trace((Sigma_A + Sigma_B) @ Sigma_C))
    assert abs(th_var_sh - 5.547547135416667) < 1e-10

    eA = (RNG.exponential(1.0, size=(N_MC, K_sel)) - 1.0) @ L_A.T
    Z_B = RNG.gamma(k_B, 1.0 / k_B, size=(N_MC, 1))
    eB = (RNG.poisson(lam=Z_B * lam_B[None, :]) - lam_B[None, :]) * 0.25
    eC = (RNG.exponential(1.0, size=(N_MC, K_sel)) - 1.0) * s_C[None, :]
    R_ind = np.sum((delta[None, :] - eA) * (delta[None, :] - eB), axis=1)
    R_sh = np.sum((delta[None, :] - eA + eC) * (delta[None, :] - eB + eC), axis=1)
    exact_bias_sh = float(np.trace(Sigma_C))
    emp_bias_sh = float(R_sh.mean() - np.sum(delta ** 2))
    print(f"[Thm 5b Indep 2-Split (1M MC)] Var emp={R_ind.var(ddof=1):.5f} vs exact={th_var_indep:.5f} (rel={abs(R_ind.var(ddof=1)-th_var_indep)/th_var_indep:.5f})")
    print(f"[Prop 5.1 Shared-Ctrl (1M MC)] bias emp={emp_bias_sh:.5f} vs exact={exact_bias_sh:.5f} | "
          f"Var emp={R_sh.var(ddof=1):.5f} vs exact={th_var_sh:.5f} (rounds 5.5475; rel={abs(R_sh.var(ddof=1)-th_var_sh)/th_var_sh:.5f})")
    assert abs(exact_bias_sh - 0.865) < 1e-15
    assert abs(emp_bias_sh - exact_bias_sh) < 0.015  # explicit shared-control bias assertion
    assert abs(R_ind.var(ddof=1) - th_var_indep) / th_var_indep < 0.005
    assert abs(R_sh.var(ddof=1) - th_var_sh) / th_var_sh < 0.008

    # (d) MANDATORY REGRESSION TEST #2: Zero Discovery Effect D=(1,0), E=(1,1)
    #     PLUS Nonzero Sign-Flip Masked Decomposition Regression D=(1,-2,0,3), E=(-1,-1,4,0)!
    D_z = np.array([1.0, 0.0])
    E_z = np.array([1.0, 1.0])
    mask_pos = D_z != 0.0
    D_plus = float(np.sum(np.abs(D_z[mask_pos])))
    A_sel_m = float(np.sum(np.abs(D_z[mask_pos]) - np.sign(D_z[mask_pos]) * E_z[mask_pos])) / D_plus
    A_mag_m = float(np.sum(np.abs(D_z[mask_pos]) - np.abs(E_z[mask_pos]))) / D_plus
    A_flip_m = float(np.sum(2.0 * np.abs(E_z[mask_pos]) * (D_z[mask_pos] * E_z[mask_pos] < 0))) / D_plus
    A_same_m = float(np.sum((np.abs(D_z[mask_pos]) - np.abs(E_z[mask_pos])) * (D_z[mask_pos] * E_z[mask_pos] >= 0))) / D_plus
    A_opp_m = float(np.sum((np.abs(D_z[mask_pos]) + np.abs(E_z[mask_pos])) * (D_z[mask_pos] * E_z[mask_pos] < 0))) / D_plus
    A_mag_un = float(np.sum(np.abs(D_z) - np.abs(E_z))) / D_plus
    A_flip_un = float(np.sum(2.0 * np.abs(E_z) * (D_z * E_z < 0))) / D_plus
    zero_corr = float(np.sum(np.abs(E_z[~mask_pos]))) / D_plus
    print(f"[REGRESSION Zero Discovery D=(1,0), E=(1,1)] masked A_sel={A_sel_m:.1f} == A_mag({A_mag_m:.1f})+A_flip({A_flip_m:.1f}); "
          f"unmasked A_mag+A_flip={A_mag_un+A_flip_un:.1f} + zero_corr({zero_corr:.1f}) == {A_sel_m:.1f}")
    assert A_sel_m == 0.0 and A_mag_m == 0.0 and A_flip_m == 0.0
    assert A_sel_m == A_same_m + A_opp_m
    assert abs(A_sel_m - (A_mag_un + A_flip_un + zero_corr)) < 1e-15

    # Complementary nonzero sign-flip regression: D=(1,-2,0,3), E=(-1,-1,4,0)
    D_nz = np.array([1.0, -2.0, 0.0, 3.0])
    E_nz = np.array([-1.0, -1.0, 4.0, 0.0])
    m_nz = D_nz != 0.0
    Dp_nz = float(np.sum(np.abs(D_nz[m_nz])))
    As_nz = float(np.sum(np.abs(D_nz[m_nz]) - np.sign(D_nz[m_nz]) * E_nz[m_nz])) / Dp_nz
    Am_nz = float(np.sum(np.abs(D_nz[m_nz]) - np.abs(E_nz[m_nz]))) / Dp_nz
    Af_nz = float(np.sum(2.0 * np.abs(E_nz[m_nz]) * (D_nz[m_nz] * E_nz[m_nz] < 0))) / Dp_nz
    Asame_nz = float(np.sum((np.abs(D_nz[m_nz]) - np.abs(E_nz[m_nz])) * (D_nz[m_nz] * E_nz[m_nz] >= 0))) / Dp_nz
    Aopp_nz = float(np.sum((np.abs(D_nz[m_nz]) + np.abs(E_nz[m_nz])) * (D_nz[m_nz] * E_nz[m_nz] < 0))) / Dp_nz
    Am_un_nz = float(np.sum(np.abs(D_nz) - np.abs(E_nz))) / Dp_nz
    Af_un_nz = float(np.sum(2.0 * np.abs(E_nz) * (D_nz * E_nz < 0))) / Dp_nz
    zc_nz = float(np.sum(np.abs(E_nz[~m_nz]))) / Dp_nz
    assert abs(Dp_nz - 6.0) < 1e-15
    assert abs(As_nz - 1.0) < 1e-15 and abs(Am_nz - 2.0 / 3.0) < 1e-15 and abs(Af_nz - 1.0 / 3.0) < 1e-15
    assert abs(As_nz - (Asame_nz + Aopp_nz)) < 1e-15
    assert abs(Am_un_nz - 0.0) < 1e-15 and abs(Af_un_nz - 1.0 / 3.0) < 1e-15 and abs(zc_nz - 2.0 / 3.0) < 1e-15
    assert abs(As_nz - (Am_un_nz + Af_un_nz + zc_nz)) < 1e-15
    print(f"[REGRESSION Nonzero Sign-Flip D=(1,-2,0,3), E=(-1,-1,4,0)] D+={Dp_nz:.1f}, "
          f"masked A_sel={As_nz:.4f}=A_mag({Am_nz:.4f})+A_flip({Af_nz:.4f}); unmasked 0+1/3+corr(2/3)=1.")

    # (e) Independent discovery/evaluation conditional unbiasedness of numerator + random-ratio counterexample
    mu_t5 = np.array([0.6, -0.3, 0.0, 1.1, -0.8])
    D_fixed = np.array([0.9, -0.5, 0.0, 1.4, -0.2])  # includes structural zero!
    E_indep = mu_t5[None, :] + (RNG.exponential(1.0, size=(200_000, 5)) - 1.0) * 0.7
    num_emp = float(np.mean(np.sum(np.abs(D_fixed)[None, :] - np.sign(D_fixed)[None, :] * E_indep, axis=1)))
    num_exact = float(np.sum(np.abs(D_fixed) - np.sign(D_fixed) * mu_t5))
    # Random-ratio negative expectation witness: D in {1, 3} w.p. 1/2 each, E = mu = 2 => E[(D-mu)/D] = -1/3
    ratio_witness = 0.5 * ((1.0 - 2.0) / 1.0 + (3.0 - 2.0) / 3.0)
    print(f"[Thm 5c Indep Num Unbiasedness (200k MC)] emp={num_emp:.5f} vs exact={num_exact:.5f} | ratio witness={ratio_witness:.6f} (-1/3)")
    assert abs(num_emp - num_exact) < 0.01
    assert abs(ratio_witness - (-1.0 / 3.0)) < 1e-15


if __name__ == "__main__":
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    verify_theorem_5()
    sep("ALL V3 MATHEMATICAL IDENTITIES AND REGRESSIONS PASSED!")
