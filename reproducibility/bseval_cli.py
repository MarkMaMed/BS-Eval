#!/usr/bin/env python3
"""
bseval_cli.py — Standalone Bioinformatics CLI & Python API for the BS-Eval Protocol.

Supports all four evaluation workflows of the BS-Eval Problem Solving Protocol
(both built-in --demo and custom --input-npz real-data bundles):
  1. --mode centroid : Paired common-gallery U-statistic protocol (Algorithm 1;
                       BS-PlugIn, BS-Debiased, Raw, Raw-Debiased, OS_b, OS_b-Deb,
                       symmetric eps_tie handling, n>=b vs n>=2b eligibility funnel,
                       optional --stage5-report with budget-grid retention, CEGv2
                       essentiality testing, deterministic joint b* selection, and
                       fixed-distractor & full-pair Manski breakdown thresholds)
  2. --mode cloud    : Dual-budget (b_q, b_g) three-sample U-statistic evaluation for
                       generative single-cell clouds (Energy Distance, fixed-gamma RBF MMD^2,
                       and optional log-stabilized entropic Sinkhorn divergence; Corollary 2c)
  3. --mode donor    : Matched-donor block U-statistic evaluation across r shared donors
                       with m_0 cells/donor (Proposition 2b & Remark 4) PLUS exact unbalanced
                       one-way random-effects ANOVA donor ICC (classical n_0 vs harmonic mean)
                       and design effect DEFF_36
  4. --mode deg      : K-fold cross-fitted top-K_gene DEG squared-error risk with
                       independent control subsamples, 4-step ablation (Naive -> Split-J PlugIn
                       -> Split-J Shared-Ctrl Cross-Fit -> Full Indep-Ctrl Cross-Fit),
                       and masked A_sel = A_mag + A_flip (Theorem 5 & Proposition 5.1)

Quick Start (zero external datasets required):
  python bseval_cli.py --mode centroid --demo --budget 12 --k-mc 20 --metric sq_l2 --seed 42
  python bseval_cli.py --mode cloud    --demo --budget 12 --query-budget 24 --k-mc 10 --sinkhorn-blur 0.5 --seed 42
  python bseval_cli.py --mode donor    --demo --n-donors 3 --cells-per-donor 6 --k-mc 15 --seed 42
  python bseval_cli.py --mode deg      --demo --k-fold 4 --top-k-genes 20 --seed 42

Custom Real-Data NPZ Schemas (--input-npz):
  - centroid : M_total, gallery_0..gallery_{M-1}, query_<model>
  - cloud    : M_total, query_0..query_{M-1}, gallery_0..gallery_{M-1}, optional gamma_oos (scalar)
  - donor    : M_total, r_donors, donor_pool_{u}_{c} (u=0..M-1, c=0..r-1), query_<model> (or query)
  - deg      : M_total, K_fold, pred_deltas (M,d), disc_0..disc_{M-1}, score_{t}_{k}, ctrl_disc, ctrl_fold_{k}
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


def _pairwise_dist(Q: np.ndarray, G: np.ndarray, metric: str, var_diag: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute M x M distance matrix between query predictions Q (M, d) and gallery centroids G (M, d)."""
    Q64 = np.asarray(Q, dtype=np.float64)
    G64 = np.asarray(G, dtype=np.float64)
    if metric == "sq_l2":
        q2 = np.sum(Q64 * Q64, axis=1, keepdims=True)
        g2 = np.sum(G64 * G64, axis=1, keepdims=True).T
        D = np.maximum(q2 + g2 - 2.0 * (Q64 @ G64.T), 0.0)
        if var_diag is not None:
            D = D - np.asarray(var_diag, dtype=np.float64)[None, :]
        return D
    elif metric == "cosine":
        qn = np.linalg.norm(Q64, axis=1, keepdims=True)
        gn = np.linalg.norm(G64, axis=1, keepdims=True)
        Qn = np.divide(Q64, np.maximum(qn, 1e-12))
        Gn = np.divide(G64, np.maximum(gn, 1e-12))
        sim = Qn @ Gn.T
        zero_mask = (qn[:, 0] <= 1e-12)[:, None] | (gn[:, 0] <= 1e-12)[None, :]
        D = 1.0 - sim
        D[zero_mask] = 1.0
        return D
    elif metric == "l1":
        return np.sum(np.abs(Q64[:, None, :] - G64[None, :, :]), axis=2)
    else:
        raise ValueError(f"Unsupported metric: {metric}. Choose from 'sq_l2', 'cosine', 'l1'.")


def half_tie_win_rate(D: np.ndarray, eps_tie: float = 0.0) -> np.ndarray:
    """Per-target complementary half-tie retrieval win rate (Eq. 1; h - 1/2 antisymmetric for any eps_tie >= 0)."""
    if eps_tie < 0.0:
        raise ValueError("eps_tie must be non-negative.")
    M = D.shape[0]
    if M < 2:
        raise ValueError("At least 2 targets are required to compute retrieval win rates.")
    diag = np.diag(D)[:, None]
    diff = D - diag  # positive => target beats distractor
    if eps_tie == 0.0:
        W = (diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)
    else:
        W = (diff > eps_tie).astype(np.float64) + 0.5 * (np.abs(diff) <= eps_tie).astype(np.float64)
    np.fill_diagonal(W, 0.0)
    return W.sum(axis=1) / float(M - 1)


def _centroids_and_var(pools: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    means = np.vstack([np.asarray(p, dtype=np.float64).mean(axis=0) for p in pools])
    vdiag = np.array([
        float(np.sum(np.var(np.asarray(p, dtype=np.float64), axis=0, ddof=1)) / float(p.shape[0]))
        if p.shape[0] >= 2 else 0.0
        for p in pools
    ], dtype=np.float64)
    return means, vdiag


def compute_stage5_funnel_and_manski(
    counts: np.ndarray,
    is_ceg: Optional[np.ndarray] = None,
    budget_grid: Tuple[int, ...] = (8, 12, 16, 24, 32, 48),
    retention_threshold_pct: float = 70.0,
    top2_delta_obs: Optional[float] = None,
    active_budget: Optional[int] = None,
    m_test_total: Optional[int] = None,
) -> Dict:
    """Compute Stage-5 eligibility funnel, CEGv2 essentiality skew, deterministic b* selection, and Manski breakdown."""
    cnt = np.asarray(counts, dtype=int)
    m_all = int(len(cnt))
    if m_test_total is not None and int(m_test_total) < m_all:
        raise ValueError(f"m_test_total ({m_test_total}) cannot be smaller than M_all ({m_all}).")
    m_denom = int(m_test_total) if m_test_total is not None else m_all
    if m_all < 2:
        raise ValueError("Stage-5 funnel requires at least 2 perturbations.")

    ceg_mask = None
    if is_ceg is not None:
        ceg_mask = np.asarray(is_ceg, dtype=bool)
        if len(ceg_mask) != m_all:
            raise ValueError(f"is_ceg length ({len(ceg_mask)}) must match counts length ({m_all}).")

    funnel_rows = []
    b_star_overall = None
    b_star_joint = None
    b_star_2b_overall = None
    b_star_2b_joint = None
    denom_scope = "M_test_total_pre_intersection" if m_test_total is not None else "M_all_common_models"
    for b in sorted(set(int(x) for x in budget_grid if int(x) >= 1)):
        m_ge_b = int(np.sum(cnt >= b))
        m_ge_2b = int(np.sum(cnt >= 2 * b))
        ret_b = 100.0 * m_ge_b / float(m_all)
        ret_2b = 100.0 * m_ge_2b / float(m_all)
        ret_b_mtest = 100.0 * m_ge_b / float(m_denom)
        ret_2b_mtest = 100.0 * m_ge_2b / float(m_denom)
        p_pair_b_all = (
            float(m_ge_b * (m_ge_b - 1)) / float(m_all * (m_all - 1))
            if (m_ge_b >= 2 and m_all >= 2) else 0.0
        )
        p_pair_2b_all = (
            float(m_ge_2b * (m_ge_2b - 1)) / float(m_all * (m_all - 1))
            if (m_ge_2b >= 2 and m_all >= 2) else 0.0
        )
        p_pair_b = (
            float(m_ge_b * (m_ge_b - 1)) / float(m_denom * (m_denom - 1))
            if (m_ge_b >= 2 and m_denom >= 2) else 0.0
        )
        p_pair_2b = (
            float(m_ge_2b * (m_ge_2b - 1)) / float(m_denom * (m_denom - 1))
            if (m_ge_2b >= 2 and m_denom >= 2) else 0.0
        )
        meets_ov = bool(ret_b >= retention_threshold_pct)
        meets_2b_ov = bool(ret_2b >= retention_threshold_pct)
        row = {
            "b": b,
            "M_ge_b": m_ge_b,
            "ret_ge_b_pct": round(ret_b, 2),
            "ret_ge_b_of_M_test_pct": round(ret_b_mtest, 2),
            "M_ge_2b": m_ge_2b,
            "ret_ge_2b_pct": round(ret_2b, 2),
            "ret_ge_2b_of_M_test_pct": round(ret_2b_mtest, 2),
            "ordered_pair_cov_ge_b_of_M_all_pct": round(100.0 * p_pair_b_all, 2),
            "ordered_pair_cov_ge_2b_of_M_all_pct": round(100.0 * p_pair_2b_all, 2),
            "ordered_pair_cov_ge_b_pct": round(100.0 * p_pair_b, 2),
            "ordered_pair_cov_ge_2b_pct": round(100.0 * p_pair_2b, 2),
            "meets_overall_rule": meets_ov,
            "meets_dual_gallery_2b_rule": meets_2b_ov,
        }
        if ceg_mask is not None and int(np.sum(ceg_mask)) > 0:
            n_ceg_total = int(np.sum(ceg_mask))
            ceg_ret = 100.0 * int(np.sum(cnt[ceg_mask] >= b)) / float(n_ceg_total)
            ceg_ret_2b = 100.0 * int(np.sum(cnt[ceg_mask] >= 2 * b)) / float(n_ceg_total)
            meets_jnt = bool(meets_ov and (ceg_ret >= retention_threshold_pct))
            meets_2b_jnt = bool(meets_2b_ov and (ceg_ret_2b >= retention_threshold_pct))
            row["ceg_ret_ge_b_pct"] = round(ceg_ret, 2)
            row["ceg_ret_ge_2b_pct"] = round(ceg_ret_2b, 2)
            row["meets_joint_overall_and_ceg_rule"] = meets_jnt
            row["meets_dual_gallery_2b_joint_ceg_rule"] = meets_2b_jnt
            if meets_jnt:
                b_star_joint = b
            if meets_2b_jnt:
                b_star_2b_joint = b
        else:
            row["meets_joint_overall_and_ceg_rule"] = meets_ov
            row["meets_dual_gallery_2b_joint_ceg_rule"] = meets_2b_ov
            if meets_ov:
                b_star_joint = b
            if meets_2b_ov:
                b_star_2b_joint = b
        if meets_ov:
            b_star_overall = b
        if meets_2b_ov:
            b_star_2b_overall = b
        funnel_rows.append(row)

    out: Dict = {
        "M_all": m_all,
        "M_denominator_manski": m_denom,
        "denominator_scope": denom_scope,
        "denominator_note": (
            "ret_ge_b_pct/ret_ge_2b_pct use M_all (common evaluated perturbations); "
            "ret_ge_*_of_M_test_pct, ordered_pair_cov_ge_*_pct, and Manski bounds use M_denominator_manski "
            "(pre-intersection M_test_total when supplied, otherwise M_all)."
        ),
        "retention_threshold_pct": float(retention_threshold_pct),
        "scored_budget_b": int(active_budget) if active_budget is not None else None,
        "selected_b_star_overall_only": b_star_overall,
        "selected_b_star_joint_ceg_guard": b_star_joint,
        "selected_b_star_dual_gallery_2b_overall": b_star_2b_overall,
        "selected_b_star_dual_gallery_2b_joint_ceg": b_star_2b_joint,
        "budget_role_note": (
            "scored_budget_b is the explicit --budget evaluated for retrieval scores and Manski bounds; "
            "selected_b_star_* are Stage-2 recommendations on the candidate grid (single-gallery n>=b and dual-gallery n>=2b)."
        ),
        "budget_grid_funnel": funnel_rows,
    }

    warnings_list: List[str] = []
    if ceg_mask is None:
        ceg_guard_status = "skipped_no_ceg_supplied"
        warnings_list.append("No CEG mask supplied; joint selection falls back to overall retention rule.")
    elif int(np.sum(ceg_mask)) == 0:
        ceg_guard_status = "skipped_zero_ceg_matches"
        warnings_list.append("CEG mask matched 0 perturbations; joint selection falls back to overall retention rule.")
    else:
        ceg_guard_status = "applied"

    viable_grid = [r["b"] for r in funnel_rows if r["M_ge_b"] >= 2]
    fallback_min_b = viable_grid[0] if viable_grid else None
    if b_star_joint is not None:
        selection_status = "selected_joint" if ceg_guard_status == "applied" else "selected_overall_only"
    else:
        selection_status = "no_grid_budget_meets_threshold_fallback_min_viable"
        warnings_list.append(
            f"No budget in grid met >= {retention_threshold_pct:.1f}% retention; "
            f"fallback minimum viable budget with M_ge_b >= 2 is {fallback_min_b}."
        )
    out["ceg_guard_status"] = ceg_guard_status
    out["selection_status"] = selection_status
    out["fallback_min_viable_budget"] = fallback_min_b
    out["warnings"] = warnings_list

    if ceg_mask is not None:
        n_ceg = int(np.sum(ceg_mask))
        n_other = int(m_all - n_ceg)
        ess_info: Dict = {"n_ceg": n_ceg, "n_other": n_other}
        if n_ceg >= 1 and n_other >= 1:
            ceg_cnt = cnt[ceg_mask]
            oth_cnt = cnt[~ceg_mask]
            ess_info["median_count_ceg"] = float(np.median(ceg_cnt))
            ess_info["median_count_other"] = float(np.median(oth_cnt))
            try:
                from scipy.stats import mannwhitneyu
                stat = mannwhitneyu(ceg_cnt, oth_cnt, alternative="two-sided")
                ess_info["mann_whitney_u"] = float(stat.statistic)
                ess_info["mann_whitney_p_two_sided"] = float(stat.pvalue)
            except Exception:
                ess_info["mann_whitney_p_two_sided"] = None
        out["cegv2_essentiality_skew"] = ess_info

    if top2_delta_obs is not None and active_budget is not None:
        d_obs = float(top2_delta_obs)
        b_act = int(active_budget)
        manski_block = {}
        for label, m_el in [
            ("single_gallery_n_ge_b", int(np.sum(cnt >= b_act))),
            ("zero_overlap_n_ge_2b", int(np.sum(cnt >= 2 * b_act))),
        ]:
            p_obs = float(m_el) / float(m_denom)
            p_pair = (
                float(m_el * (m_el - 1)) / float(m_denom * (m_denom - 1))
                if (m_el >= 2 and m_denom >= 2) else 0.0
            )
            if p_obs < 1.0:
                d_mag = (p_obs / (1.0 - p_obs)) * abs(d_obs)
                d_shift = abs(d_obs) / (1.0 - p_obs)
                b_fixed = [round(p_obs * d_obs - (1.0 - p_obs), 4), round(p_obs * d_obs + (1.0 - p_obs), 4)]
            else:
                d_mag = d_shift = float("inf")
                b_fixed = [round(d_obs, 4), round(d_obs, 4)]
            if p_pair < 1.0:
                d_pair = (p_pair / (1.0 - p_pair)) * abs(d_obs)
                b_pair = [round(p_pair * d_obs - (1.0 - p_pair), 4), round(p_pair * d_obs + (1.0 - p_pair), 4)]
            else:
                d_pair = float("inf")
                b_pair = [round(d_obs, 4), round(d_obs, 4)]
            manski_block[label] = {
                "M_elig": m_el,
                "p_obs": round(p_obs, 4),
                "fixed_distractor_bounds": b_fixed,
                "delta_crit_mag": round(d_mag, 4) if np.isfinite(d_mag) else "inf",
                "delta_crit_shift": round(d_shift, 4) if np.isfinite(d_shift) else "inf",
                "p_pair": round(p_pair, 4),
                "full_pair_bounds": b_pair,
                "delta_crit_pair": round(d_pair, 4) if np.isfinite(d_pair) else "inf",
            }
        out["manski_status"] = "computed"
        out["manski_breakdown_at_budget"] = {"budget_b": b_act, "M_denominator": m_denom, "obs_diff": round(d_obs, 6), **manski_block}
    elif top2_delta_obs is None:
        out["manski_status"] = "skipped_requires_at_least_2_models"
    else:
        out["manski_status"] = "skipped_no_active_budget"
    return out


def evaluate_bs_eval(
    queries: Dict[str, np.ndarray],
    gallery_pools: List[np.ndarray],
    budget: int = 12,
    k_mc: int = 20,
    metric: str = "sq_l2",
    eps_tie: float = 0.0,
    seed: int = 42,
    stage5_report: bool = False,
    is_ceg: Optional[np.ndarray] = None,
    budget_grid: Tuple[int, ...] = (8, 12, 16, 24, 32, 48),
    retention_threshold_pct: float = 70.0,
    m_test_total: Optional[int] = None,
) -> Dict:
    """Execute Algorithm 1 (BS-Eval Paired Common-Gallery Protocol) across frozen centroid predictors."""
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}.")
    if k_mc < 1:
        raise ValueError(f"k_mc must be >= 1, got {k_mc}.")
    if eps_tie < 0.0:
        raise ValueError(f"eps_tie must be >= 0.0, got {eps_tie}.")
    if not queries:
        raise ValueError("queries dictionary must be non-empty.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    M_total = len(gallery_pools)
    if m_test_total is not None and int(m_test_total) < M_total:
        raise ValueError(f"m_test_total ({m_test_total}) cannot be smaller than M_total ({M_total}).")
    m_denom = int(m_test_total) if m_test_total is not None else M_total
    denom_scope = "M_test_total_pre_intersection" if m_test_total is not None else "M_all_common_models"
    counts = np.array([p.shape[0] for p in gallery_pools], dtype=int)
    elig_idx = np.where(counts >= budget)[0]
    n_ge_2b = int(np.sum(counts >= 2 * budget))
    if len(elig_idx) < 2:
        raise ValueError(f"Fewer than 2 eligible perturbations with n_u >= {budget}.")

    elig_pools = [np.asarray(gallery_pools[i], dtype=np.float64) for i in elig_idx]
    M_elig = len(elig_pools)
    G_raw, V_raw = _centroids_and_var(elig_pools)

    # Pre-draw K_MC shared gallery subsets OUTSIDE the model loop (Algorithm 1 common-gallery pairing)
    G_draws, V_draws = [], []
    for _ in range(k_mc):
        sub_pools = [p[rng.choice(p.shape[0], budget, replace=False)] for p in elig_pools]
        g_k, v_k = _centroids_and_var(sub_pools)
        G_draws.append(g_k)
        V_draws.append(v_k)

    do_raw_deb = (metric == "sq_l2" and int(counts[elig_idx].min()) >= 2)
    do_bs_deb = (metric == "sq_l2" and budget >= 2)
    p_pair_all = float(M_elig * (M_elig - 1)) / float(M_total * (M_total - 1)) if M_total >= 2 else 1.0
    p_pair = float(M_elig * (M_elig - 1)) / float(m_denom * (m_denom - 1)) if m_denom >= 2 else 1.0
    results = {
        "mode": "centroid",
        "protocol": "BS-Eval Paired Common-Gallery U-Statistic (Algorithm 1)",
        "metric": metric,
        "budget_b": int(budget),
        "k_mc": int(k_mc),
        "eps_tie": float(eps_tie),
        "seed": int(seed),
        "eligibility": {
            "M_total": int(M_total),
            "M_test_total": int(m_denom),
            "denominator_scope": denom_scope,
            "M_elig_ge_b": int(M_elig),
            "retention_ge_b_pct": round(100.0 * M_elig / M_total, 2),
            "retention_ge_b_of_M_test_pct": round(100.0 * M_elig / m_denom, 2),
            "M_elig_ge_2b_disjoint": int(n_ge_2b),
            "retention_ge_2b_pct": round(100.0 * n_ge_2b / M_total, 2),
            "retention_ge_2b_of_M_test_pct": round(100.0 * n_ge_2b / m_denom, 2),
            "ordered_pair_coverage_of_M_all_pct": round(100.0 * p_pair_all, 2),
            "ordered_pair_coverage_pct": round(100.0 * p_pair, 2),
            "min_count_elig": int(counts[elig_idx].min()),
            "median_count_elig": float(np.median(counts[elig_idx])),
            "max_count_elig": int(counts[elig_idx].max()),
        },
        "models": {},
    }

    for name, Q_full in queries.items():
        Q_arr = np.asarray(Q_full, dtype=np.float64)
        if Q_arr.shape[0] != M_total:
            raise ValueError(f"Query '{name}' has {Q_arr.shape[0]} rows, expected M_total={M_total}.")
        Q = Q_arr[elig_idx]
        w_raw = half_tie_win_rate(_pairwise_dist(Q, G_raw, metric), eps_tie=eps_tie)
        entry = {"raw_macro": float(w_raw.mean())}
        if do_raw_deb:
            w_rdeb = half_tie_win_rate(_pairwise_dist(Q, G_raw, "sq_l2", var_diag=V_raw), eps_tie=eps_tie)
            entry["raw_debiased_macro"] = float(w_rdeb.mean())

        z_plug = np.zeros(k_mc, dtype=np.float64)
        z_deb = np.zeros(k_mc, dtype=np.float64)
        for k in range(k_mc):
            z_plug[k] = half_tie_win_rate(_pairwise_dist(Q, G_draws[k], metric), eps_tie=eps_tie).mean()
            if do_bs_deb:
                z_deb[k] = half_tie_win_rate(_pairwise_dist(Q, G_draws[k], "sq_l2", var_diag=V_draws[k]), eps_tie=eps_tie).mean()

        entry["os_plugin_macro"] = float(z_plug[0])
        entry["bs_plugin_macro"] = float(z_plug.mean())
        entry["bs_plugin_v_alg"] = float(np.var(z_plug, ddof=1) / k_mc) if k_mc >= 2 else None
        entry["v_alg_status"] = "defined_k_mc_ge_2" if k_mc >= 2 else "undefined_requires_k_mc_ge_2"
        if do_bs_deb:
            entry["os_debiased_macro"] = float(z_deb[0])
            entry["bs_debiased_macro"] = float(z_deb.mean())
            entry["bs_debiased_v_alg"] = float(np.var(z_deb, ddof=1) / k_mc) if k_mc >= 2 else None
        results["models"][name] = entry

    primary_key = "bs_debiased_macro" if do_bs_deb else "bs_plugin_macro"
    ranked = sorted(results["models"].items(), key=lambda kv: (-kv[1][primary_key], kv[0]))
    results["tie_breaking_rule"] = "descending_primary_score_then_lexicographic_model_name"
    results["leaderboard_order"] = [k for k, _ in ranked]
    if len(ranked) >= 2:
        top1, top2 = ranked[0], ranked[1]
        delta_obs = float(top1[1][primary_key] - top2[1][primary_key])
        p_obs = float(M_elig) / float(m_denom)
        if p_obs < 1.0:
            delta_crit = (p_obs / (1.0 - p_obs)) * abs(delta_obs)
            delta_shift = abs(delta_obs) / (1.0 - p_obs)
            lo = p_obs * delta_obs - (1.0 - p_obs)
            hi = p_obs * delta_obs + (1.0 - p_obs)
        else:
            delta_crit = delta_shift = float("inf")
            lo = hi = delta_obs
        if p_pair < 1.0:
            lo_pair = p_pair * delta_obs - (1.0 - p_pair)
            hi_pair = p_pair * delta_obs + (1.0 - p_pair)
            crit_pair = (p_pair / (1.0 - p_pair)) * abs(delta_obs)
        else:
            crit_pair = float("inf")
            lo_pair = hi_pair = delta_obs
        results["top2_manski_status"] = "computed"
        results["top2_manski_diagnostic"] = {
            "contrast": f"{top1[0]} - {top2[0]}",
            "primary_estimator": primary_key,
            "M_denominator": int(m_denom),
            "denominator_scope": denom_scope,
            "obs_diff": round(delta_obs, 6),
            "p_elig": round(p_obs, 4),
            "fixed_distractor_manski_bounds": [round(lo, 4), round(hi, 4)],
            "delta_crit_mag": round(delta_crit, 4) if np.isfinite(delta_crit) else "inf",
            "delta_crit_shift": round(delta_shift, 4) if np.isfinite(delta_shift) else "inf",
            "p_pair": round(p_pair, 4),
            "full_pair_manski_bounds": [round(lo_pair, 4), round(hi_pair, 4)],
            "delta_crit_pair": round(crit_pair, 4) if np.isfinite(crit_pair) else "inf",
        }
    else:
        results["top2_manski_status"] = "skipped_requires_at_least_2_models"
    if stage5_report or (is_ceg is not None):
        top2_d = results["top2_manski_diagnostic"]["obs_diff"] if "top2_manski_diagnostic" in results else None
        results["stage5_eligibility_and_manski_report"] = compute_stage5_funnel_and_manski(
            counts=counts,
            is_ceg=is_ceg,
            budget_grid=budget_grid,
            retention_threshold_pct=retention_threshold_pct,
            top2_delta_obs=top2_d,
            active_budget=budget,
            m_test_total=m_test_total,
        )
    results["wall_clock_sec"] = round(time.perf_counter() - t0, 4)
    return results


def _sinkhorn_ot_cost_with_resid(C: np.ndarray, eps: float, n_iter: int = 40) -> Tuple[float, float]:
    """Log-stabilized entropic OT cost OT_eps(a, b) plus final dual fixed-point residual."""
    n, m = C.shape
    log_a = -np.log(float(n))
    log_b = -np.log(float(m))
    K_log = -C / eps
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    dual_resid = 0.0
    for it in range(n_iter):
        tmp = K_log + (g[None, :] / eps)
        m_row = np.max(tmp, axis=1)
        lse_row = m_row + np.log(np.sum(np.exp(tmp - m_row[:, None]), axis=1))
        f_new = eps * (log_a - lse_row)

        tmp2 = K_log.T + (f_new[None, :] / eps)
        m_col = np.max(tmp2, axis=1)
        lse_col = m_col + np.log(np.sum(np.exp(tmp2 - m_col[:, None]), axis=1))
        g_new = eps * (log_b - lse_col)
        if it == n_iter - 1:
            dual_resid = float(max(np.max(np.abs(f_new - f)), np.max(np.abs(g_new - g))))
        f, g = f_new, g_new
    return float(np.mean(f) + np.mean(g)), dual_resid


def _sinkhorn_ot_cost(C: np.ndarray, eps: float, n_iter: int = 40) -> float:
    """Log-stabilized entropic OT cost OT_eps(a, b) with uniform marginals for small single-cell clouds."""
    val, _ = _sinkhorn_ot_cost_with_resid(C, eps, n_iter=n_iter)
    return val


def _sinkhorn_matrix(
    Q_clouds: List[np.ndarray],
    G_clouds: List[np.ndarray],
    blur: float,
    n_iter: int = 100,
    return_max_resid: bool = False,
):
    """Compute M x M debiased entropic Sinkhorn divergence S_eps(P, Q) = OT_eps(P,Q) - 0.5 OT_eps(P,P) - 0.5 OT_eps(Q,Q)."""
    eps = max(float(blur) ** 2, 1e-8)
    M = len(Q_clouds)
    q_self = np.zeros(M, dtype=np.float64)
    g_self = np.zeros(M, dtype=np.float64)
    max_resid = 0.0
    for i, A in enumerate(Q_clouds):
        A64 = np.asarray(A, dtype=np.float64)
        a2 = np.sum(A64 * A64, axis=1, keepdims=True)
        C = 0.5 * np.maximum(a2 + a2.T - 2.0 * (A64 @ A64.T), 0.0)
        q_self[i], r_i = _sinkhorn_ot_cost_with_resid(C, eps, n_iter=n_iter)
        max_resid = max(max_resid, r_i)
    for j, B in enumerate(G_clouds):
        B64 = np.asarray(B, dtype=np.float64)
        b2 = np.sum(B64 * B64, axis=1, keepdims=True)
        C = 0.5 * np.maximum(b2 + b2.T - 2.0 * (B64 @ B64.T), 0.0)
        g_self[j], r_j = _sinkhorn_ot_cost_with_resid(C, eps, n_iter=n_iter)
        max_resid = max(max_resid, r_j)
    S = np.zeros((M, M), dtype=np.float64)
    for i, A in enumerate(Q_clouds):
        A64 = np.asarray(A, dtype=np.float64)
        a2 = np.sum(A64 * A64, axis=1, keepdims=True)
        for j, B in enumerate(G_clouds):
            B64 = np.asarray(B, dtype=np.float64)
            b2 = np.sum(B64 * B64, axis=1, keepdims=True).T
            C = 0.5 * np.maximum(a2 + b2 - 2.0 * (A64 @ B64.T), 0.0)
            c_ij, r_ij = _sinkhorn_ot_cost_with_resid(C, eps, n_iter=n_iter)
            max_resid = max(max_resid, r_ij)
            S[i, j] = c_ij - 0.5 * (q_self[i] + g_self[j])
    if return_max_resid:
        return S, max_resid
    return S


def _ed_mmd_matrix(Q_clouds: List[np.ndarray], G_clouds: List[np.ndarray], gamma: float, vstat: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Compute M x M Energy Distance and fixed-gamma RBF MMD^2 matrices (U-stat or V-stat)."""
    M = len(Q_clouds)
    ed_mat = np.zeros((M, M), dtype=np.float64)
    mmd_mat = np.zeros((M, M), dtype=np.float64)

    q_ed_self, q_k_self = np.zeros(M), np.zeros(M)
    g_ed_self, g_k_self = np.zeros(M), np.zeros(M)

    for i, A in enumerate(Q_clouds):
        A64 = np.asarray(A, dtype=np.float64)
        n = A64.shape[0]
        d2 = np.maximum(np.sum(A64 * A64, axis=1, keepdims=True) + np.sum(A64 * A64, axis=1) - 2.0 * (A64 @ A64.T), 0.0)
        d1 = np.sqrt(d2)
        K = np.exp(-gamma * d2)
        if vstat:
            q_ed_self[i] = float(d1.mean())
            q_k_self[i] = float(K.mean())
        else:
            denom = float(n * (n - 1))
            q_ed_self[i] = float((d1.sum() - np.trace(d1)) / denom)
            q_k_self[i] = float((K.sum() - np.trace(K)) / denom)

    for j, B in enumerate(G_clouds):
        B64 = np.asarray(B, dtype=np.float64)
        m = B64.shape[0]
        d2 = np.maximum(np.sum(B64 * B64, axis=1, keepdims=True) + np.sum(B64 * B64, axis=1) - 2.0 * (B64 @ B64.T), 0.0)
        d1 = np.sqrt(d2)
        K = np.exp(-gamma * d2)
        if vstat:
            g_ed_self[j] = float(d1.mean())
            g_k_self[j] = float(K.mean())
        else:
            denom = float(m * (m - 1))
            g_ed_self[j] = float((d1.sum() - np.trace(d1)) / denom)
            g_k_self[j] = float((K.sum() - np.trace(K)) / denom)

    for i, A in enumerate(Q_clouds):
        A64 = np.asarray(A, dtype=np.float64)
        a2 = np.sum(A64 * A64, axis=1, keepdims=True)
        for j, B in enumerate(G_clouds):
            B64 = np.asarray(B, dtype=np.float64)
            b2 = np.sum(B64 * B64, axis=1, keepdims=True).T
            d2 = np.maximum(a2 + b2 - 2.0 * (A64 @ B64.T), 0.0)
            cross_ed = float(np.sqrt(d2).mean())
            cross_k = float(np.exp(-gamma * d2).mean())
            ed_mat[i, j] = 2.0 * cross_ed - q_ed_self[i] - g_ed_self[j]
            mmd_mat[i, j] = q_k_self[i] + g_k_self[j] - 2.0 * cross_k
    return ed_mat, mmd_mat


def evaluate_cloud_bs_eval(
    query_clouds: List[np.ndarray],
    gallery_pools: List[np.ndarray],
    b_q: int = 24,
    b_g: int = 12,
    k_mc: int = 10,
    gamma_oos: Optional[float] = None,
    sinkhorn_blur: Optional[float] = None,
    sinkhorn_iters: int = 100,
    eps_tie: float = 0.0,
    seed: int = 42,
    stage5_report: bool = False,
    m_test_total: Optional[int] = None,
) -> Dict:
    """Dual-budget (b_q, b_g) three-sample U-statistic evaluation for generative clouds (Corollary 2c)."""
    if b_q < 2 or b_g < 2:
        raise ValueError(
            "Uniform --mode cloud floor requires b_q >= 2 and b_g >= 2 for diagonal-removed ED/MMD^2 U-statistics "
            "(entropic Sinkhorn alone is mathematically defined for b >= 1)."
        )
    if k_mc < 1:
        raise ValueError(f"k_mc must be >= 1, got {k_mc}.")
    if len(query_clouds) != len(gallery_pools):
        raise ValueError("query_clouds and gallery_pools must have the same length.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    M_total = len(gallery_pools)
    elig_idx = [u for u in range(M_total) if query_clouds[u].shape[0] >= b_q and gallery_pools[u].shape[0] >= b_g]
    if len(elig_idx) < 2:
        raise ValueError(f"Fewer than 2 eligible targets with n_q >= {b_q} and n_g >= {b_g}.")

    Q_elig = [np.asarray(query_clouds[u], dtype=np.float64) for u in elig_idx]
    G_elig = [np.asarray(gallery_pools[u], dtype=np.float64) for u in elig_idx]
    M_elig = len(elig_idx)

    gamma_source = "user_supplied_oos"
    if gamma_oos is None:
        # Fallback median heuristic when --gamma-oos is not supplied; pass held-out F-split sigma_oos in practice
        gamma_source = "fallback_query_median_heuristic"
        sample_pts = np.vstack([q[:min(4, len(q))] for q in Q_elig])[:120]
        d2 = np.maximum(np.sum(sample_pts**2, axis=1, keepdims=True) + np.sum(sample_pts**2, axis=1) - 2.0 * (sample_pts @ sample_pts.T), 0.0)
        med = float(np.median(d2[np.triu_indices(len(sample_pts), 1)]))
        gamma_oos = 1.0 / max(med, 1e-8)

    ed_v, mmd_v = _ed_mmd_matrix(Q_elig, G_elig, gamma_oos, vstat=True)
    ed_dec, mmd_dec = _ed_mmd_matrix(Q_elig, G_elig, gamma_oos, vstat=False)
    z_ed = np.zeros(k_mc)
    z_mmd = np.zeros(k_mc)
    z_sk = np.zeros(k_mc) if sinkhorn_blur is not None else None
    sk_dec_macro = None
    sk_max_resid = 0.0
    if sinkhorn_blur is not None:
        if sinkhorn_blur <= 0.0:
            raise ValueError("sinkhorn_blur must be > 0.")
        if sinkhorn_iters < 1:
            raise ValueError("sinkhorn_iters must be >= 1.")
        sk_mat_dec, r_dec = _sinkhorn_matrix(
            Q_elig, G_elig, blur=sinkhorn_blur, n_iter=sinkhorn_iters, return_max_resid=True
        )
        sk_max_resid = max(sk_max_resid, r_dec)
        sk_dec_macro = float(half_tie_win_rate(sk_mat_dec, eps_tie=eps_tie).mean())

    for k in range(k_mc):
        q_sub = [q[rng.choice(q.shape[0], b_q, replace=False)] for q in Q_elig]
        g_sub = [g[rng.choice(g.shape[0], b_g, replace=False)] for g in G_elig]
        ed_k, mmd_k = _ed_mmd_matrix(q_sub, g_sub, gamma_oos, vstat=False)
        z_ed[k] = half_tie_win_rate(ed_k, eps_tie=eps_tie).mean()
        z_mmd[k] = half_tie_win_rate(mmd_k, eps_tie=eps_tie).mean()
        if sinkhorn_blur is not None:
            sk_k, r_k = _sinkhorn_matrix(
                q_sub, g_sub, blur=sinkhorn_blur, n_iter=sinkhorn_iters, return_max_resid=True
            )
            sk_max_resid = max(sk_max_resid, r_k)
            z_sk[k] = half_tie_win_rate(sk_k, eps_tie=eps_tie).mean()

    res = {
        "mode": "cloud",
        "protocol": "BS-Eval Dual-Budget (b_q, b_g) Three-Sample U-Statistic (Corollary 2c)",
        "M_total": int(M_total),
        "M_elig": int(M_elig),
        "retention_pct": round(100.0 * M_elig / M_total, 2),
        "b_q": int(b_q),
        "b_g": int(b_g),
        "k_mc": int(k_mc),
        "v_alg_status": "defined_k_mc_ge_2" if k_mc >= 2 else "undefined_requires_k_mc_ge_2",
        "eps_tie": float(eps_tie),
        "gamma_oos": round(float(gamma_oos), 6),
        "gamma_source": gamma_source,
        "budget_floor_note": "b_q, b_g >= 2 enforced uniformly by --mode cloud for diagonal-removed ED/MMD^2 U-statistics; Sinkhorn alone is defined for b >= 1.",
        "energy_distance": {
            "vstat_macro": round(float(half_tie_win_rate(ed_v, eps_tie=eps_tie).mean()), 6),
            "decoupled_u_macro": round(float(half_tie_win_rate(ed_dec, eps_tie=eps_tie).mean()), 6),
            "bs_dual_budget_macro": round(float(z_ed.mean()), 6),
            "bs_v_alg": round(float(np.var(z_ed, ddof=1) / k_mc), 8) if k_mc >= 2 else None,
        },
        "rbf_mmd2": {
            "vstat_macro": round(float(half_tie_win_rate(mmd_v, eps_tie=eps_tie).mean()), 6),
            "decoupled_u_macro": round(float(half_tie_win_rate(mmd_dec, eps_tie=eps_tie).mean()), 6),
            "bs_dual_budget_macro": round(float(z_mmd.mean()), 6),
            "bs_v_alg": round(float(np.var(z_mmd, ddof=1) / k_mc), 8) if k_mc >= 2 else None,
        },
    }
    if sinkhorn_blur is not None:
        sk_entry = {
            "blur": float(sinkhorn_blur),
            "n_iter": int(sinkhorn_iters),
            "max_dual_residual": float(sk_max_resid),
            "converged_tol_1e4": bool(sk_max_resid <= 1e-4),
            "decoupled_macro": round(sk_dec_macro, 6),
            "bs_dual_budget_macro": round(float(z_sk.mean()), 6),
            "bs_v_alg": round(float(np.var(z_sk, ddof=1) / k_mc), 8) if k_mc >= 2 else None,
        }
        if sk_max_resid > 1e-4:
            sk_entry["convergence_warning"] = (
                f"Max Sinkhorn dual fixed-point residual {sk_max_resid:.2e} > 1e-4 after "
                f"{sinkhorn_iters} iterations; increase --sinkhorn-iters or blur."
            )
        res["entropic_sinkhorn"] = sk_entry
    if stage5_report:
        if m_test_total is not None and int(m_test_total) < M_total:
            raise ValueError(f"m_test_total ({m_test_total}) cannot be smaller than M_total ({M_total}).")
        m_denom = int(m_test_total) if m_test_total is not None else M_total
        p_pair_c = float(M_elig * (M_elig - 1)) / float(m_denom * (m_denom - 1)) if (M_elig >= 2 and m_denom >= 2) else 0.0
        res["stage5_eligibility_summary"] = {
            "mode_scope": "cloud_single_generator_eligibility_only",
            "M_all": int(M_total),
            "M_denominator": int(m_denom),
            "M_elig": int(M_elig),
            "retention_of_M_all_pct": round(100.0 * M_elig / float(M_total), 2),
            "retention_of_M_denom_pct": round(100.0 * M_elig / float(m_denom), 2),
            "ordered_pair_coverage_pct": round(100.0 * p_pair_c, 2),
            "manski_status": "skipped_single_generator_cloud_mode",
            "note": (
                "Full multi-model CEGv2/Manski Stage-5 funnel applies to multi-predictor --mode centroid; "
                "single-generator --mode cloud reports exact dual-budget target and ordered-pair eligibility coverage."
            ),
        }
    res["wall_clock_sec"] = round(time.perf_counter() - t0, 4)
    return res


def compute_unbalanced_anova_donor_icc(donor_pools: List[List[np.ndarray]]) -> Dict:
    """Exact trace-scale unbalanced one-way random-effects ANOVA donor ICC (classical n_0 vs harmonic mean)."""
    iccs_n0_trunc, iccs_n0_raw, iccs_hm_trunc = [], [], []
    n_trunc = 0
    for dp in donor_pools:
        valid = [np.asarray(a, dtype=np.float64) for a in dp if a.shape[0] >= 2]
        C = len(valid)
        if C < 2:
            continue
        ms = np.array([a.shape[0] for a in valid], dtype=np.float64)
        N = float(ms.sum())
        if N <= C:
            continue
        means = np.vstack([a.mean(axis=0) for a in valid])
        grand = np.sum(means * ms[:, None], axis=0) / N
        ss_b = float(np.sum(ms[:, None] * ((means - grand[None, :]) ** 2)))
        ss_w = float(sum(np.sum((a - means[i][None, :]) ** 2) for i, a in enumerate(valid)))
        ms_b = ss_b / float(C - 1)
        ms_w = ss_w / float(N - C)

        n0 = (N - float(np.sum(ms ** 2)) / N) / float(C - 1)
        m_harm = float(C) / float(np.sum(1.0 / ms))
        sig_cl_n0_raw = (ms_b - ms_w) / max(n0, 1e-12)
        if sig_cl_n0_raw < 0.0:
            n_trunc += 1
        sig_cl_n0 = max(sig_cl_n0_raw, 0.0)
        sig_cl_hm = max((ms_b - ms_w) / max(m_harm, 1e-12), 0.0)

        denom_n0 = sig_cl_n0 + ms_w
        denom_raw = sig_cl_n0_raw + ms_w
        denom_hm = sig_cl_hm + ms_w
        iccs_n0_trunc.append(sig_cl_n0 / denom_n0 if denom_n0 > 0 else 0.0)
        iccs_n0_raw.append(sig_cl_n0_raw / denom_raw if denom_raw > 0 else 0.0)
        iccs_hm_trunc.append(sig_cl_hm / denom_hm if denom_hm > 0 else 0.0)

    if not iccs_n0_trunc:
        return {"n_targets": 0}
    mean_n0 = float(np.mean(iccs_n0_trunc))
    mean_hm = float(np.mean(iccs_hm_trunc))
    return {
        "n_targets": len(iccs_n0_trunc),
        "classical_n0_mean_icc_trunc": round(mean_n0, 6),
        "classical_n0_median_icc_trunc": round(float(np.median(iccs_n0_trunc)), 6),
        "classical_n0_mean_icc_untrunc": round(float(np.mean(iccs_n0_raw)), 6),
        "harmonic_mean_icc_trunc": round(mean_hm, 6),
        "zero_truncated_fraction": round(float(n_trunc) / len(iccs_n0_trunc), 4),
        "deff36_classical_n0": round(1.0 + 35.0 * mean_n0, 4),
        "deff36_harmonic": round(1.0 + 35.0 * mean_hm, 4),
    }


def evaluate_donor_block_bs_eval(
    queries: Dict[str, np.ndarray],
    donor_pools: List[List[np.ndarray]],
    m0: int = 6,
    k_mc: int = 15,
    eps_tie: float = 0.0,
    seed: int = 42,
    stage5_report: bool = False,
    m_test_total: Optional[int] = None,
) -> Dict:
    """Matched-donor block U-statistic across r shared donors with m0 cells/donor (Prop. 2b, Remark 4)."""
    if isinstance(queries, np.ndarray):
        queries = {"Predictor": queries}
    if m0 < 1:
        raise ValueError(f"m0 must be >= 1, got {m0}.")
    if k_mc < 1:
        raise ValueError(f"k_mc must be >= 1, got {k_mc}.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    M_total = len(donor_pools)
    r = len(donor_pools[0])
    b_total = r * m0
    elig_idx = [u for u in range(M_total) if len(donor_pools[u]) == r and all(a.shape[0] >= m0 for a in donor_pools[u])]
    if len(elig_idx) < 2:
        raise ValueError(f"Fewer than 2 eligible targets with >= {m0} cells in all {r} donors.")

    elig_donor_pools = [[np.asarray(donor_pools[u][c], dtype=np.float64) for c in range(r)] for u in elig_idx]
    M_elig = len(elig_idx)
    d_dim = elig_donor_pools[0][0].shape[1]
    flat_pools = [np.vstack(dp) for dp in elig_donor_pools]

    # Pre-draw shared gallery blocks outside the model loop (Algorithm 1 + Proposition 2b pairing)
    G_iid_draws, G_blk_draws, V_blk_draws = [], [], []
    for _ in range(k_mc):
        iid_sub = [fp[rng.choice(fp.shape[0], b_total, replace=False)] for fp in flat_pools]
        g_iid, _ = _centroids_and_var(iid_sub)
        G_iid_draws.append(g_iid)

        blk_means = np.zeros((M_elig, d_dim), dtype=np.float64)
        blk_within_v = np.zeros(M_elig, dtype=np.float64)
        for u in range(M_elig):
            c_means = []
            c_vars = 0.0
            for c in range(r):
                arr = elig_donor_pools[u][c]
                sub = arr[rng.choice(arr.shape[0], m0, replace=False)]
                c_means.append(sub.mean(axis=0))
                if m0 >= 2:
                    c_vars += float(np.sum(np.var(sub, axis=0, ddof=1)) / float(m0))
            blk_means[u] = np.mean(c_means, axis=0)
            blk_within_v[u] = c_vars / float(r * r)
        G_blk_draws.append(blk_means)
        V_blk_draws.append(blk_within_v)

    models_out = {}
    for name, Q_full in queries.items():
        Q = np.asarray(Q_full, dtype=np.float64)[elig_idx]
        z_iid_plug = np.zeros(k_mc)
        z_blk_plug = np.zeros(k_mc)
        z_blk_wdeb = np.zeros(k_mc)
        for k in range(k_mc):
            z_iid_plug[k] = half_tie_win_rate(_pairwise_dist(Q, G_iid_draws[k], "sq_l2"), eps_tie=eps_tie).mean()
            z_blk_plug[k] = half_tie_win_rate(_pairwise_dist(Q, G_blk_draws[k], "sq_l2"), eps_tie=eps_tie).mean()
            z_blk_wdeb[k] = half_tie_win_rate(_pairwise_dist(Q, G_blk_draws[k], "sq_l2", var_diag=V_blk_draws[k]), eps_tie=eps_tie).mean()
        models_out[name] = {
            "iid_equal_budget_plugin_macro": round(float(z_iid_plug.mean()), 6),
            "matched_donor_block_plugin_macro": round(float(z_blk_plug.mean()), 6),
            "matched_donor_within_debiased_macro": round(float(z_blk_wdeb.mean()), 6),
            "block_plugin_v_alg": round(float(np.var(z_blk_plug, ddof=1) / k_mc), 8) if k_mc >= 2 else None,
            "v_alg_status": "defined_k_mc_ge_2" if k_mc >= 2 else "undefined_requires_k_mc_ge_2",
        }

    first_m = next(iter(models_out.values()))
    out_donor = {
        "mode": "donor",
        "protocol": "BS-Eval Matched-Donor Block U-Statistic (Proposition 2b & Remark 4)",
        "M_total": int(M_total),
        "M_elig": int(M_elig),
        "r_shared_donors": int(r),
        "m0_cells_per_donor": int(m0),
        "k_mc": int(k_mc),
        "eps_tie": float(eps_tie),
        "anova_donor_icc": compute_unbalanced_anova_donor_icc(elig_donor_pools),
        "models": models_out,
        # Top-level backward-compatible fields for single-predictor callers
        "iid_equal_budget_plugin_macro": first_m["iid_equal_budget_plugin_macro"],
        "matched_donor_block_plugin_macro": first_m["matched_donor_block_plugin_macro"],
        "matched_donor_within_debiased_macro": first_m["matched_donor_within_debiased_macro"],
        "block_plugin_v_alg": first_m["block_plugin_v_alg"],
    }
    if stage5_report:
        if m_test_total is not None and int(m_test_total) < M_total:
            raise ValueError(f"m_test_total ({m_test_total}) cannot be smaller than M_total ({M_total}).")
        m_denom = int(m_test_total) if m_test_total is not None else M_total
        p_obs_d = float(M_elig) / float(m_denom)
        p_pair_d = float(M_elig * (M_elig - 1)) / float(m_denom * (m_denom - 1)) if (M_elig >= 2 and m_denom >= 2) else 0.0
        s5_d = {
            "mode_scope": "donor_matched_block_eligibility",
            "M_all": int(M_total),
            "M_denominator": int(m_denom),
            "M_elig": int(M_elig),
            "retention_of_M_all_pct": round(100.0 * M_elig / float(M_total), 2),
            "retention_of_M_denom_pct": round(100.0 * p_obs_d, 2),
            "ordered_pair_coverage_pct": round(100.0 * p_pair_d, 2),
        }
        ranked_d = sorted(models_out.items(), key=lambda kv: (-kv[1]["matched_donor_block_plugin_macro"], kv[0]))
        if len(ranked_d) >= 2:
            d_obs = float(ranked_d[0][1]["matched_donor_block_plugin_macro"] - ranked_d[1][1]["matched_donor_block_plugin_macro"])
            d_mag = (p_obs_d / (1.0 - p_obs_d)) * abs(d_obs) if p_obs_d < 1.0 else float("inf")
            d_pair = (p_pair_d / (1.0 - p_pair_d)) * abs(d_obs) if p_pair_d < 1.0 else float("inf")
            s5_d["manski_status"] = "computed"
            s5_d["top2_contrast"] = f"{ranked_d[0][0]} - {ranked_d[1][0]}"
            s5_d["obs_diff"] = round(d_obs, 6)
            s5_d["delta_crit_mag"] = round(d_mag, 4) if np.isfinite(d_mag) else "inf"
            s5_d["delta_crit_pair"] = round(d_pair, 4) if np.isfinite(d_pair) else "inf"
        else:
            s5_d["manski_status"] = "skipped_requires_at_least_2_models"
        out_donor["stage5_eligibility_summary"] = s5_d
    out_donor["wall_clock_sec"] = round(time.perf_counter() - t0, 4)
    return out_donor


def evaluate_deg_crossfit(
    pred_deltas: np.ndarray,
    disc_pools: List[np.ndarray],
    score_folds: List[List[np.ndarray]],
    ctrl_disc: np.ndarray,
    ctrl_folds: List[np.ndarray],
    top_k_genes: int = 20,
    stage5_report: bool = False,
) -> Dict:
    """K-fold cross-fitted top-K_gene DEG squared risk, 4-step ablation & masked A_sel = A_mag + A_flip (Theorem 5)."""
    t0 = time.perf_counter()
    M, d = pred_deltas.shape
    K_fold = len(score_folds[0])
    if K_fold < 2:
        raise ValueError("K_fold must be >= 2 for cross-fitted DEG risk.")
    mu_cd = np.asarray(ctrl_disc, dtype=np.float64).mean(axis=0)
    mu_cf = [np.asarray(cf, dtype=np.float64).mean(axis=0) for cf in ctrl_folds]
    mu_c_shared = np.vstack([np.asarray(cf, dtype=np.float64) for cf in ctrl_folds]).mean(axis=0)

    naive_risks, split_plugin_risks, shared_ctrl_cf_risks, cf_risks = [], [], [], []
    num_sel = num_mag = num_flip = denom_plus = 0.0
    for t in range(M):
        delta_D = np.asarray(disc_pools[t], dtype=np.float64).mean(axis=0) - mu_cd
        J = np.argsort(-np.abs(delta_D))[:min(top_k_genes, d)]
        hat_mu = np.asarray(pred_deltas[t], dtype=np.float64)
        # Step 1: Naive (same-data J & plug-in)
        naive_risks.append(float(np.sum((hat_mu[J] - delta_D[J]) ** 2)))

        # Step 2: Split-J Plug-in (independent J, plug-in squared risk on pooled scoring cells)
        S_folds = [np.asarray(score_folds[t][k], dtype=np.float64).mean(axis=0) - mu_cf[k] for k in range(K_fold)]
        delta_E = np.mean(S_folds, axis=0)
        split_plugin_risks.append(float(np.sum((hat_mu[J] - delta_E[J]) ** 2)))

        # Step 3: Split-J Shared-Control Cross-Fit (retains +tr(Sigma_{C,J}) per Prop. 5.1)
        S_sh = [np.asarray(score_folds[t][k], dtype=np.float64).mean(axis=0) - mu_c_shared for k in range(K_fold)]
        e_sh = [hat_mu[J] - S_sh[k][J] for k in range(K_fold)]
        r_sh = sum(float(np.dot(e_sh[a], e_sh[b])) for a in range(K_fold) for b in range(K_fold) if a != b) / float(K_fold * (K_fold - 1))
        shared_ctrl_cf_risks.append(r_sh)

        # Step 4: Full Independent-Control Cross-Fit (Theorem 5)
        errs = [hat_mu[J] - S_folds[k][J] for k in range(K_fold)]
        r_cf = sum(float(np.dot(errs[a], errs[b])) for a in range(K_fold) for b in range(K_fold) if a != b) / float(K_fold * (K_fold - 1))
        cf_risks.append(r_cf)

        for g in J:
            if delta_D[g] != 0.0:
                denom_plus += abs(delta_D[g])
                num_sel += abs(delta_D[g]) - np.sign(delta_D[g]) * delta_E[g]
                num_mag += abs(delta_D[g]) - abs(delta_E[g])
                if delta_D[g] * delta_E[g] < 0.0:
                    num_flip += 2.0 * abs(delta_E[g])

    a_sel = num_sel / max(denom_plus, 1e-12)
    a_mag = num_mag / max(denom_plus, 1e-12)
    a_flip = num_flip / max(denom_plus, 1e-12)
    out_deg = {
        "mode": "deg",
        "protocol": "BS-Eval K-Fold Independent-Control Cross-Fitted Top-K DEG Risk (Theorem 5)",
        "M_targets": int(M),
        "K_fold": int(K_fold),
        "top_k_genes": int(top_k_genes),
        "naive_squared_risk_mean": round(float(np.mean(naive_risks)), 6),
        "split_j_plugin_squared_risk_mean": round(float(np.mean(split_plugin_risks)), 6),
        "split_j_shared_ctrl_crossfit_mean": round(float(np.mean(shared_ctrl_cf_risks)), 6),
        "crossfit_squared_risk_mean": round(float(np.mean(cf_risks)), 6),
        "A_sel": round(float(a_sel), 6),
        "A_mag": round(float(a_mag), 6),
        "A_flip": round(float(a_flip), 6),
        "identity_residual_abs": float(abs(a_sel - (a_mag + a_flip))),
    }
    if stage5_report:
        out_deg["stage5_eligibility_summary"] = {
            "mode_scope": "deg_crossfit_pre_split_targets",
            "M_targets": int(M),
            "K_fold": int(K_fold),
            "top_k_genes": int(top_k_genes),
            "manski_status": "not_applicable_deg_squared_risk_mode",
            "note": (
                "DEG cross-fit mode evaluates squared risk and A_sel on pre-split discovery/scoring pools; "
                "Manski target-missingness bounds apply to multi-model retrieval leaderboards (--mode centroid)."
            ),
        }
    out_deg["wall_clock_sec"] = round(time.perf_counter() - t0, 4)
    return out_deg


def _parse_budget_grid(grid_str: str) -> Tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in grid_str.split(",") if x.strip())
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"Invalid --budget-grid: {grid_str!r}")
    return vals


def _load_ceg_mask(args, npz=None, m_total: Optional[int] = None) -> Optional[np.ndarray]:
    if npz is not None and "is_ceg" in npz.files:
        return np.asarray(npz["is_ceg"], dtype=bool)
    if args.ceg_file is not None:
        ceg_genes = set()
        for line in Path(args.ceg_file).read_text(encoding="utf-8").splitlines():
            toks = line.strip().split()
            if toks:
                ceg_genes.add(toks[0])
        if npz is not None and "target_names" in npz.files:
            names = [str(x) for x in npz["target_names"].tolist()]
            return np.array([g in ceg_genes for g in names], dtype=bool)
        raise ValueError("--ceg-file requires 'target_names' array in --input-npz (or provide boolean 'is_ceg').")
    return None


def _run_demo(args) -> Dict:
    rng = np.random.default_rng(args.seed)
    if args.mode == "centroid":
        M, d = 60, 50
        true_mu = rng.normal(0.0, 0.35, size=(M, d))
        counts = np.array([12 if i < M // 2 else 48 for i in range(M)])
        counts[:4] = 6  # simulate 4 low-count essential targets below b=12
        is_ceg_demo = None
        if args.stage5_report:
            is_ceg_demo = np.zeros(M, dtype=bool)
            is_ceg_demo[:15] = True  # simulate lower-count CEGv2 essential gene enrichment
        pools = [true_mu[u] + rng.normal(0.0, 1.0, size=(counts[u], d)) for u in range(M)]
        queries = {
            "Strong_Predictor": true_mu + rng.normal(0.0, 0.15, size=(M, d)),
            "Moderate_Predictor": 0.7 * true_mu + rng.normal(0.0, 0.25, size=(M, d)),
            "Constant_Control": np.zeros((M, d)),
        }
        return evaluate_bs_eval(
            queries, pools, budget=args.budget, k_mc=args.k_mc,
            metric=args.metric, eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=args.stage5_report, is_ceg=is_ceg_demo,
            budget_grid=_parse_budget_grid(args.budget_grid),
            retention_threshold_pct=args.retention_threshold,
            m_test_total=args.m_test_total,
        )
    elif args.mode == "cloud":
        M, d = 24, 30
        true_mu = rng.normal(0.0, 0.45, size=(M, d))
        q_clouds = [true_mu[u] + rng.normal(0.0, 0.85, size=(32, d)) for u in range(M)]
        g_counts = [12 if u < M // 2 else 48 for u in range(M)]
        g_pools = [true_mu[u] + rng.normal(0.0, 1.0, size=(g_counts[u], d)) for u in range(M)]
        return evaluate_cloud_bs_eval(
            q_clouds, g_pools, b_q=args.query_budget, b_g=args.budget,
            k_mc=args.k_mc, gamma_oos=args.gamma_oos, sinkhorn_blur=args.sinkhorn_blur,
            sinkhorn_iters=args.sinkhorn_iters, eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=args.stage5_report, m_test_total=args.m_test_total,
        )
    elif args.mode == "donor":
        M, d, r = 30, 40, args.n_donors
        true_mu = rng.normal(0.0, 0.4, size=(M, d))
        donor_shift = rng.normal(0.0, 0.35, size=(r, d))
        donor_pools = []
        for u in range(M):
            dp = []
            for c in range(r):
                n_uc = 18 if (c == 0 and u % 2 == 0) else 6
                dp.append(true_mu[u] + donor_shift[c] + rng.normal(0.0, 0.9, size=(n_uc, d)))
            donor_pools.append(dp)
        Q = {"Demo_Predictor": true_mu + rng.normal(0.0, 0.2, size=(M, d))}
        return evaluate_donor_block_bs_eval(
            Q, donor_pools, m0=args.cells_per_donor, k_mc=args.k_mc,
            eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=args.stage5_report, m_test_total=args.m_test_total,
        )
    elif args.mode == "deg":
        M, d, K_fold = 30, 100, args.k_fold
        true_mu = np.zeros((M, d))
        true_mu[:, :10] = rng.normal(0.0, 0.6, size=(M, 10))
        disc_pools = [true_mu[t] + rng.normal(0.0, 1.0, size=(16, d)) for t in range(M)]
        score_folds = [[true_mu[t] + rng.normal(0.0, 1.0, size=(8, d)) for _ in range(K_fold)] for t in range(M)]
        ctrl_disc = rng.normal(0.0, 1.0, size=(60, d))
        ctrl_folds = [rng.normal(0.0, 1.0, size=(40, d)) for _ in range(K_fold)]
        pred_deltas = 0.5 * np.vstack([p.mean(axis=0) - ctrl_disc.mean(axis=0) for p in disc_pools])
        return evaluate_deg_crossfit(
            pred_deltas, disc_pools, score_folds, ctrl_disc, ctrl_folds,
            top_k_genes=args.top_k_genes, stage5_report=args.stage5_report,
        )
    raise ValueError(f"Unknown mode: {args.mode}")


def _run_from_npz(args) -> Dict:
    npz = np.load(args.input_npz, allow_pickle=False)
    if args.mode == "centroid":
        n_t = int(npz["M_total"])
        pools = [npz[f"gallery_{u}"] for u in range(n_t)]
        queries = {k[len("query_"):]: npz[k] for k in npz.files if k.startswith("query_")}
        is_ceg = _load_ceg_mask(args, npz=npz, m_total=n_t)
        m_test_tot = args.m_test_total
        if m_test_tot is None and "M_test_total" in npz.files:
            m_test_tot = int(npz["M_test_total"])
        return evaluate_bs_eval(
            queries, pools, budget=args.budget, k_mc=args.k_mc,
            metric=args.metric, eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=bool(args.stage5_report or is_ceg is not None),
            is_ceg=is_ceg,
            budget_grid=_parse_budget_grid(args.budget_grid),
            retention_threshold_pct=args.retention_threshold,
            m_test_total=m_test_tot,
        )
    elif args.mode == "cloud":
        n_t = int(npz["M_total"])
        q_clouds = [npz[f"query_{u}"] for u in range(n_t)]
        g_pools = [npz[f"gallery_{u}"] for u in range(n_t)]
        gamma = args.gamma_oos if args.gamma_oos is not None else (float(npz["gamma_oos"]) if "gamma_oos" in npz.files else None)
        m_test_tot = args.m_test_total if args.m_test_total is not None else (int(npz["M_test_total"]) if "M_test_total" in npz.files else None)
        return evaluate_cloud_bs_eval(
            q_clouds, g_pools, b_q=args.query_budget, b_g=args.budget,
            k_mc=args.k_mc, gamma_oos=gamma, sinkhorn_blur=args.sinkhorn_blur,
            sinkhorn_iters=args.sinkhorn_iters, eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=args.stage5_report, m_test_total=m_test_tot,
        )
    elif args.mode == "donor":
        n_t = int(npz["M_total"])
        r = int(npz["r_donors"])
        donor_pools = [[npz[f"donor_pool_{u}_{c}"] for c in range(r)] for u in range(n_t)]
        queries = {k[len("query_"):]: npz[k] for k in npz.files if k.startswith("query_")}
        if not queries and "query" in npz.files:
            queries = {"Predictor": npz["query"]}
        m_test_tot = args.m_test_total if args.m_test_total is not None else (int(npz["M_test_total"]) if "M_test_total" in npz.files else None)
        return evaluate_donor_block_bs_eval(
            queries, donor_pools, m0=args.cells_per_donor, k_mc=args.k_mc,
            eps_tie=args.eps_tie, seed=args.seed,
            stage5_report=args.stage5_report, m_test_total=m_test_tot,
        )
    elif args.mode == "deg":
        n_t = int(npz["M_total"])
        K_fold = int(npz["K_fold"])
        pred_deltas = npz["pred_deltas"]
        disc_pools = [npz[f"disc_{t}"] for t in range(n_t)]
        score_folds = [[npz[f"score_{t}_{k}"] for k in range(K_fold)] for t in range(n_t)]
        ctrl_disc = npz["ctrl_disc"]
        ctrl_folds = [npz[f"ctrl_fold_{k}"] for k in range(K_fold)]
        return evaluate_deg_crossfit(
            pred_deltas, disc_pools, score_folds, ctrl_disc, ctrl_folds,
            top_k_genes=args.top_k_genes, stage5_report=args.stage5_report,
        )
    raise ValueError(f"Unknown mode: {args.mode}")


def main():
    ap = argparse.ArgumentParser(description="BS-Eval Cell-Budget-Standardized Perturbation Protocol CLI")
    ap.add_argument("--mode", type=str, default="centroid", choices=["centroid", "cloud", "donor", "deg"],
                    help="Protocol mode: centroid (Alg. 1), cloud (Cor. 2c), donor (Prop. 2b/Rem. 4), or deg (Thm. 5)")
    ap.add_argument("--demo", action="store_true", help="Run built-in synthetic demonstration for the chosen mode")
    ap.add_argument("--input-npz", type=str, default=None,
                    help="Path to NPZ benchmark bundle (supports all four modes; see docstring/README for key schemas)")
    ap.add_argument("--budget", type=int, default=12, help="Common gallery cell budget b / b_g (default: 12)")
    ap.add_argument("--query-budget", type=int, default=24, help="Query cloud budget b_q for cloud mode (default: 24)")
    ap.add_argument("--gamma-oos", type=float, default=None, help="Out-of-sample RBF gamma for cloud mode")
    ap.add_argument("--sinkhorn-blur", type=float, default=None, help="Optional entropic Sinkhorn blur (sigma) for cloud mode")
    ap.add_argument("--sinkhorn-iters", type=int, default=100, help="Log-stabilized Sinkhorn iterations for cloud mode (default: 100)")
    ap.add_argument("--n-donors", type=int, default=3, help="Shared donor count r for donor demo (default: 3)")
    ap.add_argument("--cells-per-donor", type=int, default=6, help="Per-donor cell budget m_0 for donor mode (default: 6)")
    ap.add_argument("--k-fold", type=int, default=4, help="Number of independent-control scoring folds for deg mode (default: 4)")
    ap.add_argument("--top-k-genes", type=int, default=20, help="Top-K_gene DEG set size for deg mode (default: 20)")
    ap.add_argument("--k-mc", type=int, default=20, help="Paired common-gallery MC draws K_MC (default: 20)")
    ap.add_argument("--metric", type=str, default="sq_l2", choices=["sq_l2", "cosine", "l1"])
    ap.add_argument("--eps-tie", type=float, default=0.0, help="Symmetric tie tolerance eps_tie >= 0 (default: 0.0)")
    ap.add_argument("--stage5-report", action="store_true",
                    help="Emit Stage-5 eligibility funnel, CEGv2 skew, joint b* & Manski breakdown (centroid mode) or explicit eligibility/scope summary (cloud/donor/deg)")
    ap.add_argument("--budget-grid", type=str, default="8,12,16,24,32,48",
                    help="Comma-separated candidate budget grid for --stage5-report (default: 8,12,16,24,32,48)")
    ap.add_argument("--ceg-file", type=str, default=None,
                    help="Optional essential-gene list file (e.g. CEGv2.txt) matched against target_names in --input-npz")
    ap.add_argument("--retention-threshold", type=float, default=70.0,
                    help="Minimum retention percentage for deterministic Stage-2/5 b* selection (default: 70.0)")
    ap.add_argument("--m-test-total", type=int, default=None,
                    help="Optional full pre-intersection test set size M_test for unconditional Manski denominators")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default=None, help="Optional JSON output file path")
    args = ap.parse_args()

    res = _run_demo(args) if (args.demo or args.input_npz is None) else _run_from_npz(args)
    out_str = json.dumps(res, indent=2)
    if args.output:
        Path(args.output).write_text(out_str, encoding="utf-8")
    print(out_str)


if __name__ == "__main__":
    main()
