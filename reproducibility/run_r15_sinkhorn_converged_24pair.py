#!/usr/bin/env python3
"""
R15/R9 Upgrade 1: Full 24-Pair (6 Cloud Architectures x 4 Cell Lines) 2000-HVG Converged
Sinkhorn Benchmark (GeomLoss scaling=0.99 vs scaling=0.5 & Exact tol=1e-7 Solver Diagnostics).

Uses BIT-FOR-BIT IDENTICAL data splits, leakage-free trained neural cloud generators, OOS sigma,
and RNG seeds as reb7_ot_eval.py (Ticket 161), evaluating:
  1. Exact fixed-epsilon log-domain Sinkhorn (float64, tol=1e-7, max_iter=5000) convergence audit
     vs GeomLoss scaling in {0.5, 0.9, 0.99} on real 2000-HVG R_{48,48} matrices for STATE_Official
     across all 4 cell lines at both blur=0.50*sigma_oos (primary) and blur=0.10*sigma_oos (tightest).
  2. Full 24-pair (6 architectures x 4 cell lines) converged scaling=0.99 benchmark at primary blur
     0.50*sigma_oos (n_reps=8, k_ref=8, k_mc=4) AND tightest blur 0.10*sigma_oos (n_reps=3, k_ref=6, k_mc=3),
     plus direct paired R_{48,48} matrix/win-rate/tie comparison between scaling=0.5 and scaling=0.99
     on all 24 pairs.
  3. Complete 5-blur sweep ({0.10, 0.25, 0.50, 1.00, 2.00}*sigma_oos) for STATE_Official across all
     4 cell lines (all 20 cells of Table S3D2) at converged scaling=0.99.
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

for p in [
    os.environ.get("BS_EVAL_CODE_161", ""),
    os.environ.get("BS_EVAL_GEOMLOSS_DIR", ""),
]:
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import geomloss  # noqa: E402
import reb7_ot_eval as r7e  # noqa: E402
from reb7_kernels import cross_group_gap_pp
from bs_eval_methods import win_rate_from_dist_matrix
from reb7_neural_models import (
    CELL_LINES,
    N_HVG,
    load_raw_line_for_training,
    build_leakage_free_features,
)

ALIGN_PATH = os.environ.get("BS_EVAL_ALIGN_PATH", "./data/state_hvg2000_alignment.json")
GENUINE_ARCHS = r7e.GENUINE_ARCHS
BLUR_MULTS = [0.10, 0.25, 0.50, 1.00, 2.00]


@torch.no_grad()
def sinkhorn_matrix_sc(X_batch, Y_batch, blur, scaling=0.99, debias=True, use_f64=False, chunk=40):
    M1, nx, dim = X_batch.shape
    M2, ny, _ = Y_batch.shape
    dt = torch.float64 if use_f64 else torch.float32
    X = X_batch.to(dt).contiguous()
    Y = Y_batch.to(dt).contiguous()
    loss_fn = geomloss.SamplesLoss(
        "sinkhorn", p=2, blur=float(blur), scaling=float(scaling), debias=debias, backend="tensorized"
    )
    out = torch.empty((M1, M2), device=X.device, dtype=torch.float64)
    for s in range(0, M1, chunk):
        e = min(M1, s + chunk)
        Xe = X[s:e, None].expand(e - s, M2, nx, dim).reshape((e - s) * M2, nx, dim).contiguous()
        Ye = Y[None, :].expand(e - s, M2, ny, dim).reshape((e - s) * M2, ny, dim).contiguous()
        out[s:e] = loss_fn(Xe, Ye).reshape(e - s, M2).to(torch.float64)
    return out


@torch.no_grad()
def sinkhorn_unequal_blocks_sc(Xh, Xl, Yh, Yl, hi, li, blur, scaling=0.99, debias=True, chunk=40):
    M = len(hi) + len(li)
    dev = Xh.device
    dist = torch.empty((M, M), device=dev, dtype=torch.float64)
    ht = torch.as_tensor(hi, device=dev, dtype=torch.long)
    lt = torch.as_tensor(li, device=dev, dtype=torch.long)
    for rows, Xr in [(ht, Xh), (lt, Xl)]:
        for cols, Yc in [(ht, Yh), (lt, Yl)]:
            dist[rows[:, None], cols[None, :]] = sinkhorn_matrix_sc(
                Xr, Yc, blur=blur, scaling=scaling, debias=debias, chunk=chunk
            )
    return dist


@torch.no_grad()
def split_half_floor_sinkhorn_sc(Y_batch, blur, scaling=0.99, debias=True, S=5, rng=None):
    M, n, dim = Y_batch.shape
    h = n // 2
    assert h >= 2
    Y32 = Y_batch.to(torch.float32).contiguous()
    loss_fn = geomloss.SamplesLoss(
        "sinkhorn", p=2, blur=float(blur), scaling=float(scaling), debias=debias, backend="tensorized"
    )
    fl = torch.zeros(M, device=Y_batch.device, dtype=torch.float64)
    for _ in range(S):
        perms = np.stack([rng.permutation(n) for _ in range(M)], axis=0)
        p_t = torch.tensor(perms, device=Y_batch.device, dtype=torch.long)
        Yp = torch.gather(Y32, 1, p_t.unsqueeze(-1).expand(-1, -1, dim))
        fl += loss_fn(Yp[:, :h].contiguous(), Yp[:, h : 2 * h].contiguous()).to(torch.float64) / float(S)
    return fl


@torch.no_grad()
def _exact_sinkhorn_batch_f64(X, Y, blur, tol=1e-7, max_iter=5000):
    eps = float(blur) ** 2
    B, nx, _ = X.shape
    ny = Y.shape[1]
    C = 0.5 * torch.cdist(X, Y, p=2.0).pow(2)
    la = -math.log(nx)
    lb = -math.log(ny)
    f = torch.zeros((B, nx), device=X.device, dtype=torch.float64)
    g = torch.zeros((B, ny), device=X.device, dtype=torch.float64)
    err = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        f_new = -eps * torch.logsumexp(lb + (g[:, None, :] - C) / eps, dim=2)
        g_new = -eps * torch.logsumexp(la + (f_new[:, :, None] - C) / eps, dim=1)
        if it % 5 == 0 or it == 1:
            err = max(float((f_new - f).abs().max().item()), float((g_new - g).abs().max().item()))
            f, g = f_new, g_new
            if err < tol:
                break
        else:
            f, g = f_new, g_new
    # Final residual check
    f_chk = -eps * torch.logsumexp(lb + (g[:, None, :] - C) / eps, dim=2)
    g_chk = -eps * torch.logsumexp(la + (f_chk[:, :, None] - C) / eps, dim=1)
    dual_err = max(float((f_chk - f).abs().max().item()), float((g_chk - g).abs().max().item()))
    logP = la + lb + (f[:, :, None] + g[:, None, :] - C) / eps
    P = torch.exp(logP)
    marg_err = max(
        float((P.sum(dim=2) - 1.0 / nx).abs().max().item()),
        float((P.sum(dim=1) - 1.0 / ny).abs().max().item()),
    )
    val = f.mean(dim=1) + g.mean(dim=1)
    return val, it, dual_err, marg_err


@torch.no_grad()
def exact_deb_sinkhorn_matrix_f64(X_batch, Y_batch, blur, tol=1e-7, max_iter=5000, chunk=10):
    X64 = X_batch.to(torch.float64).contiguous()
    Y64 = Y_batch.to(torch.float64).contiguous()
    M1, nx, dim = X64.shape
    M2, ny, _ = Y64.shape
    ox, itx, exx, mxx = _exact_sinkhorn_batch_f64(X64, X64, blur, tol=tol, max_iter=max_iter)
    oy, ity, eyy, myy = _exact_sinkhorn_batch_f64(Y64, Y64, blur, tol=tol, max_iter=max_iter)
    oxy = torch.empty((M1, M2), device=X64.device, dtype=torch.float64)
    max_it = max(itx, ity)
    max_dual = max(exx, eyy)
    max_marg = max(mxx, myy)
    for s in range(0, M1, chunk):
        e = min(M1, s + chunk)
        Xe = X64[s:e, None].expand(e - s, M2, nx, dim).reshape((e - s) * M2, nx, dim).contiguous()
        Ye = Y64[None, :].expand(e - s, M2, ny, dim).reshape((e - s) * M2, ny, dim).contiguous()
        v, it_c, de_c, me_c = _exact_sinkhorn_batch_f64(Xe, Ye, blur, tol=tol, max_iter=max_iter)
        oxy[s:e] = v.reshape(e - s, M2)
        max_it = max(max_it, it_c)
        max_dual = max(max_dual, de_c)
        max_marg = max(max_marg, me_c)
    S = oxy - 0.5 * ox[:, None] - 0.5 * oy[None, :]
    return S, {"max_iter_used": int(max_it), "max_dual_err": float(max_dual), "max_primal_marg_err": float(max_marg)}


def _count_offdiag_ties(D, tol=1e-12):
    diag = D.diag().unsqueeze(1)
    diff = (D - diag).abs()
    mask = ~torch.eye(D.shape[0], device=D.device, dtype=torch.bool)
    return int(((diff <= tol) & mask).sum().item())


def _matrix_pair_diag(S_a, S_b):
    diff = (S_a - S_b).abs()
    denom = max(float(S_b.abs().max().item()), 1e-12)
    w_a = win_rate_from_dist_matrix(S_a)
    w_b = win_rate_from_dist_matrix(S_b)
    dw = (w_a - w_b).abs()
    return {
        "max_abs_dist_diff": float(diff.max().item()),
        "mean_abs_dist_diff": float(diff.mean().item()),
        "rel_max_dist_diff": float(diff.max().item() / denom),
        "max_abs_win_delta": float(dw.max().item()),
        "mean_abs_win_delta": float(dw.mean().item()),
        "macro_win_a": float(w_a.mean().item()),
        "macro_win_b": float(w_b.mean().item()),
        "abs_macro_win_delta": float(abs(w_a.mean().item() - w_b.mean().item())),
        "n_targets_changed_gt_1e-12": int((dw > 1e-12).sum().item()),
        "M_targets": int(S_a.shape[0]),
        "n_ties_a": _count_offdiag_ties(S_a),
        "n_ties_b": _count_offdiag_ties(S_b),
    }


def eval_sinkhorn_for_blur_sc(P_t, D_t, R_t, blur, splits, scaling=0.99, bg=12, n_reps=8, k_ref=8, k_mc=4, seed=99):
    rng = np.random.default_rng(seed)
    dev = P_t.device
    M_ed = P_t.shape[0]
    ref_p_key = "ref12_p" if bg == 12 else "ref24_p"
    ref_r_key = "ref12_r" if bg == 12 else "ref24_r"
    mc_q_key = "mc_q12" if bg == 12 else "mc_q24"
    mc_d_key = "mc_d_48_12" if bg == 12 else "mc_d_48_24"

    S_R48_48 = sinkhorn_matrix_sc(P_t, R_t, blur=blur, scaling=scaling, debias=True)
    refs = {
        "R48_48": win_rate_from_dist_matrix(S_R48_48),
        "R12_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
        "R48_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
    }
    for k in range(k_ref):
        pi = torch.tensor(splits[ref_p_key][k], device=dev, dtype=torch.long)
        ri = torch.tensor(splits[ref_r_key][k], device=dev, dtype=torch.long)
        P_sub = torch.gather(P_t, 1, pi.unsqueeze(-1).expand(-1, -1, N_HVG))
        R_sub = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG))
        refs["R12_12"] += win_rate_from_dist_matrix(sinkhorn_matrix_sc(P_sub, R_sub, blur=blur, scaling=scaling, debias=True)) / float(k_ref)
        refs["R48_12"] += win_rate_from_dist_matrix(sinkhorn_matrix_sc(P_t, R_sub, blur=blur, scaling=scaling, debias=True)) / float(k_ref)

    names = [
        "sinkhorn_deb_coupled",
        "sinkhorn_deb_decoupled",
        "sinkhorn_deb_popfloor_halfsub",
        "sinkhorn_deb_bs_R48_bg",
        "sinkhorn_deb_bs_Rbg_bg",
    ]
    rec = {en: {"g": [], "macro": [], "mse_vs_R48_48": [], "mse_vs_R12_12": [], "mse_vs_R48_12": [], "alg_var": []} for en in names}
    fl_diag = {"sk_H48": [], f"sk_L{bg}": []}

    for rep in splits["reps"][:n_reps]:
        ih = rep["ih"]
        ih_t = torch.tensor(ih, device=dev)
        hi, li = np.where(ih)[0], np.where(~ih)[0]
        ht = torch.tensor(hi, device=dev, dtype=torch.long)
        lt = torch.tensor(li, device=dev, dtype=torch.long)
        dp_t = torch.tensor(rep["d_perms"], device=dev, dtype=torch.long)
        D_perm = torch.gather(D_t, 1, dp_t.unsqueeze(-1).expand(-1, -1, N_HVG))

        Yh_A, Yl_A = D_perm[hi, :48], D_perm[li, :bg]
        Yh_B, Yl_B = D_perm[li, :48], D_perm[hi, :bg]

        d_cA = sinkhorn_unequal_blocks_sc(P_t[hi, :48], P_t[li, :bg], Yh_A, Yl_A, hi, li, blur=blur, scaling=scaling, debias=True)
        d_cB = sinkhorn_unequal_blocks_sc(P_t[li, :48], P_t[hi, :bg], Yh_B, Yl_B, li, hi, blur=blur, scaling=scaling, debias=True)
        r7e._record_step(rec["sinkhorn_deb_coupled"], d_cA, d_cB, ih_t, refs)

        d_dA = sinkhorn_unequal_blocks_sc(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li, blur=blur, scaling=scaling, debias=True)
        d_dB = sinkhorn_unequal_blocks_sc(P_t[li, :48], P_t[hi, :48], Yh_B, Yl_B, li, hi, blur=blur, scaling=scaling, debias=True)
        r7e._record_step(rec["sinkhorn_deb_decoupled"], d_dA, d_dB, ih_t, refs)

        fl_hA = split_half_floor_sinkhorn_sc(Yh_A, blur=blur, scaling=scaling, debias=True, S=5, rng=rng)
        fl_lA = split_half_floor_sinkhorn_sc(Yl_A, blur=blur, scaling=scaling, debias=True, S=5, rng=rng)
        fl_hB = split_half_floor_sinkhorn_sc(Yh_B, blur=blur, scaling=scaling, debias=True, S=5, rng=rng)
        fl_lB = split_half_floor_sinkhorn_sc(Yl_B, blur=blur, scaling=scaling, debias=True, S=5, rng=rng)
        fl_A = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_B = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_A[ht], fl_A[lt] = fl_hA, fl_lA
        fl_B[lt], fl_B[ht] = fl_hB, fl_lB
        fl_diag["sk_H48"].append(float(fl_hA.mean().item()))
        fl_diag[f"sk_L{bg}"].append(float(fl_lA.mean().item()))
        r7e._record_step(rec["sinkhorn_deb_popfloor_halfsub"], d_dA - fl_A.unsqueeze(0), d_dB - fl_B.unsqueeze(0), ih_t, refs)

        D_subB = D_perm[:, :bg]
        m48B = sinkhorn_matrix_sc(P_t, D_subB, blur=blur, scaling=scaling, debias=True)
        g48B = cross_group_gap_pp(m48B, ~ih_t)

        d48_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        dbg_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        g48, gbg = [], []
        for k in range(k_mc):
            qi = torch.tensor(rep[mc_q_key][k], device=dev, dtype=torch.long)
            di = torch.tensor(rep[mc_d_key][k], device=dev, dtype=torch.long)
            P_sub = torch.gather(P_t, 1, qi.unsqueeze(-1).expand(-1, -1, N_HVG))
            D_subA = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
            m48A = sinkhorn_matrix_sc(P_t, D_subA, blur=blur, scaling=scaling, debias=True)
            mbgA = sinkhorn_matrix_sc(P_sub, D_subA, blur=blur, scaling=scaling, debias=True)
            mbgB = sinkhorn_matrix_sc(P_sub, D_subB, blur=blur, scaling=scaling, debias=True)
            d48_A[k] = win_rate_from_dist_matrix(m48A)
            dbg_A[k] = win_rate_from_dist_matrix(mbgA)
            g48.append(0.5 * (cross_group_gap_pp(m48A, ih_t) + g48B))
            gbg.append(0.5 * (cross_group_gap_pp(mbgA, ih_t) + cross_group_gap_pp(mbgB, ~ih_t)))

        for en, dA, gl in [("sinkhorn_deb_bs_R48_bg", d48_A, g48), ("sinkhorn_deb_bs_Rbg_bg", dbg_A, gbg)]:
            wA = dA.mean(dim=0)
            rec[en]["g"].append(float(np.mean(gl)))
            rec[en]["macro"].append(float(wA.mean().item()))
            for rkey in ["R48_48", "R12_12", "R48_12"]:
                rec[en][f"mse_vs_{rkey}"].append(float(((wA - refs[rkey]) ** 2).mean().item()))
            rec[en]["alg_var"].append(float((dA.mean(dim=1).var(unbiased=True) / float(k_mc)).item()))

    return {
        "bg": bg,
        "scaling": float(scaling),
        "blur": float(blur),
        "n_reps": int(n_reps),
        "k_ref": int(k_ref),
        "k_mc": int(k_mc),
        "split_half_floor_means": {k: float(np.mean(v)) for k, v in fl_diag.items()},
        "summary": r7e._summarize_records(rec),
    }, S_R48_48


def _build_aggregate_payload(lines_out, conv_diag_out, device, t0):
    # Aggregate 24-pair summary tables (exact paper reporting metrics)
    def _agg_blur(bkey):
        pairs = []
        for cl in CELL_LINES:
            for arch in GENUINE_ARCHS:
                s = lines_out[cl]["architectures"][arch]["sinkhorn_blurs_sc0.99"][bkey]["summary"]
                d_r48 = lines_out[cl]["architectures"][arch]["r48_48_sc0.5_vs_sc0.99_diag"][bkey]
                pairs.append({"cl": cl, "arch": arch, "s": s, "r48_diag": d_r48})

        def _stats(est_bs, est_base, ref_k):
            diffs = [p["s"][est_bs][ref_k] - p["s"][est_base][ref_k] for p in pairs]
            pcts = [100.0 * (p["s"][est_bs][ref_k] - p["s"][est_base][ref_k]) / p["s"][est_base][ref_k] for p in pairs]
            wins = sum(1 for x in diffs if x < 0.0)
            by_line = {}
            for cl in CELL_LINES:
                sub = [p for p in pairs if p["cl"] == cl]
                by_line[cl] = {
                    "base_mean": round(float(np.mean([p["s"][est_base][ref_k] for p in sub])), 5),
                    "bs_mean": round(float(np.mean([p["s"][est_bs][ref_k] for p in sub])), 5),
                    "base_G_pp": round(float(np.mean([p["s"][est_base]["G_alloc_pp"] for p in sub])), 2),
                    "bs_G_pp": round(float(np.mean([p["s"][est_bs]["G_alloc_pp"] for p in sub])), 2),
                    "wins_of_6": int(sum(1 for p in sub if p["s"][est_bs][ref_k] < p["s"][est_base][ref_k])),
                }
            by_arch = {}
            for arch in GENUINE_ARCHS:
                sub = [p for p in pairs if p["arch"] == arch]
                b_m = float(np.mean([p["s"][est_base][ref_k] for p in sub]))
                s_m = float(np.mean([p["s"][est_bs][ref_k] for p in sub]))
                by_arch[arch] = {
                    "base_mean": round(b_m, 5),
                    "bs_mean": round(s_m, 5),
                    "rel_pct": round(100.0 * (s_m - b_m) / b_m, 2),
                    "wins_of_4": int(sum(1 for p in sub if p["s"][est_bs][ref_k] < p["s"][est_base][ref_k])),
                }
            lolo = [float(np.mean([p["s"][est_bs][ref_k] - p["s"][est_base][ref_k] for p in pairs if p["cl"] != cl])) for cl in CELL_LINES]
            loao = [float(np.mean([p["s"][est_bs][ref_k] - p["s"][est_base][ref_k] for p in pairs if p["arch"] != a])) for a in GENUINE_ARCHS]
            return {
                "base_mean_24": round(float(np.mean([p["s"][est_base][ref_k] for p in pairs])), 5),
                "bs_mean_24": round(float(np.mean([p["s"][est_bs][ref_k] for p in pairs])), 5),
                "mean_diff_24": round(float(np.mean(diffs)), 5),
                "mean_rel_pct_24": round(float(np.mean(pcts)), 2),
                "overall_rel_pct_24": round(100.0 * (float(np.mean([p["s"][est_bs][ref_k] for p in pairs])) - float(np.mean([p["s"][est_base][ref_k] for p in pairs]))) / float(np.mean([p["s"][est_base][ref_k] for p in pairs])), 2),
                "wins_of_24": int(wins),
                "losses": [(p["cl"], p["arch"], round(p["s"][est_base][ref_k], 5), round(p["s"][est_bs][ref_k], 5)) for p in pairs if p["s"][est_bs][ref_k] >= p["s"][est_base][ref_k]],
                "lolo_diff_range": [round(min(lolo), 5), round(max(lolo), 5)],
                "loao_diff_range": [round(min(loao), 5), round(max(loao), 5)],
                "by_line": by_line,
                "by_arch": by_arch,
            }

        return {
            "bs_R48_12_vs_decoupled_on_R48_48": _stats("sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_decoupled", "mse_vs_R48_48"),
            "bs_R48_12_vs_coupled_on_R48_48": _stats("sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_coupled", "mse_vs_R48_48"),
            "bs_R48_12_vs_popfloor_on_R48_48": _stats("sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_popfloor_halfsub", "mse_vs_R48_48"),
            "bs_R48_12_vs_decoupled_on_R48_12": _stats("sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_decoupled", "mse_vs_R48_12"),
            "bs_R12_12_vs_decoupled_on_R48_48": _stats("sinkhorn_deb_bs_Rbg_bg", "sinkhorn_deb_decoupled", "mse_vs_R48_48"),
            "bs_R12_12_vs_decoupled_on_R12_12": _stats("sinkhorn_deb_bs_Rbg_bg", "sinkhorn_deb_decoupled", "mse_vs_R12_12"),
            "mean_G_alloc_pp_24": {
                en: round(float(np.mean([p["s"][en]["G_alloc_pp"] for p in pairs])), 2)
                for en in ["sinkhorn_deb_coupled", "sinkhorn_deb_decoupled", "sinkhorn_deb_popfloor_halfsub", "sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_bs_Rbg_bg"]
            },
            "r48_48_sc0.5_vs_sc0.99_across_24": {
                "max_abs_win_delta_over_24": round(max(p["r48_diag"]["max_abs_win_delta"] for p in pairs), 5),
                "mean_abs_win_delta_over_24": round(float(np.mean([p["r48_diag"]["mean_abs_win_delta"] for p in pairs])), 6),
                "max_abs_macro_delta_over_24": round(max(p["r48_diag"]["abs_macro_win_delta"] for p in pairs), 6),
                "max_rel_dist_diff_over_24": float(max(p["r48_diag"]["rel_max_dist_diff"] for p in pairs)),
                "total_targets_changed_over_24": int(sum(p["r48_diag"]["n_targets_changed_gt_1e-12"] for p in pairs)),
                "total_targets_evaluated_over_24": int(sum(p["r48_diag"]["M_targets"] for p in pairs)),
            },
        }

    state_5blur_20cells = {}
    wins_20_dec = 0
    wins_20_coup = 0
    losses_20_dec = []
    for bm in BLUR_MULTS:
        bkey = f"blur_{bm:.2f}x"
        state_5blur_20cells[bkey] = {}
        for cl in CELL_LINES:
            s = lines_out[cl]["architectures"]["STATE_Official"]["sinkhorn_blurs_sc0.99"][bkey]["summary"]
            dec_m = s["sinkhorn_deb_decoupled"]["mse_vs_R48_48"]
            bs_m = s["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"]
            cp_m = s["sinkhorn_deb_coupled"]["mse_vs_R48_48"]
            if bs_m < dec_m:
                wins_20_dec += 1
            else:
                losses_20_dec.append((bkey, cl, round(dec_m, 5), round(bs_m, 5)))
            if bs_m < cp_m:
                wins_20_coup += 1
            state_5blur_20cells[bkey][cl] = {
                "coupled_mse_R48": round(cp_m, 5),
                "decoupled_mse_R48": round(dec_m, 5),
                "bs_R48_12_mse_R48": round(bs_m, 5),
                "decoupled_G_pp": round(s["sinkhorn_deb_decoupled"]["G_alloc_pp"], 2),
                "bs_R48_12_G_pp": round(s["sinkhorn_deb_bs_R48_bg"]["G_alloc_pp"], 2),
            }

    return {
        "experiment": "r15_sinkhorn_converged_24pair_2000hvg",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "geomloss_version": getattr(geomloss, "__version__", "unknown"),
        "scaling_converged": 0.99,
        "architectures": GENUINE_ARCHS,
        "cell_lines_order": CELL_LINES,
        "exact_solver_convergence_diagnostics": conv_diag_out,
        "aggregate_24pair_0.50x": _agg_blur("blur_0.50x"),
        "aggregate_24pair_0.10x": _agg_blur("blur_0.10x"),
        "state_5blur_20cells_sc0.99": {
            "wins_vs_decoupled_of_20": wins_20_dec,
            "wins_vs_coupled_of_20": wins_20_coup,
            "losses_vs_decoupled": losses_20_dec,
            "cells": state_5blur_20cells,
        },
        "cell_lines": lines_out,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out_path", type=str)
    ap.add_argument("legacy_path", nargs="?", default=None)
    ap.add_argument("--lines", type=str, default=",".join(CELL_LINES), help="Comma-separated cell lines to run")
    ap.add_argument("--merge", nargs="+", default=None, help="Merge partial JSON files into final out_path")
    args = ap.parse_args()

    out_path = Path(args.out_path)
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.merge:
        lines_out = {}
        conv_diag_out = {}
        for mp in args.merge:
            d = json.loads(Path(mp).read_text(encoding="utf-8"))
            lines_out.update(d["cell_lines"])
            conv_diag_out.update(d["exact_solver_convergence_diagnostics"])
        assert all(cl in lines_out for cl in CELL_LINES), f"Missing lines: {set(CELL_LINES) - set(lines_out)}"
        payload = _build_aggregate_payload(lines_out, conv_diag_out, device, t0)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[R15 SINKHORN MERGED] -> {out_path}", flush=True)
        print("SUMMARY 0.50x bs_R48_12 vs dec:", json.dumps(payload["aggregate_24pair_0.50x"]["bs_R48_12_vs_decoupled_on_R48_48"], indent=2))
        print("SUMMARY 0.10x bs_R48_12 vs dec:", json.dumps(payload["aggregate_24pair_0.10x"]["bs_R48_12_vs_decoupled_on_R48_48"], indent=2))
        print("SUMMARY STATE 5-blur 20 cells:", payload["state_5blur_20cells_sc0.99"]["wins_vs_decoupled_of_20"], "/20 vs dec")
        return

    legacy_path = Path(args.legacy_path) if args.legacy_path else None
    legacy_data = json.loads(legacy_path.read_text(encoding="utf-8")) if (legacy_path and legacy_path.exists()) else None
    target_lines = [x.strip().lower() for x in args.lines.split(",") if x.strip()]

    print(f"[R15 SINKHORN CONVERGED] lines={target_lines} device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    with open(ALIGN_PATH) as f:
        align_info = json.load(f)
    with open(f"{r7e.PRED_DIR}/training_manifest.json") as f:
        t_man = json.load(f)

    all_raw = {
        cl: load_raw_line_for_training(cl, align_info, r7e.RAW_DIR, r7e.TOML_DIR, r7e.STATE_DIR, device, seed=42)
        for cl in CELL_LINES
    }
    print(f"[LOADED all_raw] {time.time() - t0:.1f}s", flush=True)

    lines_out = {}
    conv_diag_out = {}

    for idx_cl, cl in enumerate(CELL_LINES):
        if cl not in target_lines:
            continue
        tl = time.time()
        tr_perts, va_perts, _, F_tr, F_va, F_te = build_leakage_free_features(cl, all_raw, seed=42)
        bundle = r7e.load_eval_bundle(cl, align_info, t_man, all_raw[cl], tr_perts, va_perts, F_tr, F_va, F_te, device)
        splits = r7e.build_shared_splits(bundle["M_ed"], n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=30, seed=7000 + idx_cl)
        sigma_oos = bundle["sigma_oos"]
        print(f"\n=== CELL LINE {cl.upper()} (M_ed={bundle['M_ed']}, sigma_oos={sigma_oos:.4f}) ===", flush=True)

        # 1. Exact fixed-eps solver convergence audit on STATE_Official R48_48 at 0.50x and 0.10x
        P_state = bundle["clouds"]["STATE_Official"]
        R_t = bundle["R_t"]
        conv_diag_out[cl] = {"M_ed": int(bundle["M_ed"]), "sigma_oos": float(sigma_oos), "by_blur": {}}
        for bm in [0.50, 0.10]:
            blur = bm * sigma_oos
            torch.cuda.synchronize()
            tex0 = time.time()
            S_ex, ex_info = exact_deb_sinkhorn_matrix_f64(P_state, R_t, blur=blur, tol=1e-7, max_iter=5000, chunk=10)
            torch.cuda.synchronize()
            tex = time.time() - tex0
            sc_map = {}
            for sc in [0.5, 0.9, 0.99]:
                torch.cuda.synchronize()
                tsc0 = time.time()
                S_gl = sinkhorn_matrix_sc(P_state, R_t, blur=blur, scaling=sc, debias=True, use_f64=False, chunk=40)
                torch.cuda.synchronize()
                tsc = time.time() - tsc0
                d_info = _matrix_pair_diag(S_gl, S_ex)
                d_info["wall_sec_single_R48_48"] = round(tsc, 4)
                sc_map[f"sc_{sc}"] = d_info
            conv_diag_out[cl]["by_blur"][f"blur_{bm:.2f}x"] = {
                "blur": float(blur),
                "exact_f64_tol1e7": {**ex_info, "wall_sec_single_R48_48": round(tex, 4)},
                "geomloss_vs_exact": sc_map,
            }
            c99 = sc_map["sc_0.99"]
            c50 = sc_map["sc_0.5"]
            print(
                f"  [CONV {cl.upper()} {bm:.2f}x] exact_it={ex_info['max_iter_used']} dual={ex_info['max_dual_err']:.2e} marg={ex_info['max_primal_marg_err']:.2e} | "
                f"sc0.5: rel={c50['rel_max_dist_diff']:.2e} max|dw|={c50['max_abs_win_delta']:.4f} chg={c50['n_targets_changed_gt_1e-12']}/{bundle['M_ed']} | "
                f"sc0.99: rel={c99['rel_max_dist_diff']:.2e} max|dw|={c99['max_abs_win_delta']:.4f} chg={c99['n_targets_changed_gt_1e-12']}/{bundle['M_ed']}",
                flush=True,
            )

        # 2. Full 6-architecture converged scaling=0.99 sweep at 0.50x (main) & 0.10x (tightest)
        #    Plus all 5 blurs for STATE_Official (Table S3D2 full convergence!)
        arch_out = {}
        for idx_a, arch in enumerate(GENUINE_ARCHS):
            ta = time.time()
            P_t = bundle["clouds"][arch]
            blurs_to_run = BLUR_MULTS if arch == "STATE_Official" else [0.10, 0.50]
            sk_res = {}
            r48_parity_05_vs_99 = {}
            for bm in blurs_to_run:
                is_main = abs(bm - 0.50) < 1e-6
                b_idx = BLUR_MULTS.index(bm)
                res99, S99 = eval_sinkhorn_for_blur_sc(
                    P_t, bundle["D_t"], bundle["R_t"],
                    blur=bm * sigma_oos, splits=splits, scaling=0.99, bg=12,
                    n_reps=(8 if is_main else 3), k_ref=(8 if is_main else 6), k_mc=(4 if is_main else 3),
                    seed=8000 + idx_cl * 100 + idx_a * 10 + b_idx,
                )
                sk_res[f"blur_{bm:.2f}x"] = res99
                if bm in (0.10, 0.50):
                    S05 = sinkhorn_matrix_sc(P_t, bundle["R_t"], blur=bm * sigma_oos, scaling=0.5, debias=True)
                    r48_parity_05_vs_99[f"blur_{bm:.2f}x"] = _matrix_pair_diag(S05, S99)

            # Bit-for-bit sanity check against legacy scaling=0.5 on first pair
            legacy_parity = None
            if legacy_data is not None:
                leg_050 = legacy_data["part1_neural_ot_fm"]["cell_lines"][cl]["architectures"][arch]["sinkhorn_0.50x_bg12"]["summary"]
                leg_010 = legacy_data["part1_neural_ot_fm"]["cell_lines"][cl]["architectures"][arch]["sinkhorn_5blur_sweep"]["blur_0.10x"]["summary"]
                cur_050 = sk_res["blur_0.50x"]["summary"]
                cur_010 = sk_res["blur_0.10x"]["summary"]
                legacy_parity = {
                    "blur_0.50x_mse_delta_99_minus_05": {
                        k: round(cur_050[k]["mse_vs_R48_48"] - leg_050[k]["mse_vs_R48_48"], 6)
                        for k in cur_050
                    },
                    "blur_0.50x_G_delta_99_minus_05": {
                        k: round(cur_050[k]["G_alloc_pp"] - leg_050[k]["G_alloc_pp"], 4)
                        for k in cur_050
                    },
                    "blur_0.10x_mse_delta_99_minus_05": {
                        k: round(cur_010[k]["mse_vs_R48_48"] - leg_010[k]["mse_vs_R48_48"], 6)
                        for k in cur_010
                    },
                }

            arch_out[arch] = {
                "sinkhorn_0.50x_bg12_sc0.99": sk_res["blur_0.50x"],
                "sinkhorn_0.10x_bg12_sc0.99": sk_res["blur_0.10x"],
                "sinkhorn_blurs_sc0.99": sk_res,
                "r48_48_sc0.5_vs_sc0.99_diag": r48_parity_05_vs_99,
                "delta_vs_legacy_sc0.5": legacy_parity,
                "elapsed_sec": round(time.time() - ta, 2),
            }
            s50 = sk_res["blur_0.50x"]["summary"]
            s10 = sk_res["blur_0.10x"]["summary"]
            print(
                f"  [{cl.upper()} | {arch:19s}] {arch_out[arch]['elapsed_sec']:5.1f}s | "
                f"0.50x R48: dec={s50['sinkhorn_deb_decoupled']['mse_vs_R48_48']:.5f} bs48_12={s50['sinkhorn_deb_bs_R48_bg']['mse_vs_R48_48']:.5f} "
                f"G: dec={s50['sinkhorn_deb_decoupled']['G_alloc_pp']:+.2f} bs={s50['sinkhorn_deb_bs_R48_bg']['G_alloc_pp']:+.2f} | "
                f"0.10x R48: dec={s10['sinkhorn_deb_decoupled']['mse_vs_R48_48']:.5f} bs48_12={s10['sinkhorn_deb_bs_R48_bg']['mse_vs_R48_48']:.5f}",
                flush=True,
            )

        lines_out[cl] = {
            "cell_line": cl,
            "M_ed": int(bundle["M_ed"]),
            "sigma_oos": float(sigma_oos),
            "architectures": arch_out,
            "elapsed_sec": round(time.time() - tl, 2),
        }

    if all(cl in lines_out for cl in CELL_LINES):
        payload = _build_aggregate_payload(lines_out, conv_diag_out, device, t0)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[R15 SINKHORN DONE] {payload['total_elapsed_sec']}s -> {out_path}", flush=True)
        print("SUMMARY 0.50x bs_R48_12 vs dec:", json.dumps(payload["aggregate_24pair_0.50x"]["bs_R48_12_vs_decoupled_on_R48_48"], indent=2))
        print("SUMMARY 0.10x bs_R48_12 vs dec:", json.dumps(payload["aggregate_24pair_0.10x"]["bs_R48_12_vs_decoupled_on_R48_48"], indent=2))
        print("SUMMARY STATE 5-blur 20 cells:", payload["state_5blur_20cells_sc0.99"]["wins_vs_decoupled_of_20"], "/20 vs dec")
    else:
        partial = {
            "lines_included": list(lines_out.keys()),
            "exact_solver_convergence_diagnostics": conv_diag_out,
            "cell_lines": lines_out,
            "total_elapsed_sec": round(time.time() - t0, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")
        print(f"\n[R15 SINKHORN PARTIAL {list(lines_out.keys())} DONE] {partial['total_elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
