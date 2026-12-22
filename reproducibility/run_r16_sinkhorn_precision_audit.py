#!/usr/bin/env python3
"""
R16 High-Precision Sinkhorn Convergence & Pairwise-Flip Audit (2000-HVG, float64).

Directly addresses all R15/R9 Sinkhorn precision & scope points:
  1. Primary blur 0.50*sigma_oos: Audits ALL 24 architecture x cell-line R_{48,48} matrices
     (2,046 targets, 192,420 ordered pairs) against exact fixed-eps float64 log-Sinkhorn
     (tol=1e-7), recording dual residual, primal marginal residual, target win-rate changes,
     AND exact ordered-pair indicator flips + discovery-arm Rep-0 audit on all 4 lines.
  2. Tight blur 0.10*sigma_oos: Uses epsilon-annealed warm start followed by pure fixed-eps
     float64 Sinkhorn iterations to drive max dual residual well below 1e-4 (target tol=1e-6,
     max 30,000 fixed-eps iters), auditing:
       (a) All 4 lines STATE_Official R_{48,48} (341 targets, 31,340 ordered pairs),
       (b) ALL 6 Jurkat architectures R_{48,48} (600 targets, 59,400 ordered pairs), AND
       (c) Jurkat Rep-0 discovery arms (Coupled, Decoupled, BS(48,12)) across ALL 6 Jurkat
           architectures to verify whether Jurkat's 0/6 loss vs Decoupled holds identically
           under <1e-6 fixed-eps float64 Sinkhorn.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

for p in [
    str(Path(__file__).resolve().parent),
    os.environ.get("BS_EVAL_CODE_161", ""),
    os.environ.get("BS_EVAL_GEOMLOSS_DIR", ""),
]:
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import geomloss  # noqa: E402
import reb7_ot_eval as r7e  # noqa: E402
from bs_eval_methods import win_rate_from_dist_matrix  # noqa: E402
from reb7_neural_models import (  # noqa: E402
    CELL_LINES,
    N_HVG,
    load_raw_line_for_training,
    build_leakage_free_features,
)
from run_r15_sinkhorn_converged_24pair import (  # noqa: E402
    sinkhorn_matrix_sc,
    sinkhorn_unequal_blocks_sc,
)

ALIGN_PATH = os.environ.get("BS_EVAL_ALIGN_PATH", "./data/state_hvg2000_alignment.json")
GENUINE_ARCHS = r7e.GENUINE_ARCHS


@torch.no_grad()
def _fixed_eps_sinkhorn_batch_f64(X, Y, blur, tol=1e-6, max_iter=200000, warm_start=True):
    """Exact fixed-eps float64 log-domain Sinkhorn with eps-scaling warm start & active-set masking.

    After annealing reaches eps_target, runs ONLY pure fixed-eps iterations. Individual
    subproblems leave the active batch once max(|f_new - f|, |g_new - g|) < tol; an
    independent full-batch final fixed-eps residual check is always computed at exit.
    """
    eps = float(blur) ** 2
    B, nx, _ = X.shape
    ny = Y.shape[1]
    C = 0.5 * torch.cdist(X, Y, p=2.0).pow(2)
    la = -math.log(nx)
    lb = -math.log(ny)
    f = torch.zeros((B, nx), device=X.device, dtype=torch.float64)
    g = torch.zeros((B, ny), device=X.device, dtype=torch.float64)

    warm_steps = 0
    if warm_start:
        c_scale = float(C.max().item())
        eps_cur = max(eps, 0.25 * c_scale)
        while eps_cur > eps * 1.0001:
            f = -eps_cur * torch.logsumexp(lb + (g[:, None, :] - C) / eps_cur, dim=2)
            g = -eps_cur * torch.logsumexp(la + (f[:, :, None] - C) / eps_cur, dim=1)
            eps_cur = max(eps, eps_cur * 0.85)
            warm_steps += 1

    active = torch.arange(B, device=X.device, dtype=torch.long)
    C_act = C
    f_act = f
    g_act = g
    it = 0
    check_every = 20 if max_iter <= 5000 else 100
    for it in range(1, max_iter + 1):
        f_new = -eps * torch.logsumexp(lb + (g_act[:, None, :] - C_act) / eps, dim=2)
        g_new = -eps * torch.logsumexp(la + (f_new[:, :, None] - C_act) / eps, dim=1)
        if it % check_every == 0 or it == 1:
            err_vec = torch.maximum((f_new - f_act).abs().amax(dim=1), (g_new - g_act).abs().amax(dim=1))
            f_act, g_act = f_new, g_new
            still = err_vec >= tol
            if not bool(still.any().item()):
                f[active] = f_act
                g[active] = g_act
                break
            if not bool(still.all().item()):
                done = ~still
                f[active[done]] = f_act[done]
                g[active[done]] = g_act[done]
                active = active[still]
                C_act = C_act[still]
                f_act = f_act[still]
                g_act = g_act[still]
                if active.numel() <= 128:
                    check_every = 200
        else:
            f_act, g_act = f_new, g_new
    else:
        f[active] = f_act
        g[active] = g_act

    # Independent full-batch final fixed-eps residual check (identical definition to bseval_cli.py)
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
    return val, it, warm_steps, dual_err, marg_err


@torch.no_grad()
def exact_deb_sinkhorn_matrix_f64_fast(X_batch, Y_batch, blur, tol=1e-6, max_iter=200000, chunk=50, warm_start=True):
    X64 = X_batch.to(torch.float64).contiguous()
    Y64 = Y_batch.to(torch.float64).contiguous()
    M1, nx, dim = X64.shape
    M2, ny, _ = Y64.shape
    ox, itx, wx, exx, mxx = _fixed_eps_sinkhorn_batch_f64(X64, X64, blur, tol=tol, max_iter=max_iter, warm_start=warm_start)
    oy, ity, wy, eyy, myy = _fixed_eps_sinkhorn_batch_f64(Y64, Y64, blur, tol=tol, max_iter=max_iter, warm_start=warm_start)
    oxy = torch.empty((M1, M2), device=X64.device, dtype=torch.float64)
    max_it = max(itx, ity)
    max_dual = max(exx, eyy)
    max_marg = max(mxx, myy)
    for s in range(0, M1, chunk):
        e = min(M1, s + chunk)
        Xe = X64[s:e, None].expand(e - s, M2, nx, dim).reshape((e - s) * M2, nx, dim).contiguous()
        Ye = Y64[None, :].expand(e - s, M2, ny, dim).reshape((e - s) * M2, ny, dim).contiguous()
        v, it_c, _, de_c, me_c = _fixed_eps_sinkhorn_batch_f64(Xe, Ye, blur, tol=tol, max_iter=max_iter, warm_start=warm_start)
        oxy[s:e] = v.reshape(e - s, M2)
        max_it = max(max_it, it_c)
        max_dual = max(max_dual, de_c)
        max_marg = max(max_marg, me_c)
    S = oxy - 0.5 * ox[:, None] - 0.5 * oy[None, :]
    return S, {
        "max_fixed_eps_iter_used": int(max_it),
        "warm_steps": int(max(wx, wy)),
        "max_dual_err": float(max_dual),
        "max_primal_marg_err": float(max_marg),
    }


@torch.no_grad()
def exact_unequal_blocks_f64(Xh, Xl, Yh, Yl, hi, li, blur, tol=1e-6, max_iter=200000, chunk=50):
    M = len(hi) + len(li)
    dev = Xh.device
    dist = torch.empty((M, M), device=dev, dtype=torch.float64)
    ht = torch.as_tensor(hi, device=dev, dtype=torch.long)
    lt = torch.as_tensor(li, device=dev, dtype=torch.long)
    max_dual = 0.0
    max_marg = 0.0
    max_it = 0
    for rows, Xr in [(ht, Xh), (lt, Xl)]:
        for cols, Yc in [(ht, Yh), (lt, Yl)]:
            blk, info = exact_deb_sinkhorn_matrix_f64_fast(Xr, Yc, blur=blur, tol=tol, max_iter=max_iter, chunk=chunk)
            dist[rows[:, None], cols[None, :]] = blk
            max_dual = max(max_dual, info["max_dual_err"])
            max_marg = max(max_marg, info["max_primal_marg_err"])
            max_it = max(max_it, info["max_fixed_eps_iter_used"])
    return dist, {"max_fixed_eps_iter_used": max_it, "max_dual_err": max_dual, "max_primal_marg_err": max_marg}


def pair_and_target_diag(S_gl, S_ex):
    diff = (S_gl - S_ex).abs()
    denom = max(float(S_ex.abs().max().item()), 1e-12)
    w_gl = win_rate_from_dist_matrix(S_gl)
    w_ex = win_rate_from_dist_matrix(S_ex)
    dw = (w_gl - w_ex).abs()

    d_gl = S_gl - S_gl.diag().unsqueeze(1)
    d_ex = S_ex - S_ex.diag().unsqueeze(1)
    h_gl = (d_gl > 0).to(torch.float64) + 0.5 * (d_gl == 0).to(torch.float64)
    h_ex = (d_ex > 0).to(torch.float64) + 0.5 * (d_ex == 0).to(torch.float64)
    mask = ~torch.eye(S_gl.shape[0], device=S_gl.device, dtype=torch.bool)
    pair_flips = int(((h_gl != h_ex) & mask).sum().item())
    total_pairs = int(mask.sum().item())
    abs_margins = d_ex.abs()[mask]
    min_margin = float(abs_margins.min().item())
    q01_margin = float(torch.quantile(abs_margins, 0.01).item())
    return {
        "M_targets": int(S_gl.shape[0]),
        "total_ordered_pairs": total_pairs,
        "n_targets_changed": int((dw > 1e-12).sum().item()),
        "n_ordered_pair_flips": pair_flips,
        "max_abs_win_delta": float(dw.max().item()),
        "abs_macro_win_delta": float(abs(w_gl.mean().item() - w_ex.mean().item())),
        "max_abs_dist_diff": float(diff.max().item()),
        "rel_max_dist_diff": float(diff.max().item() / denom),
        "min_abs_pair_margin": min_margin,
        "q01_abs_pair_margin": q01_margin,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_path", type=str)
    ap.add_argument("--lines", type=str, default=",".join(CELL_LINES))
    ap.add_argument("--merge", nargs="+", default=None)
    args = ap.parse_args()

    out_path = Path(args.out_path)
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.merge:
        lines_out = {}
        for mp in args.merge:
            d = json.loads(Path(mp).read_text(encoding="utf-8"))
            lines_out.update(d["lines"])
        assert all(cl in lines_out for cl in CELL_LINES)

        # Aggregate 24-pair 0.50x R48_48
        agg50 = {
            "total_targets": 0,
            "total_ordered_pairs": 0,
            "total_targets_changed_sc99": 0,
            "total_pair_flips_sc99": 0,
            "total_targets_changed_sc05": 0,
            "total_pair_flips_sc05": 0,
            "max_dual_err": 0.0,
            "max_primal_marg_err": 0.0,
            "max_rel_dist_diff_sc99": 0.0,
            "max_win_delta_sc99": 0.0,
        }
        for cl in CELL_LINES:
            for arch in GENUINE_ARCHS:
                rec = lines_out[cl]["blur_0.50x_all6_R48_48"][arch]
                agg50["total_targets"] += rec["sc0.99_vs_f64"]["M_targets"]
                agg50["total_ordered_pairs"] += rec["sc0.99_vs_f64"]["total_ordered_pairs"]
                agg50["total_targets_changed_sc99"] += rec["sc0.99_vs_f64"]["n_targets_changed"]
                agg50["total_pair_flips_sc99"] += rec["sc0.99_vs_f64"]["n_ordered_pair_flips"]
                agg50["total_targets_changed_sc05"] += rec["sc0.5_vs_f64"]["n_targets_changed"]
                agg50["total_pair_flips_sc05"] += rec["sc0.5_vs_f64"]["n_ordered_pair_flips"]
                agg50["max_dual_err"] = max(agg50["max_dual_err"], rec["f64_diag"]["max_dual_err"])
                agg50["max_primal_marg_err"] = max(agg50["max_primal_marg_err"], rec["f64_diag"]["max_primal_marg_err"])
                agg50["max_rel_dist_diff_sc99"] = max(agg50["max_rel_dist_diff_sc99"], rec["sc0.99_vs_f64"]["rel_max_dist_diff"])
                agg50["max_win_delta_sc99"] = max(agg50["max_win_delta_sc99"], rec["sc0.99_vs_f64"]["max_abs_win_delta"])

        # Aggregate 4-line STATE 0.10x R48_48
        agg10_state = {
            "total_targets": 0,
            "total_ordered_pairs": 0,
            "total_targets_changed_sc99": 0,
            "total_pair_flips_sc99": 0,
            "max_dual_err": 0.0,
            "max_primal_marg_err": 0.0,
            "max_rel_dist_diff_sc99": 0.0,
            "max_win_delta_sc99": 0.0,
        }
        for cl in CELL_LINES:
            rec = lines_out[cl]["blur_0.10x_R48_48"]["STATE_Official"]
            agg10_state["total_targets"] += rec["sc0.99_vs_f64"]["M_targets"]
            agg10_state["total_ordered_pairs"] += rec["sc0.99_vs_f64"]["total_ordered_pairs"]
            agg10_state["total_targets_changed_sc99"] += rec["sc0.99_vs_f64"]["n_targets_changed"]
            agg10_state["total_pair_flips_sc99"] += rec["sc0.99_vs_f64"]["n_ordered_pair_flips"]
            agg10_state["max_dual_err"] = max(agg10_state["max_dual_err"], rec["f64_diag"]["max_dual_err"])
            agg10_state["max_primal_marg_err"] = max(agg10_state["max_primal_marg_err"], rec["f64_diag"]["max_primal_marg_err"])
            agg10_state["max_rel_dist_diff_sc99"] = max(agg10_state["max_rel_dist_diff_sc99"], rec["sc0.99_vs_f64"]["rel_max_dist_diff"])
            agg10_state["max_win_delta_sc99"] = max(agg10_state["max_win_delta_sc99"], rec["sc0.99_vs_f64"]["max_abs_win_delta"])

        # Aggregate Jurkat 6-arch 0.10x R48_48 & Rep-0 discovery
        jk_r48 = lines_out["jurkat"]["blur_0.10x_R48_48"]
        jk_disc = lines_out["jurkat"]["blur_0.10x_rep0_discovery_all6"]
        agg10_jk = {
            "total_targets": sum(jk_r48[a]["sc0.99_vs_f64"]["M_targets"] for a in GENUINE_ARCHS),
            "total_ordered_pairs": sum(jk_r48[a]["sc0.99_vs_f64"]["total_ordered_pairs"] for a in GENUINE_ARCHS),
            "total_targets_changed_sc99": sum(jk_r48[a]["sc0.99_vs_f64"]["n_targets_changed"] for a in GENUINE_ARCHS),
            "total_pair_flips_sc99": sum(jk_r48[a]["sc0.99_vs_f64"]["n_ordered_pair_flips"] for a in GENUINE_ARCHS),
            "max_dual_err_r48": max(jk_r48[a]["f64_diag"]["max_dual_err"] for a in GENUINE_ARCHS),
            "max_primal_marg_err_r48": max(jk_r48[a]["f64_diag"]["max_primal_marg_err"] for a in GENUINE_ARCHS),
            "max_dual_err_disc": max(jk_disc[a]["max_dual_err"] for a in GENUINE_ARCHS),
            "max_primal_marg_err_disc": max(jk_disc[a]["max_primal_marg_err"] for a in GENUINE_ARCHS),
            "disc_rep0_dec_pair_flips_of_6arch": sum(jk_disc[a]["dec_A_sc99_vs_f64"]["n_ordered_pair_flips"] for a in GENUINE_ARCHS),
            "disc_rep0_bs_k0_pair_flips_of_6arch": sum(jk_disc[a]["bs_k0_sc99_vs_f64"]["n_ordered_pair_flips"] for a in GENUINE_ARCHS),
            "disc_rep0_f64_bs_wins_vs_dec_of_6": sum(1 for a in GENUINE_ARCHS if jk_disc[a]["f64_bs_mse_rep0"] < jk_disc[a]["f64_dec_mse_rep0"]),
            "disc_rep0_sc99_bs_wins_vs_dec_of_6": sum(1 for a in GENUINE_ARCHS if jk_disc[a]["sc99_bs_mse_rep0"] < jk_disc[a]["sc99_dec_mse_rep0"]),
            "disc_rep0_max_abs_mse_diff_f64_vs_sc99": max(
                max(
                    abs(jk_disc[a]["f64_dec_mse_rep0"] - jk_disc[a]["sc99_dec_mse_rep0"]),
                    abs(jk_disc[a]["f64_bs_mse_rep0"] - jk_disc[a]["sc99_bs_mse_rep0"]),
                )
                for a in GENUINE_ARCHS
            ),
        }

        payload = {
            "experiment": "r16_sinkhorn_high_precision_pairwise_audit",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "geomloss_version": getattr(geomloss, "__version__", "unknown"),
            "aggregate_0.50x_all24_R48_48": agg50,
            "aggregate_0.10x_state4_R48_48": agg10_state,
            "aggregate_0.10x_jurkat6_R48_and_rep0_disc": agg10_jk,
            "lines": lines_out,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("[R16 MERGED]", json.dumps({
            "0.50x_all24": agg50,
            "0.10x_state4": agg10_state,
            "0.10x_jurkat6": agg10_jk,
        }, indent=2), flush=True)
        return

    target_lines = [x.strip().lower() for x in args.lines.split(",") if x.strip()]
    with open(ALIGN_PATH) as f:
        align_info = json.load(f)
    with open(f"{r7e.PRED_DIR}/training_manifest.json") as f:
        t_man = json.load(f)

    all_raw = {
        cl: load_raw_line_for_training(cl, align_info, r7e.RAW_DIR, r7e.TOML_DIR, r7e.STATE_DIR, device, seed=42)
        for cl in CELL_LINES
    }
    print(f"[R16 LOADED all_raw] {time.time()-t0:.1f}s lines={target_lines}", flush=True)

    lines_out = {}
    for idx_cl, cl in enumerate(CELL_LINES):
        if cl not in target_lines:
            continue
        tl = time.time()
        tr_perts, va_perts, _, F_tr, F_va, F_te = build_leakage_free_features(cl, all_raw, seed=42)
        bundle = r7e.load_eval_bundle(cl, align_info, t_man, all_raw[cl], tr_perts, va_perts, F_tr, F_va, F_te, device)
        splits = r7e.build_shared_splits(bundle["M_ed"], n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=30, seed=7000 + idx_cl)
        sigma_oos = bundle["sigma_oos"]
        R_t = bundle["R_t"]
        D_t = bundle["D_t"]
        print(f"\n=== R16 {cl.upper()} (M={bundle['M_ed']}, sigma={sigma_oos:.4f}) ===", flush=True)

        # 1. ALL 6 architectures at 0.50*sigma_oos R_{48,48} (tol=1e-7)
        blur50 = 0.50 * sigma_oos
        res50_all6 = {}
        for arch in GENUINE_ARCHS:
            P_t = bundle["clouds"][arch]
            S_ex, ex_d = exact_deb_sinkhorn_matrix_f64_fast(P_t, R_t, blur=blur50, tol=1e-7, max_iter=5000, chunk=50, warm_start=True)
            S_99 = sinkhorn_matrix_sc(P_t, R_t, blur=blur50, scaling=0.99, debias=True)
            S_05 = sinkhorn_matrix_sc(P_t, R_t, blur=blur50, scaling=0.5, debias=True)
            d99 = pair_and_target_diag(S_99, S_ex)
            d05 = pair_and_target_diag(S_05, S_ex)
            res50_all6[arch] = {"f64_diag": ex_d, "sc0.99_vs_f64": d99, "sc0.5_vs_f64": d05}
            print(
                f"  [0.50x {cl.upper()} {arch:19s}] dual={ex_d['max_dual_err']:.2e} it={ex_d['max_fixed_eps_iter_used']} | "
                f"sc99: tgt_chg={d99['n_targets_changed']}/{d99['M_targets']} pair_flips={d99['n_ordered_pair_flips']}/{d99['total_ordered_pairs']} "
                f"rel={d99['rel_max_dist_diff']:.2e} | sc05: pair_flips={d05['n_ordered_pair_flips']}",
                flush=True,
            )

        # 1b. Discovery-arm Rep-0 audit at 0.50x on STATE_Official (Decoupled A + BS k=0)
        rep0 = splits["reps"][0]
        ih = rep0["ih"]
        hi, li = np.where(ih)[0], np.where(~ih)[0]
        dp_t = torch.tensor(rep0["d_perms"], device=device, dtype=torch.long)
        D_perm = torch.gather(D_t, 1, dp_t.unsqueeze(-1).expand(-1, -1, N_HVG))
        Yh_A, Yl_A = D_perm[hi, :48], D_perm[li, :12]
        di0 = torch.tensor(rep0["mc_d_48_12"][0], device=device, dtype=torch.long)
        D_subA0 = torch.gather(D_perm, 1, di0.unsqueeze(-1).expand(-1, -1, N_HVG))

        P_st = bundle["clouds"]["STATE_Official"]
        d50_dec_ex, d50_dec_info = exact_unequal_blocks_f64(P_st[hi, :48], P_st[li, :48], Yh_A, Yl_A, hi, li, blur=blur50, tol=1e-7, max_iter=5000, chunk=50)
        d50_dec_99 = sinkhorn_unequal_blocks_sc(P_st[hi, :48], P_st[li, :48], Yh_A, Yl_A, hi, li, blur=blur50, scaling=0.99, debias=True)
        d50_bs_ex, d50_bs_info = exact_deb_sinkhorn_matrix_f64_fast(P_st, D_subA0, blur=blur50, tol=1e-7, max_iter=5000, chunk=50)
        d50_bs_99 = sinkhorn_matrix_sc(P_st, D_subA0, blur=blur50, scaling=0.99, debias=True)
        disc50_state = {
            "dec_A_f64_diag": d50_dec_info,
            "dec_A_sc99_vs_f64": pair_and_target_diag(d50_dec_99, d50_dec_ex),
            "bs_k0_f64_diag": d50_bs_info,
            "bs_k0_sc99_vs_f64": pair_and_target_diag(d50_bs_99, d50_bs_ex),
        }
        print(
            f"  [0.50x DISC REP0 {cl.upper()} STATE] dec_flips={disc50_state['dec_A_sc99_vs_f64']['n_ordered_pair_flips']} "
            f"bs_flips={disc50_state['bs_k0_sc99_vs_f64']['n_ordered_pair_flips']} "
            f"max_dual={max(d50_dec_info['max_dual_err'], d50_bs_info['max_dual_err']):.2e}",
            flush=True,
        )

        # 2. Tight blur 0.10*sigma_oos with <1e-6 fixed-eps float64 (STATE on all 4 lines; ALL 6 archs on Jurkat!)
        blur10 = 0.10 * sigma_oos
        archs10 = GENUINE_ARCHS if cl == "jurkat" else ["STATE_Official"]
        res10_r48 = {}
        res10_jk_disc = {}
        for arch in archs10:
            P_t = bundle["clouds"][arch]
            S_ex10, ex_d10 = exact_deb_sinkhorn_matrix_f64_fast(P_t, R_t, blur=blur10, tol=1e-6, max_iter=200000, chunk=50, warm_start=True)
            S_99_10 = sinkhorn_matrix_sc(P_t, R_t, blur=blur10, scaling=0.99, debias=True)
            S_05_10 = sinkhorn_matrix_sc(P_t, R_t, blur=blur10, scaling=0.5, debias=True)
            d99_10 = pair_and_target_diag(S_99_10, S_ex10)
            d05_10 = pair_and_target_diag(S_05_10, S_ex10)
            res10_r48[arch] = {"f64_diag": ex_d10, "sc0.99_vs_f64": d99_10, "sc0.5_vs_f64": d05_10}
            print(
                f"  [0.10x {cl.upper()} {arch:19s}] dual={ex_d10['max_dual_err']:.2e} marg={ex_d10['max_primal_marg_err']:.2e} it={ex_d10['max_fixed_eps_iter_used']} | "
                f"sc99: tgt_chg={d99_10['n_targets_changed']}/{d99_10['M_targets']} pair_flips={d99_10['n_ordered_pair_flips']}/{d99_10['total_ordered_pairs']} "
                f"rel={d99_10['rel_max_dist_diff']:.2e}",
                flush=True,
            )

            # On Jurkat, ALSO audit Rep-0 discovery arms (Decoupled A + all k_mc=3 BS(48,12) draws) in <1e-6 float64!
            if cl == "jurkat":
                w_ref_f64 = win_rate_from_dist_matrix(S_ex10)
                w_ref_99 = win_rate_from_dist_matrix(S_99_10)

                decA_f64, decA_i = exact_unequal_blocks_f64(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li, blur=blur10, tol=1e-6, max_iter=200000, chunk=50)
                decA_99 = sinkhorn_unequal_blocks_sc(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li, blur=blur10, scaling=0.99, debias=True)
                w_dec_f64 = win_rate_from_dist_matrix(decA_f64)
                w_dec_99 = win_rate_from_dist_matrix(decA_99)

                w_bs_f64_acc = torch.zeros_like(w_ref_f64)
                w_bs_99_acc = torch.zeros_like(w_ref_99)
                bs_k0_diag = None
                max_d_disc = decA_i["max_dual_err"]
                max_m_disc = decA_i["max_primal_marg_err"]
                for k_i in range(3):
                    dik = torch.tensor(rep0["mc_d_48_12"][k_i], device=device, dtype=torch.long)
                    D_subAk = torch.gather(D_perm, 1, dik.unsqueeze(-1).expand(-1, -1, N_HVG))
                    bsk_f64, bsk_i = exact_deb_sinkhorn_matrix_f64_fast(P_t, D_subAk, blur=blur10, tol=1e-6, max_iter=200000, chunk=50)
                    bsk_99 = sinkhorn_matrix_sc(P_t, D_subAk, blur=blur10, scaling=0.99, debias=True)
                    max_d_disc = max(max_d_disc, bsk_i["max_dual_err"])
                    max_m_disc = max(max_m_disc, bsk_i["max_primal_marg_err"])
                    if k_i == 0:
                        bs_k0_diag = pair_and_target_diag(bsk_99, bsk_f64)
                    w_bs_f64_acc += win_rate_from_dist_matrix(bsk_f64) / 3.0
                    w_bs_99_acc += win_rate_from_dist_matrix(bsk_99) / 3.0

                mse_dec_f64 = float(((w_dec_f64 - w_ref_f64) ** 2).mean().item())
                mse_bs_f64 = float(((w_bs_f64_acc - w_ref_f64) ** 2).mean().item())
                mse_dec_99 = float(((w_dec_99 - w_ref_99) ** 2).mean().item())
                mse_bs_99 = float(((w_bs_99_acc - w_ref_99) ** 2).mean().item())
                res10_jk_disc[arch] = {
                    "max_dual_err": float(max_d_disc),
                    "max_primal_marg_err": float(max_m_disc),
                    "dec_A_sc99_vs_f64": pair_and_target_diag(decA_99, decA_f64),
                    "bs_k0_sc99_vs_f64": bs_k0_diag,
                    "f64_dec_mse_rep0": round(mse_dec_f64, 6),
                    "f64_bs_mse_rep0": round(mse_bs_f64, 6),
                    "sc99_dec_mse_rep0": round(mse_dec_99, 6),
                    "sc99_bs_mse_rep0": round(mse_bs_99, 6),
                    "f64_bs_minus_dec_rep0": round(mse_bs_f64 - mse_dec_f64, 6),
                    "sc99_bs_minus_dec_rep0": round(mse_bs_99 - mse_dec_99, 6),
                }
                print(
                    f"    [JK 0.10x DISC REP0 {arch:19s}] max_dual={max_d_disc:.2e} "
                    f"dec_flips={res10_jk_disc[arch]['dec_A_sc99_vs_f64']['n_ordered_pair_flips']} "
                    f"bs_k0_flips={bs_k0_diag['n_ordered_pair_flips']} | "
                    f"f64 dec={mse_dec_f64:.5f} bs={mse_bs_f64:.5f} vs sc99 dec={mse_dec_99:.5f} bs={mse_bs_99:.5f}",
                    flush=True,
                )

        lines_out[cl] = {
            "M_ed": int(bundle["M_ed"]),
            "sigma_oos": float(sigma_oos),
            "blur_0.50x_all6_R48_48": res50_all6,
            "blur_0.50x_rep0_discovery_state": disc50_state,
            "blur_0.10x_R48_48": res10_r48,
            "blur_0.10x_rep0_discovery_all6": res10_jk_disc if cl == "jurkat" else None,
            "elapsed_sec": round(time.time() - tl, 2),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"lines": lines_out, "elapsed_sec": round(time.time() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"[R16 PARTIAL {target_lines} DONE] {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
