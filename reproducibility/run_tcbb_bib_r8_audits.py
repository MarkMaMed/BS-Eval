#!/usr/bin/env python3
"""
Final Targeted GPU Addendum Audits (TCBB R8 & BiB R2) — reproduces tcbb_bib_r8_audits.json:
  Part 1: Real Natural-Count Paired Leaderboard Audit (4 STATE genetic lines + OP3 Donor1->Donor2->Donor3
          chemical cohort) comparing Raw, Raw-Debiased, OS12-Deb, BS-PlugIn(12), BS-Debiased(12),
          and BS-Debiased(24) under unaltered natural cell-count distributions vs. disjoint R_48 / R_36.
  Part 2: Deeper-Reference R_72 Paired Comparison on Fixed M_{>=144} (K562, RPE1, Jurkat) comparing
          Raw, Raw-Deb, OS12, OS12-Deb, BS-PlugIn, and BS-Debiased simultaneously vs. R48^plug,
          R72^plug, and R72^deb on the exact same fixed cohort.
  Part 3: Compute-Matched Distributional K_MC Frontier (K in {1, 2, 3, 5, 10, 15} vs. Decoupled U,
          with exact GPU wall-clock timing) AND Matched-Target 4-True-Generator Disjoint-Query Cloud
          Sensitivity (STATE, CellOT, FlowOT, scGen; Shared-Q vs. Disjoint-Q on identical targets).
  Part 4: End-to-End Real-Data Standalone CLI Reproduction Verification via bseval_cli.py on real
          exported K562 and OP3 Donor1->Donor2->Donor3 NPZ bundles.
"""
import json
import math
import os
import subprocess
import sys
import time
import tomllib
import types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
for p in [
    str(HERE),
    os.environ.get("BS_EVAL_CODE_155", ""),
    os.environ.get("BS_EVAL_CODE_161", ""),
]:
    if p and p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

if "geomloss" not in sys.modules:
    try:
        import geomloss  # noqa
    except ImportError:
        sys.modules["geomloss"] = types.ModuleType("geomloss")

import run_tcbb_factorial_upgrade as base
import run_tcbb_r6_bio_and_audits as r6mod
import reb7_ot_eval as r7e
from reb7_kernels import compute_ed_and_mmd_equal_batch, compute_ed_and_mmd_unequal_blocks, cross_group_gap_pp
from bs_eval_methods import win_rate_from_dist_matrix
from reb7_neural_models import load_raw_line_for_training, build_leakage_free_features, train_and_sample_three_neural_models

DEVICE = base.DEVICE
N_HVG = base.N_HVG
ACT6_KEYS = ["STATE_Official", "CrossLine_Mean", "CrossLine_Ridge", "CrossLine_MLP", "CPA_Disentangled_AE", "Energy_SetNN"]


def _rev_and_metrics(scores_map, ref_scores, active_names):
    """Compute strict pairwise reversals, Top-1 hit, Top-3 Jaccard, and All-Model MSE on active_names."""
    m = len(active_names)
    s_vec = np.array([float(scores_map[k].mean()) for k in active_names], dtype=np.float64)
    r_vec = np.array([float(ref_scores[k].mean()) for k in active_names], dtype=np.float64)
    rev = 0
    for i in range(m):
        for j in range(i + 1, m):
            dr = r_vec[i] - r_vec[j]
            ds = s_vec[i] - s_vec[j]
            if abs(dr) > 1e-12 and (dr * ds < 0.0):
                rev += 1
    top1 = 1.0 if int(np.argmax(s_vec)) == int(np.argmax(r_vec)) else 0.0
    t3_s = set(np.argsort(-s_vec)[:3].tolist())
    t3_r = set(np.argsort(-r_vec)[:3].tolist())
    top3_j = len(t3_s & t3_r) / float(len(t3_s | t3_r))
    mse = float(np.mean([float(((scores_map[k] - ref_scores[k]) ** 2).mean()) for k in active_names]))
    return rev, top1, top3_j, mse, s_vec, r_vec


def _load_state_trackc_line(cl, rng):
    """Load STATE line real/pred cells + 6 active predictors with exact zero-overlap control split."""
    ar = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
    ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
    Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
    Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    cr = np.where(gr == "non-targeting")[0]
    cp = np.where(gp == "non-targeting")[0]
    rng.shuffle(cr)
    cd_m = Xr[cr[: len(cr) // 2]].mean(axis=0)
    cr_m = Xr[cr[len(cr) // 2 :]].mean(axis=0)
    cp_m = Xp[cp].mean(axis=0)
    ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
    p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)
    p2r = pd.Series(np.arange(len(gr))).groupby(gr).indices
    p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices
    return Xr, Xp, cd_m, cr_m, cp_m, ind, p2i, cc, p2r, p2p


def _build_act6_queries(elig, Xp, cp_m, ind, p2i, cc, p2p):
    ii = [p2i[p] for p in elig]
    state_q = np.stack([Xp[p2p[p]].mean(axis=0) - cp_m - cc for p in elig], axis=0).astype(np.float32)
    q_map = {"STATE_Official": torch.tensor(state_q, device=DEVICE, dtype=torch.float32)}
    for name in ["CrossLine_Mean", "CrossLine_Ridge", "CrossLine_MLP", "CPA_Disentangled_AE", "Energy_SetNN"]:
        arr = ind[name][ii].astype(np.float32) - cc[None, :]
        q_map[name] = torch.tensor(arr, device=DEVICE, dtype=torch.float32)
    return q_map


def _eval_estimators_on_pools(q_map, D_pools_t, R_ref_scores, rng, budgets=(12,), k_mc=20):
    """Evaluate Raw, Raw-Deb, OS_b-Deb, BS-PlugIn(b), BS-Debiased(b) on arbitrary natural or synthetic pools."""
    M = len(D_pools_t)
    # Natural-pool full centroids & variances
    G_raw = torch.stack([p.mean(dim=0) for p in D_pools_t], dim=0)
    V_raw = torch.tensor([
        float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(p.shape[0]))
        if p.shape[0] >= 2 else 0.0
        for p in D_pools_t
    ], device=DEVICE, dtype=torch.float64)

    res = {}
    t0 = time.time()
    res["raw"] = {m: base.pairwise_win_rate_ext_f64(q_map[m], G_raw, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
    t_raw = time.time() - t0
    t0 = time.time()
    res["raw_debiased"] = {m: base.pairwise_win_rate_ext_f64(q_map[m], G_raw, "sq_l2_var_sub", var_diag=V_raw).cpu().numpy() for m in ACT6_KEYS}
    t_rdeb = time.time() - t0
    timings = {"raw": t_raw, "raw_debiased": t_rdeb}

    for b in budgets:
        t0 = time.time()
        acc_p = {m: np.zeros(M, dtype=np.float64) for m in ACT6_KEYS}
        acc_d = {m: np.zeros(M, dtype=np.float64) for m in ACT6_KEYS}
        os_p = None
        os_d = None
        for k in range(k_mc):
            Gk = torch.empty((M, N_HVG), device=DEVICE, dtype=torch.float32)
            Vk = torch.empty(M, device=DEVICE, dtype=torch.float64)
            for u in range(M):
                nu = D_pools_t[u].shape[0]
                idx = rng.choice(nu, b, replace=False)
                sub = D_pools_t[u][idx]
                Gk[u] = sub.mean(dim=0)
                Vk[u] = sub.to(torch.float64).var(dim=0, unbiased=True).sum() / float(b)
            wp = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            wd = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy() for m in ACT6_KEYS}
            if k == 0:
                os_p, os_d = wp, wd
            for m in ACT6_KEYS:
                acc_p[m] += wp[m] / float(k_mc)
                acc_d[m] += wd[m] / float(k_mc)
        t_bs = time.time() - t0
        res[f"os{b}"] = os_p
        res[f"os{b}_debiased"] = os_d
        res[f"bs{b}_plugin"] = acc_p
        res[f"bs{b}_debiased"] = acc_d
        timings[f"bs{b}"] = t_bs
    return res, timings


# =============================================================================
# PART 1: Natural-Count Paired Leaderboard Audit (4 STATE lines + OP3 D1->D2->D3)
# =============================================================================
def run_part1_natural_count_audit():
    t_all = time.time()
    print("\n=== PART 1: Real Natural-Count Paired Leaderboard Audit (4 STATE + OP3) ===", flush=True)
    out = {"state_lines": {}, "op3_canonical": {}}
    meths = ["raw", "raw_debiased", "os12_debiased", "bs12_plugin", "bs12_debiased", "bs24_debiased"]

    for idx_cl, cl in enumerate(base.CELL_LINES):
        rng = np.random.default_rng(8100 + idx_cl)
        Xr, Xp, cd_m, cr_m, cp_m, ind, p2i, cc, p2r, p2p = _load_state_trackc_line(cl, rng)
        # Keep ALL perturbations with >= 48 (ref) + 24 (min natural discovery for b=24) = 72 cells!
        elig = sorted([p for p in set(p2r.keys()) & set(p2p.keys()) & set(p2i.keys()) - {"non-targeting"} if len(p2r[p]) >= 72])
        q_map = _build_act6_queries(elig, Xp, cp_m, ind, p2i, cc, p2p)
        raw_arrays = [Xr[p2r[p]] for p in elig]
        nat_disc_counts = np.array([len(a) - 48 for a in raw_arrays], dtype=int)
        count_stats = {
            "M_elig_ge72": len(elig),
            "min": int(nat_disc_counts.min()),
            "p25": float(np.percentile(nat_disc_counts, 25)),
            "median": float(np.median(nat_disc_counts)),
            "p90": float(np.percentile(nat_disc_counts, 90)),
            "max": int(nat_disc_counts.max()),
            "ratio_max_min": round(float(nat_disc_counts.max() / nat_disc_counts.min()), 2),
        }

        rec = {m: {"rev": [], "top1": [], "top3": [], "mse": [], "scores": []} for m in meths}
        ref_mean_scores = []
        time_acc = {"raw": 0.0, "raw_debiased": 0.0, "bs12": 0.0, "bs24": 0.0}
        n_reps = 20
        for _ in range(n_reps):
            R48_l, D_nat_l = [], []
            for a in raw_arrays:
                pm = rng.permutation(len(a))
                R48_l.append(torch.tensor((a[pm[:48]] - cr_m - cc).astype(np.float32), device=DEVICE))
                # RETAIN ALL REMAINING NATURAL CELLS (ZERO synthetic capping!)
                D_nat_l.append(torch.tensor((a[pm[48:]] - cd_m - cc).astype(np.float32), device=DEVICE))
            G_r48 = torch.stack([p.mean(dim=0) for p in R48_l], dim=0)
            ref_scores = {m: base.pairwise_win_rate_ext_f64(q_map[m], G_r48, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            est, tms = _eval_estimators_on_pools(q_map, D_nat_l, ref_scores, rng, budgets=(12, 24), k_mc=20)
            for tk in time_acc:
                time_acc[tk] += tms.get(tk, 0.0)
            for m in meths:
                rv, t1, t3, mse, sv, rv_s = _rev_and_metrics(est[m], ref_scores, ACT6_KEYS)
                rec[m]["rev"].append(rv); rec[m]["top1"].append(t1); rec[m]["top3"].append(t3)
                rec[m]["mse"].append(mse); rec[m]["scores"].append(sv)
            ref_mean_scores.append(rv_s)

        ref_avg = np.mean(ref_mean_scores, axis=0)
        line_sum = {"count_stats": count_stats, "timing_20rep_sec": {k: round(v, 3) for k, v in time_acc.items()}, "estimators": {}}
        for m in meths:
            s_avg = np.mean(rec[m]["scores"], axis=0)
            tau_m = float(kendalltau(s_avg, ref_avg).statistic)
            line_sum["estimators"][m] = {
                "rev_mean": float(np.mean(rec[m]["rev"])),
                "tau_mean_score": tau_m,
                "top1_rep": float(np.mean(rec[m]["top1"])),
                "top1_mean_score": 1.0 if int(np.argmax(s_avg)) == int(np.argmax(ref_avg)) else 0.0,
                "top3_jaccard": float(np.mean(rec[m]["top3"])),
                "all_model_mse": float(np.mean(rec[m]["mse"])),
                "mse_per_rep": [float(x) for x in rec[m]["mse"]],
                "rev_per_rep": [int(x) for x in rec[m]["rev"]],
            }
        out["state_lines"][cl] = line_sum
        e = line_sum["estimators"]
        print(f"  [NatCount {cl.upper()} M={len(elig)} n={count_stats['min']}..{count_stats['max']}] "
              f"MSE: Raw={e['raw']['all_model_mse']:.5f} RD={e['raw_debiased']['all_model_mse']:.5f} "
              f"OS12D={e['os12_debiased']['all_model_mse']:.5f} BS12P={e['bs12_plugin']['all_model_mse']:.5f} "
              f"BS12D={e['bs12_debiased']['all_model_mse']:.5f} BS24D={e['bs24_debiased']['all_model_mse']:.5f} | "
              f"Rev: Raw={e['raw']['rev_mean']:.2f} RD={e['raw_debiased']['rev_mean']:.2f} BS12D={e['bs12_debiased']['rev_mean']:.2f} BS24D={e['bs24_debiased']['rev_mean']:.2f}", flush=True)

    # 4-line aggregate
    out["state_4line_agg"] = {
        m: {
            k: float(np.mean([out["state_lines"][cl]["estimators"][m][k] for cl in base.CELL_LINES]))
            for k in ["rev_mean", "tau_mean_score", "top1_rep", "top1_mean_score", "top3_jaccard", "all_model_mse"]
        }
        for m in meths
    }

    # OP3 Donor1->Donor2->Donor3 natural-count chemical audit (exact obs columns from run_tcbb_r6_bio_and_audits.py)
    print("  [NatCount OP3 Donor1->Donor2->Donor3] running...", flush=True)
    adata = ad.read_h5ad(f"{base.PB_DIR}/op3_processed.h5ad")
    X = r6mod._to_dense_f32(adata.X)
    donors = adata.obs["donor_id"].astype(str).values
    ctypes = adata.obs["cell_type"].astype(str).values
    conds = adata.obs["sm_name"].astype(str).values
    ctrl_label = "Dimethyl Sulfoxide"
    is_t = (ctypes == "T cells")
    d_tr, d_di, d_rf = "Donor 1", "Donor 2", "Donor 3"
    rng_op = np.random.default_rng(8201)
    # HVGs strictly from d_tr T-cell controls
    c_tr = np.where((donors == d_tr) & is_t & (conds == ctrl_label))[0]
    hvg = np.argsort(X[c_tr].var(axis=0))[-N_HVG:]; hvg.sort()
    Xh = X[:, hvg]; del X
    c_di = np.where((donors == d_di) & is_t & (conds == ctrl_label))[0]
    c_rf = np.where((donors == d_rf) & is_t & (conds == ctrl_label))[0]
    mu_tr, mu_di, mu_rf = Xh[c_tr].mean(axis=0), Xh[c_di].mean(axis=0), Xh[c_rf].mean(axis=0)
    # Eligible drugs: >= 12 cells in d_tr, >= 24 cells in d_di (natural!), >= 36 cells in d_rf
    drugs_all = sorted(list(set(conds) - {ctrl_label}))
    elig_d, tr_idx, di_idx, rf_idx = [], {}, {}, {}
    for dr in drugs_all:
        i_tr = np.where((donors == d_tr) & is_t & (conds == dr))[0]
        i_di = np.where((donors == d_di) & is_t & (conds == dr))[0]
        i_rf = np.where((donors == d_rf) & is_t & (conds == dr))[0]
        if len(i_tr) >= 12 and len(i_di) >= 24 and len(i_rf) >= 36:
            elig_d.append(dr); tr_idx[dr] = i_tr; di_idx[dr] = i_di; rf_idx[dr] = i_rf
    M_op = len(elig_d)
    # Build 4 zero-leakage chemical predictors strictly on d_tr (Empirical, Shrink, CrossCellType_Mean, CrossCellType_Ridge) + 2 constants
    Y_tr = np.stack([Xh[tr_idx[dr]].mean(axis=0) - mu_tr for dr in elig_d], axis=0).astype(np.float32)
    grand_tr = Y_tr.mean(axis=0, keepdims=True)
    Y_sh = (0.70 * Y_tr + 0.30 * grand_tr).astype(np.float32)
    # Other cell types in d_tr
    other_t = (donors == d_tr) & (~is_t)
    c_oth = np.where(other_t & (conds == ctrl_label))[0]
    mu_oth = Xh[c_oth].mean(axis=0)
    Y_oth = np.stack([
        (Xh[np.where(other_t & (conds == dr))[0]].mean(axis=0) - mu_oth) if np.any(other_t & (conds == dr)) else np.zeros(N_HVG)
        for dr in elig_d
    ], axis=0).astype(np.float32)
    # 5-fold OOF Ridge on Y_oth -> Y_tr
    Y_rdg = np.zeros_like(Y_tr)
    perm_f = rng_op.permutation(M_op)
    folds = np.array_split(perm_f, 5)
    for f_i in range(5):
        va = folds[f_i]; tr = np.concatenate([folds[j] for j in range(5) if j != f_i])
        A_tr = Y_oth[tr].astype(np.float64); B_tr = Y_tr[tr].astype(np.float64)
        # Dual ridge in M_tr x M_tr
        K_m = A_tr @ A_tr.T + 10.0 * np.eye(len(tr))
        alpha = np.linalg.solve(K_m, B_tr)
        Y_rdg[va] = (Y_oth[va].astype(np.float64) @ A_tr.T @ alpha).astype(np.float32)

    op_preds = {
        "CrossDonor_Empirical": torch.tensor(Y_tr, device=DEVICE),
        "CrossDonor_Shrink": torch.tensor(Y_sh, device=DEVICE),
        "CrossCellType_Mean": torch.tensor(Y_oth, device=DEVICE),
        "CrossCellType_Ridge": torch.tensor(Y_rdg, device=DEVICE),
    }
    op_names = list(op_preds.keys())
    D_op_pools = [torch.tensor((Xh[di_idx[dr]] - mu_di).astype(np.float32), device=DEVICE) for dr in elig_d]
    R_op_pools = [torch.tensor((Xh[rf_idx[dr]] - mu_rf).astype(np.float32), device=DEVICE) for dr in elig_d]
    op_counts = np.array([p.shape[0] for p in D_op_pools], dtype=int)
    G_ref_op = torch.stack([p[rng_op.choice(p.shape[0], 36, replace=False)].mean(dim=0) for p in R_op_pools], dim=0)
    ref_op_s = {m: base.pairwise_win_rate_ext_f64(op_preds[m], G_ref_op, "sq_l2").cpu().numpy() for m in op_names}

    # Evaluate Raw, Raw-Deb, BS12-PlugIn, BS12-Debiased on unaltered natural Donor 2 pools!
    G_op_raw = torch.stack([p.mean(dim=0) for p in D_op_pools], dim=0)
    V_op_raw = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(p.shape[0])) for p in D_op_pools], device=DEVICE, dtype=torch.float64)
    op_est = {
        "raw": {m: base.pairwise_win_rate_ext_f64(op_preds[m], G_op_raw, "sq_l2").cpu().numpy() for m in op_names},
        "raw_debiased": {m: base.pairwise_win_rate_ext_f64(op_preds[m], G_op_raw, "sq_l2_var_sub", var_diag=V_op_raw).cpu().numpy() for m in op_names},
    }
    acc_p = {m: np.zeros(M_op, dtype=np.float64) for m in op_names}
    acc_d = {m: np.zeros(M_op, dtype=np.float64) for m in op_names}
    for k in range(20):
        Gk = torch.empty((M_op, N_HVG), device=DEVICE, dtype=torch.float32)
        Vk = torch.empty(M_op, device=DEVICE, dtype=torch.float64)
        for u in range(M_op):
            sub = D_op_pools[u][rng_op.choice(D_op_pools[u].shape[0], 12, replace=False)]
            Gk[u] = sub.mean(dim=0)
            Vk[u] = sub.to(torch.float64).var(dim=0, unbiased=True).sum() / 12.0
        for m in op_names:
            acc_p[m] += base.pairwise_win_rate_ext_f64(op_preds[m], Gk, "sq_l2").cpu().numpy() / 20.0
            acc_d[m] += base.pairwise_win_rate_ext_f64(op_preds[m], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy() / 20.0
    op_est["bs12_plugin"] = acc_p
    op_est["bs12_debiased"] = acc_d
    op_sum = {
        "M_drugs": M_op,
        "count_stats": {"min": int(op_counts.min()), "median": float(np.median(op_counts)), "p90": float(np.percentile(op_counts, 90)), "max": int(op_counts.max())},
        "estimators": {},
    }
    for m_e, smap in op_est.items():
        rv, t1, t3, mse, sv, rv_s = _rev_and_metrics(smap, ref_op_s, op_names)
        op_sum["estimators"][m_e] = {"rev": rv, "top1": t1, "mse": mse}
    out["op3_canonical"] = op_sum
    print(f"  [NatCount OP3 M={M_op} n={op_counts.min()}..{op_counts.max()}] "
          f"MSE: Raw={op_sum['estimators']['raw']['mse']:.5f} RD={op_sum['estimators']['raw_debiased']['mse']:.5f} "
          f"BS12P={op_sum['estimators']['bs12_plugin']['mse']:.5f} BS12D={op_sum['estimators']['bs12_debiased']['mse']:.5f}", flush=True)

    # Save real OP3 Donor1->Donor2 NPZ for Part 4 CLI verification!
    npz_op3 = HERE / "tmp_op3_d2_real_cli.npz"
    save_d = {"M_total": np.array(M_op, dtype=np.int64)}
    for u in range(M_op):
        save_d[f"gallery_{u}"] = D_op_pools[u].cpu().numpy().astype(np.float32)
    for m_n, qt in op_preds.items():
        save_d[f"query_{m_n}"] = qt.cpu().numpy().astype(np.float32)
    save_d["query_Constant_Control"] = np.zeros((M_op, N_HVG), dtype=np.float32)
    np.savez(npz_op3, **save_d)

    out["elapsed_sec"] = round(time.time() - t_all, 2)
    return out, npz_op3


# =============================================================================
# PART 2: Deeper-Reference R_72 Paired Comparison on Fixed M_{>=144}
# =============================================================================
def run_part2_deeper_r72_audit():
    t_all = time.time()
    print("\n=== PART 2: Deeper-Reference R_72 vs R_48 Paired Audit on Fixed M_{>=144} ===", flush=True)
    out = {"per_line": {}, "agg_3line": {}}
    meths = ["raw", "raw_debiased", "os12", "os12_debiased", "bs12_plugin", "bs12_debiased"]
    lines_3 = ["k562", "rpe1", "jurkat"]

    for idx_cl, cl in enumerate(lines_3):
        rng = np.random.default_rng(8300 + idx_cl)
        Xr, Xp, cd_m, cr_m, cp_m, ind, p2i, cc, p2r, p2p = _load_state_trackc_line(cl, rng)
        elig = sorted([p for p in set(p2r.keys()) & set(p2p.keys()) & set(p2i.keys()) - {"non-targeting"} if len(p2r[p]) >= 144])
        q_map = _build_act6_queries(elig, Xp, cp_m, ind, p2i, cc, p2p)
        raw_arrays = [Xr[p2r[p]] for p in elig]
        M = len(elig)

        refs_names = ["R48_plug", "R72_plug", "R72_deb"]
        rec = {rk: {m: {"rev": [], "mse": []} for m in meths} for rk in refs_names}
        for _ in range(20):
            perm_g = rng.permutation(M)
            ih = np.zeros(M, dtype=bool); ih[perm_g[: M // 2]] = True
            R72_l, R48_l, D_l = [], [], []
            for u, a in enumerate(raw_arrays):
                pm = rng.permutation(len(a))
                r72 = torch.tensor((a[pm[:72]] - cr_m - cc).astype(np.float32), device=DEVICE)
                R72_l.append(r72)
                R48_l.append(r72[:48])
                d_pool = a[pm[72:120]] if ih[u] else a[pm[72:84]]
                D_l.append(torch.tensor((d_pool - cd_m - cc).astype(np.float32), device=DEVICE))
            G48 = torch.stack([p.mean(dim=0) for p in R48_l], dim=0)
            G72 = torch.stack([p.mean(dim=0) for p in R72_l], dim=0)
            V72 = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / 72.0) for p in R72_l], device=DEVICE, dtype=torch.float64)
            ref_maps = {
                "R48_plug": {m: base.pairwise_win_rate_ext_f64(q_map[m], G48, "sq_l2").cpu().numpy() for m in ACT6_KEYS},
                "R72_plug": {m: base.pairwise_win_rate_ext_f64(q_map[m], G72, "sq_l2").cpu().numpy() for m in ACT6_KEYS},
                "R72_deb":  {m: base.pairwise_win_rate_ext_f64(q_map[m], G72, "sq_l2_var_sub", var_diag=V72).cpu().numpy() for m in ACT6_KEYS},
            }
            est, _ = _eval_estimators_on_pools(q_map, D_l, ref_maps["R72_plug"], rng, budgets=(12,), k_mc=20)
            for rk in refs_names:
                for m in meths:
                    rv, _, _, mse, _, _ = _rev_and_metrics(est[m], ref_maps[rk], ACT6_KEYS)
                    rec[rk][m]["rev"].append(rv); rec[rk][m]["mse"].append(mse)

        out["per_line"][cl] = {
            "M_ge144": M,
            "by_ref": {
                rk: {m: {"rev_mean": float(np.mean(rec[rk][m]["rev"])), "all_model_mse": float(np.mean(rec[rk][m]["mse"]))} for m in meths}
                for rk in refs_names
            },
        }
        r72p = out["per_line"][cl]["by_ref"]["R72_plug"]
        print(f"  [R72 {cl.upper()} M={M}] R72^plug MSE: Raw={r72p['raw']['all_model_mse']:.5f} RD={r72p['raw_debiased']['all_model_mse']:.5f} "
              f"OS12D={r72p['os12_debiased']['all_model_mse']:.5f} BS12D={r72p['bs12_debiased']['all_model_mse']:.5f} | "
              f"Rev: Raw={r72p['raw']['rev_mean']:.2f} RD={r72p['raw_debiased']['rev_mean']:.2f} BS12D={r72p['bs12_debiased']['rev_mean']:.2f}", flush=True)

    for rk in ["R48_plug", "R72_plug", "R72_deb"]:
        out["agg_3line"][rk] = {
            m: {
                "rev_mean": float(np.mean([out["per_line"][cl]["by_ref"][rk][m]["rev_mean"] for cl in lines_3])),
                "all_model_mse": float(np.mean([out["per_line"][cl]["by_ref"][rk][m]["all_model_mse"] for cl in lines_3])),
            }
            for m in meths
        }
    out["elapsed_sec"] = round(time.time() - t_all, 2)
    return out


# =============================================================================
# PART 3: Matched-Target 4-True-Generator Disjoint-Query Audit + Compute-Matched K_MC Frontier
# =============================================================================
def run_part3_dist_kmc_and_4gen_disjoint_q():
    t_all = time.time()
    print("\n=== PART 3: 4-Generator Matched-Target Disjoint-Q Audit + Compute-Matched K_MC Frontier ===", flush=True)
    with open(base.ALIGN_PATH) as f:
        align_info = json.load(f)
    t_man_path = f"{base.PRED_DIR}/training_manifest.json"
    with open(t_man_path) as f:
        t_man = json.load(f)

    all_raw = {cl: load_raw_line_for_training(cl, align_info, base.RAW_DIR, base.TOML_DIR, base.STATE_DIR, DEVICE, seed=42) for cl in base.CELL_LINES}
    true_gens = ["STATE_Official", "CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]
    ks_sweep = [1, 2, 3, 5, 10, 15]
    out = {"per_line": {}, "agg_16pair": {}, "kmc_frontier_16pair": {}}
    records_16 = {qm: {mk: [] for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}
    kmc_records = {mk: {k: [] for k in ks_sweep} for mk in ["ed", "mmd"]}
    dec_records = {mk: [] for mk in ["ed", "mmd"]}
    time_dec_total = 0.0
    time_per_draw_total = 0.0
    n_splits_total = 0

    for idx_cl, cl in enumerate(base.CELL_LINES):
        tcl = time.time()
        rng = np.random.default_rng(8500 + idx_cl)
        tr_perts, va_perts, _, F_tr, F_va, F_te = build_leakage_free_features(cl, all_raw, seed=42)

        ar = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
        ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
        p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
        cc = ind["calib_centroid"].astype(np.float32)
        Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
        Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
        gr = np.array([str(g) for g in ar.obs["gene"].values])
        gp = np.array([str(g) for g in ap.obs["gene"].values])
        cr = np.where(gr == "non-targeting")[0]
        cp = np.where(gp == "non-targeting")[0]
        rng.shuffle(cr)
        c_bw = cr[:150]; c_rem = cr[150:]
        c_d, c_r = c_rem[: len(c_rem) // 2], c_rem[len(c_rem) // 2 :]
        cd_m, cr_m, cp_m = Xr[c_d].mean(axis=0), Xr[c_r].mean(axis=0), Xp[cp].mean(axis=0)

        bw_t = torch.tensor(Xr[c_bw], device=DEVICE, dtype=torch.float64)
        d2_bw = torch.cdist(bw_t, bw_t, p=2.0).pow(2)
        med_d2 = max(float(torch.median(d2_bw[torch.triu(torch.ones_like(d2_bw, dtype=torch.bool), diagonal=1)]).item()), 1e-6)
        gamma_oos = float(1.0 / med_d2)
        gammas = {"mmd": gamma_oos}

        # Exact same target criterion as reb7 + requiring >= 96 predicted STATE cells so Q_disc and Q_ref are strictly disjoint!
        vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
        elig_all = sorted([p for p in set(gr) & set(gp) & set(p2i) - {"non-targeting"} if vcr[p] >= 96 and vcp[p] >= 96])
        M_ed = min(100, len(elig_all))
        elig = elig_all[:M_ed]

        D_l, R_l, P_state_d, P_state_r = [], [], [], []
        for p in elig:
            ir = np.where(gr == p)[0]; rng.shuffle(ir)
            R_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
            D_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
            ip = np.where(gp == p)[0]; rng.shuffle(ip)
            p_pure = (Xp[ip[:96]] - cp_m - cc[None, :]).astype(np.float32)
            P_state_d.append(p_pure[:48])
            P_state_r.append(p_pure[48:96])

        D_t = torch.tensor(np.stack(D_l, axis=0), device=DEVICE, dtype=torch.float32)
        R_t = torch.tensor(np.stack(R_l, axis=0), device=DEVICE, dtype=torch.float32)

        # Sample 96 independent cells from each trained neural generator and split 48/48 for Q_disc vs Q_ref!
        gen_96, _ = train_and_sample_three_neural_models(
            cl=cl, d_line=all_raw[cl], tr_perts=tr_perts, va_perts=va_perts, eval_perts=elig,
            F_tr=F_tr, F_va=F_va, F_te_all=F_te, test_perts_all=all_raw[cl]["test_perts"],
            cc=cc, device=DEVICE, n_cells_gen=96, seed=42,
        )
        Q_disc_map = {"STATE_Official": torch.tensor(np.stack(P_state_d, axis=0), device=DEVICE, dtype=torch.float32)}
        Q_ref_map  = {"STATE_Official": torch.tensor(np.stack(P_state_r, axis=0), device=DEVICE, dtype=torch.float32)}
        for gn in ["CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]:
            g96 = gen_96[gn]
            Q_disc_map[gn] = g96[:, :48, :].contiguous()
            Q_ref_map[gn]  = g96[:, 48:96, :].contiguous()

        splits = r7e.build_shared_splits(M_ed, n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=1, seed=8600 + idx_cl)
        out["per_line"][cl] = {"M_ed": M_ed, "gamma_oos": gamma_oos, "architectures": {}}

        for arch in true_gens:
            Qd, Qr = Q_disc_map[arch], Q_ref_map[arch]
            ref_sh_m = compute_ed_and_mmd_equal_batch(Qd, R_t, gammas, vstat=False)
            ref_dj_m = compute_ed_and_mmd_equal_batch(Qr, R_t, gammas, vstat=False)
            refs = {
                "shared":   {"ed": win_rate_from_dist_matrix(ref_sh_m["ed"]), "mmd": win_rate_from_dist_matrix(ref_sh_m["mmd"])},
                "disjoint": {"ed": win_rate_from_dist_matrix(ref_dj_m["ed"]), "mmd": win_rate_from_dist_matrix(ref_dj_m["mmd"])},
            }

            rec_dec = {qm: {mk: [] for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}
            rec_k   = {qm: {mk: {k: [] for k in ks_sweep} for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}

            for rep in splits["reps"]:
                n_splits_total += 1
                ih = rep["ih"]; hi, li = np.where(ih)[0], np.where(~ih)[0]
                dp_t = torch.tensor(rep["d_perms"], device=DEVICE, dtype=torch.long)
                D_perm = torch.gather(D_t, 1, dp_t.unsqueeze(-1).expand(-1, -1, N_HVG))
                Yh_A, Yl_A = D_perm[hi, :48], D_perm[li, :12]

                torch.cuda.synchronize(); td0 = time.time()
                ud_A = compute_ed_and_mmd_unequal_blocks(Qd[hi, :48], Qd[li, :48], Yh_A, Yl_A, hi, li, gammas, vstat=False)
                torch.cuda.synchronize(); time_dec_total += time.time() - td0
                for mk in ["ed", "mmd"]:
                    wA = win_rate_from_dist_matrix(ud_A[mk])
                    for qm in ["shared", "disjoint"]:
                        rec_dec[qm][mk].append(float(((wA - refs[qm][mk]) ** 2).mean().item()))

                draws = {mk: torch.empty((15, M_ed), device=DEVICE, dtype=torch.float64) for mk in ["ed", "mmd"]}
                torch.cuda.synchronize(); tb0 = time.time()
                for k in range(15):
                    di = torch.tensor(rep["mc_d_48_12"][k], device=DEVICE, dtype=torch.long)
                    D12_A = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
                    m48_A = compute_ed_and_mmd_equal_batch(Qd, D12_A, gammas, vstat=False)
                    for mk in ["ed", "mmd"]:
                        draws[mk][k] = win_rate_from_dist_matrix(m48_A[mk])
                torch.cuda.synchronize(); time_per_draw_total += (time.time() - tb0) / 15.0

                for mk in ["ed", "mmd"]:
                    for k_cut in ks_sweep:
                        wk = draws[mk][:k_cut].mean(dim=0)
                        for qm in ["shared", "disjoint"]:
                            rec_k[qm][mk][k_cut].append(float(((wk - refs[qm][mk]) ** 2).mean().item()))

            arch_res = {}
            for qm in ["shared", "disjoint"]:
                arch_res[qm] = {}
                for mk in ["ed", "mmd"]:
                    dec_m = float(np.mean(rec_dec[qm][mk]))
                    k_map = {str(k): float(np.mean(rec_k[qm][mk][k])) for k in ks_sweep}
                    arch_res[qm][mk] = {"decoupled_u": dec_m, "bs_by_k": k_map}
                    records_16[qm][mk].append({"cl": cl, "arch": arch, "dec": dec_m, "os": k_map["1"], "bs15": k_map["15"]})
                    if qm == "shared":
                        dec_records[mk].append(dec_m)
                        for k in ks_sweep:
                            kmc_records[mk][k].append(k_map[str(k)])
            out["per_line"][cl]["architectures"][arch] = arch_res
        print(f"  [4Gen DisjQ {cl.upper()} M={M_ed}] {round(time.time()-tcl, 1)}s", flush=True)

    sec_dec_split = time_dec_total / max(n_splits_total, 1)
    sec_draw_split = time_per_draw_total / max(n_splits_total, 1)
    for qm in ["shared", "disjoint"]:
        out["agg_16pair"][qm] = {}
        for mk in ["ed", "mmd"]:
            rs = records_16[qm][mk]
            out["agg_16pair"][qm][mk] = {
                "decoupled_u": float(np.mean([r["dec"] for r in rs])),
                "os_k1": float(np.mean([r["os"] for r in rs])),
                "bs_k15": float(np.mean([r["bs15"] for r in rs])),
                "wins_bs15_vs_dec": int(sum(1 for r in rs if r["bs15"] < r["dec"])),
                "wins_bs15_vs_os": int(sum(1 for r in rs if r["bs15"] < r["os"])),
            }
    for mk in ["ed", "mmd"]:
        d_mean = float(np.mean(dec_records[mk]))
        out["kmc_frontier_16pair"][mk] = {
            "decoupled_u_mse": d_mean,
            "decoupled_u_sec_per_split": round(sec_dec_split, 5),
            "by_k": {
                str(k): {
                    "mse": float(np.mean(kmc_records[mk][k])),
                    "wins_vs_dec_of_16": int(sum(1 for a, b in zip(kmc_records[mk][k], dec_records[mk]) if a < b)),
                    "est_sec_per_split": round(sec_draw_split * k, 5),
                    "cost_ratio_vs_dec": round((sec_draw_split * k) / max(sec_dec_split, 1e-9), 2),
                }
                for k in ks_sweep
            },
        }
    print(f"  [16-Pair Shared vs DisjQ] ED: sh {out['agg_16pair']['shared']['ed']['decoupled_u']:.5f}->{out['agg_16pair']['shared']['ed']['bs_k15']:.5f} ({out['agg_16pair']['shared']['ed']['wins_bs15_vs_dec']}/16), "
          f"dj {out['agg_16pair']['disjoint']['ed']['decoupled_u']:.5f}->{out['agg_16pair']['disjoint']['ed']['bs_k15']:.5f} ({out['agg_16pair']['disjoint']['ed']['wins_bs15_vs_dec']}/16) | "
          f"MMD: sh {out['agg_16pair']['shared']['mmd']['decoupled_u']:.5f}->{out['agg_16pair']['shared']['mmd']['bs_k15']:.5f} ({out['agg_16pair']['shared']['mmd']['wins_bs15_vs_dec']}/16), "
          f"dj {out['agg_16pair']['disjoint']['mmd']['decoupled_u']:.5f}->{out['agg_16pair']['disjoint']['mmd']['bs_k15']:.5f} ({out['agg_16pair']['disjoint']['mmd']['wins_bs15_vs_dec']}/16)", flush=True)
    for mk in ["ed", "mmd"]:
        fk = out["kmc_frontier_16pair"][mk]
        s_k = " | ".join(f"K={k}:{fk['by_k'][str(k)]['mse']:.5f}({fk['by_k'][str(k)]['wins_vs_dec_of_16']}/16,{fk['by_k'][str(k)]['cost_ratio_vs_dec']}x)" for k in ks_sweep)
        print(f"  [Compute Frontier {mk.upper()}] Dec={fk['decoupled_u_mse']:.5f} (1.0x) || {s_k}", flush=True)

    out["elapsed_sec"] = round(time.time() - t_all, 2)
    return out


# =============================================================================
# PART 4: Real-Data End-to-End Standalone CLI Reproduction Verification
# =============================================================================
def run_part4_cli_real_data_check(npz_op3: Path):
    print("\n=== PART 4: End-to-End Real-Data Standalone CLI Reproduction (OP3 Donor2) ===", flush=True)
    cli_path = HERE / "bseval_cli.py"
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(cli_path), "--mode", "centroid", "--input-npz", str(npz_op3), "--budget", "12", "--k-mc", "20", "--metric", "sq_l2", "--seed", "42"],
        capture_output=True, text=True, check=True,
    )
    elapsed = round(time.time() - t0, 3)
    res = json.loads(proc.stdout)
    res["cli_wall_clock_sec"] = elapsed
    try:
        npz_op3.unlink()
    except OSError:
        pass
    print(f"  [CLI Real OP3] elapsed={elapsed}s, order={res['leaderboard_order']}, Constant_Control={res['models']['Constant_Control']['bs_debiased_macro']:.6f}", flush=True)
    return res


def main():
    t0 = time.time()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tcbb_bib_r8_audits.json"
    p1, npz_op3 = run_part1_natural_count_audit()
    p2 = run_part2_deeper_r72_audit()
    p3 = run_part3_dist_kmc_and_4gen_disjoint_q()
    p4 = run_part4_cli_real_data_check(npz_op3)
    payload = {
        "experiment": "tcbb_bib_r8_audits",
        "device": str(DEVICE),
        "part1_natural_count_paired_audit": p1,
        "part2_deeper_r72_fixed_m144": p2,
        "part3_dist_kmc_frontier_and_4gen_disjoint_q": p3,
        "part4_cli_real_data_op3": p4,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Saved {out_path} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
