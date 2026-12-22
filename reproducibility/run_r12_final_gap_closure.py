#!/usr/bin/env python3
"""
TCBB R12 & BiB R6 Final Gap-Closure GPU & Statistical Audit Suite -> tcbb_bib_r12_gap_closure.json
Closes all verified R11 TCBB & R5 BiB blind-review gaps with exact matched hardware/seeds/data:
  Part 1 (Gap 1): Stage-2 RPE1 joint-rule b*=32 (M>=64=190, 98.0% overall, 95.1% CEGv2) paired audit
                  alongside b=48 (overall-only, M>=96=103, 66.7% CEGv2) sensitivity row.
  Part 2 (Gap 2): Same-cohort 16-pair Shared-Q vs Disjoint-Q cloud K_MC frontier WITH K=4 measured
                  directly on identical targets/bandwidths/seeds/GPU (plus direct timed K=4 wall-clock).
  Part 3 (Gap 3): OP3 exact unbalanced ANOVA donor ICC audit (both donor-centered & global-DMSO),
                  explicitly separating mean-of-per-drug-ICCs vs ratio-of-means, verifying exact
                  max |ICC_hm - ICC_n0| bounds (0.00231 donor-centered vs 0.00378 global-DMSO),
                  and exporting exact hand-verifiable single-drug numerical rows.
  Part 4 (Gap 4): Natural-count Raw-Deb vs BS-Deb on all 3 canonical Srivatsan20 lines (A549, K562,
                  MCF7; b=12 & b=24 vs disjoint R36), expanding natural-count external coverage 3/3 -> 6/6.
  Part 5 (Gap 4): Complete 16-row (4 lines x 4 real models) 7-block GEM-lane-isolated 4-step DEG
                  breakdown with per-fold control cell counts, Shared-Ctrl CF RMSE, and target-level
                  paired incremental deltas + 95% CIs (Naive -> Split-J -> Shared-Ctrl CF -> Full CF).
  Part 6 (Gap 4): Numerical parity audit between native bseval_cli.py log-stabilized Sinkhorn and
                  GeomLoss SamplesLoss("sinkhorn", p=2, blur=..., debias=True) on real K562 clouds.
  Part 7 (Gap 4): Exact 3-term finite-T synthetic MSE closure (ddof=0 centered Cov, 2*bias_product,
                  and uncentered oracle-error cross-moment) to <1e-15.
"""
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.sparse import issparse
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
for p in [
    str(HERE),
    os.environ.get("BS_EVAL_CODE_155", ""),
    os.environ.get("BS_EVAL_CODE_157", ""),
    os.environ.get("BS_EVAL_CODE_161", ""),
    os.environ.get("BS_EVAL_GEOMLOSS_DIR", ""),
]:
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import geomloss  # noqa: E402
import bseval_cli  # noqa: E402
import run_tcbb_factorial_upgrade as base  # noqa: E402
import run_tcbb_r6_bio_and_audits as r6mod  # noqa: E402
import run_r10_comprehensive_audits as r10mod  # noqa: E402
import reb7_ot_eval as r7e  # noqa: E402
from reb7_kernels import compute_ed_and_mmd_equal_batch, compute_ed_and_mmd_unequal_blocks  # noqa: E402
from bs_eval_methods import win_rate_from_dist_matrix  # noqa: E402
from reb7_neural_models import (  # noqa: E402
    load_raw_line_for_training,
    build_leakage_free_features,
    train_and_sample_three_neural_models,
)

DEVICE = base.DEVICE
N_HVG = 2000
ACT4_DEG = ["STATE_Official", "CrossLine_Ridge", "CPA_Disentangled_AE", "Energy_SetNN"]
ACT6_KEYS = [
    "STATE_Official",
    "CrossLine_Mean",
    "CrossLine_Ridge",
    "CrossLine_MLP",
    "CPA_Disentangled_AE",
    "Energy_SetNN",
]


def _paired_boot_ci(diff_arr: np.ndarray, seed: int = 202712, n_boot: int = 2000):
    arr = np.asarray(diff_arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), [float(lo), float(hi)]


def part1_rpe1_b32_vs_b48():
    print("\n=== PART 1: Stage-2 RPE1 Joint-Rule b*=32 (M>=64=190) vs Overall-Only b=48 ===", flush=True)
    t0 = time.time()
    ceg = set(pd.read_csv(base.CEG_PATH, sep="\t").iloc[:, 0].astype(str).tolist())
    ar = ad.read_h5ad(f"{base.STATE_DIR}/rpe1/adata_real.h5ad")
    ap = ad.read_h5ad(f"{base.STATE_DIR}/rpe1/adata_pred.h5ad")
    Xr = r10mod._dense_log1p(ar.X)
    Xp = r10mod._dense_log1p(ap.X)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    ind = np.load(f"{base.PRED_DIR}/rpe1_independent_preds.npz", allow_pickle=True)
    p2i = {str(p): i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)
    p2r = pd.Series(np.arange(len(gr))).groupby(gr).indices
    p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices

    all_perts = sorted([p for p in p2i if p in p2r and p in p2p])
    counts = {p: len(p2r[p]) for p in all_perts}
    ceg_all = [p for p in all_perts if p in ceg]
    M_all = len(all_perts)
    M_test = 421  # verified from tcbb_r6_bio_and_audits.json

    out = {"M_all": M_all, "M_test": M_test, "n_ceg": len(ceg_all), "by_b": {}}

    for b_star in [32, 48]:
        # Exact same RNG initialization as R10 Part 4 for rpe1 (idx_cl=1 -> seed 4401)
        rng = np.random.default_rng(4401)
        cr = np.where(gr == "non-targeting")[0]
        rng.shuffle(cr)
        cd_m = Xr[cr[: len(cr) // 2]].mean(axis=0)
        cr_m = Xr[cr[len(cr) // 2 :]].mean(axis=0)
        cp_m = Xp[gp == "non-targeting"].mean(axis=0)

        m_b = sum(counts[p] >= b_star for p in all_perts)
        elig_star = [p for p in all_perts if counts[p] >= 2 * b_star]
        M_star = len(elig_star)
        ret_b = 100.0 * m_b / M_all
        ret_2b = 100.0 * M_star / M_all
        ret_ceg = 100.0 * sum(counts[p] >= b_star for p in ceg_all) / max(len(ceg_all), 1)
        ii = [p2i[p] for p in elig_star]
        q_map = {
            "STATE_Official": torch.tensor(
                np.stack([Xp[p2p[p]].mean(axis=0) - cp_m - cc for p in elig_star], axis=0),
                device=DEVICE,
                dtype=torch.float32,
            ),
            **{
                m: torch.tensor(ind[m][ii].astype(np.float32) - cc[None, :], device=DEVICE, dtype=torch.float32)
                for m in ACT6_KEYS
                if m != "STATE_Official"
            },
        }
        raw_mses, rdeb_mses, bsp_mses, bsd_mses = [], [], [], []
        raw_revs, rdeb_revs, bsp_revs, bsd_revs = [], [], [], []
        delta_obs_list = []
        t_b = time.perf_counter()
        for _ in range(20):
            D_l, R_l = [], []
            for p in elig_star:
                perm = rng.permutation(p2r[p])
                R_l.append(torch.tensor(Xr[perm[:b_star]] - cr_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
                D_l.append(torch.tensor(Xr[perm[b_star:]] - cd_m[None, :] - cc[None, :], device=DEVICE, dtype=torch.float32))
            Gr = torch.stack([x.mean(dim=0) for x in R_l], dim=0).to(torch.float64)
            ref_s = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gr, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            Gd = torch.stack([x.mean(dim=0) for x in D_l], dim=0).to(torch.float64)
            Vd = torch.tensor(
                [float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(x.shape[0])) for x in D_l],
                device=DEVICE,
                dtype=torch.float64,
            )
            w_raw = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gd, "sq_l2").cpu().numpy() for m in ACT6_KEYS}
            w_rdeb = {m: base.pairwise_win_rate_ext_f64(q_map[m], Gd, "sq_l2_var_sub", var_diag=Vd).cpu().numpy() for m in ACT6_KEYS}
            acc_p = {m: np.zeros(M_star) for m in ACT6_KEYS}
            acc_d = {m: np.zeros(M_star) for m in ACT6_KEYS}
            for _k in range(20):
                sub = [x[rng.choice(x.shape[0], b_star, replace=False)] for x in D_l]
                Gk = torch.stack([x.mean(dim=0) for x in sub], dim=0).to(torch.float64)
                Vk = torch.tensor(
                    [float(x.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_star)) for x in sub],
                    device=DEVICE,
                    dtype=torch.float64,
                )
                for m in ACT6_KEYS:
                    acc_p[m] += base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2").cpu().numpy() / 20.0
                    acc_d[m] += base.pairwise_win_rate_ext_f64(q_map[m], Gk, "sq_l2_var_sub", var_diag=Vk).cpu().numpy() / 20.0

            def _mr(wm):
                ms = float(np.mean([float(((wm[m] - ref_s[m]) ** 2).mean()) for m in ACT6_KEYS]))
                sv = np.array([wm[m].mean() for m in ACT6_KEYS])
                rv = np.array([ref_s[m].mean() for m in ACT6_KEYS])
                rv_c = sum(
                    1
                    for i in range(6)
                    for j in range(i + 1, 6)
                    if abs(rv[i] - rv[j]) > 1e-12 and (rv[i] - rv[j]) * (sv[i] - sv[j]) < 0.0
                )
                return ms, rv_c

            m1, r1 = _mr(w_raw); raw_mses.append(m1); raw_revs.append(r1)
            m2, r2 = _mr(w_rdeb); rdeb_mses.append(m2); rdeb_revs.append(r2)
            m3, r3 = _mr(acc_p); bsp_mses.append(m3); bsp_revs.append(r3)
            m4, r4 = _mr(acc_d); bsd_mses.append(m4); bsd_revs.append(r4)
            delta_obs_list.append(float(acc_d["CrossLine_Mean"].mean() - acc_d["STATE_Official"].mean()))
        el_b = time.perf_counter() - t_b

        d_obs = float(np.mean(delta_obs_list))
        p_obs = float(M_star) / float(M_all)
        p_pair = float(M_star * (M_star - 1)) / float(M_all * (M_all - 1))
        dcrit_mag = (p_obs / (1.0 - p_obs)) * abs(d_obs)
        dcrit_pair = (p_pair / (1.0 - p_pair)) * abs(d_obs)

        p_obs_test = float(M_star) / float(M_test)
        p_pair_test = float(M_star * (M_star - 1)) / float(M_test * (M_test - 1))
        dcrit_mag_test = (p_obs_test / (1.0 - p_obs_test)) * abs(d_obs)
        dcrit_pair_test = (p_pair_test / (1.0 - p_pair_test)) * abs(d_obs)

        out["by_b"][f"b{b_star}"] = {
            "b": b_star,
            "rule": "joint_overall_ge70_and_cegv2_ge70" if b_star == 32 else "overall_only_ge70_sensitivity",
            "M_ge_b": m_b,
            "ret_ge_b_pct": round(ret_b, 2),
            "ceg_ret_pct": round(ret_ceg, 2),
            "M_ge_2b": M_star,
            "ret_ge_2b_pct": round(ret_2b, 2),
            "raw_mse": round(float(np.mean(raw_mses)), 5),
            "raw_rev": round(float(np.mean(raw_revs)), 3),
            "raw_deb_mse": round(float(np.mean(rdeb_mses)), 5),
            "raw_deb_rev": round(float(np.mean(rdeb_revs)), 3),
            "bs_plug_mse": round(float(np.mean(bsp_mses)), 5),
            "bs_plug_rev": round(float(np.mean(bsp_revs)), 3),
            "bs_deb_mse": round(float(np.mean(bsd_mses)), 5),
            "bs_deb_rev": round(float(np.mean(bsd_revs)), 3),
            "mse_vs_raw_deb_pct": round(
                100.0 * (float(np.mean(bsd_mses)) - float(np.mean(rdeb_mses))) / float(np.mean(rdeb_mses)), 2
            ),
            "crossline_minus_state_obs": round(d_obs, 4),
            "p_obs_2b_Mall": round(p_obs, 4),
            "delta_crit_mag_Mall": round(dcrit_mag, 4),
            "p_pair_2b_Mall": round(p_pair, 4),
            "delta_crit_pair_Mall": round(dcrit_pair, 4),
            "p_obs_2b_Mtest": round(p_obs_test, 4),
            "delta_crit_mag_Mtest": round(dcrit_mag_test, 4),
            "p_pair_2b_Mtest": round(p_pair_test, 4),
            "delta_crit_pair_Mtest": round(dcrit_pair_test, 4),
            "elapsed_20rep_sec": round(el_b, 2),
        }
        rec = out["by_b"][f"b{b_star}"]
        print(
            f"  [RPE1 b={b_star}] M_ge_b={m_b} ({ret_b:.2f}%, CEG={ret_ceg:.2f}%) | M_ge_2b={M_star} ({ret_2b:.2f}%) | "
            f"RD={rec['raw_deb_mse']:.5f}({rec['raw_deb_rev']:.2f}) -> BS-D={rec['bs_deb_mse']:.5f}({rec['bs_deb_rev']:.2f}) "
            f"[{rec['mse_vs_raw_deb_pct']:+.2f}%] | d_obs={d_obs:+.4f} | dcrit_mag/pair(Mall)={dcrit_mag:.4f}/{dcrit_pair:.4f}",
            flush=True,
        )
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def part2_cloud_kmc_with_k4():
    print("\n=== PART 2: Same-Cohort 16-Pair Cloud K_MC Frontier WITH K=4 (Shared-Q & Disjoint-Q) ===", flush=True)
    t_all = time.time()
    with open(base.ALIGN_PATH) as f:
        align_info = json.load(f)

    all_raw = {
        cl: load_raw_line_for_training(cl, align_info, base.RAW_DIR, base.TOML_DIR, base.STATE_DIR, DEVICE, seed=42)
        for cl in base.CELL_LINES
    }
    true_gens = ["STATE_Official", "CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]
    ks_sweep = [1, 2, 3, 4, 5, 10, 15]
    out = {"per_line": {}, "kmc_frontier_16pair": {"shared": {}, "disjoint": {}}, "timing": {}}

    kmc_records = {qm: {mk: {k: [] for k in ks_sweep} for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}
    dec_records = {qm: {mk: [] for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}
    pair_meta = []

    dec_times = []
    draw_times = []
    direct_k4_times = []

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
        c_bw = cr[:150]
        c_rem = cr[150:]
        c_d, c_r = c_rem[: len(c_rem) // 2], c_rem[len(c_rem) // 2 :]
        cd_m, cr_m, cp_m = Xr[c_d].mean(axis=0), Xr[c_r].mean(axis=0), Xp[cp].mean(axis=0)

        bw_t = torch.tensor(Xr[c_bw], device=DEVICE, dtype=torch.float64)
        d2_bw = torch.cdist(bw_t, bw_t, p=2.0).pow(2)
        med_d2 = max(
            float(torch.median(d2_bw[torch.triu(torch.ones_like(d2_bw, dtype=torch.bool), diagonal=1)]).item()),
            1e-6,
        )
        gamma_oos = float(1.0 / med_d2)
        gammas = {"mmd": gamma_oos}

        vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
        elig_all = sorted([p for p in set(gr) & set(gp) & set(p2i) - {"non-targeting"} if vcr[p] >= 96 and vcp[p] >= 96])
        M_ed = min(100, len(elig_all))
        elig = elig_all[:M_ed]

        D_l, R_l, P_state_d, P_state_r = [], [], [], []
        for p in elig:
            ir = np.where(gr == p)[0]
            rng.shuffle(ir)
            R_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
            D_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
            ip = np.where(gp == p)[0]
            rng.shuffle(ip)
            p_pure = (Xp[ip[:96]] - cp_m - cc[None, :]).astype(np.float32)
            P_state_d.append(p_pure[:48])
            P_state_r.append(p_pure[48:96])

        D_t = torch.tensor(np.stack(D_l, axis=0), device=DEVICE, dtype=torch.float32)
        R_t = torch.tensor(np.stack(R_l, axis=0), device=DEVICE, dtype=torch.float32)

        gen_96, _ = train_and_sample_three_neural_models(
            cl=cl,
            d_line=all_raw[cl],
            tr_perts=tr_perts,
            va_perts=va_perts,
            eval_perts=elig,
            F_tr=F_tr,
            F_va=F_va,
            F_te_all=F_te,
            test_perts_all=all_raw[cl]["test_perts"],
            cc=cc,
            device=DEVICE,
            n_cells_gen=96,
            seed=42,
        )
        Q_disc_map = {"STATE_Official": torch.tensor(np.stack(P_state_d, axis=0), device=DEVICE, dtype=torch.float32)}
        Q_ref_map = {"STATE_Official": torch.tensor(np.stack(P_state_r, axis=0), device=DEVICE, dtype=torch.float32)}
        for gn in ["CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]:
            g96 = gen_96[gn]
            Q_disc_map[gn] = g96[:, :48, :].contiguous()
            Q_ref_map[gn] = g96[:, 48:96, :].contiguous()

        splits = r7e.build_shared_splits(M_ed, n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=1, seed=8600 + idx_cl)
        out["per_line"][cl] = {"M_ed": M_ed, "gamma_oos": gamma_oos, "architectures": {}}

        for arch in true_gens:
            pair_meta.append((cl, arch))
            Qd, Qr = Q_disc_map[arch], Q_ref_map[arch]
            ref_sh_m = compute_ed_and_mmd_equal_batch(Qd, R_t, gammas, vstat=False)
            ref_dj_m = compute_ed_and_mmd_equal_batch(Qr, R_t, gammas, vstat=False)
            refs = {
                "shared": {"ed": win_rate_from_dist_matrix(ref_sh_m["ed"]), "mmd": win_rate_from_dist_matrix(ref_sh_m["mmd"])},
                "disjoint": {"ed": win_rate_from_dist_matrix(ref_dj_m["ed"]), "mmd": win_rate_from_dist_matrix(ref_dj_m["mmd"])},
            }

            rec_dec = {qm: {mk: [] for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}
            rec_k = {qm: {mk: {k: [] for k in ks_sweep} for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]}

            for rep in splits["reps"]:
                ih = rep["ih"]
                hi, li = np.where(ih)[0], np.where(~ih)[0]
                dp_t = torch.tensor(rep["d_perms"], device=DEVICE, dtype=torch.long)
                D_perm = torch.gather(D_t, 1, dp_t.unsqueeze(-1).expand(-1, -1, N_HVG))
                Yh_A, Yl_A = D_perm[hi, :48], D_perm[li, :12]

                torch.cuda.synchronize()
                td0 = time.perf_counter()
                ud_A = compute_ed_and_mmd_unequal_blocks(Qd[hi, :48], Qd[li, :48], Yh_A, Yl_A, hi, li, gammas, vstat=False)
                torch.cuda.synchronize()
                dec_times.append(time.perf_counter() - td0)
                for mk in ["ed", "mmd"]:
                    wA = win_rate_from_dist_matrix(ud_A[mk])
                    for qm in ["shared", "disjoint"]:
                        rec_dec[qm][mk].append(float(((wA - refs[qm][mk]) ** 2).mean().item()))

                draws = {mk: torch.empty((15, M_ed), device=DEVICE, dtype=torch.float64) for mk in ["ed", "mmd"]}
                torch.cuda.synchronize()
                tb0 = time.perf_counter()
                t_k4_end = None
                for k in range(15):
                    di = torch.tensor(rep["mc_d_48_12"][k], device=DEVICE, dtype=torch.long)
                    D12_A = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
                    m48_A = compute_ed_and_mmd_equal_batch(Qd, D12_A, gammas, vstat=False)
                    for mk in ["ed", "mmd"]:
                        draws[mk][k] = win_rate_from_dist_matrix(m48_A[mk])
                    if k == 3:
                        torch.cuda.synchronize()
                        t_k4_end = time.perf_counter() - tb0
                torch.cuda.synchronize()
                t15 = time.perf_counter() - tb0
                draw_times.append(t15 / 15.0)
                direct_k4_times.append(t_k4_end)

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
                    dec_records[qm][mk].append(dec_m)
                    for k in ks_sweep:
                        kmc_records[qm][mk][k].append(k_map[str(k)])
            out["per_line"][cl]["architectures"][arch] = arch_res
        print(f"  [K=4 Cloud {cl.upper()} M={M_ed}] {round(time.time()-tcl, 1)}s", flush=True)

    sec_dec_mean = float(np.mean(dec_times))
    sec_draw_mean = float(np.mean(draw_times))
    sec_k4_direct_mean = float(np.mean(direct_k4_times))
    out["timing"] = {
        "n_splits_total": len(dec_times),
        "decoupled_u_sec_mean": round(sec_dec_mean, 5),
        "decoupled_u_sec_median": round(float(np.median(dec_times)), 5),
        "per_draw_sec_mean": round(sec_draw_mean, 5),
        "direct_k4_sec_mean": round(sec_k4_direct_mean, 5),
        "direct_k4_sec_median": round(float(np.median(direct_k4_times)), 5),
        "direct_k4_cost_ratio_vs_dec": round(sec_k4_direct_mean / max(sec_dec_mean, 1e-9), 2),
        "linear_k4_cost_ratio_vs_dec": round((4.0 * sec_draw_mean) / max(sec_dec_mean, 1e-9), 2),
        "per_draw_cost_ratio": round(sec_draw_mean / max(sec_dec_mean, 1e-9), 3),
    }

    for qm in ["shared", "disjoint"]:
        for mk in ["ed", "mmd"]:
            d_arr = np.array(dec_records[qm][mk], dtype=np.float64)
            d_mean = float(d_arr.mean())
            by_k = {}
            for k in ks_sweep:
                k_arr = np.array(kmc_records[qm][mk][k], dtype=np.float64)
                diffs = k_arr - d_arr
                lolo_neg = sum(
                    1 for cl_out in base.CELL_LINES if float(np.mean([diffs[i] for i, (c, _) in enumerate(pair_meta) if c != cl_out])) < 0.0
                )
                loao_neg = sum(
                    1 for ar_out in true_gens if float(np.mean([diffs[i] for i, (_, a) in enumerate(pair_meta) if a != ar_out])) < 0.0
                )
                by_k[str(k)] = {
                    "mse": round(float(k_arr.mean()), 6),
                    "diff_vs_dec": round(float(diffs.mean()), 6),
                    "rel_pct_vs_dec": round(100.0 * float(diffs.mean()) / d_mean, 2),
                    "wins_vs_dec_of_16": int(np.sum(k_arr < d_arr)),
                    "lolo_neg_of_4": int(lolo_neg),
                    "loao_neg_of_4": int(loao_neg),
                    "est_sec_per_split": round(sec_draw_mean * k, 5),
                    "cost_ratio_vs_dec": round((sec_draw_mean * k) / max(sec_dec_mean, 1e-9), 2),
                }
            out["kmc_frontier_16pair"][qm][mk] = {
                "decoupled_u_mse": round(d_mean, 6),
                "by_k": by_k,
            }
            fk4 = by_k["4"]
            fk3 = by_k["3"]
            fk5 = by_k["5"]
            print(
                f"  [{qm:8s} {mk:3s}] Dec={d_mean:.5f} | K=3:{fk3['mse']:.5f}({fk3['wins_vs_dec_of_16']}/16,{fk3['cost_ratio_vs_dec']:.2f}x) | "
                f"K=4:{fk4['mse']:.5f}({fk4['wins_vs_dec_of_16']}/16,{fk4['cost_ratio_vs_dec']:.2f}x,LOLO={fk4['lolo_neg_of_4']}/4,LOAO={fk4['loao_neg_of_4']}/4) | "
                f"K=5:{fk5['mse']:.5f}({fk5['wins_vs_dec_of_16']}/16,{fk5['cost_ratio_vs_dec']:.2f}x)",
                flush=True,
            )
    print(f"  [Timing] {out['timing']}", flush=True)
    out["elapsed_sec"] = round(time.time() - t_all, 2)
    return out


def part3_op3_anova_icc_reconstructability():
    print("\n=== PART 3: OP3 Exact Unbalanced ANOVA ICC (Donor-Centered vs Global-DMSO + Single-Drug Rows) ===", flush=True)
    t0 = time.time()
    op3 = ad.read_h5ad(f"{base.PB_DIR}/op3_processed.h5ad")
    obs = op3.obs.copy()
    X_all_csr = r10mod._sparse_log1p_cp10k(op3.X)
    donors = ["Donor 1", "Donor 2", "Donor 3"]
    out = {"donor_centered": {}, "global_dmso": {}, "single_drug_examples": {}, "max_diff_summary": {}}

    for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]:
        cmask = obs["cell_type"].astype(str).values == ct
        X_ct_csr = X_all_csr[cmask]
        obs_ct = obs.iloc[np.where(cmask)[0]]
        is_dmso = obs_ct["sm_name"].astype(str).values == "Dimethyl Sulfoxide"
        gv = r10mod._sparse_col_var(X_ct_csr[is_dmso])
        hvg = np.argsort(-gv)[:N_HVG]
        X_h = X_ct_csr[:, hvg].toarray().astype(np.float32) if issparse(X_ct_csr) else np.asarray(X_ct_csr[:, hvg], dtype=np.float32)
        d_col = obs_ct["donor_id"].astype(str).values
        s_col = obs_ct["sm_name"].astype(str).values

        global_dmso = X_h[is_dmso].mean(axis=0)
        donor_dmso = {dn: X_h[is_dmso & (d_col == dn)].mean(axis=0) for dn in donors}
        drugs = sorted([d for d in np.unique(s_col) if d != "Dimethyl Sulfoxide"])

        for mode_name, center_fn in [
            ("donor_centered", lambda dn: donor_dmso[dn]),
            ("global_dmso", lambda dn: global_dmso),
        ]:
            per_drug_rows = []
            for dr in drugs:
                dmask = s_col == dr
                pools = [X_h[dmask & (d_col == dn)] - center_fn(dn)[None, :] for dn in donors]
                if any(p.shape[0] < 6 for p in pools):
                    continue
                ms = np.array([p.shape[0] for p in pools], dtype=np.float64)
                C = 3
                N = float(ms.sum())
                means = np.vstack([p.mean(axis=0, dtype=np.float64) for p in pools])
                grand = np.sum(means * ms[:, None], axis=0) / N
                ss_b = float(np.sum(ms[:, None] * ((means - grand[None, :]) ** 2)))
                ss_w = float(sum(np.sum((p.astype(np.float64) - means[i][None, :]) ** 2) for i, p in enumerate(pools)))
                ms_b = ss_b / float(C - 1)
                ms_w = ss_w / float(N - C)
                n0 = (N - float(np.sum(ms ** 2)) / N) / float(C - 1)
                m_hm = float(C) / float(np.sum(1.0 / ms))
                sc_n0_u = (ms_b - ms_w) / n0
                sc_n0_t = max(sc_n0_u, 0.0)
                sc_hm_t = max((ms_b - ms_w) / m_hm, 0.0)
                icc_n0 = sc_n0_t / (sc_n0_t + ms_w)
                icc_hm = sc_hm_t / (sc_hm_t + ms_w)
                # Verify closed-form direct formula (MS_B - MS_W)/(MS_B + (n0 - 1)*MS_W) when MS_B >= MS_W
                if ms_b >= ms_w:
                    direct_n0 = (ms_b - ms_w) / (ms_b + (n0 - 1.0) * ms_w)
                    assert abs(direct_n0 - icc_n0) < 1e-12
                per_drug_rows.append({
                    "drug": dr,
                    "m_donors": [int(x) for x in ms],
                    "N": int(N),
                    "n0": round(n0, 4),
                    "m_hm": round(m_hm, 4),
                    "MS_B": round(ms_b, 4),
                    "MS_W": round(ms_w, 4),
                    "ICC_n0": round(icc_n0, 6),
                    "ICC_hm": round(icc_hm, 6),
                    "abs_diff": round(abs(icc_hm - icc_n0), 6),
                })

            arr_n0 = np.array([r["ICC_n0"] for r in per_drug_rows], dtype=np.float64)
            arr_hm = np.array([r["ICC_hm"] for r in per_drug_rows], dtype=np.float64)
            mean_msb = float(np.mean([r["MS_B"] for r in per_drug_rows]))
            mean_msw = float(np.mean([r["MS_W"] for r in per_drug_rows]))
            mean_n0 = float(np.mean([r["n0"] for r in per_drug_rows]))
            mean_hm = float(np.mean([r["m_hm"] for r in per_drug_rows]))
            ratio_of_means_n0 = (mean_msb - mean_msw) / (mean_msb + (mean_n0 - 1.0) * mean_msw)
            mean_of_iccs_n0 = float(arr_n0.mean())
            mean_of_iccs_hm = float(arr_hm.mean())
            diff_n0_hm = abs(mean_of_iccs_hm - mean_of_iccs_n0)

            out[mode_name][ct] = {
                "n_drugs_elig": len(per_drug_rows),
                "mean_MS_between": round(mean_msb, 4),
                "mean_MS_within": round(mean_msw, 4),
                "mean_n0": round(mean_n0, 2),
                "mean_m_hm": round(mean_hm, 2),
                "mean_of_per_drug_icc_n0": round(mean_of_iccs_n0, 6),
                "mean_of_per_drug_icc_hm": round(mean_of_iccs_hm, 6),
                "abs_diff_mean_n0_vs_hm": round(diff_n0_hm, 6),
                "ratio_of_means_icc_n0": round(float(ratio_of_means_n0), 6),
                "deff36_n0": round(1.0 + 35.0 * mean_of_iccs_n0, 4),
                "deff36_hm": round(1.0 + 35.0 * mean_of_iccs_hm, 4),
            }

            if ct in ("T cells", "Myeloid cells"):
                # Pick the exact median-ICC drug (and also a high-unbalance drug if informative) for hand verification
                order = np.argsort(arr_n0)
                med_row = per_drug_rows[int(order[len(order) // 2])]
                p75_row = per_drug_rows[int(order[(3 * len(order)) // 4])]
                out["single_drug_examples"][f"{mode_name}__{ct.replace(' ', '_')}"] = {
                    "median_icc_drug": med_row,
                    "p75_icc_drug": p75_row,
                }
                print(
                    f"  [OP3 {mode_name:14s} {ct:13s}] mean_of_ICC={mean_of_iccs_n0:.5f} (hm={mean_of_iccs_hm:.5f}, |diff|={diff_n0_hm:.5f}) "
                    f"vs ratio_of_means={ratio_of_means_n0:.5f} | ex drug={med_row['drug']} m={med_row['m_donors']} n0={med_row['n0']} "
                    f"MSB={med_row['MS_B']} MSW={med_row['MS_W']} ICC_n0={med_row['ICC_n0']} ICC_hm={med_row['ICC_hm']}",
                    flush=True,
                )

    for mode_name in ["donor_centered", "global_dmso"]:
        diffs = {ct: out[mode_name][ct]["abs_diff_mean_n0_vs_hm"] for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]}
        max_ct = max(diffs, key=diffs.get)
        out["max_diff_summary"][mode_name] = {"max_abs_diff": diffs[max_ct], "argmax_cell_type": max_ct, "by_cell_type": diffs}
    print(f"  [Max |ICC_hm - ICC_n0|] {out['max_diff_summary']}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def part4_srivatsan20_natural_count():
    print("\n=== PART 4: Srivatsan20 Natural-Count Raw-Deb vs BS-Deb (All 3 Canonical Lines -> 6/6 Coverage) ===", flush=True)
    t0 = time.time()
    ad_sr = ad.read_h5ad(f"{base.PB_DIR}/srivatsan20_highest_dose_processed.h5ad")
    obs_s = ad_sr.obs
    X_sr = r6mod._to_dense_f32(ad_sr.X)
    cl_col = obs_s["cell_type"].astype(str).values
    rep_col = obs_s["replicate"].astype(str).values
    pert_col = obs_s["perturbation"].astype(str).values
    pw_map = dict(zip(obs_s["perturbation"].astype(str).values, obs_s["pathway"].astype(str).values))
    del ad_sr

    sr_lines = ["a549", "k562", "mcf7"]
    sr_idx = {}
    for cl in sr_lines:
        for rp in ["rep1", "rep2"]:
            m = np.where((cl_col == cl) & (rep_col == rp))[0]
            g = pd.Series(m).groupby(pert_col[m]).indices
            sr_idx[(cl, rp)] = {k: m[v] for k, v in g.items()}
        m_all = np.where(cl_col == cl)[0]
        g_all = pd.Series(m_all).groupby(pert_col[m_all]).indices
        sr_idx[(cl, "all")] = {k: m_all[v] for k, v in g_all.items()}

    active_sr = [
        "SourceLine1_Transfer",
        "SourceLine2_Transfer",
        "CrossLine_Mean",
        "CrossLine_Shrink",
        "CrossLine_SVD20",
        "Pathway_Mean_Transfer",
    ]
    out = {"canonical_rep1_to_rep2": {}, "reverse_rep2_to_rep1": {}}

    for idx_l, cl in enumerate(sr_lines):
        src_lines = [l for l in sr_lines if l != cl]
        drugs_cl = sorted([
            p
            for p in set(sr_idx[(cl, "rep1")].keys()) & set(sr_idx[(cl, "rep2")].keys()) - {"control"}
            if len(sr_idx[(cl, "rep1")][p]) >= 36
            and len(sr_idx[(cl, "rep2")][p]) >= 36
            and all(p in sr_idx[(sl, "all")] and len(sr_idx[(sl, "all")][p]) >= 10 for sl in src_lines)
        ])
        M_s = len(drugs_cl)
        ctrl_src = np.concatenate([sr_idx[(sl, "all")]["control"] for sl in src_lines])
        hvg_s = np.argsort(X_sr[ctrl_src].var(axis=0))[-N_HVG:]
        hvg_s.sort()

        src_deltas = []
        for sl in src_lines:
            cm_sl = X_sr[sr_idx[(sl, "all")]["control"]][:, hvg_s].mean(axis=0)
            src_deltas.append(np.vstack([X_sr[sr_idx[(sl, "all")][p]][:, hvg_s].mean(axis=0) - cm_sl for p in drugs_cl]))
        Y_s1, Y_s2 = src_deltas[0], src_deltas[1]
        Y_mean = 0.5 * (Y_s1 + Y_s2)
        grand_m = Y_mean.mean(axis=0, keepdims=True)
        U_sv, S_sv, Vt_sv = np.linalg.svd(Y_mean - grand_m, full_matrices=False)
        k_sv = min(20, len(S_sv))
        Y_svd = (U_sv[:, :k_sv] * S_sv[:k_sv]) @ Vt_sv[:k_sv, :] + grand_m
        pws = [pw_map[p] for p in drugs_cl]
        Y_pw = np.zeros_like(Y_mean)
        for i_p, pw in enumerate(pws):
            same = [j for j, pw2 in enumerate(pws) if pw2 == pw and j != i_p]
            Y_pw[i_p] = Y_mean[same].mean(axis=0) if same else grand_m[0]

        preds_s = {
            "SourceLine1_Transfer": torch.tensor(Y_s1, device=DEVICE, dtype=torch.float32),
            "SourceLine2_Transfer": torch.tensor(Y_s2, device=DEVICE, dtype=torch.float32),
            "CrossLine_Mean": torch.tensor(Y_mean, device=DEVICE, dtype=torch.float32),
            "CrossLine_Shrink": torch.tensor(0.70 * Y_mean + 0.30 * grand_m, device=DEVICE, dtype=torch.float32),
            "CrossLine_SVD20": torch.tensor(Y_svd, device=DEVICE, dtype=torch.float32),
            "Pathway_Mean_Transfer": torch.tensor(Y_pw, device=DEVICE, dtype=torch.float32),
        }

        for dir_key, (r_disc, r_ref), s_off in [
            ("canonical_rep1_to_rep2", ("rep1", "rep2"), 0),
            ("reverse_rep2_to_rep1", ("rep2", "rep1"), 100),
        ]:
            cm_d = X_sr[sr_idx[(cl, r_disc)]["control"]][:, hvg_s].mean(axis=0)
            cm_r = X_sr[sr_idx[(cl, r_ref)]["control"]][:, hvg_s].mean(axis=0)
            D_cells = [torch.tensor(X_sr[sr_idx[(cl, r_disc)][p]][:, hvg_s] - cm_d, device=DEVICE, dtype=torch.float32) for p in drugs_cl]
            R_cells = [torch.tensor(X_sr[sr_idx[(cl, r_ref)][p]][:, hvg_s] - cm_r, device=DEVICE, dtype=torch.float32) for p in drugs_cl]
            res_b12 = r10mod._eval_natural_pool_on_disjoint_ref(
                preds_s, active_sr, D_cells, R_cells, b_eval=12, b_ref=36, K_mc=20, n_reps=10, seed=20280 + idx_l * 10 + s_off
            )
            res_b24 = r10mod._eval_natural_pool_on_disjoint_ref(
                preds_s, active_sr, D_cells, R_cells, b_eval=24, b_ref=36, K_mc=20, n_reps=10, seed=20285 + idx_l * 10 + s_off
            )
            out[dir_key][cl] = {
                "direction": f"{cl}_{r_disc}->{r_ref}",
                "M": M_s,
                "natural_b12_vs_R36": res_b12,
                "natural_b24_vs_R36": res_b24,
            }
            print(
                f"  [Sriv20 Nat {cl.upper()} {r_disc}->{r_ref} M={M_s} n={res_b12['count_stats_D']['min']}..{res_b12['count_stats_D']['max']}] "
                f"b=12: RD={res_b12['raw_debiased']['mse']:.5f} -> BSD={res_b12['bs_debiased']['mse']:.5f} ({res_b12['bs_vs_raw_deb_mse_pct']:+.2f}%) | "
                f"b=24: RD={res_b24['raw_debiased']['mse']:.5f} -> BSD={res_b24['bs_debiased']['mse']:.5f} ({res_b24['bs_vs_raw_deb_mse_pct']:+.2f}%)",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def part5_deg_16row_incremental_cis():
    print("\n=== PART 5: 16-Row Lane-Isolated DEG Incremental Paired Deltas, CIs & Control Pool Sizes ===", flush=True)
    t0 = time.time()
    align = json.loads(Path(base.ALIGN_PATH).read_text(encoding="utf-8"))
    out = {"per_line": {}, "pooled_16pair": {}}
    all_rows = []
    pooled_deltas = {"split_minus_naive": [], "shared_minus_split": [], "full_minus_shared": [], "full_minus_split": []}
    pooled_rmse_deltas = {"shared_minus_split": [], "full_minus_shared": [], "full_minus_split": []}

    for idx_cl, cl in enumerate(["k562", "rpe1", "hepg2", "jurkat"]):
        rng = np.random.default_rng(7700 + idx_cl)
        ar = ad.read_h5ad(f"{base.RAW_DIR}/{cl}.h5ad")
        info = align["per_cell_line"][cl]
        raw_gene_idx = np.array(info["raw_col_indices"], dtype=int)
        X_csr_raw = r10mod._sparse_log1p_cp10k(ar.X)
        X_raw = X_csr_raw[:, raw_gene_idx].toarray().astype(np.float32) if issparse(X_csr_raw) else np.asarray(X_csr_raw[:, raw_gene_idx], dtype=np.float32)
        genes = np.array([str(g) for g in ar.obs["gene"].values])
        gems = np.array([str(g) for g in ar.obs["gem_group"].values])
        uniq_gems = sorted(np.unique(gems).tolist())
        rng.shuffle(uniq_gems)

        lane_groups = np.array_split(uniq_gems, 7)
        g_disc = set(lane_groups[0])
        g_folds = [set(lane_groups[k + 1]) for k in range(4)]
        g_refA = set(lane_groups[5])
        g_refB = set(lane_groups[6])

        ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        Xp = r10mod._dense_log1p(ap.X)
        gp = np.array([str(g) for g in ap.obs["gene"].values])
        cp_m = Xp[gp == "non-targeting"].mean(axis=0)
        p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices
        ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
        p2i = {str(p): i for i, p in enumerate(list(ind["test_perts"]))}

        is_nt = genes == "non-targeting"
        ctrl_disc = X_raw[is_nt & np.isin(gems, list(g_disc))]
        ctrl_folds = [X_raw[is_nt & np.isin(gems, list(g_folds[k]))] for k in range(4)]
        ctrl_refA = X_raw[is_nt & np.isin(gems, list(g_refA))]
        ctrl_refB = X_raw[is_nt & np.isin(gems, list(g_refB))]
        mu_cd = ctrl_disc.mean(axis=0, dtype=np.float64)
        mu_cf = [cf.mean(axis=0, dtype=np.float64) for cf in ctrl_folds]
        mu_c_shared = np.vstack(ctrl_folds).mean(axis=0, dtype=np.float64)
        mu_rA = ctrl_refA.mean(axis=0, dtype=np.float64)
        mu_rB = ctrl_refB.mean(axis=0, dtype=np.float64)

        p2r = pd.Series(np.arange(len(genes))).groupby(genes).indices
        elig = []
        for p in sorted(p2i.keys()):
            if p not in p2r or p not in p2p:
                continue
            idxs = p2r[p]
            pg = gems[idxs]
            counts_7 = [int(np.isin(pg, list(g)).sum()) for g in [g_disc] + g_folds + [g_refA, g_refB]]
            if min(counts_7) >= 2:
                elig.append(p)

        disc_pools, score_folds_l, refA_pools, refB_pools = [], [], [], []
        for p in elig:
            idxs = p2r[p]
            pg = gems[idxs]
            disc_pools.append(X_raw[idxs[np.isin(pg, list(g_disc))]])
            score_folds_l.append([X_raw[idxs[np.isin(pg, list(g_folds[k]))]] for k in range(4)])
            refA_pools.append(X_raw[idxs[np.isin(pg, list(g_refA))]])
            refB_pools.append(X_raw[idxs[np.isin(pg, list(g_refB))]])

        ii = [p2i[p] for p in elig]
        preds_map = {
            "STATE_Official": np.stack([Xp[p2p[p]].mean(axis=0) - cp_m for p in elig], axis=0).astype(np.float64),
            "CrossLine_Ridge": ind["CrossLine_Ridge"][ii].astype(np.float64),
            "CPA_Disentangled_AE": ind["CPA_Disentangled_AE"][ii].astype(np.float64),
            "Energy_SetNN": ind["Energy_SetNN"][ii].astype(np.float64),
        }

        cl_res = {
            "M_elig": len(elig),
            "n_gem_lanes": len(uniq_gems),
            "lanes_per_block": {
                "disc": len(g_disc),
                "folds": [len(g) for g in g_folds],
                "refA": len(g_refA),
                "refB": len(g_refB),
            },
            "ctrl_cells_per_block": {
                "disc": int(len(ctrl_disc)),
                "folds": [int(len(c)) for c in ctrl_folds],
                "shared_4folds_total": int(sum(len(c) for c in ctrl_folds)),
                "refA": int(len(ctrl_refA)),
                "refB": int(len(ctrl_refB)),
            },
            "models": {},
        }
        top_k = 20
        for m_idx, (mn, Pmat) in enumerate(preds_map.items()):
            r_ora, r_naive, r_sp_plug, r_sp_sh, r_cf = [], [], [], [], []
            for t in range(len(elig)):
                d_D = disc_pools[t].mean(axis=0, dtype=np.float64) - mu_cd
                J = np.argsort(-np.abs(d_D))[:top_k]
                h = Pmat[t, J]
                d_rA = refA_pools[t].mean(axis=0, dtype=np.float64)[J] - mu_rA[J]
                d_rB = refB_pools[t].mean(axis=0, dtype=np.float64)[J] - mu_rB[J]
                r_ora.append(float(np.dot(h - d_rA, h - d_rB)))
                r_naive.append(float(np.sum((h - d_D[J]) ** 2)))
                S_ind = [score_folds_l[t][k].mean(axis=0, dtype=np.float64)[J] - mu_cf[k][J] for k in range(4)]
                d_E = np.mean(S_ind, axis=0)
                r_sp_plug.append(float(np.sum((h - d_E) ** 2)))
                S_sh = [score_folds_l[t][k].mean(axis=0, dtype=np.float64)[J] - mu_c_shared[J] for k in range(4)]
                e_sh = [h - S_sh[k] for k in range(4)]
                r_sp_sh.append(sum(float(np.dot(e_sh[a], e_sh[b])) for a in range(4) for b in range(4) if a != b) / 12.0)
                e_ind = [h - S_ind[k] for k in range(4)]
                r_cf.append(sum(float(np.dot(e_ind[a], e_ind[b])) for a in range(4) for b in range(4) if a != b) / 12.0)

            ora = np.array(r_ora); nv = np.array(r_naive); sp = np.array(r_sp_plug); sh = np.array(r_sp_sh); cf = np.array(r_cf)
            d_sp_nv, ci_sp_nv = _paired_boot_ci((sp - ora) - (nv - ora), seed=88000 + idx_cl * 10 + m_idx)
            d_sh_sp, ci_sh_sp = _paired_boot_ci((sh - ora) - (sp - ora), seed=88100 + idx_cl * 10 + m_idx)
            d_cf_sh, ci_cf_sh = _paired_boot_ci((cf - ora) - (sh - ora), seed=88200 + idx_cl * 10 + m_idx)
            d_cf_sp, ci_cf_sp = _paired_boot_ci((cf - ora) - (sp - ora), seed=88300 + idx_cl * 10 + m_idx)

            rmse_nv = float(np.sqrt(np.mean((nv - ora) ** 2)))
            rmse_sp = float(np.sqrt(np.mean((sp - ora) ** 2)))
            rmse_sh = float(np.sqrt(np.mean((sh - ora) ** 2)))
            rmse_cf = float(np.sqrt(np.mean((cf - ora) ** 2)))
            b_nv = float(np.mean(nv - ora)); b_sp = float(np.mean(sp - ora))
            b_sh = float(np.mean(sh - ora)); b_cf = float(np.mean(cf - ora))

            rec = {
                "naive_bias": round(b_nv, 5),
                "split_j_plugin_bias": round(b_sp, 5),
                "split_j_shared_ctrl_cf_bias": round(b_sh, 5),
                "full_indep_ctrl_cf_bias": round(b_cf, 5),
                "bias_red_split_j_pct": round(100.0 * (1.0 - abs(b_sp) / abs(b_nv)), 2),
                "bias_red_shared_cf_pct": round(100.0 * (1.0 - abs(b_sh) / abs(b_nv)), 2),
                "bias_red_full_cf_pct": round(100.0 * (1.0 - abs(b_cf) / abs(b_nv)), 2),
                "naive_rmse": round(rmse_nv, 5),
                "split_j_plugin_rmse": round(rmse_sp, 5),
                "shared_ctrl_cf_rmse": round(rmse_sh, 5),
                "full_cf_rmse": round(rmse_cf, 5),
                "delta_split_minus_naive": {"mean": round(d_sp_nv, 5), "ci95": [round(ci_sp_nv[0], 5), round(ci_sp_nv[1], 5)]},
                "delta_shared_minus_split": {"mean": round(d_sh_sp, 5), "ci95": [round(ci_sh_sp[0], 5), round(ci_sh_sp[1], 5)]},
                "delta_full_minus_shared": {"mean": round(d_cf_sh, 5), "ci95": [round(ci_cf_sh[0], 5), round(ci_cf_sh[1], 5)]},
                "delta_full_minus_split": {"mean": round(d_cf_sp, 5), "ci95": [round(ci_cf_sp[0], 5), round(ci_cf_sp[1], 5)]},
            }
            cl_res["models"][mn] = rec
            all_rows.append({"cl": cl, "model": mn, **rec})
            pooled_deltas["split_minus_naive"].append(d_sp_nv)
            pooled_deltas["shared_minus_split"].append(d_sh_sp)
            pooled_deltas["full_minus_shared"].append(d_cf_sh)
            pooled_deltas["full_minus_split"].append(d_cf_sp)
            pooled_rmse_deltas["shared_minus_split"].append(rmse_sh - rmse_sp)
            pooled_rmse_deltas["full_minus_shared"].append(rmse_cf - rmse_sh)
            pooled_rmse_deltas["full_minus_split"].append(rmse_cf - rmse_sp)
        out["per_line"][cl] = cl_res
        print(
            f"  [DEG {cl.upper()} M={len(elig)}] ctrl_folds={cl_res['ctrl_cells_per_block']['folds']} | "
            f"mean Split->ShCF={np.mean([cl_res['models'][m]['delta_shared_minus_split']['mean'] for m in ACT4_DEG]):+.5f}, "
            f"ShCF->Full={np.mean([cl_res['models'][m]['delta_full_minus_shared']['mean'] for m in ACT4_DEG]):+.5f}",
            flush=True,
        )

    out["pooled_16pair"] = {
        "mean_bias_steps": {
            "naive": round(float(np.mean([r["naive_bias"] for r in all_rows])), 5),
            "split_j_plugin": round(float(np.mean([r["split_j_plugin_bias"] for r in all_rows])), 5),
            "shared_ctrl_cf": round(float(np.mean([r["split_j_shared_ctrl_cf_bias"] for r in all_rows])), 5),
            "full_indep_ctrl_cf": round(float(np.mean([r["full_indep_ctrl_cf_bias"] for r in all_rows])), 5),
        },
        "mean_rmse_steps": {
            "naive": round(float(np.mean([r["naive_rmse"] for r in all_rows])), 5),
            "split_j_plugin": round(float(np.mean([r["split_j_plugin_rmse"] for r in all_rows])), 5),
            "shared_ctrl_cf": round(float(np.mean([r["shared_ctrl_cf_rmse"] for r in all_rows])), 5),
            "full_indep_ctrl_cf": round(float(np.mean([r["full_cf_rmse"] for r in all_rows])), 5),
        },
        "incremental_bias_deltas_16pair": {
            k: {
                "mean": round(float(np.mean(v)), 5),
                "min": round(float(np.min(v)), 5),
                "max": round(float(np.max(v)), 5),
                "boot95_ci_16pairs": [round(x, 5) for x in _paired_boot_ci(np.array(v), seed=99001)[1]],
            }
            for k, v in pooled_deltas.items()
        },
        "incremental_rmse_deltas_16pair": {
            k: {
                "mean": round(float(np.mean(v)), 5),
                "wins_lt_0_of_16": int(sum(1 for x in v if x < 0.0)),
            }
            for k, v in pooled_rmse_deltas.items()
        },
    }
    print("  [Part 5 Pooled]", json.dumps(out["pooled_16pair"], indent=2), flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def part6_sinkhorn_cli_vs_geomloss_parity():
    print("\n=== PART 6: Native CLI Sinkhorn vs GeomLoss Numerical Parity Audit ===", flush=True)
    t0 = time.time()
    sig_str = str(inspect.signature(geomloss.SamplesLoss.__init__))
    print(f"  GeomLoss SamplesLoss.__init__ signature: {sig_str}", flush=True)

    # Build real K562 cloud bundle (exact same 30-target 50-D PCA projection as R10 Part 4!)
    rng = np.random.default_rng(4400)
    ar = ad.read_h5ad(f"{base.STATE_DIR}/k562/adata_real.h5ad")
    ap = ad.read_h5ad(f"{base.STATE_DIR}/k562/adata_pred.h5ad")
    Xr = r10mod._dense_log1p(ar.X)
    Xp = r10mod._dense_log1p(ap.X)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    cr = np.where(gr == "non-targeting")[0]
    rng.shuffle(cr)
    cd_m = Xr[cr[: len(cr) // 2]].mean(axis=0)
    cr_m = Xr[cr[len(cr) // 2 :]].mean(axis=0)
    cp_m = Xp[gp == "non-targeting"].mean(axis=0)
    ind = np.load(f"{base.PRED_DIR}/k562_independent_preds.npz", allow_pickle=True)
    p2i = {str(p): i for i, p in enumerate(list(ind["test_perts"]))}
    p2r = pd.Series(np.arange(len(gr))).groupby(gr).indices
    p2p = pd.Series(np.arange(len(gp))).groupby(gp).indices
    all_perts = sorted([p for p in p2i if p in p2r and p in p2p])
    elig_cl = [p for p in all_perts if len(p2r[p]) >= 96 and len(p2p[p]) >= 24][:20]

    c_mat = Xr[cr[:500]]
    c_mat = c_mat - c_mat.mean(axis=0, keepdims=True)
    _, _, Vt_c = np.linalg.svd(c_mat, full_matrices=False)
    V50 = Vt_c[:50].T.astype(np.float64)
    c_proj = (Xr[cr[500:700]] - cr_m[None, :]) @ V50
    d2_c = np.sum(c_proj**2, axis=1, keepdims=True) + np.sum(c_proj**2, axis=1) - 2.0 * (c_proj @ c_proj.T)
    sigma_oos_50 = float(math.sqrt(max(float(np.median(np.maximum(d2_c[np.triu_indices(len(c_proj), 1)], 0.0))), 1e-8)))

    Q_clouds = [((Xp[p2p[p][:24]] - cp_m[None, :]) @ V50).astype(np.float64) for p in elig_cl]
    G_clouds = [((Xr[p2r[p][:12]] - cd_m[None, :]) @ V50).astype(np.float64) for p in elig_cl]
    Q_t = torch.tensor(np.stack(Q_clouds, axis=0), device=DEVICE, dtype=torch.float64)
    G_t = torch.tensor(np.stack(G_clouds, axis=0), device=DEVICE, dtype=torch.float64)
    M = len(elig_cl)

    out = {
        "geomloss_init_signature": sig_str,
        "dataset": "K562_STATE_50D_PCA",
        "M": M,
        "b_q": 24,
        "b_g": 12,
        "sigma_oos_50d": round(sigma_oos_50, 4),
        "cost_convention": "C(x,y) = 0.5 * ||x - y||_2^2, eps = blur^2, uniform marginals",
        "by_blur": {},
    }

    for tag, blur_val in [
        ("blur_0.5_sigma", 0.5 * sigma_oos_50),
        ("blur_1.0_sigma", 1.0 * sigma_oos_50),
        ("blur_2.0_sigma", 2.0 * sigma_oos_50),
        ("blur_1.0_abs", 1.0),
    ]:
        S_cli_35 = bseval_cli._sinkhorn_matrix(Q_clouds, G_clouds, blur=blur_val, n_iter=35)
        S_cli_100 = bseval_cli._sinkhorn_matrix(Q_clouds, G_clouds, blur=blur_val, n_iter=100)

        gl_res = {}
        for sc_tag, sc_val in [("default_sc0.5", 0.5), ("sc0.9", 0.9), ("sc0.99", 0.99)]:
            loss_fn = geomloss.SamplesLoss("sinkhorn", p=2, blur=float(blur_val), scaling=sc_val, debias=True, backend="tensorized")
            S_gl = np.zeros((M, M), dtype=np.float64)
            for i in range(M):
                Xi = Q_t[i:i+1].expand(M, -1, -1).contiguous()
                S_gl[i] = loss_fn(Xi, G_t).cpu().numpy()

            w_gl = bseval_cli.half_tie_win_rate(S_gl)
            w_35 = bseval_cli.half_tie_win_rate(S_cli_35)
            w_100 = bseval_cli.half_tie_win_rate(S_cli_100)

            diff_35 = np.abs(S_cli_35 - S_gl)
            diff_100 = np.abs(S_cli_100 - S_gl)
            gl_res[sc_tag] = {
                "cli35_vs_gl_max_abs": float(diff_35.max()),
                "cli35_vs_gl_rel_max": float(diff_35.max() / max(np.abs(S_gl).max(), 1e-12)),
                "cli35_vs_gl_pearson": float(pearsonr(S_cli_35.ravel(), S_gl.ravel()).statistic),
                "cli35_vs_gl_spearman": float(spearmanr(S_cli_35.ravel(), S_gl.ravel()).statistic),
                "cli35_vs_gl_macro_win_diff": float(abs(w_35.mean() - w_gl.mean())),
                "cli35_vs_gl_max_target_win_diff": float(np.max(np.abs(w_35 - w_gl))),
                "cli100_vs_gl_max_abs": float(diff_100.max()),
                "cli100_vs_gl_rel_max": float(diff_100.max() / max(np.abs(S_gl).max(), 1e-12)),
                "cli100_vs_gl_macro_win_diff": float(abs(w_100.mean() - w_gl.mean())),
                "cli100_vs_gl_max_target_win_diff": float(np.max(np.abs(w_100 - w_gl))),
                "gl_macro_win": round(float(w_gl.mean()), 6),
                "cli35_macro_win": round(float(w_35.mean()), 6),
                "cli100_macro_win": round(float(w_100.mean()), 6),
            }
        out["by_blur"][tag] = {"blur": round(blur_val, 4), "comparisons": gl_res}
        c99 = gl_res["sc0.99"]
        cdef = gl_res["default_sc0.5"]
        print(
            f"  [Sinkhorn {tag} blur={blur_val:.3f}] vs GL(0.99): cli35 max_abs={c99['cli35_vs_gl_max_abs']:.2e} (win_diff={c99['cli35_vs_gl_macro_win_diff']:.2e}), "
            f"cli100 max_abs={c99['cli100_vs_gl_max_abs']:.2e} (win_diff={c99['cli100_vs_gl_macro_win_diff']:.2e}) | "
            f"vs GL(default 0.5): cli100 max_abs={cdef['cli100_vs_gl_max_abs']:.2e} (win_diff={cdef['cli100_vs_gl_macro_win_diff']:.2e})",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def part7_exact_3term_synthetic_closure():
    print("\n=== PART 7: Exact 3-Term Finite-T Synthetic Ground-Truth Closure ===", flush=True)
    res = {}
    for regime_name, mu_scale, pred_noise in [
        ("moderate_snr_scRNA_like", 0.045, 0.030),
        ("high_snr_well_separated", 0.095, 0.050),
    ]:
        rng = np.random.default_rng(202709 if "mod" in regime_name else 202710)
        M, d, n_L, n_H, b_ref, T_rep, K_mc = 40, 200, 12, 48, 48, 200, 20
        mu = rng.normal(0.0, mu_scale, size=(M, d))
        scales = [1.0, 0.85, 0.70, 0.55, 0.35, 0.0]
        Qs = [s * mu + rng.normal(0.0, pred_noise, size=(M, d)) for s in scales]

        K_ora = 1500
        ora = np.zeros((6, M), dtype=np.float64)
        for _ in range(K_ora):
            G = mu + rng.normal(0.0, 1.0 / math.sqrt(b_ref), size=(M, d))
            for mi, Q in enumerate(Qs):
                q2 = np.sum(Q**2, axis=1, keepdims=True)
                g2 = np.sum(G**2, axis=1, keepdims=True).T
                D = np.maximum(q2 + g2 - 2.0 * (Q @ G.T), 0.0)
                diag = np.diag(D)[:, None]
                W = (diag < D).astype(np.float64) + 0.5 * (diag == D).astype(np.float64)
                np.fill_diagonal(W, 0.0)
                ora[mi] += W.sum(axis=1) / float(M - 1) / float(K_ora)

        est_names = ["raw", "raw_deb", "os12_deb", "bs12_plug", "bs12_deb"]
        W_mat = {e: np.zeros((T_rep, 6, M), dtype=np.float64) for e in est_names}
        R_mat = np.zeros((T_rep, 6, M), dtype=np.float64)

        def _win(Q, G, v=None):
            q2 = np.sum(Q**2, axis=1, keepdims=True)
            g2 = np.sum(G**2, axis=1, keepdims=True).T
            D = np.maximum(q2 + g2 - 2.0 * (Q @ G.T), 0.0)
            if v is not None:
                D = D - v[None, :]
            diag = np.diag(D)[:, None]
            W = (diag < D).astype(np.float64) + 0.5 * (diag == D).astype(np.float64)
            np.fill_diagonal(W, 0.0)
            return W.sum(axis=1) / float(M - 1)

        for t in range(T_rep):
            G_r = mu + rng.normal(0.0, 1.0 / math.sqrt(b_ref), size=(M, d))
            for mi, Q in enumerate(Qs):
                R_mat[t, mi] = _win(Q, G_r)
            pools = [mu[u] + rng.normal(0.0, 1.0, size=(n_L if u < M // 2 else n_H, d)) for u in range(M)]
            G_raw = np.vstack([p.mean(axis=0) for p in pools])
            V_raw = np.array([float(np.sum(np.var(p, axis=0, ddof=1)) / p.shape[0]) for p in pools])
            for mi, Q in enumerate(Qs):
                W_mat["raw"][t, mi] = _win(Q, G_raw)
                W_mat["raw_deb"][t, mi] = _win(Q, G_raw, V_raw)
            acc_p = np.zeros((6, M)); acc_d = np.zeros((6, M))
            for k in range(K_mc):
                sub = [p[rng.choice(p.shape[0], n_L, replace=False)] for p in pools]
                Gk = np.vstack([s.mean(axis=0) for s in sub])
                Vk = np.array([float(np.sum(np.var(s, axis=0, ddof=1)) / n_L) for s in sub])
                for mi, Q in enumerate(Qs):
                    wp = _win(Q, Gk); wd = _win(Q, Gk, Vk)
                    if k == 0:
                        W_mat["os12_deb"][t, mi] = wd
                    acc_p[mi] += wp / K_mc
                    acc_d[mi] += wd / K_mc
            W_mat["bs12_plug"][t] = acc_p
            W_mat["bs12_deb"][t] = acc_d

        R_mean = R_mat.mean(axis=0)
        var_R48 = float(np.mean(np.var(R_mat, axis=0, ddof=0)))
        bias2_R48 = float(np.mean((R_mean - ora) ** 2))
        mse_R48_vs_ora = float(np.mean((R_mat - ora[None, :, :]) ** 2))
        assert abs((var_R48 + bias2_R48) - mse_R48_vs_ora) < 1e-14

        ests_out = {}
        for e in est_names:
            W = W_mat[e]
            W_mean = W.mean(axis=0)
            mse_ora = float(np.mean((W - ora[None, :, :]) ** 2))
            bias2 = float(np.mean((W_mean - ora) ** 2))
            var0 = float(np.mean(np.var(W, axis=0, ddof=0)))
            mse_r48 = float(np.mean((W - R_mat) ** 2))
            # Exact 3-term decomposition of finite-T cross-moment:
            # E_T[(W - o)(R - o)] = Cov_T(W, R) [ddof=0 centered] + (mean_T(W) - o)(mean_T(R) - o)
            cov_centered = float(np.mean((W - W_mean[None, :, :]) * (R_mat - R_mean[None, :, :])))
            bias_prod = float(np.mean((W_mean - ora) * (R_mean - ora)))
            cross_uncentered = float(np.mean((W - ora[None, :, :]) * (R_mat - ora[None, :, :])))
            err_cross_id = abs((cov_centered + bias_prod) - cross_uncentered)
            err_finite_ref = abs((mse_ora + mse_R48_vs_ora - 2.0 * cov_centered - 2.0 * bias_prod) - mse_r48)
            assert abs((bias2 + var0) - mse_ora) < 1e-14
            assert err_cross_id < 1e-14
            assert err_finite_ref < 1e-14
            ests_out[e] = {
                "mse_R48_true": round(mse_ora, 6),
                "bias2": round(bias2, 6),
                "var_ddof0": round(var0, 6),
                "closure_err_abs": float(abs((bias2 + var0) - mse_ora)),
                "mse_iid_R48": round(mse_r48, 6),
                "emp_cross_cov": round(cross_uncentered, 6),
                "emp_cov_centered_ddof0": round(cov_centered, 6),
                "emp_bias_product": round(bias_prod, 6),
                "two_emp_bias_product": round(2.0 * bias_prod, 6),
                "cross_identity_err_abs": float(err_cross_id),
                "finite_ref_closure_err_abs": float(err_finite_ref),
            }
        res[regime_name] = {
            "dgp": {
                "M": M, "d": d, "n_L": n_L, "n_H": n_H, "b_ref": b_ref,
                "T_rep": T_rep, "K_mc": K_mc, "K_oracle": K_ora,
                "mu_scale": mu_scale, "pred_noise": pred_noise, "ddof": 0,
            },
            "mean_R48_true": [round(float(ora[i].mean()), 4) for i in range(6)],
            "ref_R48_var_ddof0": round(var_R48, 6),
            "ref_R48_bias2_vs_oracle": round(bias2_R48, 6),
            "ref_R48_mse_vs_oracle": round(mse_R48_vs_ora, 6),
            "estimators": ests_out,
        }
        print(
            f"  [Synth3 {regime_name}] RD: cov_c={ests_out['raw_deb']['emp_cov_centered_ddof0']:+.6f}, "
            f"bp={ests_out['raw_deb']['emp_bias_product']:+.6f}, cross={ests_out['raw_deb']['emp_cross_cov']:+.6f} | "
            f"BSD: cov_c={ests_out['bs12_deb']['emp_cov_centered_ddof0']:+.6f}, "
            f"bp={ests_out['bs12_deb']['emp_bias_product']:+.6f}, cross={ests_out['bs12_deb']['emp_cross_cov']:+.6f}",
            flush=True,
        )
    return res


def main():
    t_all = time.time()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tcbb_bib_r12_gap_closure.json"
    synth_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "synthetic_ground_truth_decomp.json"

    p1 = part1_rpe1_b32_vs_b48()
    p2 = part2_cloud_kmc_with_k4()
    p3 = part3_op3_anova_icc_reconstructability()
    p4 = part4_srivatsan20_natural_count()
    p5 = part5_deg_16row_incremental_cis()
    p6 = part6_sinkhorn_cli_vs_geomloss_parity()
    p7 = part7_exact_3term_synthetic_closure()

    payload = {
        "experiment": "tcbb_bib_r12_gap_closure",
        "device": str(DEVICE),
        "part1_rpe1_b32_vs_b48": p1,
        "part2_cloud_kmc_with_k4": p2,
        "part3_op3_anova_icc_reconstructability": p3,
        "part4_srivatsan20_natural_count": p4,
        "part5_deg_16row_incremental_cis": p5,
        "part6_sinkhorn_cli_vs_geomloss_parity": p6,
        "part7_exact_3term_synthetic_closure": p7,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    synth_path.write_text(json.dumps(p7, indent=2), encoding="utf-8")
    print(f"\n[R12 GAP CLOSURE DONE] Saved {out_path} and {synth_path} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
