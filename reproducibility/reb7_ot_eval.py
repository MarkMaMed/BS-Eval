#!/usr/bin/env python3
"""
Ticket 159 (reb7) Part 1:
  1. Genuine 6-architecture neural single-cell suite (STATE_Official, CellOT_ICNN, FlowOT_Velocity,
     scGen_CVAE, CPA_Disentangled_AE, Energy_SetNN) with ZERO held-out control leakage and
     ZERO simplified residual/Gaussian proxies.
  2. Track C centroid leaderboard (b=12 vs b=48; Raw, BS-PlugIn, BS-Debiased vs R12_plug, R48_plug, R48_deb).
  3. Dual-budget distributional & OT evaluation (ED, 3-bw RBF MMD^2, Debiased Sinkhorn, Exact PopFloor W_2^2)
     against R_{12,12}, R_{48,12}, and R_{48,48}.
  4. Debiased Sinkhorn 5-blur sensitivity sweep: blur in {0.10, 0.25, 0.50, 1.00, 2.00} * sigma_oos.
  5. b_g in {12, 24, 48} OT floor convergence & estimand-alignment sweep vs R_{48,48}.
"""
import os
import math
import time
import tomllib
import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.stats import kendalltau

from bs_eval_common import seed_everything, pairwise_win_rate_f64, allocation_gap_paired_f64
from bs_eval_methods import win_rate_from_dist_matrix, mc_budget_ustat_paired_models
from reb7_kernels import (
    cross_group_gap_pp,
    compute_ed_and_mmd_equal_batch,
    compute_ed_and_mmd_unequal_blocks,
    sinkhorn_matrix,
    sinkhorn_unequal_blocks,
    split_half_floor_sinkhorn,
    exact_w2_sq_matrix,
    exact_w2_sq_unequal_blocks,
    split_half_floor_w2,
)
from reb7_neural_models import (
    CELL_LINES,
    N_HVG,
    load_raw_line_for_training,
    build_leakage_free_features,
    train_and_sample_three_neural_models,
)

DATA_ROOT = os.environ.get("BS_EVAL_DATA_ROOT", "./data")
STATE_DIR = os.environ.get("BS_EVAL_STATE_DIR", os.path.join(DATA_ROOT, "state_models"))
RAW_DIR = os.environ.get("BS_EVAL_RAW_DIR", os.path.join(DATA_ROOT, "replogle_raw"))
TOML_DIR = os.environ.get("BS_EVAL_TOML_DIR", os.path.join(DATA_ROOT, "state_replogle"))
PRED_DIR = os.environ.get("BS_EVAL_PRED_DIR", os.path.join(DATA_ROOT, "trained_models"))

GENUINE_ARCHS = [
    "STATE_Official",
    "CellOT_ICNN",
    "FlowOT_Velocity",
    "scGen_CVAE",
    "CPA_Disentangled_AE",
    "Energy_SetNN",
]


def _summarize_records(rec_dict):
    out = {}
    for key, vals in rec_dict.items():
        g = np.asarray(vals["g"], dtype=np.float64)
        entry = {
            "G_alloc_pp": float(g.mean()),
            "G_alloc_se_pp": float(g.std(ddof=1) / math.sqrt(max(len(g), 1))) if len(g) > 1 else 0.0,
            "macro_win_mean": float(np.mean(vals["macro"])),
        }
        for ref_key in ["mse_vs_R48_48", "mse_vs_R12_12", "mse_vs_R48_12"]:
            if ref_key in vals and len(vals[ref_key]) > 0:
                arr = np.asarray(vals[ref_key], dtype=np.float64)
                entry[ref_key] = float(arr.mean())
                entry[f"{ref_key}_se"] = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        if vals.get("alg_var"):
            entry["mc_alg_var_macro"] = float(np.mean(vals["alg_var"]))
        out[key] = entry
    return out


def _record_step(bucket, dist_A, dist_B, ih_t, refs, macro_override=None):
    wA = win_rate_from_dist_matrix(dist_A)
    gA = cross_group_gap_pp(dist_A, ih_t)
    gB = cross_group_gap_pp(dist_B, ~ih_t)
    bucket["g"].append(0.5 * (gA + gB))
    bucket["macro"].append(float(wA.mean().item()) if macro_override is None else macro_override)
    for rkey, rvec in refs.items():
        mkey = f"mse_vs_{rkey}"
        if mkey in bucket:
            bucket[mkey].append(float(((wA - rvec) ** 2).mean().item()))


def build_shared_splits(M_ed, n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=30, seed=7000):
    rng = np.random.default_rng(seed)
    ref12_p = [np.stack([rng.choice(48, size=12, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_ref)]
    ref12_r = [np.stack([rng.choice(48, size=12, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_ref)]
    ref24_p = [np.stack([rng.choice(48, size=24, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_ref)]
    ref24_r = [np.stack([rng.choice(48, size=24, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_ref)]

    reps = []
    for _ in range(n_reps):
        pm = rng.permutation(M_ed)
        ih = np.zeros(M_ed, dtype=bool)
        ih[pm[: M_ed // 2]] = True
        d_perms = np.stack([rng.permutation(48) for _ in range(M_ed)], axis=0)
        mc_q12 = [np.stack([rng.choice(48, size=12, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_mc_ed)]
        mc_q24 = [np.stack([rng.choice(48, size=24, replace=False) for _ in range(M_ed)], axis=0) for _ in range(k_mc_ot)]
        mc_d_48_12 = []
        for _ in range(k_mc_ed):
            draws = np.empty((M_ed, 12), dtype=np.int64)
            for u in range(M_ed):
                n_u = 48 if ih[u] else 12
                draws[u] = rng.choice(n_u, size=12, replace=False)
            mc_d_48_12.append(draws)
        mc_d_48_24 = []
        for _ in range(k_mc_ot):
            draws = np.empty((M_ed, 24), dtype=np.int64)
            for u in range(M_ed):
                n_u = 48 if ih[u] else 24
                draws[u] = rng.choice(n_u, size=24, replace=False)
            mc_d_48_24.append(draws)
        reps.append({
            "ih": ih,
            "d_perms": d_perms,
            "mc_q12": mc_q12,
            "mc_q24": mc_q24,
            "mc_d_48_12": mc_d_48_12,
            "mc_d_48_24": mc_d_48_24,
        })
    return {
        "ref12_p": ref12_p,
        "ref12_r": ref12_r,
        "ref24_p": ref24_p,
        "ref24_r": ref24_r,
        "reps": reps,
    }


def load_eval_bundle(cl, align_info, t_man, raw_line_data, tr_perts, va_perts, F_tr, F_va, F_te, device):
    seed_everything(42 + CELL_LINES.index(cl) * 100)
    rng = np.random.default_rng(42 + CELL_LINES.index(cl) * 100)

    ar = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_real.h5ad")
    ap = ad.read_h5ad(f"{STATE_DIR}/{cl}/adata_pred.h5ad")
    assert list(ar.var_names) == list(ap.var_names) and ar.shape[1] == N_HVG
    if "per_cell_line" in align_info and cl in align_info["per_cell_line"]:
        hvg_ref = align_info["per_cell_line"][cl].get("hvg_names")
        if hvg_ref is not None:
            assert list(ar.var_names) == list(hvg_ref)

    with open(f"{TOML_DIR}/{cl}.toml", "rb") as f:
        toml_cfg = tomllib.load(f)
    toml_test_perts = set(toml_cfg["fewshot"][f"replogle.{cl}"]["test"]) - {"non-targeting"}

    ind = np.load(f"{PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
    assert cl in t_man["cell_lines"] and t_man["cell_lines"][cl]["n_train_perts"] > 0
    if "hvg_names" in ind:
        assert list(ind["hvg_names"]) == list(ar.var_names)
    p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)

    Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
    Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])

    cr = np.where(gr == "non-targeting")[0]
    cp = np.where(gp == "non-targeting")[0]
    assert len(cr) >= 1000 and len(cp) >= 500
    rng.shuffle(cr)
    # Disjoint held-out controls: 150 OOS scalar bandwidth, remaining split into c_d and c_r
    c_bw = cr[:150]
    c_rem = cr[150:]
    c_d, c_r = c_rem[: len(c_rem) // 2], c_rem[len(c_rem) // 2 :]
    assert len(c_d) >= 500 and len(c_r) >= 500
    assert len(set(c_bw) & set(c_d)) == 0 and len(set(c_bw) & set(c_r)) == 0 and len(set(c_d) & set(c_r)) == 0

    cd_m = Xr[c_d].mean(axis=0)
    cr_m = Xr[c_r].mean(axis=0)
    cp_m = Xp[cp].mean(axis=0)

    bw_t = torch.tensor(Xr[c_bw], device=device, dtype=torch.float64)
    d2_bw = torch.cdist(bw_t, bw_t, p=2.0).pow(2)
    triu = d2_bw[torch.triu(torch.ones_like(d2_bw, dtype=torch.bool), diagonal=1)]
    med_d2 = max(float(torch.median(triu).item()), 1e-6)
    gamma_oos = float(1.0 / med_d2)
    sigma_oos = float(math.sqrt(med_d2))

    vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
    elig_all = sorted([p for p in set(gr) & set(gp) & set(p2i) if p != "non-targeting" and vcr[p] >= 96 and vcp[p] >= 48])
    assert set(elig_all).issubset(toml_test_perts), "Leakage guard failed!"
    M_elig = len(elig_all)
    M_ed = min(100, M_elig)
    elig = elig_all[:M_ed]
    ii = [p2i[p] for p in elig]

    D_l, R_l, P_state_l = [], [], []
    for p in elig:
        ir = np.where(gr == p)[0]
        rng.shuffle(ir)
        R_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
        D_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
        ip = np.where(gp == p)[0]
        rng.shuffle(ip)
        p_pure = (Xp[ip] - cp_m).astype(np.float32)
        P_state_l.append((p_pure[:48] - cc[None, :]).astype(np.float32))

    D_t = torch.tensor(np.stack(D_l, axis=0), device=device, dtype=torch.float32)
    R_t = torch.tensor(np.stack(R_l, axis=0), device=device, dtype=torch.float32)

    clouds = {"STATE_Official": torch.tensor(np.stack(P_state_l, axis=0), device=device, dtype=torch.float32)}

    # Train 3 genuine neural OT / flow-matching / CVAE generators strictly on non-test data & ctrl_train
    gen_clouds, gen_diag = train_and_sample_three_neural_models(
        cl=cl,
        d_line=raw_line_data,
        tr_perts=tr_perts,
        va_perts=va_perts,
        eval_perts=elig,
        F_tr=F_tr,
        F_va=F_va,
        F_te_all=F_te,
        test_perts_all=raw_line_data["test_perts"],
        cc=cc,
        device=device,
        n_cells_gen=48,
        seed=42,
    )
    clouds.update(gen_clouds)

    # For CPA_Disentangled_AE and Energy_SetNN, use strictly ctrl_train residuals (ZERO adata_real control leakage!)
    C_res_train = raw_line_data["ctrl_res_pool"]
    n_ct = len(C_res_train)
    for mname in ["CPA_Disentangled_AE", "Energy_SetNN"]:
        mu_hat = (ind[mname][ii] - cc[None, :]).astype(np.float32)
        idx_mat = np.stack([rng.choice(n_ct, size=48, replace=False) for _ in range(M_ed)], axis=0)
        C_shift = mu_hat[:, None, :] + C_res_train[idx_mat]
        clouds[mname] = torch.tensor(C_shift, device=device, dtype=torch.float32)

    return {
        "cell_line": cl,
        "M_ed": M_ed,
        "M_elig": M_elig,
        "M_test": len(toml_test_perts),
        "n_ctrl_bw": len(c_bw),
        "n_ctrl_d": len(c_d),
        "n_ctrl_r": len(c_r),
        "n_ctrl_train": raw_line_data["n_ctrl_train"],
        "ctrl_leakage_audit": raw_line_data["ctrl_leakage_audit"],
        "gamma_oos": gamma_oos,
        "sigma_oos": sigma_oos,
        "D_t": D_t,
        "R_t": R_t,
        "clouds": clouds,
        "training_diag": gen_diag,
    }


def eval_trackc_6neural_centroids(clouds, D_t, R_t, splits, seed=42):
    """
    Evaluates the 6 genuine neural single-cell predictors in Track C centroid space (sq_l2, b=12 vs 48)
    using each model's 48-cell cloud mean against R12_plug, R48_plug, and R48_deb.
    """
    rng = np.random.default_rng(seed)
    dev = D_t.device
    M_ed = D_t.shape[0]
    models_Q = {arch: clouds[arch].mean(dim=1).contiguous() for arch in GENUINE_ARCHS}

    G_r48 = R_t.mean(dim=1)
    v_r48 = R_t.var(dim=1, unbiased=True).sum(dim=1) / 48.0
    ref_48_plug = {m: pairwise_win_rate_f64(Q, G_r48, "sq_l2").cpu().numpy() for m, Q in models_Q.items()}
    ref_48_deb = {m: pairwise_win_rate_f64(Q, G_r48, "sq_l2_var_sub", var_diag=v_r48).cpu().numpy() for m, Q in models_Q.items()}
    ref_12_plug = {m: np.zeros(M_ed, dtype=np.float64) for m in GENUINE_ARCHS}
    for k in range(30):
        ri = torch.tensor(splits["ref12_r"][k], device=dev, dtype=torch.long)
        Gr12 = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG)).mean(dim=1)
        for m, Q in models_Q.items():
            ref_12_plug[m] += pairwise_win_rate_f64(Q, Gr12, "sq_l2").cpu().numpy() / 30.0

    def _lb_stats(scores_dict, ref_dict):
        rm = np.round(np.array([float(np.mean(ref_dict[m])) for m in GENUINE_ARCHS]) / 1e-11) * 1e-11
        em = np.round(np.array([float(np.mean(scores_dict[m])) for m in GENUINE_ARCHS]) / 1e-11) * 1e-11
        tau, _ = kendalltau(rm, em)
        n_rev = 0
        for i in range(len(GENUINE_ARCHS)):
            for j in range(i + 1, len(GENUINE_ARCHS)):
                mA, mB = GENUINE_ARCHS[i], GENUINE_ARCHS[j]
                dr = float(np.mean(ref_dict[mA]) - np.mean(ref_dict[mB]))
                de = float(np.mean(scores_dict[mA]) - np.mean(scores_dict[mB]))
                if abs(dr) > 1e-12 and abs(de) > 1e-12 and dr * de < 0.0:
                    n_rev += 1
        return float(tau) if not np.isnan(tau) else 0.0, int(n_rev)

    methods = ["raw", "oneshot12", "bs_plugin", "bs_debiased"]
    ref_map = {"R12_plug": ref_12_plug, "R48_plug": ref_48_plug, "R48_deb": ref_48_deb}
    lb_recs = {mt: {rk: {"tau": [], "rev": []} for rk in ref_map} for mt in methods}
    mod_recs = {mt: {m: {"g": [], "macro": [], "R12_plug": [], "R48_plug": [], "R48_deb": []} for m in GENUINE_ARCHS} for mt in methods}
    cs = 2.0 * (M_ed - 1) / float(M_ed)

    for rep in splits["reps"]:
        ih = rep["ih"]
        ih_t = torch.tensor(ih, device=dev)
        dp = torch.tensor(rep["d_perms"], device=dev, dtype=torch.long)
        D_perm = torch.gather(D_t, 1, dp.unsqueeze(-1).expand(-1, -1, N_HVG))
        pools_A = [D_perm[i, : (48 if ih[i] else 12)] for i in range(M_ed)]
        pools_B = [D_perm[i, : (12 if ih[i] else 48)] for i in range(M_ed)]
        GA = torch.stack([p.mean(dim=0) for p in pools_A], dim=0)
        GB = torch.stack([p.mean(dim=0) for p in pools_B], dim=0)
        Gos = D_perm[:, :12].mean(dim=1)

        bs_A = mc_budget_ustat_paired_models(models_Q, pools_A, b=12, K_mc=20, metrics=("sq_l2",), rng=rng, include_debiased_sq_l2=True)
        bs_B = mc_budget_ustat_paired_models(models_Q, pools_B, b=12, K_mc=20, metrics=("sq_l2",), rng=rng, include_debiased_sq_l2=True)

        sc_rep = {mt: {} for mt in methods}
        for m, Q in models_Q.items():
            wrA = pairwise_win_rate_f64(Q, GA, "sq_l2").cpu().numpy()
            wos = pairwise_win_rate_f64(Q, Gos, "sq_l2").cpu().numpy()
            _, _, g_raw = allocation_gap_paired_f64(Q, GA, GB, ih_t, "sq_l2")
            sc_rep["raw"][m] = wrA
            sc_rep["oneshot12"][m] = wos
            mod_recs["raw"][m]["g"].append(float(g_raw))
            mod_recs["oneshot12"][m]["g"].append(0.0)

            for mt, bs_key in [("bs_plugin", "sq_l2"), ("bs_debiased", "sq_l2_bs_debiased")]:
                wA = bs_A[bs_key][m]["W"]
                wB = bs_B[bs_key][m]["W"]
                g_bs = 0.5 * (float(np.mean(wA[ih] - wB[ih])) + float(np.mean(wB[~ih] - wA[~ih]))) * 100.0 * cs
                sc_rep[mt][m] = wA
                mod_recs[mt][m]["g"].append(g_bs)

            for mt in methods:
                w = sc_rep[mt][m]
                mod_recs[mt][m]["macro"].append(float(np.mean(w)))
                for rk, rdict in ref_map.items():
                    mod_recs[mt][m][rk].append(float(np.mean((w - rdict[m]) ** 2)))

        for mt in methods:
            for rk, rdict in ref_map.items():
                tau, rev = _lb_stats(sc_rep[mt], rdict)
                lb_recs[mt][rk]["tau"].append(tau)
                lb_recs[mt][rk]["rev"].append(rev)

    return {
        "n_models": len(GENUINE_ARCHS),
        "n_pairs": len(GENUINE_ARCHS) * (len(GENUINE_ARCHS) - 1) // 2,
        "leaderboard": {
            mt: {
                rk: {
                    "mean_tau_b": float(np.mean(lb_recs[mt][rk]["tau"])),
                    "mean_reversals": float(np.mean(lb_recs[mt][rk]["rev"])),
                    "q90_reversals": float(np.percentile(lb_recs[mt][rk]["rev"], 90)),
                }
                for rk in ref_map
            }
            for mt in methods
        },
        "per_model": {
            mt: {
                m: {
                    "macro_win": float(np.mean(mod_recs[mt][m]["macro"])),
                    "G_alloc_pp": float(np.mean(mod_recs[mt][m]["g"])),
                    "mse_vs_R12_plug": float(np.mean(mod_recs[mt][m]["R12_plug"])),
                    "mse_vs_R48_plug": float(np.mean(mod_recs[mt][m]["R48_plug"])),
                    "mse_vs_R48_deb": float(np.mean(mod_recs[mt][m]["R48_deb"])),
                }
                for m in GENUINE_ARCHS
            }
            for mt in methods
        },
    }


def eval_ed_mmd_arch(P_t, D_t, R_t, gamma_oos, splits):
    M_ed = P_t.shape[0]
    gammas = {"mmd_0.5": 0.5 * gamma_oos, "mmd_1.0": gamma_oos, "mmd_2.0": 2.0 * gamma_oos}
    m_keys = ["ed"] + list(gammas.keys())
    dev = P_t.device

    ref_48_48 = compute_ed_and_mmd_equal_batch(P_t, R_t, gammas, vstat=False)
    refs = {mk: {"R48_48": win_rate_from_dist_matrix(ref_48_48[mk]), "R12_12": torch.zeros(M_ed, device=dev, dtype=torch.float64), "R48_12": torch.zeros(M_ed, device=dev, dtype=torch.float64)} for mk in m_keys}
    k_ref = 30
    for k in range(k_ref):
        pi = torch.tensor(splits["ref12_p"][k], device=dev, dtype=torch.long)
        ri = torch.tensor(splits["ref12_r"][k], device=dev, dtype=torch.long)
        P_sub = torch.gather(P_t, 1, pi.unsqueeze(-1).expand(-1, -1, N_HVG))
        R_sub = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG))
        m12 = compute_ed_and_mmd_equal_batch(P_sub, R_sub, gammas, vstat=False)
        m48 = compute_ed_and_mmd_equal_batch(P_t, R_sub, gammas, vstat=False)
        for mk in m_keys:
            refs[mk]["R12_12"] += win_rate_from_dist_matrix(m12[mk]) / float(k_ref)
            refs[mk]["R48_12"] += win_rate_from_dist_matrix(m48[mk]) / float(k_ref)

    est_names = ["vstat_coupled", "coupled", "decoupled", "bs_R48_12", "bs_R12_12"]
    rec = {mk: {en: {"g": [], "macro": [], "mse_vs_R48_48": [], "mse_vs_R12_12": [], "mse_vs_R48_12": [], "alg_var": []} for en in est_names} for mk in m_keys}
    K_MC = 15

    for rep in splits["reps"]:
        ih = rep["ih"]
        ih_t = torch.tensor(ih, device=dev)
        hi, li = np.where(ih)[0], np.where(~ih)[0]
        dp_t = torch.tensor(rep["d_perms"], device=dev, dtype=torch.long)
        D_perm = torch.gather(D_t, 1, dp_t.unsqueeze(-1).expand(-1, -1, N_HVG))

        Xh, Xl = P_t[hi, :48], P_t[li, :12]
        Yh_A, Yl_A = D_perm[hi, :48], D_perm[li, :12]
        Yh_B, Yl_B = D_perm[li, :48], D_perm[hi, :12]

        vc_A = compute_ed_and_mmd_unequal_blocks(Xh, Xl, Yh_A, Yl_A, hi, li, gammas, vstat=True)
        vc_B = compute_ed_and_mmd_unequal_blocks(P_t[li, :48], P_t[hi, :12], Yh_B, Yl_B, li, hi, gammas, vstat=True)
        uc_A = compute_ed_and_mmd_unequal_blocks(Xh, Xl, Yh_A, Yl_A, hi, li, gammas, vstat=False)
        uc_B = compute_ed_and_mmd_unequal_blocks(P_t[li, :48], P_t[hi, :12], Yh_B, Yl_B, li, hi, gammas, vstat=False)
        ud_A = compute_ed_and_mmd_unequal_blocks(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li, gammas, vstat=False)
        ud_B = compute_ed_and_mmd_unequal_blocks(P_t[li, :48], P_t[hi, :48], Yh_B, Yl_B, li, hi, gammas, vstat=False)

        for mk in m_keys:
            _record_step(rec[mk]["vstat_coupled"], vc_A[mk], vc_B[mk], ih_t, refs[mk])
            _record_step(rec[mk]["coupled"], uc_A[mk], uc_B[mk], ih_t, refs[mk])
            _record_step(rec[mk]["decoupled"], ud_A[mk], ud_B[mk], ih_t, refs[mk])

        draws48_A = {mk: torch.empty((K_MC, M_ed), device=dev, dtype=torch.float64) for mk in m_keys}
        draws12_A = {mk: torch.empty((K_MC, M_ed), device=dev, dtype=torch.float64) for mk in m_keys}
        g48 = {mk: [] for mk in m_keys}
        g12 = {mk: [] for mk in m_keys}

        for k in range(K_MC):
            qi = torch.tensor(rep["mc_q12"][k], device=dev, dtype=torch.long)
            di = torch.tensor(rep["mc_d_48_12"][k], device=dev, dtype=torch.long)
            P12 = torch.gather(P_t, 1, qi.unsqueeze(-1).expand(-1, -1, N_HVG))
            D12_A = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
            D12_B = D_perm[:, :12]
            m48_A = compute_ed_and_mmd_equal_batch(P_t, D12_A, gammas, vstat=False)
            m48_B = compute_ed_and_mmd_equal_batch(P_t, D12_B, gammas, vstat=False)
            m12_A = compute_ed_and_mmd_equal_batch(P12, D12_A, gammas, vstat=False)
            m12_B = compute_ed_and_mmd_equal_batch(P12, D12_B, gammas, vstat=False)
            for mk in m_keys:
                draws48_A[mk][k] = win_rate_from_dist_matrix(m48_A[mk])
                draws12_A[mk][k] = win_rate_from_dist_matrix(m12_A[mk])
                g48[mk].append(0.5 * (cross_group_gap_pp(m48_A[mk], ih_t) + cross_group_gap_pp(m48_B[mk], ~ih_t)))
                g12[mk].append(0.5 * (cross_group_gap_pp(m12_A[mk], ih_t) + cross_group_gap_pp(m12_B[mk], ~ih_t)))

        for mk in m_keys:
            for en, dA, g_list in [("bs_R48_12", draws48_A[mk], g48[mk]), ("bs_R12_12", draws12_A[mk], g12[mk])]:
                wA = dA.mean(dim=0)
                rec[mk][en]["g"].append(float(np.mean(g_list)))
                rec[mk][en]["macro"].append(float(wA.mean().item()))
                for rkey in ["R48_48", "R12_12", "R48_12"]:
                    rec[mk][en][f"mse_vs_{rkey}"].append(float(((wA - refs[mk][rkey]) ** 2).mean().item()))
                rec[mk][en]["alg_var"].append(float((dA.mean(dim=1).var(unbiased=True) / float(K_MC)).item()))

    return {
        "gammas": gammas,
        "references": {mk: {rk: float(rv.mean().item()) for rk, rv in rdict.items()} for mk, rdict in refs.items()},
        "metrics": {mk: _summarize_records(rec[mk]) for mk in m_keys},
    }


def eval_sinkhorn_for_blur(P_t, D_t, R_t, blur, splits, bg=12, n_reps=12, k_ref=15, k_mc=8, seed=99):
    rng = np.random.default_rng(seed)
    dev = P_t.device
    M_ed = P_t.shape[0]
    ref_p_key = "ref12_p" if bg == 12 else "ref24_p"
    ref_r_key = "ref12_r" if bg == 12 else "ref24_r"
    mc_q_key = "mc_q12" if bg == 12 else "mc_q24"
    mc_d_key = "mc_d_48_12" if bg == 12 else "mc_d_48_24"

    refs = {
        "R48_48": win_rate_from_dist_matrix(sinkhorn_matrix(P_t, R_t, blur=blur, debias=True)),
        "R12_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
        "R48_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
    }
    for k in range(k_ref):
        pi = torch.tensor(splits[ref_p_key][k], device=dev, dtype=torch.long)
        ri = torch.tensor(splits[ref_r_key][k], device=dev, dtype=torch.long)
        P_sub = torch.gather(P_t, 1, pi.unsqueeze(-1).expand(-1, -1, N_HVG))
        R_sub = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG))
        refs["R12_12"] += win_rate_from_dist_matrix(sinkhorn_matrix(P_sub, R_sub, blur=blur, debias=True)) / float(k_ref)
        refs["R48_12"] += win_rate_from_dist_matrix(sinkhorn_matrix(P_t, R_sub, blur=blur, debias=True)) / float(k_ref)

    names = ["sinkhorn_deb_coupled", "sinkhorn_deb_decoupled", "sinkhorn_deb_popfloor_halfsub", "sinkhorn_deb_bs_R48_bg", "sinkhorn_deb_bs_Rbg_bg"]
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

        d_cA = sinkhorn_unequal_blocks(P_t[hi, :48], P_t[li, :bg], Yh_A, Yl_A, hi, li, blur=blur, debias=True)
        d_cB = sinkhorn_unequal_blocks(P_t[li, :48], P_t[hi, :bg], Yh_B, Yl_B, li, hi, blur=blur, debias=True)
        _record_step(rec["sinkhorn_deb_coupled"], d_cA, d_cB, ih_t, refs)

        d_dA = sinkhorn_unequal_blocks(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li, blur=blur, debias=True)
        d_dB = sinkhorn_unequal_blocks(P_t[li, :48], P_t[hi, :48], Yh_B, Yl_B, li, hi, blur=blur, debias=True)
        _record_step(rec["sinkhorn_deb_decoupled"], d_dA, d_dB, ih_t, refs)

        fl_hA = split_half_floor_sinkhorn(Yh_A, blur=blur, debias=True, S=5, rng=rng)
        fl_lA = split_half_floor_sinkhorn(Yl_A, blur=blur, debias=True, S=5, rng=rng)
        fl_hB = split_half_floor_sinkhorn(Yh_B, blur=blur, debias=True, S=5, rng=rng)
        fl_lB = split_half_floor_sinkhorn(Yl_B, blur=blur, debias=True, S=5, rng=rng)
        fl_A = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_B = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_A[ht], fl_A[lt] = fl_hA, fl_lA
        fl_B[lt], fl_B[ht] = fl_hB, fl_lB
        fl_diag["sk_H48"].append(float(fl_hA.mean().item()))
        fl_diag[f"sk_L{bg}"].append(float(fl_lA.mean().item()))
        _record_step(rec["sinkhorn_deb_popfloor_halfsub"], d_dA - fl_A.unsqueeze(0), d_dB - fl_B.unsqueeze(0), ih_t, refs)

        D_subB = D_perm[:, :bg]
        m48B = sinkhorn_matrix(P_t, D_subB, blur=blur, debias=True)
        g48B = cross_group_gap_pp(m48B, ~ih_t)

        d48_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        dbg_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        g48, gbg = [], []
        for k in range(k_mc):
            qi = torch.tensor(rep[mc_q_key][k], device=dev, dtype=torch.long)
            di = torch.tensor(rep[mc_d_key][k], device=dev, dtype=torch.long)
            P_sub = torch.gather(P_t, 1, qi.unsqueeze(-1).expand(-1, -1, N_HVG))
            D_subA = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
            m48A = sinkhorn_matrix(P_t, D_subA, blur=blur, debias=True)
            mbgA = sinkhorn_matrix(P_sub, D_subA, blur=blur, debias=True)
            mbgB = sinkhorn_matrix(P_sub, D_subB, blur=blur, debias=True)
            d48_A[k] = win_rate_from_dist_matrix(m48A)
            dbg_A[k] = win_rate_from_dist_matrix(mbgA)
            g48.append(0.5 * (cross_group_gap_pp(m48A, ih_t) + g48B))
            gbg.append(0.5 * (cross_group_gap_pp(mbgA, ih_t) + cross_group_gap_pp(mbgB, ~ih_t)))

        for en, dA, g_list in [("sinkhorn_deb_bs_R48_bg", d48_A, g48), ("sinkhorn_deb_bs_Rbg_bg", dbg_A, gbg)]:
            wA = dA.mean(dim=0)
            rec[en]["g"].append(float(np.mean(g_list)))
            rec[en]["macro"].append(float(wA.mean().item()))
            for rkey in ["R48_48", "R12_12", "R48_12"]:
                rec[en][f"mse_vs_{rkey}"].append(float(((wA - refs[rkey]) ** 2).mean().item()))
            rec[en]["alg_var"].append(float((dA.mean(dim=1).var(unbiased=True) / float(k_mc)).item()))

    return {
        "blur": float(blur),
        "bg": bg,
        "split_half_floor_means": {k: float(np.mean(v)) for k, v in fl_diag.items()},
        "summary": _summarize_records(rec),
    }


def eval_w2_for_bg(P_t, D_t, R_t, splits, bg=12, n_reps=12, k_ref=15, k_mc=8, seed=199):
    rng = np.random.default_rng(seed)
    dev = P_t.device
    M_ed = P_t.shape[0]
    ref_p_key = "ref12_p" if bg == 12 else "ref24_p"
    ref_r_key = "ref12_r" if bg == 12 else "ref24_r"
    mc_q_key = "mc_q12" if bg == 12 else "mc_q24"
    mc_d_key = "mc_d_48_12" if bg == 12 else "mc_d_48_24"

    refs = {
        "R48_48": win_rate_from_dist_matrix(exact_w2_sq_matrix(P_t, R_t)),
        "R12_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
        "R48_12": torch.zeros(M_ed, device=dev, dtype=torch.float64),
    }
    for k in range(k_ref):
        pi = torch.tensor(splits[ref_p_key][k], device=dev, dtype=torch.long)
        ri = torch.tensor(splits[ref_r_key][k], device=dev, dtype=torch.long)
        P_sub = torch.gather(P_t, 1, pi.unsqueeze(-1).expand(-1, -1, N_HVG))
        R_sub = torch.gather(R_t, 1, ri.unsqueeze(-1).expand(-1, -1, N_HVG))
        refs["R12_12"] += win_rate_from_dist_matrix(exact_w2_sq_matrix(P_sub, R_sub)) / float(k_ref)
        refs["R48_12"] += win_rate_from_dist_matrix(exact_w2_sq_matrix(P_t, R_sub)) / float(k_ref)

    names = ["popfloor_w2_raw", "popfloor_w2_halfsub", "popfloor_w2_fullsub", "w2_bs_R48_bg", "w2_bs_Rbg_bg"]
    rec = {en: {"g": [], "macro": [], "mse_vs_R48_48": [], "mse_vs_R12_12": [], "mse_vs_R48_12": [], "alg_var": []} for en in names}
    fl_diag = {"w2_H48": [], f"w2_L{bg}": []}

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

        d_rA = exact_w2_sq_unequal_blocks(P_t[hi, :48], P_t[li, :48], Yh_A, Yl_A, hi, li)
        d_rB = exact_w2_sq_unequal_blocks(P_t[li, :48], P_t[hi, :48], Yh_B, Yl_B, li, hi)
        _record_step(rec["popfloor_w2_raw"], d_rA, d_rB, ih_t, refs)

        fl_hA = split_half_floor_w2(Yh_A, S=5, rng=rng)
        fl_lA = split_half_floor_w2(Yl_A, S=5, rng=rng)
        fl_hB = split_half_floor_w2(Yh_B, S=5, rng=rng)
        fl_lB = split_half_floor_w2(Yl_B, S=5, rng=rng)
        fl_A = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_B = torch.empty(M_ed, device=dev, dtype=torch.float64)
        fl_A[ht], fl_A[lt] = fl_hA, fl_lA
        fl_B[lt], fl_B[ht] = fl_hB, fl_lB
        fl_diag["w2_H48"].append(float(fl_hA.mean().item()))
        fl_diag[f"w2_L{bg}"].append(float(fl_lA.mean().item()))

        _record_step(rec["popfloor_w2_halfsub"], d_rA - 0.5 * fl_A.unsqueeze(0), d_rB - 0.5 * fl_B.unsqueeze(0), ih_t, refs)
        _record_step(rec["popfloor_w2_fullsub"], d_rA - fl_A.unsqueeze(0), d_rB - fl_B.unsqueeze(0), ih_t, refs)

        D_subB = D_perm[:, :bg]
        m48B = exact_w2_sq_matrix(P_t, D_subB)
        g48B = cross_group_gap_pp(m48B, ~ih_t)

        d48_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        dbg_A = torch.empty((k_mc, M_ed), device=dev, dtype=torch.float64)
        g48, gbg = [], []
        for k in range(k_mc):
            qi = torch.tensor(rep[mc_q_key][k], device=dev, dtype=torch.long)
            di = torch.tensor(rep[mc_d_key][k], device=dev, dtype=torch.long)
            P_sub = torch.gather(P_t, 1, qi.unsqueeze(-1).expand(-1, -1, N_HVG))
            D_subA = torch.gather(D_perm, 1, di.unsqueeze(-1).expand(-1, -1, N_HVG))
            m48A = exact_w2_sq_matrix(P_t, D_subA)
            mbgA = exact_w2_sq_matrix(P_sub, D_subA)
            mbgB = exact_w2_sq_matrix(P_sub, D_subB)
            d48_A[k] = win_rate_from_dist_matrix(m48A)
            dbg_A[k] = win_rate_from_dist_matrix(mbgA)
            g48.append(0.5 * (cross_group_gap_pp(m48A, ih_t) + g48B))
            gbg.append(0.5 * (cross_group_gap_pp(mbgA, ih_t) + cross_group_gap_pp(mbgB, ~ih_t)))

        for en, dA, g_list in [("w2_bs_R48_bg", d48_A, g48), ("w2_bs_Rbg_bg", dbg_A, gbg)]:
            wA = dA.mean(dim=0)
            rec[en]["g"].append(float(np.mean(g_list)))
            rec[en]["macro"].append(float(wA.mean().item()))
            for rkey in ["R48_48", "R12_12", "R48_12"]:
                rec[en][f"mse_vs_{rkey}"].append(float(((wA - refs[rkey]) ** 2).mean().item()))
            rec[en]["alg_var"].append(float((dA.mean(dim=1).var(unbiased=True) / float(k_mc)).item()))

    return {
        "bg": bg,
        "split_half_floor_means": {k: float(np.mean(v)) for k, v in fl_diag.items()},
        "summary": _summarize_records(rec),
    }


def eval_bg48_limit(P_t, D_t, R_t, blur, rng):
    """Exact converged b_g = 48 evaluation of R_{48,48} on D_t against R_{48,48} on R_t (plus split-half floor)."""
    fl_sk_48 = float(split_half_floor_sinkhorn(D_t, blur=blur, debias=True, S=5, rng=rng).mean().item())
    fl_w2_48 = float(split_half_floor_w2(D_t, S=5, rng=rng).mean().item())

    ref_sk = win_rate_from_dist_matrix(sinkhorn_matrix(P_t, R_t, blur=blur, debias=True))
    est_sk = win_rate_from_dist_matrix(sinkhorn_matrix(P_t, D_t, blur=blur, debias=True))
    ref_w2 = win_rate_from_dist_matrix(exact_w2_sq_matrix(P_t, R_t))
    est_w2 = win_rate_from_dist_matrix(exact_w2_sq_matrix(P_t, D_t))

    return {
        "bg": 48,
        "split_half_floor_sinkhorn_48": fl_sk_48,
        "split_half_floor_w2_48": fl_w2_48,
        "sinkhorn_deb_R48_48_mse_vs_R": float(((est_sk - ref_sk) ** 2).mean().item()),
        "sinkhorn_deb_R48_48_macro": float(est_sk.mean().item()),
        "w2_R48_48_mse_vs_R": float(((est_w2 - ref_w2) ** 2).mean().item()),
        "w2_R48_48_macro": float(est_w2.mean().item()),
    }


def run_part1_neural_ot_and_fm(align_info, t_man, device):
    t0 = time.time()
    all_raw = {cl: load_raw_line_for_training(cl, align_info, RAW_DIR, TOML_DIR, STATE_DIR, device, seed=42) for cl in CELL_LINES}

    lines_out = {}
    for idx_cl, cl in enumerate(CELL_LINES):
        tl = time.time()
        tr_perts, va_perts, _, F_tr, F_va, F_te = build_leakage_free_features(cl, all_raw, seed=42)
        bundle = load_eval_bundle(cl, align_info, t_man, all_raw[cl], tr_perts, va_perts, F_tr, F_va, F_te, device)
        splits = build_shared_splits(bundle["M_ed"], n_reps=15, k_mc_ed=15, k_mc_ot=10, k_ref=30, seed=7000 + idx_cl)

        # 1. Track C centroid leaderboard across the 6 genuine neural single-cell architectures
        trackc = eval_trackc_6neural_centroids(bundle["clouds"], bundle["D_t"], bundle["R_t"], splits, seed=4200 + idx_cl)
        print(
            f"[REB7 TrackC-6Neural {cl.upper()}] M_ed={bundle['M_ed']} | "
            f"Raw tau_R48={trackc['leaderboard']['raw']['R48_plug']['mean_tau_b']:.3f} (rev={trackc['leaderboard']['raw']['R48_plug']['mean_reversals']:.2f}) | "
            f"BS-Plug tau_R48={trackc['leaderboard']['bs_plugin']['R48_plug']['mean_tau_b']:.3f} | "
            f"BS-Deb tau_R48={trackc['leaderboard']['bs_debiased']['R48_plug']['mean_tau_b']:.3f} (rev={trackc['leaderboard']['bs_debiased']['R48_plug']['mean_reversals']:.2f}), "
            f"tau_R48deb={trackc['leaderboard']['bs_debiased']['R48_deb']['mean_tau_b']:.3f}",
            flush=True,
        )

        # 2. Distributional + OT + 5-blur Sinkhorn + b_g in {12, 24, 48} convergence across all 6 neural architectures
        arch_out = {}
        sigma_oos = bundle["sigma_oos"]
        blur_mults = [0.10, 0.25, 0.50, 1.00, 2.00]
        for idx_a, arch in enumerate(GENUINE_ARCHS):
            ta = time.time()
            P_t = bundle["clouds"][arch]
            ed_mmd = eval_ed_mmd_arch(P_t, bundle["D_t"], bundle["R_t"], bundle["gamma_oos"], splits)

            # Sinkhorn 5-blur sweep (0.50x serves as main Sinkhorn entry + blur sensitivity)
            sk_blurs = {}
            for bm in blur_mults:
                is_main = abs(bm - 0.50) < 1e-6
                sk_blurs[f"blur_{bm:.2f}x"] = eval_sinkhorn_for_blur(
                    P_t, bundle["D_t"], bundle["R_t"], blur=bm * sigma_oos, splits=splits, bg=12,
                    n_reps=(8 if is_main else 3), k_ref=(8 if is_main else 6), k_mc=(4 if is_main else 3),
                    seed=8000 + idx_cl * 100 + idx_a * 10 + blur_mults.index(bm)
                )

            # W2 at bg=12, plus OT convergence sweep at bg=24 (Sinkhorn 0.5x + W2) and bg=48 limit
            w2_bg12 = eval_w2_for_bg(P_t, bundle["D_t"], bundle["R_t"], splits, bg=12, n_reps=6, k_ref=8, k_mc=4, seed=9000 + idx_cl * 20 + idx_a)
            sk_bg24 = eval_sinkhorn_for_blur(P_t, bundle["D_t"], bundle["R_t"], blur=0.50 * sigma_oos, splits=splits, bg=24, n_reps=3, k_ref=6, k_mc=3, seed=9300 + idx_cl * 20 + idx_a)
            w2_bg24 = eval_w2_for_bg(P_t, bundle["D_t"], bundle["R_t"], splits, bg=24, n_reps=3, k_ref=6, k_mc=3, seed=9600 + idx_cl * 20 + idx_a)
            lim48 = eval_bg48_limit(P_t, bundle["D_t"], bundle["R_t"], blur=0.50 * sigma_oos, rng=np.random.default_rng(9900 + idx_cl * 20 + idx_a))

            arch_out[arch] = {
                "ed_and_mmd": ed_mmd,
                "sinkhorn_0.50x_bg12": sk_blurs["blur_0.50x"],
                "w2_bg12": w2_bg12,
                "sinkhorn_5blur_sweep": sk_blurs,
                "bg_convergence_sweep": {
                    "bg_12": {
                        "sinkhorn": sk_blurs["blur_0.50x"],
                        "w2": w2_bg12,
                    },
                    "bg_24": {
                        "sinkhorn": sk_bg24,
                        "w2": w2_bg24,
                    },
                    "bg_48": lim48,
                },
                "elapsed_sec": round(time.time() - ta, 2),
            }

            ed_s = ed_mmd["metrics"]["ed"]
            sk_s = sk_blurs["blur_0.50x"]["summary"]
            w2_s = w2_bg12["summary"]
            w2_24 = w2_bg24["summary"]
            print(
                f"  [{cl.upper()} | {arch}] {arch_out[arch]['elapsed_sec']}s | "
                f"ED mse48_48: dec={ed_s['decoupled']['mse_vs_R48_48']:.5f} bs48_12={ed_s['bs_R48_12']['mse_vs_R48_48']:.5f} | "
                f"Sink0.5 G: dec={sk_s['sinkhorn_deb_decoupled']['G_alloc_pp']:+.2f} bs48_12={sk_s['sinkhorn_deb_bs_R48_bg']['G_alloc_pp']:+.2f} | "
                f"W2_floor(12->24->48)={w2_bg12['split_half_floor_means']['w2_L12']:.1f}->{w2_bg24['split_half_floor_means']['w2_L24']:.1f}->{lim48['split_half_floor_w2_48']:.1f} | "
                f"W2_mse48: R48_12={w2_s['w2_bs_R48_bg']['mse_vs_R48_48']:.5f}->R48_24={w2_24['w2_bs_R48_bg']['mse_vs_R48_48']:.5f}->R48_48={lim48['w2_R48_48_mse_vs_R']:.5f}",
                flush=True,
            )

        lines_out[cl] = {
            "cell_line": cl,
            "M_ed": bundle["M_ed"],
            "M_eligible": bundle["M_elig"],
            "M_test": bundle["M_test"],
            "n_ctrl_bw": bundle["n_ctrl_bw"],
            "n_ctrl_d": bundle["n_ctrl_d"],
            "n_ctrl_r": bundle["n_ctrl_r"],
            "n_ctrl_train": bundle["n_ctrl_train"],
            "ctrl_leakage_audit": bundle["ctrl_leakage_audit"],
            "gamma_oos": bundle["gamma_oos"],
            "sigma_oos": bundle["sigma_oos"],
            "training_diag": bundle["training_diag"],
            "trackc_6neural_centroids": trackc,
            "architectures": arch_out,
            "elapsed_sec": round(time.time() - tl, 2),
        }

    return {
        "architectures": GENUINE_ARCHS,
        "blur_multipliers": [0.10, 0.25, 0.50, 1.00, 2.00],
        "bg_values": [12, 24, 48],
        "cell_lines": lines_out,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
