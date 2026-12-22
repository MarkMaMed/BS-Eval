#!/usr/bin/env python3
"""
TCBB Round 2 Track C Extension (bit-identical 20 paired splits as tcbb_trackc.json, zero RNG perturbation):
Adds:
  - os12_debiased: single-draw equal-budget debiased (b=12, K_MC=1, D_hat^2) -> cleanly separates
                   budget standardization (b=12, K=1) from MC U-stat averaging (K=20).
  - emp_bayes_diag: per-gene heteroscedastic diagonal James-Stein shrinkage
                    hat_mu_{u,g} = lam_{u,g} bar_Y_{u,g} + (1 - lam_{u,g}) grand_mean_g,
                    lam_{u,g} = tau_g^2 / (tau_g^2 + v_{u,g}) (0 if tau_g^2 <= 1e-12).
"""
import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_tcbb_factorial_upgrade as base


@torch.no_grad()
def compute_eb_diag(pool_list_t):
    M = len(pool_list_t)
    D = pool_list_t[0].shape[1]
    dev = pool_list_t[0].device
    means = torch.empty((M, D), device=dev, dtype=torch.float64)
    v_ug = torch.empty((M, D), device=dev, dtype=torch.float64)
    for i in range(M):
        sub = pool_list_t[i].to(torch.float64)
        ni = sub.shape[0]
        m_i = sub.mean(dim=0)
        means[i] = m_i
        xc = sub - m_i.unsqueeze(0)
        v_ug[i] = (xc * xc).sum(dim=0) / float(max(ni * (ni - 1), 1))
    gmean = means.mean(dim=0, keepdim=True)
    tot_var_g = ((means - gmean) ** 2).sum(dim=0) / float(max(M - 1, 1))
    mean_v_g = v_ug.mean(dim=0)
    tau2_g = torch.clamp(tot_var_g - mean_v_g, min=0.0)
    denom = tau2_g.unsqueeze(0) + v_ug
    lam = torch.where(
        (tau2_g.unsqueeze(0) > 1e-12) & (denom > 1e-12),
        tau2_g.unsqueeze(0) / denom.clamp(min=1e-12),
        torch.zeros_like(v_ug),
    )
    return (lam * means + (1.0 - lam) * gmean).to(torch.float32)


def eval_cl(cl, align_info):
    import anndata as ad
    import pandas as pd
    t0 = time.time()
    base.seed_everything(42)
    rng = np.random.default_rng(42)
    ae_fit = base.fit_ahlmann_eltze_pca_linear(cl, align_info, base.RAW_DIR, base.TOML_DIR, base.DEVICE, seed=42)
    ae_p2i = {p: i for i, p in enumerate(ae_fit["test_perts"])}
    ar = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
    ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
    Xr = ar.X.toarray() if hasattr(ar.X, "toarray") else np.asarray(ar.X)
    Xp = ap.X.toarray() if hasattr(ap.X, "toarray") else np.asarray(ap.X)
    Xr = np.asarray(Xr, dtype=np.float32)
    Xp = np.asarray(Xp, dtype=np.float32)
    gr = np.array([str(g) for g in ar.obs["gene"].values])
    gp = np.array([str(g) for g in ap.obs["gene"].values])
    cr = np.where(gr == "non-targeting")[0]
    cp = np.where(gp == "non-targeting")[0]
    rng.shuffle(cr)
    c_d_idx, c_r_idx = cr[: len(cr) // 2], cr[len(cr) // 2 :]
    cd_m, cr_m, cp_m = Xr[c_d_idx].mean(axis=0), Xr[c_r_idx].mean(axis=0), Xp[cp].mean(axis=0)
    ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
    p2i = {p: i for i, p in enumerate(list(ind["test_perts"]))}
    cc = ind["calib_centroid"].astype(np.float32)
    vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
    common_perts = sorted([p for p in set(gr) & set(gp) & set(p2i) & set(ae_p2i) if p != "non-targeting"])
    Q_st_common_l = [((Xp[np.where(gp == p)[0]] - cp_m).astype(np.float32).mean(axis=0) - cc) for p in common_perts]
    ii_common = [p2i[p] for p in common_perts]
    ae_ii_common = [ae_p2i[p] for p in common_perts]
    Q_st_common = torch.tensor(np.vstack(Q_st_common_l), device=base.DEVICE)
    all_models_common = {
        "STATE_Official": Q_st_common,
        "CrossLine_Ridge": torch.tensor(ind["CrossLine_Ridge"][ii_common] - cc[None, :], device=base.DEVICE),
        "CPA_Disentangled_AE": torch.tensor(ind["CPA_Disentangled_AE"][ii_common] - cc[None, :], device=base.DEVICE),
        "Energy_SetNN": torch.tensor(ind["Energy_SetNN"][ii_common] - cc[None, :], device=base.DEVICE),
        "CrossLine_MLP": torch.tensor(ind["CrossLine_MLP"][ii_common] - cc[None, :], device=base.DEVICE),
        "CrossLine_Mean": torch.tensor(ind["CrossLine_Mean"][ii_common] - cc[None, :], device=base.DEVICE),
        "GEARS_CoExpr_GNN": torch.tensor(ind["GEARS_CoExpr_GNN"][ii_common] - cc[None, :], device=base.DEVICE),
        "Linear_Ridge_ZeroShot": torch.tensor(ind["Linear_Ridge_ZeroShot"][ii_common] - cc[None, :], device=base.DEVICE),
        "AhlmannEltze_PCA_Linear": torch.tensor(ae_fit["preds"][ae_ii_common] - cc[None, :], device=base.DEVICE),
        "Perturbed_Centroid": torch.zeros_like(Q_st_common),
        "NoPerturb_Control": torch.tensor(-np.tile(cc[None, :], (len(common_perts), 1)), device=base.DEVICE),
    }
    elig = [p for p in common_perts if vcr[p] >= 96 and vcp[p] >= 48]
    elig_idx = [common_perts.index(p) for p in elig]
    M = len(elig)
    real_models = {mn: all_models_common[mn][elig_idx] for mn in all_models_common}
    names_11 = list(real_models.keys())
    names_10 = [mn for mn in names_11 if mn != "AhlmannEltze_PCA_Linear"]

    D48_l, R48_l = [], []
    for p in elig:
        ir = np.where(gr == p)[0]
        rng.shuffle(ir)
        R48_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
        D48_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
    D48_t = torch.tensor(np.stack(D48_l, axis=0), device=base.DEVICE)
    R48_t = torch.tensor(np.stack(R48_l, axis=0), device=base.DEVICE)
    G_r48 = R48_t.mean(dim=1)
    v_r48 = R48_t.var(dim=1, unbiased=True).sum(dim=1) / 48.0
    ref48_plug = {mn: base.pairwise_win_rate_ext_f64(real_models[mn], G_r48, "sq_l2").cpu().numpy() for mn in names_11}
    ref48_deb = {mn: base.pairwise_win_rate_ext_f64(real_models[mn], G_r48, "sq_l2_var_sub", var_diag=v_r48).cpu().numpy() for mn in names_11}
    ref12_plug = {mn: np.zeros(M, dtype=np.float64) for mn in names_11}
    ref12_deb = {mn: np.zeros(M, dtype=np.float64) for mn in names_11}
    for _ in range(40):
        ri = torch.tensor(np.array([rng.choice(48, 12, replace=False) for _ in range(M)]), device=base.DEVICE, dtype=torch.long)
        sub12 = torch.gather(R48_t, 1, ri.unsqueeze(-1).expand(-1, -1, base.N_HVG))
        G12 = sub12.mean(dim=1)
        v12 = sub12.var(dim=1, unbiased=True).sum(dim=1) / 12.0
        for mn, Qm in real_models.items():
            ref12_plug[mn] += base.pairwise_win_rate_ext_f64(Qm, G12, "sq_l2").cpu().numpy() / 40.0
            ref12_deb[mn] += base.pairwise_win_rate_ext_f64(Qm, G12, "sq_l2_var_sub", var_diag=v12).cpu().numpy() / 40.0

    N_REPS = 20
    ESTS = ["os12_debiased", "emp_bayes_diag"]
    rep_scores = {e: [] for e in ESTS}
    gaps_cross = {e: {mn: [] for mn in names_11} for e in ESTS}
    for _rep in range(N_REPS):
        pm = rng.permutation(M)
        ih = np.zeros(M, dtype=bool)
        ih[pm[: M // 2]] = True
        ih_t = torch.tensor(ih, device=base.DEVICE)
        pA, pB = [], []
        Gos = torch.empty((M, base.N_HVG), device=base.DEVICE)
        Gos_B = torch.empty((M, base.N_HVG), device=base.DEVICE)
        vos = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        vos_B = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        for i in range(M):
            pi = rng.permutation(48)
            pA.append(D48_t[i, pi[:48] if ih[i] else pi[:12]])
            pB.append(D48_t[i, pi[:12] if ih[i] else pi[:48]])
            c_os = D48_t[i, pi[:12]]
            Gos[i] = c_os.mean(dim=0)
            vos[i] = c_os.to(torch.float64).var(dim=0, unbiased=True).sum() / 12.0
            pi2 = rng.permutation(48)
            c_osB = D48_t[i, pi2[:12]]
            Gos_B[i] = c_osB.mean(dim=0)
            vos_B[i] = c_osB.to(torch.float64).var(dim=0, unbiased=True).sum() / 12.0
        _ = base.mc_budget_ustat_ext_paired(
            real_models, pA, 12, 20, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t
        )
        G_ebd_A = compute_eb_diag(pA)
        G_ebd_B = compute_eb_diag(pB)
        d_rep = {e: {} for e in ESTS}
        for mn, Qm in real_models.items():
            d_rep["os12_debiased"][mn] = base.pairwise_win_rate_ext_f64(Qm, Gos, "sq_l2_var_sub", var_diag=vos).cpu().numpy()
            d_rep["emp_bayes_diag"][mn] = base.pairwise_win_rate_ext_f64(Qm, G_ebd_A, "sq_l2").cpu().numpy()
            _, _, g_osd = base.allocation_gap_ext_paired_f64(Qm, Gos, Gos_B, ih_t, "sq_l2_var_sub", var_A=vos, var_B=vos_B)
            _, _, g_ebd = base.allocation_gap_ext_paired_f64(Qm, G_ebd_A, G_ebd_B, ih_t, "sq_l2")
            gaps_cross["os12_debiased"][mn].append(g_osd)
            gaps_cross["emp_bayes_diag"][mn].append(g_ebd)
        for e in ESTS:
            rep_scores[e].append(d_rep[e])

    refs = {"vs_ref48_plugin": ref48_plug, "vs_ref48_debiased": ref48_deb, "vs_ref12_plugin": ref12_plug, "vs_ref12_debiased": ref12_deb}
    sets_out = {}
    for sname, mnames in [("6_active", base.ACTIVE_6), ("7_active", base.ACTIVE_7), ("10_predictors", names_10), ("11_predictors", names_11)]:
        sets_out[sname] = {}
        for rname, rdict in refs.items():
            sets_out[sname][rname] = {}
            ref_macros = np.array([float(rdict[m].mean()) for m in mnames])
            for e in ESTS:
                W_mat = {m: np.vstack([rep_scores[e][r][m] for r in range(N_REPS)]) for m in mnames}
                est_macros = np.array([float(W_mat[m].mean()) for m in mnames])
                from scipy.stats import kendalltau
                tau_obs = float(kendalltau(np.round(est_macros, 10), np.round(ref_macros, 10)).statistic)
                revs, top1s, jacc3s = [], [], []
                ref_ord = np.argsort(-ref_macros)
                ref_top1 = ref_ord[0]
                ref_top3 = set(ref_ord[:3])
                for r in range(N_REPS):
                    rm = np.array([float(W_mat[m][r].mean()) for m in mnames])
                    cnt = 0
                    for a_i in range(len(mnames)):
                        for b_i in range(a_i + 1, len(mnames)):
                            dr = ref_macros[a_i] - ref_macros[b_i]
                            de = rm[a_i] - rm[b_i]
                            if abs(dr) > 1e-10 and abs(de) > 1e-10 and (dr * de < 0):
                                cnt += 1
                    revs.append(cnt)
                    ord_r = np.argsort(-rm)
                    top1s.append(1.0 if ord_r[0] == ref_top1 else 0.0)
                    jacc3s.append(len(ref_top3 & set(ord_r[:3])) / float(len(ref_top3 | set(ord_r[:3]))))
                top1_sc = 1.0 if np.argsort(-est_macros)[0] == ref_top1 else 0.0
                st_mse = float(np.mean([(W_mat["STATE_Official"][r] - rdict["STATE_Official"]) ** 2 for r in range(N_REPS)]))
                all_mse = float(np.mean([np.mean([(W_mat[m][r] - rdict[m]) ** 2 for r in range(N_REPS)]) for m in mnames]))
                sets_out[sname][rname][e] = {
                    "tau_obs": tau_obs,
                    "rev_mean": float(np.mean(revs)),
                    "rev_q90": float(np.quantile(revs, 0.90)),
                    "rev_per_rep": [int(x) for x in revs],
                    "top1_hit_rep_rate": float(np.mean(top1s)),
                    "top1_hit_mean_score": top1_sc,
                    "top3_jaccard_rep": float(np.mean(jacc3s)),
                    "state_mse": st_mse,
                    "all_model_mse": all_mse,
                }
    out = {
        "cell_line": cl,
        "M_elig": M,
        "elapsed_sec": round(time.time() - t0, 2),
        "delta_alloc_cross_state_pp": {e: float(np.mean(gaps_cross[e]["STATE_Official"])) for e in ESTS},
        "delta_alloc_cross_active6_mean_abs_pp": {
            e: float(np.mean([abs(np.mean(gaps_cross[e][mn])) for mn in base.ACTIVE_6])) for e in ESTS
        },
        "sets": sets_out,
    }
    return out


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "frozen_results" / "tcbb_trackc_r2_ext.json")
    with open(base.ALIGN_PATH) as f:
        align_info = json.load(f)
    per_line = {cl: eval_cl(cl, align_info) for cl in base.CELL_LINES}
    agg = {}
    for sname in ["6_active", "7_active", "10_predictors", "11_predictors"]:
        agg[sname] = {}
        for rname in ["vs_ref48_plugin", "vs_ref48_debiased", "vs_ref12_plugin", "vs_ref12_debiased"]:
            agg[sname][rname] = {}
            for e in ["os12_debiased", "emp_bayes_diag"]:
                rows = [per_line[cl]["sets"][sname][rname][e] for cl in base.CELL_LINES]
                agg[sname][rname][e] = {
                    "mean_tau": float(np.mean([r["tau_obs"] for r in rows])),
                    "mean_rev": float(np.mean([r["rev_mean"] for r in rows])),
                    "mean_q90": float(np.mean([r["rev_q90"] for r in rows])),
                    "mean_top1_rep": float(np.mean([r["top1_hit_rep_rate"] for r in rows])),
                    "mean_top1_score": float(np.mean([r["top1_hit_mean_score"] for r in rows])),
                    "mean_top3_jaccard": float(np.mean([r["top3_jaccard_rep"] for r in rows])),
                    "mean_state_mse": float(np.mean([r["state_mse"] for r in rows])),
                    "mean_all_model_mse": float(np.mean([r["all_model_mse"] for r in rows])),
                }
    with open(out_path, "w") as f:
        json.dump({"experiment": "tcbb_trackc_r2_addendum", "agg": agg, "per_line": per_line}, f, indent=2)
    print(f"[ALL R2-EXT DONE] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
