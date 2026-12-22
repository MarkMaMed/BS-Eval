#!/usr/bin/env python3
"""
TCBB Fresh Paired Track C Extension (bit-identical 20 paired splits as tcbb_trackc.json):
Evaluates on the exact fresh paired 2x2 Track C splits across 6_active, 10_predictors, and 11_predictors:
  1. NormScaled Cosine PDS: Raw, OS12 (K=1), BS-PlugIn (K=20)
  2. Systema Orthogonal Axis Projection P_perp(v) = v - (v^T u_sys) u_sys (u_sys = C_cal / ||C_cal||_2):
     Raw, Raw-Debiased, OS12, OS12-Deb, BS-PlugIn, BS-Debiased (with exact float64 common-translation invariance check)

Note: Requires the local Replogle22 raw/STATE data directories configured via environment variables
(BS_EVAL_DATA_ROOT, BS_EVAL_STATE_DIR, BS_EVAL_PRED_DIR, BS_EVAL_TOML_DIR, BS_EVAL_ALIGN_PATH) as in run_tcbb_factorial_upgrade.py.
"""
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_tcbb_factorial_upgrade as base
from reb5_baselines import compute_dist_matrix_ext_f64


@torch.no_grad()
def project_out_axis(X, u_unit):
    """Orthogonal projection P_perp(v) = v - (v^T u_sys) u_sys."""
    proj = (X @ u_unit).unsqueeze(-1) * u_unit.unsqueeze(0)
    return X - proj


@torch.no_grad()
def test_common_translation_invariance(Q, G, var_diag, c_vec):
    """Verify common-translation invariance of plug-in and variance-debiased squared L2 in float64."""
    Q64, G64, c64 = Q.to(torch.float64), G.to(torch.float64), c_vec.to(torch.float64)
    d0 = compute_dist_matrix_ext_f64(Q64, G64, "sq_l2")
    d1 = compute_dist_matrix_ext_f64(Q64 + c64.unsqueeze(0), G64 + c64.unsqueeze(0), "sq_l2")
    err_plug = float((d0 - d1).abs().max().item())
    d0d = compute_dist_matrix_ext_f64(Q64, G64, "sq_l2_var_sub", var_diag=var_diag)
    d1d = compute_dist_matrix_ext_f64(Q64 + c64.unsqueeze(0), G64 + c64.unsqueeze(0), "sq_l2_var_sub", var_diag=var_diag)
    err_deb = float((d0d - d1d).abs().max().item())
    return max(err_plug, err_deb)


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

    cc_t = torch.tensor(cc, device=base.DEVICE, dtype=torch.float32)
    u_sys = cc_t / cc_t.norm().clamp(min=1e-12)
    models_proj = {mn: project_out_axis(Qm, u_sys) for mn, Qm in real_models.items()}

    D48_l, R48_l = [], []
    for p in elig:
        ir = np.where(gr == p)[0]
        rng.shuffle(ir)
        R48_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
        D48_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
    D48_t = torch.tensor(np.stack(D48_l, axis=0), device=base.DEVICE)
    R48_t = torch.tensor(np.stack(R48_l, axis=0), device=base.DEVICE)
    D48_p = D48_t - ((D48_t @ u_sys).unsqueeze(-1) * u_sys.view(1, 1, -1))
    R48_p = R48_t - ((R48_t @ u_sys).unsqueeze(-1) * u_sys.view(1, 1, -1))

    G_r48 = R48_t.mean(dim=1)
    v_r48 = R48_t.var(dim=1, unbiased=True).sum(dim=1) / 48.0
    trans_err = test_common_translation_invariance(real_models["STATE_Official"], G_r48, v_r48, cc_t)
    assert trans_err < 1e-10, f"Translation invariance error {trans_err}"

    G_r48_p = R48_p.mean(dim=1)
    v_r48_p = R48_p.var(dim=1, unbiased=True).sum(dim=1) / 48.0

    ref48_pds = {mn: base.pairwise_win_rate_ext_f64(real_models[mn], G_r48, "norm_scaled_cos_pds").cpu().numpy() for mn in names_11}
    ref48_sys_plug = {mn: base.pairwise_win_rate_ext_f64(models_proj[mn], G_r48_p, "sq_l2").cpu().numpy() for mn in names_11}
    ref48_sys_deb = {mn: base.pairwise_win_rate_ext_f64(models_proj[mn], G_r48_p, "sq_l2_var_sub", var_diag=v_r48_p).cpu().numpy() for mn in names_11}

    for _ in range(40):
        _ = np.array([rng.choice(48, 12, replace=False) for _ in range(M)])

    N_REPS = 20
    pds_ests = ["raw", "os12", "bs_plugin"]
    sys_ests = ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased"]
    pds_scores = {e: [] for e in pds_ests}
    pds_gaps = {e: {mn: [] for mn in names_11} for e in pds_ests}
    sys_scores = {e: [] for e in sys_ests}
    sys_gaps = {e: {mn: [] for mn in names_11} for e in sys_ests}

    for _rep in range(N_REPS):
        pm = rng.permutation(M)
        ih = np.zeros(M, dtype=bool)
        ih[pm[: M // 2]] = True
        ih_t = torch.tensor(ih, device=base.DEVICE)
        pA, pB, pAp, pBp = [], [], [], []
        GA = torch.empty((M, base.N_HVG), device=base.DEVICE)
        GB = torch.empty((M, base.N_HVG), device=base.DEVICE)
        GAp = torch.empty((M, base.N_HVG), device=base.DEVICE)
        GBp = torch.empty((M, base.N_HVG), device=base.DEVICE)
        vAp = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        vBp = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        Gos = torch.empty((M, base.N_HVG), device=base.DEVICE)
        GosB = torch.empty((M, base.N_HVG), device=base.DEVICE)
        Gosp = torch.empty((M, base.N_HVG), device=base.DEVICE)
        GosBp = torch.empty((M, base.N_HVG), device=base.DEVICE)
        vosp = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        vosBp = torch.empty(M, device=base.DEVICE, dtype=torch.float64)
        for i in range(M):
            pi = rng.permutation(48)
            ia = pi[:48] if ih[i] else pi[:12]
            ib = pi[:12] if ih[i] else pi[:48]
            pA.append(D48_t[i, ia]); pB.append(D48_t[i, ib])
            pAp.append(D48_p[i, ia]); pBp.append(D48_p[i, ib])
            GA[i] = D48_t[i, ia].mean(dim=0); GB[i] = D48_t[i, ib].mean(dim=0)
            GAp[i] = D48_p[i, ia].mean(dim=0); GBp[i] = D48_p[i, ib].mean(dim=0)
            vAp[i] = D48_p[i, ia].to(torch.float64).var(dim=0, unbiased=True).sum() / float(len(ia))
            vBp[i] = D48_p[i, ib].to(torch.float64).var(dim=0, unbiased=True).sum() / float(len(ib))
            c1 = pi[:12]
            Gos[i] = D48_t[i, c1].mean(dim=0); Gosp[i] = D48_p[i, c1].mean(dim=0)
            vosp[i] = D48_p[i, c1].to(torch.float64).var(dim=0, unbiased=True).sum() / 12.0
            pi2 = rng.permutation(48); c2 = pi2[:12]
            GosB[i] = D48_t[i, c2].mean(dim=0); GosBp[i] = D48_p[i, c2].mean(dim=0)
            vosBp[i] = D48_p[i, c2].to(torch.float64).var(dim=0, unbiased=True).sum() / 12.0

        rng_pds = copy.deepcopy(rng)
        rng_sys = copy.deepcopy(rng)
        _ = base.mc_budget_ustat_ext_paired(real_models, pA, 12, 20, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t)
        bs_pds = base.mc_budget_ustat_ext_paired(real_models, pA, 12, 20, ["norm_scaled_cos_pds"], rng_pds, include_debiased_sq_l2=False, pool_B_list_t=pB, ih_t=ih_t)
        bs_sys = base.mc_budget_ustat_ext_paired(models_proj, pAp, 12, 20, ["sq_l2"], rng_sys, include_debiased_sq_l2=True, pool_B_list_t=pBp, ih_t=ih_t)

        rp = {e: {} for e in pds_ests}
        rs = {e: {} for e in sys_ests}
        for mn in names_11:
            Qm, Qp = real_models[mn], models_proj[mn]
            rp["raw"][mn] = base.pairwise_win_rate_ext_f64(Qm, GA, "norm_scaled_cos_pds").cpu().numpy()
            rp["os12"][mn] = base.pairwise_win_rate_ext_f64(Qm, Gos, "norm_scaled_cos_pds").cpu().numpy()
            rp["bs_plugin"][mn] = bs_pds["norm_scaled_cos_pds"][mn]["W"]
            pds_gaps["raw"][mn].append(base.allocation_gap_ext_paired_f64(Qm, GA, GB, ih_t, "norm_scaled_cos_pds")[2])
            pds_gaps["os12"][mn].append(base.allocation_gap_ext_paired_f64(Qm, Gos, GosB, ih_t, "norm_scaled_cos_pds")[2])
            pds_gaps["bs_plugin"][mn].append(bs_pds["norm_scaled_cos_pds"][mn]["delta_alloc_cross_pp"])

            rs["raw"][mn] = base.pairwise_win_rate_ext_f64(Qp, GAp, "sq_l2").cpu().numpy()
            rs["raw_debiased"][mn] = base.pairwise_win_rate_ext_f64(Qp, GAp, "sq_l2_var_sub", var_diag=vAp).cpu().numpy()
            rs["os12"][mn] = base.pairwise_win_rate_ext_f64(Qp, Gosp, "sq_l2").cpu().numpy()
            rs["os12_debiased"][mn] = base.pairwise_win_rate_ext_f64(Qp, Gosp, "sq_l2_var_sub", var_diag=vosp).cpu().numpy()
            rs["bs_plugin"][mn] = bs_sys["sq_l2"][mn]["W"]
            rs["bs_debiased"][mn] = bs_sys["sq_l2_bs_debiased"][mn]["W"]
            sys_gaps["raw"][mn].append(base.allocation_gap_ext_paired_f64(Qp, GAp, GBp, ih_t, "sq_l2")[2])
            sys_gaps["raw_debiased"][mn].append(base.allocation_gap_ext_paired_f64(Qp, GAp, GBp, ih_t, "sq_l2_var_sub", var_A=vAp, var_B=vBp)[2])
            sys_gaps["os12"][mn].append(base.allocation_gap_ext_paired_f64(Qp, Gosp, GosBp, ih_t, "sq_l2")[2])
            sys_gaps["os12_debiased"][mn].append(base.allocation_gap_ext_paired_f64(Qp, Gosp, GosBp, ih_t, "sq_l2_var_sub", var_A=vosp, var_B=vosBp)[2])
            sys_gaps["bs_plugin"][mn].append(bs_sys["sq_l2"][mn]["delta_alloc_cross_pp"])
            sys_gaps["bs_debiased"][mn].append(bs_sys["sq_l2_bs_debiased"][mn]["delta_alloc_cross_pp"])

        for e in pds_ests:
            pds_scores[e].append(rp[e])
        for e in sys_ests:
            sys_scores[e].append(rs[e])

    def summarize(scores, gaps, ref_dict, ests):
        out = {
            "state_dalloc_pp": {e: float(np.mean(gaps[e]["STATE_Official"])) for e in ests},
            "act6_mean_abs_dalloc_pp": {e: float(np.mean([abs(np.mean(gaps[e][mn])) for mn in base.ACTIVE_6])) for e in ests},
            "sets": {},
        }
        for sname, mnames in [("6_active", base.ACTIVE_6), ("10_predictors", names_10), ("11_predictors", names_11)]:
            out["sets"][sname] = {}
            ref_m = np.array([float(ref_dict[m].mean()) for m in mnames])
            ref_ord = np.argsort(-ref_m); ref_t1 = ref_ord[0]; ref_t3 = set(ref_ord[:3])
            for e in ests:
                W = {m: np.vstack([scores[e][r][m] for r in range(N_REPS)]) for m in mnames}
                est_m = np.array([float(W[m].mean()) for m in mnames])
                tau = float(kendalltau(np.round(est_m, 10), np.round(ref_m, 10)).statistic)
                revs, t1s, j3s = [], [], []
                for r in range(N_REPS):
                    rm = np.array([float(W[m][r].mean()) for m in mnames])
                    cnt = sum(
                        1 for a in range(len(mnames)) for b in range(a + 1, len(mnames))
                        if abs(ref_m[a] - ref_m[b]) > 1e-10 and abs(rm[a] - rm[b]) > 1e-10 and (ref_m[a] - ref_m[b]) * (rm[a] - rm[b]) < 0
                    )
                    revs.append(cnt)
                    or_r = np.argsort(-rm)
                    t1s.append(1.0 if or_r[0] == ref_t1 else 0.0)
                    j3s.append(len(ref_t3 & set(or_r[:3])) / float(len(ref_t3 | set(or_r[:3]))))
                out["sets"][sname][e] = {
                    "tau_obs": tau,
                    "rev_mean": float(np.mean(revs)),
                    "rev_per_rep": [int(x) for x in revs],
                    "top1_rep": float(np.mean(t1s)),
                    "top1_mean": 1.0 if np.argsort(-est_m)[0] == ref_t1 else 0.0,
                    "top3_jaccard": float(np.mean(j3s)),
                    "state_mse": float(np.mean([(W["STATE_Official"][r] - ref_dict["STATE_Official"]) ** 2 for r in range(N_REPS)])),
                    "all_model_mse": float(np.mean([np.mean([(W[m][r] - ref_dict[m]) ** 2 for r in range(N_REPS)]) for m in mnames])),
                }
        return out

    return {
        "cell_line": cl,
        "M_elig": M,
        "elapsed_sec": round(time.time() - t0, 2),
        "common_translation_invariance_max_err": trans_err,
        "norm_scaled_pds": summarize(pds_scores, pds_gaps, ref48_pds, pds_ests),
        "systema_proj_vs_r48_plug": summarize(sys_scores, sys_gaps, ref48_sys_plug, sys_ests),
        "systema_proj_vs_r48_deb": summarize(sys_scores, sys_gaps, ref48_sys_deb, sys_ests),
    }


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "frozen_results" / "tcbb_trackc_r3_pds_sysproj.json")
    with open(base.ALIGN_PATH) as f:
        align_info = json.load(f)
    per_line = {cl: eval_cl(cl, align_info) for cl in base.CELL_LINES}
    agg = {}
    for suite, ests in [
        ("norm_scaled_pds", ["raw", "os12", "bs_plugin"]),
        ("systema_proj_vs_r48_plug", ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased"]),
        ("systema_proj_vs_r48_deb", ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased"]),
    ]:
        agg[suite] = {}
        for sname in ["6_active", "10_predictors", "11_predictors"]:
            agg[suite][sname] = {}
            for e in ests:
                rows = [per_line[cl][suite]["sets"][sname][e] for cl in base.CELL_LINES]
                agg[suite][sname][e] = {
                    "mean_state_dalloc_pp": float(np.mean([per_line[cl][suite]["state_dalloc_pp"][e] for cl in base.CELL_LINES])),
                    "mean_abs_state_dalloc_pp": float(np.mean([abs(per_line[cl][suite]["state_dalloc_pp"][e]) for cl in base.CELL_LINES])),
                    "mean_act6_abs_dalloc_pp": float(np.mean([per_line[cl][suite]["act6_mean_abs_dalloc_pp"][e] for cl in base.CELL_LINES])),
                    "mean_tau": float(np.mean([r["tau_obs"] for r in rows])),
                    "mean_rev": float(np.mean([r["rev_mean"] for r in rows])),
                    "mean_top1_rep": float(np.mean([r["top1_rep"] for r in rows])),
                    "mean_top1_score": float(np.mean([r["top1_mean"] for r in rows])),
                    "mean_top3_jaccard": float(np.mean([r["top3_jaccard"] for r in rows])),
                    "mean_all_model_mse": float(np.mean([r["all_model_mse"] for r in rows])),
                }
    with open(out_path, "w") as f:
        json.dump({"experiment": "tcbb_trackc_r3_pds_sysproj", "agg": agg, "per_line": per_line}, f, indent=2)
    print(f"[ALL R3 DONE] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
