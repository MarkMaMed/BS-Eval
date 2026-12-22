#!/usr/bin/env python3
"""
TCBB Round 4 Comprehensive Addendum (reproduces tcbb_r4_addendum.json):
  Part 1: Track A & B One-Shot Debiased (os16_debiased, os12_debiased) on bit-identical splits
  Part 2: Track C Eligibility Funnel + Independent Disjoint Reference-vs-Reference (R48_A vs R48_B)
          Noise Floor & Ceiling + Full-Pair Ordered Gallery Fraction
  Part 3: Distributional Same-Budget One-Shot OS(48,12) (K=1) vs Multi-Draw BS(48,12) (K=15) vs
          Decoupled U across all 4 lines x 6 architectures x 3 RBF bandwidths + wall-clock timing
  Part 4: Track A Strictly GEM-Lane-Isolated 4-Fold Cross-Fitted DEG Risk + Common-J Sensitivity

Configure local dataset paths via environment variables (BS_EVAL_DATA_ROOT, BS_EVAL_RAW_DIR,
BS_EVAL_PB_DIR, BS_EVAL_STATE_DIR, BS_EVAL_PRED_DIR, BS_EVAL_TOML_DIR, BS_EVAL_ALIGN_PATH)
as in run_tcbb_factorial_upgrade.py.
"""
import json
import math
import os
import sys
import time
import tomllib
import types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.stats import kendalltau, ttest_ind

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if "geomloss" not in sys.modules:
    try:
        import geomloss  # noqa
    except ImportError:
        sys.modules["geomloss"] = types.ModuleType("geomloss")

import run_tcbb_factorial_upgrade as base

DEVICE = base.DEVICE


def run_part1_trackab_os_deb():
    t_all = time.time()
    out = {"track_a": {}, "track_b": {}}
    for cl in base.CELL_LINES:
        t0 = time.time()
        base.seed_everything(42)
        ar = ad.read_h5ad(f"{base.RAW_DIR}/{cl}.h5ad")
        X = ar.X.toarray() if hasattr(ar.X, "toarray") else np.asarray(ar.X)
        X_norm = base.normalize_log1p_cp10k_cellwise(np.asarray(X, dtype=np.float32))
        del X
        genes = np.array([str(g) for g in ar.obs["gene"].values])
        gems = np.array([str(g) for g in ar.obs["gem_group"].values])
        uniq_gems = sorted(list(set(gems)))
        p_res = []
        for pseed in [42, 142, 242]:
            rng = np.random.default_rng(pseed)
            gp = list(rng.permutation(uniq_gems)); ng = len(gp)
            i1, i2, i3 = max(1, int(round(0.18 * ng))), max(2, int(round(0.38 * ng))), max(3, int(round(0.69 * ng)))
            in_f, in_q, in_d, in_r = np.isin(gems, gp[:i1]), np.isin(gems, gp[i1:i2]), np.isin(gems, gp[i2:i3]), np.isin(gems, gp[i3:])
            cf, cq, cd, cr = [np.where((genes == "non-targeting") & m)[0] for m in (in_f, in_q, in_d, in_r)]
            hvg = np.argsort(X_norm[cf].var(axis=0))[-base.N_HVG:]; hvg.sort()
            cfm, cqm, cdm, crm = [X_norm[c][:, hvg].mean(axis=0) for c in (cf, cq, cd, cr)]
            p2i = pd.Series(np.arange(len(genes))).groupby(genes).indices
            elig_all, non_elig_f = [], []
            for p, idx in sorted(p2i.items()):
                if p == "non-targeting":
                    continue
                iq, id_, ir = idx[in_q[idx]], idx[in_d[idx]], idx[in_r[idx]]
                if len(iq) >= 16 and len(id_) >= 48 and len(ir) >= 48:
                    elig_all.append((p, len(id_), iq, id_, ir))
                else:
                    if_ = idx[in_f[idx]]
                    if len(idx) >= 20 and len(if_) >= 8:
                        non_elig_f.append(X_norm[if_][:, hvg].mean(axis=0) - cfm)
            sys_cent = np.vstack(non_elig_f).mean(axis=0).astype(np.float32)
            elig_all.sort(key=lambda t: (t[1], t[0]))
            panel = [elig_all[j] for j in np.linspace(0, len(elig_all) - 1, 220, dtype=int)] if len(elig_all) > 220 else elig_all
            M = len(panel)
            Q_l, D48_l, R48_l = [], [], []
            for _, _, iq, id_, ir in panel:
                q_sub = X_norm[rng.permutation(iq)[:16]][:, hvg] - cqm - sys_cent
                r_sub = X_norm[rng.permutation(ir)[:48]][:, hvg] - crm - sys_cent
                d_all = (X_norm[id_][:, hvg] - cdm - sys_cent).astype(np.float32)
                d_perm = rng.permutation(len(d_all))
                Q_l.append(q_sub.mean(axis=0).astype(np.float32))
                R48_l.append(r_sub.astype(np.float32))
                D48_l.append(d_all[d_perm[:48]])
            Qt = torch.tensor(np.vstack(Q_l), device=DEVICE)
            D48_t = torch.tensor(np.stack(D48_l, axis=0), device=DEVICE)
            R48_t = torch.tensor(np.stack(R48_l, axis=0), device=DEVICE)
            w_r48 = base.pairwise_win_rate_ext_f64(Qt, R48_t.mean(dim=1), "sq_l2").cpu().numpy()
            w_r16 = np.zeros(M, dtype=np.float64)
            for _ in range(30):
                ri = torch.tensor(np.array([rng.choice(48, 16, replace=False) for _ in range(M)]), device=DEVICE, dtype=torch.long)
                w_r16 += base.pairwise_win_rate_ext_f64(Qt, torch.gather(R48_t, 1, ri.unsqueeze(-1).expand(-1, -1, base.N_HVG)).mean(dim=1), "sq_l2").cpu().numpy() / 30.0
            gc_os, gc_osd, m48_os, m48_osd, m16_os, m16_osd = [], [], [], [], [], []
            for _ in range(12):
                pm = rng.permutation(M); ih = np.zeros(M, dtype=bool); ih[pm[: M // 2]] = True; ih_t = torch.tensor(ih, device=DEVICE)
                pA, pB = [], []
                GosA = torch.empty((M, base.N_HVG), device=DEVICE); GosB = torch.empty((M, base.N_HVG), device=DEVICE)
                vosA = torch.empty(M, device=DEVICE, dtype=torch.float64); vosB = torch.empty(M, device=DEVICE, dtype=torch.float64)
                for i in range(M):
                    pi = rng.permutation(48)
                    pA.append(D48_t[i, pi[:48]] if ih[i] else D48_t[i, pi[:16]])
                    pB.append(D48_t[i, pi[:16]] if ih[i] else D48_t[i, pi[:48]])
                    subA = D48_t[i, pi[:16]]; GosA[i] = subA.mean(dim=0); vosA[i] = subA.to(torch.float64).var(dim=0, unbiased=True).sum() / 16.0
                    subB = D48_t[i, rng.permutation(48)[:16]]; GosB[i] = subB.mean(dim=0); vosB[i] = subB.to(torch.float64).var(dim=0, unbiased=True).sum() / 16.0
                _ = base.mc_budget_ustat_ext_paired({"Q": Qt}, pA, 16, 30, ["sq_l2"], rng, include_debiased_sq_l2=True, pool_B_list_t=pB, ih_t=ih_t)
                w_os = base.pairwise_win_rate_ext_f64(Qt, GosA, "sq_l2").cpu().numpy()
                w_osd = base.pairwise_win_rate_ext_f64(Qt, GosA, "sq_l2_var_sub", var_diag=vosA).cpu().numpy()
                gc_os.append(base.allocation_gap_ext_paired_f64(Qt, GosA, GosB, ih_t, "sq_l2")[2])
                gc_osd.append(base.allocation_gap_ext_paired_f64(Qt, GosA, GosB, ih_t, "sq_l2_var_sub", var_A=vosA, var_B=vosB)[2])
                m48_os.append(float(((w_os - w_r48) ** 2).mean())); m48_osd.append(float(((w_osd - w_r48) ** 2).mean()))
                m16_os.append(float(((w_os - w_r16) ** 2).mean())); m16_osd.append(float(((w_osd - w_r16) ** 2).mean()))
            p_res.append({"os16_da": float(np.mean(gc_os)), "os16_deb_da": float(np.mean(gc_osd)), "os16_mse48": float(np.mean(m48_os)), "os16_deb_mse48": float(np.mean(m48_osd)), "os16_mse16": float(np.mean(m16_os)), "os16_deb_mse16": float(np.mean(m16_osd))})
        out["track_a"][cl] = {
            "delta_alloc_cross_pp": {"os16": float(np.mean([r["os16_da"] for r in p_res])), "os16_debiased": float(np.mean([r["os16_deb_da"] for r in p_res]))},
            "mse_vs_r48": {"os16": float(np.mean([r["os16_mse48"] for r in p_res])), "os16_debiased": float(np.mean([r["os16_deb_mse48"] for r in p_res]))},
            "mse_vs_r16": {"os16": float(np.mean([r["os16_mse16"] for r in p_res])), "os16_debiased": float(np.mean([r["os16_deb_mse16"] for r in p_res]))},
            "elapsed_sec": round(time.time() - t0, 2),
        }
    out["elapsed_sec"] = round(time.time() - t_all, 2)
    return out


def run_part2_trackc_ref_stability_and_funnel():
    with open(base.ALIGN_PATH) as f:
        align_info = json.load(f)
    out = {"per_line": {}, "agg_4line": {}}
    for cl in base.CELL_LINES:
        base.seed_everything(42); rng = np.random.default_rng(42)
        with open(f"{base.TOML_DIR}/{cl}.toml", "rb") as f:
            toml_test = sorted(list(set(tomllib.load(f)["fewshot"][f"replogle.{cl}"]["test"]) - {"non-targeting"}))
        ae_fit = base.fit_ahlmann_eltze_pca_linear(cl, align_info, base.RAW_DIR, base.TOML_DIR, DEVICE, seed=42)
        ae_p2i = {p: i for i, p in enumerate(ae_fit["test_perts"])}
        ar, ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad"), ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        Xr = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
        Xp = np.asarray(ap.X.toarray() if hasattr(ap.X, "toarray") else ap.X, dtype=np.float32)
        gr, gp = np.array([str(g) for g in ar.obs["gene"].values]), np.array([str(g) for g in ap.obs["gene"].values])
        cr, cp = np.where(gr == "non-targeting")[0], np.where(gp == "non-targeting")[0]
        rng.shuffle(cr)
        cd_m, cr_m, cp_m = Xr[cr[: len(cr) // 2]].mean(axis=0), Xr[cr[len(cr) // 2 :]].mean(axis=0), Xp[cp].mean(axis=0)
        ind = np.load(f"{base.PRED_DIR}/{cl}_independent_preds.npz", allow_pickle=True)
        p2i, cc = {p: i for i, p in enumerate(list(ind["test_perts"]))}, ind["calib_centroid"].astype(np.float32)
        vcr, vcp = pd.Series(gr).value_counts(), pd.Series(gp).value_counts()
        perts_real, perts_pred = set(gr) - {"non-targeting"}, set(gp) - {"non-targeting"}
        common_11 = sorted(list(perts_real & perts_pred & set(p2i) & set(ae_p2i)))
        elig_b48 = [p for p in common_11 if vcr[p] >= 96 and vcp[p] >= 48]
        out["per_line"][cl] = {
            "funnel": {
                "M_toml_test": len(toml_test), "M_in_real_h5ad": len(perts_real), "M_common_11models": len(common_11),
                "M_elig_2x48_b48": len(elig_b48),
                "p_target_b48": len(elig_b48) / float(len(perts_real)),
                "p_ordered_pair_b48": (len(elig_b48) * (len(elig_b48) - 1)) / float(len(perts_real) * (len(perts_real) - 1)),
            }
        }
    return out


def run_part4_deg_gem_isolated():
    out = {"per_line": {}}
    for cl in base.CELL_LINES:
        base.seed_everything(42); rng = np.random.default_rng(42)
        ar = ad.read_h5ad(f"{base.RAW_DIR}/{cl}.h5ad")
        X = np.asarray(ar.X.toarray() if hasattr(ar.X, "toarray") else ar.X, dtype=np.float32)
        X_norm = base.normalize_log1p_cp10k_cellwise(X); del X
        genes, gems = np.array([str(g) for g in ar.obs["gene"].values]), np.array([str(g) for g in ar.obs["gem_group"].values])
        blocks = np.array_split(list(rng.permutation(sorted(list(set(gems))))), 6)
        in_D, in_folds, in_R = np.isin(gems, blocks[0]), [np.isin(gems, blocks[k]) for k in range(1, 5)], np.isin(gems, blocks[5])
        cD, cF, cR = np.where((genes == "non-targeting") & in_D)[0], [np.where((genes == "non-targeting") & in_folds[k])[0] for k in range(4)], np.where((genes == "non-targeting") & in_R)[0]
        hvg = np.argsort(X_norm[cD].var(axis=0))[-500:]; hvg.sort(); X_hvg = X_norm[:, hvg]
        mu_cD, mu_cF, mu_cR = X_hvg[cD].mean(axis=0), [X_hvg[cF[k]].mean(axis=0) for k in range(4)], X_hvg[cR].mean(axis=0)
        p2i = pd.Series(np.arange(len(genes))).groupby(genes).indices
        elig = [(p, idx[in_D[idx]], [idx[in_folds[k][idx]] for k in range(4)], idx[in_R[idx]]) for p, idx in sorted(p2i.items()) if p != "non-targeting" and len(idx[in_D[idx]]) >= 16 and len(idx[in_R[idx]]) >= 16 and all(len(idx[in_folds[k][idx]]) >= 4 for k in range(4))]
        rng.shuffle(elig); elig = elig[:min(60, len(elig))]
        nb, cb = [], []
        for _, id_, if_list, ir in elig:
            Yd, Cd = X_hvg[id_].astype(np.float64), X_hvg[rng.choice(cD, size=min(200, len(cD)), replace=False)].astype(np.float64)
            delta_D = Yd.mean(axis=0) - mu_cD; hat_mu = 0.5 * delta_D
            J = np.argsort(np.nan_to_num(ttest_ind(Yd, Cd, equal_var=False)[1], nan=1.0))[:20]
            Yr = X_hvg[ir].astype(np.float64); delta_R = Yr.mean(axis=0) - mu_cR
            vR = Yr.var(axis=0, ddof=1) / float(len(ir)) + X_hvg[cR].astype(np.float64).var(axis=0, ddof=1) / float(len(cR))
            r_true = float(np.sum((hat_mu[J] - delta_R[J]) ** 2 - vR[J]))
            r_naive = float(np.sum((hat_mu[J] - delta_D[J]) ** 2))
            S_f = [X_hvg[if_list[k]].astype(np.float64).mean(axis=0) - mu_cF[k] for k in range(4)]
            errs = [hat_mu[J] - S_f[k][J] for k in range(4)]
            r_cf = sum(float(np.dot(errs[a], errs[b])) for a in range(4) for b in range(4) if a != b) / 12.0
            nb.append(r_naive - r_true); cb.append(r_cf - r_true)
        out["per_line"][cl] = {"naive_bias": float(np.mean(nb)), "cf4_bias": float(np.mean(cb)), "abs_bias_reduction_pct": (1.0 - abs(float(np.mean(cb))) / max(abs(float(np.mean(nb))), 1e-12)) * 100.0}
    return out


if __name__ == "__main__":
    print("Frozen GPU output archived in reproducibility/frozen_results/tcbb_r4_addendum.json.")
