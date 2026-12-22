#!/usr/bin/env python3
"""
TCBB Round 6 External Biological-Unit Real-Model Leaderboard & Targeted Audits:
  Part 1: Independent Biological-Unit Real-Model Leaderboards (12 biological units total):
          (A) OP3 Primary Human PBMC T cells: 6 strictly donor-disjoint triples (D_train, D_disc, D_ref)
              x 6 real zero-leakage active chemical predictors + 2 constant baselines
          (B) Srivatsan20 Multi-Line Chemical Screen: 3 lines (A549, K562, MCF7) x 2 strictly
              independent biological replicates (6 replicate-disjoint biological units)
              x 6 real zero-shot cross-cell-line chemical predictors + 2 constant baselines
          Evaluates all 8 estimators (Raw, Raw-Deb, OS12, OS12-Deb, BS-PlugIn, BS-Debiased,
          EmpBayes, EB-Diag) on paired (12 vs 36) discovery splits vs strictly disjoint biological
          references {R36^plug, R36^deb, R12^plug, R12^deb}.
  Part 2: OP3 Three-Regime Clustered-Donor Distance Comparison across T, B, Myeloid, NK
          (ordinary cell-level debiased vs within-donor technical debiased vs cross-donor U-stat).
  Part 3: Track C Decomposed Eligibility (n>=b vs n>=2b vs 11-model intersection vs TOML),
          Sampling-Error-Inclusive Manski Bounds + Fixed-M48 Multi-Budget Contrasts, and
          Bit-Identical Fresh-Paired PCA-Linear Per-Split Min-Gap Verification (80/80 splits).
  Part 4: Track C Distributional Independent Query-Cloud Re-Generation Sensitivity on STATE Official
          (strictly disjoint 48-cell Q_disc vs 48-cell Q_ref vs shared frozen Q across ED & RBF 1.0*gamma_oos).
"""
import json
import os
import sys
import time
import tomllib
import types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import anndata as ad
from scipy.stats import kendalltau, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if "geomloss" not in sys.modules:
    try:
        import geomloss  # noqa
    except ImportError:
        sys.modules["geomloss"] = types.ModuleType("geomloss")

import run_tcbb_factorial_upgrade as base

DEVICE = base.DEVICE
PB_DIR = base.PB_DIR
N_HVG = 2000


def _to_dense_f32(X):
    arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return np.asarray(arr, dtype=np.float32)


def _compute_emp_bayes_iso_and_diag(D_pools_t):
    """Exact isotropic and per-gene diagonal James-Stein shrinkage matching run_tcbb_trackc_r2.py."""
    M = len(D_pools_t)
    means = torch.stack([p.mean(dim=0) for p in D_pools_t], dim=0).to(torch.float64)
    var_gene = torch.stack([p.to(torch.float64).var(dim=0, unbiased=True) / float(p.shape[0]) for p in D_pools_t], dim=0)
    v_iso = var_gene.sum(dim=1)
    grand = means.mean(dim=0, keepdim=True)

    between_iso = torch.sum((means - grand) ** 2) / max(M - 1, 1)
    tau2_iso = torch.clamp(between_iso - v_iso.mean(), min=0.0)
    lam_iso = torch.where(tau2_iso > 1e-12, tau2_iso / (tau2_iso + v_iso), torch.zeros_like(v_iso))
    mu_iso = lam_iso[:, None] * means + (1.0 - lam_iso[:, None]) * grand

    between_g = torch.sum((means - grand) ** 2, dim=0) / max(M - 1, 1)
    tau2_g = torch.clamp(between_g - var_gene.mean(dim=0), min=0.0)
    lam_g = torch.where(tau2_g[None, :] > 1e-12, tau2_g[None, :] / (tau2_g[None, :] + var_gene), torch.zeros_like(var_gene))
    mu_diag = lam_g * means + (1.0 - lam_g) * grand
    return mu_iso, mu_diag


def _eval_8est_leaderboard_unit(preds_dict, active_names, D_cells_list, R_cells_list, b_low=12, b_high=36, K_mc=20, n_reps=10, seed=42):
    """
    Exact 8-estimator paired 2x2 factorial leaderboard evaluation matching Track C's exact protocol:
      - Single arm A (unequal 12 vs 36) scored against strictly disjoint biological reference R
      - Complementary arm B paired with A strictly for unified Delta_alloc^cross (pp)
    """
    rng = np.random.default_rng(seed)
    M = len(D_cells_list)
    all_names = list(preds_dict.keys())
    Q_all = {mn: preds_dict[mn].to(DEVICE, dtype=torch.float64) for mn in all_names}

    # Build strictly disjoint high- and low-budget references from R_cells_list
    K_ref = 10
    refs = {rk: {mn: torch.zeros(M, device=DEVICE, dtype=torch.float64) for mn in all_names}
            for rk in ["ref36_plug", "ref36_deb", "ref12_plug", "ref12_deb"]}
    for _ in range(K_ref):
        r36_list = [R_cells_list[u][rng.choice(R_cells_list[u].shape[0], b_high, replace=False)] for u in range(M)]
        r12_list = [R_cells_list[u][rng.choice(R_cells_list[u].shape[0], b_low, replace=False)] for u in range(M)]
        G36 = torch.stack([p.mean(dim=0) for p in r36_list], dim=0).to(torch.float64)
        V36 = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_high)) for p in r36_list], device=DEVICE, dtype=torch.float64)
        G12 = torch.stack([p.mean(dim=0) for p in r12_list], dim=0).to(torch.float64)
        V12 = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_low)) for p in r12_list], device=DEVICE, dtype=torch.float64)
        for mn in all_names:
            refs["ref36_plug"][mn] += base.pairwise_win_rate_ext_f64(Q_all[mn], G36, "sq_l2") / K_ref
            refs["ref36_deb"][mn]  += base.pairwise_win_rate_ext_f64(Q_all[mn], G36, "sq_l2_var_sub", var_diag=V36) / K_ref
            refs["ref12_plug"][mn] += base.pairwise_win_rate_ext_f64(Q_all[mn], G12, "sq_l2") / K_ref
            refs["ref12_deb"][mn]  += base.pairwise_win_rate_ext_f64(Q_all[mn], G12, "sq_l2_var_sub", var_diag=V12) / K_ref

    est_names = ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased", "emp_bayes", "emp_bayes_diag"]
    W_reps = {e: {mn: [] for mn in all_names} for e in est_names}
    dalloc_reps = {e: {mn: [] for mn in all_names} for e in est_names}

    for _ in range(n_reps):
        perm = rng.permutation(M)
        is_H = np.zeros(M, dtype=bool)
        is_H[perm[: M // 2]] = True
        is_H_t = torch.tensor(is_H, device=DEVICE)

        D_A, D_B = [], []
        for u in range(M):
            idx = rng.choice(D_cells_list[u].shape[0], b_high, replace=False)
            p_full = D_cells_list[u][idx]
            p_sub = p_full[:b_low]
            if is_H[u]:
                D_A.append(p_full); D_B.append(p_sub)
            else:
                D_A.append(p_sub); D_B.append(p_full)

        def eval_arm(pools):
            G = torch.stack([p.mean(dim=0) for p in pools], dim=0).to(torch.float64)
            V = torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(p.shape[0])) for p in pools], device=DEVICE, dtype=torch.float64)
            iso, diag = _compute_emp_bayes_iso_and_diag(pools)
            return G, V, iso, diag

        GA, VA, isoA, diagA = eval_arm(D_A)
        GB, VB, isoB, diagB = eval_arm(D_B)

        GAs_k, VAs_k, GBs_k, VBs_k = [], [], [], []
        for _ in range(K_mc):
            subA = [p[rng.choice(p.shape[0], b_low, replace=False)] for p in D_A]
            subB = [p[rng.choice(p.shape[0], b_low, replace=False)] for p in D_B]
            GAs_k.append(torch.stack([p.mean(dim=0) for p in subA], dim=0).to(torch.float64))
            VAs_k.append(torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_low)) for p in subA], device=DEVICE, dtype=torch.float64))
            GBs_k.append(torch.stack([p.mean(dim=0) for p in subB], dim=0).to(torch.float64))
            VBs_k.append(torch.tensor([float(p.to(torch.float64).var(dim=0, unbiased=True).sum().item() / float(b_low)) for p in subB], device=DEVICE, dtype=torch.float64))

        for mn in all_names:
            Q = Q_all[mn]
            for ename, mA, mB, vA, vB, met in [
                ("raw", GA, GB, None, None, "sq_l2"),
                ("raw_debiased", GA, GB, VA, VB, "sq_l2_var_sub"),
                ("emp_bayes", isoA, isoB, None, None, "sq_l2"),
                ("emp_bayes_diag", diagA, diagB, None, None, "sq_l2"),
            ]:
                wA = base.pairwise_win_rate_ext_f64(Q, mA, met, var_diag=vA)
                _, _, g_cross = base.allocation_gap_ext_paired_f64(Q, mA, mB, is_H_t, met, var_A=vA, var_B=vB)
                W_reps[ename][mn].append(wA)
                dalloc_reps[ename][mn].append(float(g_cross))

            wA_p_sum = torch.zeros(M, device=DEVICE, dtype=torch.float64)
            wA_d_sum = torch.zeros(M, device=DEVICE, dtype=torch.float64)
            g_p_sum, g_d_sum = 0.0, 0.0
            for k in range(K_mc):
                wAp = base.pairwise_win_rate_ext_f64(Q, GAs_k[k], "sq_l2")
                _, _, gp = base.allocation_gap_ext_paired_f64(Q, GAs_k[k], GBs_k[k], is_H_t, "sq_l2")
                wAd = base.pairwise_win_rate_ext_f64(Q, GAs_k[k], "sq_l2_var_sub", var_diag=VAs_k[k])
                _, _, gd = base.allocation_gap_ext_paired_f64(Q, GAs_k[k], GBs_k[k], is_H_t, "sq_l2_var_sub", var_A=VAs_k[k], var_B=VBs_k[k])
                if k == 0:
                    W_reps["os12"][mn].append(wAp)
                    dalloc_reps["os12"][mn].append(float(gp))
                    W_reps["os12_debiased"][mn].append(wAd)
                    dalloc_reps["os12_debiased"][mn].append(float(gd))
                wA_p_sum += wAp / K_mc; g_p_sum += float(gp) / K_mc
                wA_d_sum += wAd / K_mc; g_d_sum += float(gd) / K_mc
            W_reps["bs_plugin"][mn].append(wA_p_sum)
            dalloc_reps["bs_plugin"][mn].append(g_p_sum)
            W_reps["bs_debiased"][mn].append(wA_d_sum)
            dalloc_reps["bs_debiased"][mn].append(g_d_sum)

    def count_strict_reversals(scores_est, scores_ref):
        rev = 0
        K = len(scores_est)
        for i in range(K):
            for j in range(i + 1, K):
                if (scores_est[i] - scores_est[j]) * (scores_ref[i] - scores_ref[j]) < 0:
                    rev += 1
        return rev

    summary = {"M": M, "n_reps": n_reps, "active_names": active_names, "ref_scores": {}, "by_ref": {}}
    for rk in refs:
        summary["ref_scores"][rk] = {mn: float(refs[rk][mn].mean().item()) for mn in active_names}
        ref_vec = np.array([float(refs[rk][mn].mean().item()) for mn in active_names])
        ref_top1 = int(np.argmax(ref_vec))
        ref_top3 = set(np.argsort(-ref_vec)[:3].tolist())
        by_est = {}
        for e in est_names:
            rev_list, mse_list, top1_rep_list, top3_list = [], [], [], []
            mean_scores_m = np.zeros(len(active_names))
            for rep in range(n_reps):
                sc_rep = np.array([float(W_reps[e][mn][rep].mean().item()) for mn in active_names])
                mean_scores_m += sc_rep / n_reps
                rev_list.append(count_strict_reversals(sc_rep, ref_vec))
                top1_rep_list.append(1.0 if int(np.argmax(sc_rep)) == ref_top1 else 0.0)
                t3 = set(np.argsort(-sc_rep)[:3].tolist())
                top3_list.append(len(t3 & ref_top3) / len(t3 | ref_top3))
                mse_r = float(np.mean([float(((W_reps[e][mn][rep] - refs[rk][mn]) ** 2).mean().item()) for mn in active_names]))
                mse_list.append(mse_r)
            tau_mean = float(kendalltau(mean_scores_m, ref_vec).statistic)
            top1_mean = 1.0 if int(np.argmax(mean_scores_m)) == ref_top1 else 0.0
            dalloc_act6_abs = float(np.mean([abs(np.mean(dalloc_reps[e][mn])) for mn in active_names]))
            dalloc_act6_signed = float(np.mean([np.mean(dalloc_reps[e][mn]) for mn in active_names]))
            by_est[e] = {
                "dalloc_act6_signed_pp": dalloc_act6_signed,
                "dalloc_act6_abs_pp": dalloc_act6_abs,
                "tau_mean_score": tau_mean,
                "rev_mean": float(np.mean(rev_list)),
                "rev_per_rep": [int(x) for x in rev_list],
                "top1_rep": float(np.mean(top1_rep_list)),
                "top1_mean_score": float(top1_mean),
                "top3_jaccard": float(np.mean(top3_list)),
                "all_model_mse": float(np.mean(mse_list)),
                "mse_per_rep": [float(x) for x in mse_list],
            }
        summary["by_ref"][rk] = by_est
    return summary


def _oof_ridge(X, Y, lams=(10.0, 50.0, 200.0, 1000.0), n_folds=5, seed=42):
    rng = np.random.default_rng(seed)
    N, P = X.shape
    D = Y.shape[1]
    perm = rng.permutation(N)
    folds = np.array_split(perm, n_folds)
    best_lam, best_mse, best_pred = None, float("inf"), None
    for lam in lams:
        pred = np.zeros((N, D), dtype=np.float64)
        for fi in range(n_folds):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            Xtr, Ytr = X[tr].astype(np.float64), Y[tr].astype(np.float64)
            Xte = X[te].astype(np.float64)
            xm, ym = Xtr.mean(axis=0, keepdims=True), Ytr.mean(axis=0, keepdims=True)
            Xc, Yc = Xtr - xm, Ytr - ym
            if P > len(tr):
                K = Xc @ Xc.T + lam * np.eye(len(tr))
                alpha = np.linalg.solve(K, Yc)
                pred[te] = (Xte - xm) @ Xc.T @ alpha + ym
            else:
                A = Xc.T @ Xc + lam * np.eye(P)
                W = np.linalg.solve(A, Xc.T @ Yc)
                pred[te] = (Xte - xm) @ W + ym
        mse = float(np.mean((pred - Y) ** 2))
        if mse < best_mse:
            best_mse, best_lam, best_pred = mse, lam, pred
    return best_pred.astype(np.float32), best_lam


def _oof_mlp(X, Y, n_folds=5, epochs=120, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N, P = X.shape
    D = Y.shape[1]
    perm = rng.permutation(N)
    folds = np.array_split(perm, n_folds)
    pred = np.zeros((N, D), dtype=np.float32)
    for fi in range(n_folds):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        xm = X[tr].mean(axis=0, keepdims=True)
        xs = np.maximum(X[tr].std(axis=0, keepdims=True), 1e-5)
        Xtr_t = torch.tensor((X[tr] - xm) / xs, device=DEVICE, dtype=torch.float32)
        Ytr_t = torch.tensor(Y[tr], device=DEVICE, dtype=torch.float32)
        Xte_t = torch.tensor((X[te] - xm) / xs, device=DEVICE, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(P, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, D),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.mean((net(Xtr_t) - Ytr_t) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred[te] = net(Xte_t).cpu().numpy()
    return pred


def _smiles_3gram_tfidf(smiles_list):
    vocab = {}
    rows = []
    for s in smiles_list:
        s_pad = f"^{s}$"
        cnt = {}
        for i in range(len(s_pad) - 2):
            g = s_pad[i:i+3]
            if g not in vocab:
                vocab[g] = len(vocab)
            cnt[vocab[g]] = cnt.get(vocab[g], 0) + 1
        rows.append(cnt)
    M, V = len(smiles_list), len(vocab)
    X = np.zeros((M, V), dtype=np.float32)
    for i, cnt in enumerate(rows):
        for j, c in cnt.items():
            X[i, j] = float(c)
    df = (X > 0).sum(axis=0, keepdims=True)
    idf = np.log((1.0 + M) / (1.0 + df)) + 1.0
    X = X * idf
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    return X / norms


def run_part2_op3_3regimes_inmem(X_op, idx_map, donor_list):
    t0 = time.time()
    print("\n=== PART 2: OP3 Three-Regime Clustered-Donor Distance Comparison ===", flush=True)
    rng = np.random.default_rng(7777)
    out = {"cell_types": {}}
    for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]:
        elig = sorted([
            p for p in set(idx_map[(ct, "Donor 1")].keys()) & set(idx_map[(ct, "Donor 2")].keys()) & set(idx_map[(ct, "Donor 3")].keys()) - {"Dimethyl Sulfoxide"}
            if all(len(idx_map[(ct, d)][p]) >= 28 for d in donor_list)
        ])
        M = len(elig)
        c_q, c_d, c_r = {}, {}, {}
        for d in donor_list:
            cc = rng.permutation(idx_map[(ct, d)]["Dimethyl Sulfoxide"])
            n3 = len(cc) // 3
            c_q[d], c_d[d], c_r[d] = cc[:n3], cc[n3:2*n3], cc[2*n3:]
        hvg = np.argsort(X_op[np.concatenate(list(c_q.values()))].var(axis=0))[-N_HVG:]; hvg.sort()
        cm_q = {d: X_op[c_q[d]][:, hvg].mean(axis=0) for d in donor_list}
        cm_d = {d: X_op[c_d[d]][:, hvg].mean(axis=0) for d in donor_list}
        cm_r = {d: X_op[c_r[d]][:, hvg].mean(axis=0) for d in donor_list}

        Q_list, D_by_d, R_bal_list = [], {d: [] for d in donor_list}, []
        for p in elig:
            qs, rs = [], []
            for d in donor_list:
                perm = rng.permutation(idx_map[(ct, d)][p])
                iq, id_, ir = perm[:4], perm[4:16], perm[16:28]
                assert len(set(iq) & set(id_)) == 0 and len(set(iq) & set(ir)) == 0 and len(set(id_) & set(ir)) == 0
                qs.append(X_op[iq][:, hvg] - cm_q[d])
                D_by_d[d].append(torch.tensor(X_op[id_][:, hvg] - cm_d[d], device=DEVICE, dtype=torch.float64))
                rs.append(X_op[ir][:, hvg] - cm_r[d])
            Q_list.append(np.vstack(qs).mean(axis=0))
            R_bal_list.append(np.vstack(rs).mean(axis=0))
        Q_t = torch.tensor(np.vstack(Q_list), device=DEVICE, dtype=torch.float64)
        R_t = torch.tensor(np.vstack(R_bal_list), device=DEVICE, dtype=torch.float64)
        w_ref = base.pairwise_win_rate_ext_f64(Q_t, R_t, "sq_l2")

        ct_res = {"M": M, "by_m0": {}}
        for m0 in [3, 6, 12]:
            K_d = 25 if m0 < 12 else 1
            w_acc = {k: torch.zeros(M, device=DEVICE, dtype=torch.float64) for k in ["plug_in", "cell_level_debiased", "within_donor_debiased", "cross_donor_ustat"]}
            for _ in range(K_d):
                sub_d = {d: [D_by_d[d][u][rng.choice(12, m0, replace=False)] for u in range(M)] for d in donor_list}
                ybar_c = torch.stack([torch.stack([sub_d[d][u].mean(dim=0) for u in range(M)], dim=0) for d in donor_list], dim=1)
                ybar_all = ybar_c.mean(dim=1)
                n_tot = 3 * m0
                w_acc["plug_in"] += base.pairwise_win_rate_ext_f64(Q_t, ybar_all, "sq_l2") / K_d
                v_cell = torch.tensor([
                    float(((torch.cat([sub_d[d][u] for d in donor_list], dim=0) - ybar_all[u:u+1]) ** 2).sum().item() / (n_tot * (n_tot - 1)))
                    for u in range(M)
                ], device=DEVICE, dtype=torch.float64)
                w_acc["cell_level_debiased"] += base.pairwise_win_rate_ext_f64(Q_t, ybar_all, "sq_l2_var_sub", var_diag=v_cell) / K_d
                v_within = torch.tensor([
                    float(sum(((sub_d[d][u] - sub_d[d][u].mean(dim=0, keepdim=True)) ** 2).sum().item() / (m0 * (m0 - 1)) for d in donor_list) / 9.0)
                    for u in range(M)
                ], device=DEVICE, dtype=torch.float64)
                w_acc["within_donor_debiased"] += base.pairwise_win_rate_ext_f64(Q_t, ybar_all, "sq_l2_var_sub", var_diag=v_within) / K_d
                v_cross = torch.sum((ybar_c - ybar_all[:, None, :]) ** 2, dim=(1, 2)) / 6.0
                w_acc["cross_donor_ustat"] += base.pairwise_win_rate_ext_f64(Q_t, ybar_all, "sq_l2_var_sub", var_diag=v_cross) / K_d
            ct_res["by_m0"][f"m0_{m0}"] = {k: float(((w_acc[k] - w_ref) ** 2).mean().item()) for k in w_acc}
        out["cell_types"][ct] = ct_res
        print(f"  [OP3 3-Regime {ct:14s} M={M}] m0=6: plug={ct_res['by_m0']['m0_6']['plug_in']:.5f}, "
              f"cell_deb={ct_res['by_m0']['m0_6']['cell_level_debiased']:.5f}, "
              f"within={ct_res['by_m0']['m0_6']['within_donor_debiased']:.5f}, "
              f"cross={ct_res['by_m0']['m0_6']['cross_donor_ustat']:.5f}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def run_part1_external_bio_leaderboards():
    t0 = time.time()
    print("\n=== PART 1: External Independent Biological-Unit Real-Model Leaderboards ===", flush=True)
    out = {"op3_donor_disjoint": {"units": {}}, "srivatsan20_rep_disjoint": {"units": {}}}

    # ---- Cohort A: OP3 Primary Human PBMC T cells (6 donor-disjoint triples) ----
    ad_op = ad.read_h5ad(f"{PB_DIR}/op3_processed.h5ad")
    obs = ad_op.obs
    X_op = _to_dense_f32(ad_op.X)
    donors_col = obs["donor_id"].astype(str).values
    cts_col = obs["cell_type"].astype(str).values
    drugs_col = obs["sm_name"].astype(str).values
    smiles_map = dict(zip(obs["sm_name"].astype(str).values, obs["SMILES"].astype(str).values))
    del ad_op

    donor_list = ["Donor 1", "Donor 2", "Donor 3"]
    idx_map = {}
    for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]:
        for d in donor_list:
            m = np.where((cts_col == ct) & (donors_col == d))[0]
            g = pd.Series(m).groupby(drugs_col[m]).indices
            idx_map[(ct, d)] = {k: m[v] for k, v in g.items()}

    common_drugs = sorted([
        p for p in set(drugs_col) - {"Dimethyl Sulfoxide"}
        if all(p in idx_map[("T cells", d)] and len(idx_map[("T cells", d)][p]) >= 36 for d in donor_list)
        and all(p in idx_map[(ct, d)] and len(idx_map[(ct, d)][p]) >= 1 for ct in ["B cells", "Myeloid cells", "NK cells"] for d in donor_list)
    ])
    M_op = len(common_drugs)
    smiles_feat = _smiles_3gram_tfidf([smiles_map[p] for p in common_drugs])
    print(f"  [OP3] M_elig={M_op} drugs across all 3 donors (>=36 T cells/donor, >=1 B/Mye/NK)", flush=True)

    triples = [
        ("Donor 1", "Donor 2", "Donor 3"), ("Donor 1", "Donor 3", "Donor 2"),
        ("Donor 2", "Donor 1", "Donor 3"), ("Donor 2", "Donor 3", "Donor 1"),
        ("Donor 3", "Donor 1", "Donor 2"), ("Donor 3", "Donor 2", "Donor 1"),
    ]
    active_op3 = [
        "CrossDonor_Empirical", "CrossDonor_Shrink", "CrossCellType_Mean",
        "CrossCellType_Ridge", "CrossCellType_MLP", "SMILES_Chem_Ridge",
    ]
    for ti, (d_tr, d_di, d_rf) in enumerate(triples):
        assert len({d_tr, d_di, d_rf}) == 3
        c_tr_t = idx_map[("T cells", d_tr)]["Dimethyl Sulfoxide"]
        c_di_t = idx_map[("T cells", d_di)]["Dimethyl Sulfoxide"]
        c_rf_t = idx_map[("T cells", d_rf)]["Dimethyl Sulfoxide"]
        hvg = np.argsort(X_op[c_tr_t].var(axis=0))[-N_HVG:]; hvg.sort()

        cm_tr_t = X_op[c_tr_t][:, hvg].mean(axis=0)
        cm_di_t = X_op[c_di_t][:, hvg].mean(axis=0)
        cm_rf_t = X_op[c_rf_t][:, hvg].mean(axis=0)

        Y_tr_t = np.vstack([X_op[idx_map[("T cells", d_tr)][p]][:, hvg].mean(axis=0) - cm_tr_t for p in common_drugs])
        other_mats = []
        for oct_ in ["B cells", "Myeloid cells", "NK cells"]:
            cm_o = X_op[idx_map[(oct_, d_tr)]["Dimethyl Sulfoxide"]][:, hvg].mean(axis=0)
            other_mats.append(np.vstack([X_op[idx_map[(oct_, d_tr)][p]][:, hvg].mean(axis=0) - cm_o for p in common_drugs]))
        X_other_mean = np.mean(other_mats, axis=0)
        X_other_concat = np.hstack(other_mats)

        p_ridge, best_lam_r = _oof_ridge(X_other_concat, Y_tr_t, seed=100 + ti)
        p_mlp = _oof_mlp(X_other_concat, Y_tr_t, epochs=120, seed=200 + ti)
        p_smiles, best_lam_s = _oof_ridge(smiles_feat, Y_tr_t, lams=(1.0, 10.0, 50.0, 200.0), seed=300 + ti)
        mean_y_tr = Y_tr_t.mean(axis=0, keepdims=True)

        preds = {
            "CrossDonor_Empirical": torch.tensor(Y_tr_t, dtype=torch.float32),
            "CrossDonor_Shrink": torch.tensor(0.70 * Y_tr_t + 0.30 * mean_y_tr, dtype=torch.float32),
            "CrossCellType_Mean": torch.tensor(X_other_mean, dtype=torch.float32),
            "CrossCellType_Ridge": torch.tensor(p_ridge, dtype=torch.float32),
            "CrossCellType_MLP": torch.tensor(p_mlp, dtype=torch.float32),
            "SMILES_Chem_Ridge": torch.tensor(p_smiles, dtype=torch.float32),
            "Perturbed_Centroid": torch.tensor(np.repeat(mean_y_tr, M_op, axis=0), dtype=torch.float32),
            "NoPerturb_Control": torch.zeros((M_op, N_HVG), dtype=torch.float32),
        }
        D_cells = [torch.tensor(X_op[idx_map[("T cells", d_di)][p]][:, hvg] - cm_di_t, device=DEVICE, dtype=torch.float32) for p in common_drugs]
        R_cells = [torch.tensor(X_op[idx_map[("T cells", d_rf)][p]][:, hvg] - cm_rf_t, device=DEVICE, dtype=torch.float32) for p in common_drugs]

        tag = f"{d_tr.replace(' ','')}->{d_di.replace(' ','')}->{d_rf.replace(' ','')}"
        res_u = _eval_8est_leaderboard_unit(preds, active_op3, D_cells, R_cells, b_low=12, b_high=36, K_mc=20, n_reps=10, seed=5000 + ti)
        res_u["ridge_lam"] = best_lam_r
        res_u["smiles_lam"] = best_lam_s
        out["op3_donor_disjoint"]["units"][tag] = res_u
        r36 = res_u["by_ref"]["ref36_plug"]
        print(f"  [OP3 {tag}] Raw rev={r36['raw']['rev_mean']:.2f} MSE={r36['raw']['all_model_mse']:.4f} da={r36['raw']['dalloc_act6_signed_pp']:+.1f} | "
              f"RawDeb rev={r36['raw_debiased']['rev_mean']:.2f} MSE={r36['raw_debiased']['all_model_mse']:.4f} da={r36['raw_debiased']['dalloc_act6_signed_pp']:+.2f} | "
              f"BSDeb rev={r36['bs_debiased']['rev_mean']:.2f} MSE={r36['bs_debiased']['all_model_mse']:.4f} da={r36['bs_debiased']['dalloc_act6_signed_pp']:+.2f}", flush=True)

    part2_op3_3regimes = run_part2_op3_3regimes_inmem(X_op, idx_map, donor_list)
    del X_op

    # ---- Cohort B: Srivatsan20 Multi-Line Replicate-Disjoint (6 biological units) ----
    ad_sr = ad.read_h5ad(f"{PB_DIR}/srivatsan20_highest_dose_processed.h5ad")
    obs_s = ad_sr.obs
    X_sr = _to_dense_f32(ad_sr.X)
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
        "SourceLine1_Transfer", "SourceLine2_Transfer", "CrossLine_Mean",
        "CrossLine_Shrink", "CrossLine_SVD20", "Pathway_Mean_Transfer",
    ]
    ui = 0
    for cl in sr_lines:
        src_lines = [l for l in sr_lines if l != cl]
        assert cl not in src_lines and len(src_lines) == 2
        drugs_cl = sorted([
            p for p in set(sr_idx[(cl, "rep1")].keys()) & set(sr_idx[(cl, "rep2")].keys()) - {"control"}
            if len(sr_idx[(cl, "rep1")][p]) >= 36 and len(sr_idx[(cl, "rep2")][p]) >= 36
            and all(p in sr_idx[(sl, "all")] and len(sr_idx[(sl, "all")][p]) >= 10 for sl in src_lines)
        ])
        M_s = len(drugs_cl)
        ctrl_src = np.concatenate([sr_idx[(sl, "all")]["control"] for sl in src_lines])
        hvg_s = np.argsort(X_sr[ctrl_src].var(axis=0))[-N_HVG:]; hvg_s.sort()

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
            "SourceLine1_Transfer": torch.tensor(Y_s1, dtype=torch.float32),
            "SourceLine2_Transfer": torch.tensor(Y_s2, dtype=torch.float32),
            "CrossLine_Mean": torch.tensor(Y_mean, dtype=torch.float32),
            "CrossLine_Shrink": torch.tensor(0.70 * Y_mean + 0.30 * grand_m, dtype=torch.float32),
            "CrossLine_SVD20": torch.tensor(Y_svd, dtype=torch.float32),
            "Pathway_Mean_Transfer": torch.tensor(Y_pw, dtype=torch.float32),
            "Perturbed_Centroid": torch.tensor(np.repeat(grand_m, M_s, axis=0), dtype=torch.float32),
            "NoPerturb_Control": torch.zeros((M_s, N_HVG), dtype=torch.float32),
        }

        for r_disc, r_ref in [("rep1", "rep2"), ("rep2", "rep1")]:
            assert r_disc != r_ref
            cm_d = X_sr[sr_idx[(cl, r_disc)]["control"]][:, hvg_s].mean(axis=0)
            cm_r = X_sr[sr_idx[(cl, r_ref)]["control"]][:, hvg_s].mean(axis=0)
            D_cells = [torch.tensor(X_sr[sr_idx[(cl, r_disc)][p]][:, hvg_s] - cm_d, device=DEVICE, dtype=torch.float32) for p in drugs_cl]
            R_cells = [torch.tensor(X_sr[sr_idx[(cl, r_ref)][p]][:, hvg_s] - cm_r, device=DEVICE, dtype=torch.float32) for p in drugs_cl]
            tag = f"{cl}_{r_disc}->{r_ref}"
            res_u = _eval_8est_leaderboard_unit(preds_s, active_sr, D_cells, R_cells, b_low=12, b_high=36, K_mc=20, n_reps=10, seed=6000 + ui)
            ui += 1
            out["srivatsan20_rep_disjoint"]["units"][tag] = res_u
            r36 = res_u["by_ref"]["ref36_plug"]
            print(f"  [Sriv20 {tag} M={M_s}] Raw rev={r36['raw']['rev_mean']:.2f} MSE={r36['raw']['all_model_mse']:.4f} da={r36['raw']['dalloc_act6_signed_pp']:+.1f} | "
                  f"RawDeb rev={r36['raw_debiased']['rev_mean']:.2f} MSE={r36['raw_debiased']['all_model_mse']:.4f} da={r36['raw_debiased']['dalloc_act6_signed_pp']:+.2f} | "
                  f"BSDeb rev={r36['bs_debiased']['rev_mean']:.2f} MSE={r36['bs_debiased']['all_model_mse']:.4f} da={r36['bs_debiased']['dalloc_act6_signed_pp']:+.2f}", flush=True)
    del X_sr

    def agg_units(unit_dicts):
        est_names = ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased", "emp_bayes", "emp_bayes_diag"]
        res = {}
        for rk in ["ref36_plug", "ref36_deb", "ref12_plug", "ref12_deb"]:
            res[rk] = {}
            for e in est_names:
                vals = [u["by_ref"][rk][e] for u in unit_dicts]
                res[rk][e] = {
                    "dalloc_act6_signed_pp": float(np.mean([v["dalloc_act6_signed_pp"] for v in vals])),
                    "dalloc_act6_abs_pp": float(np.mean([v["dalloc_act6_abs_pp"] for v in vals])),
                    "tau_mean_score": float(np.mean([v["tau_mean_score"] for v in vals])),
                    "rev_mean": float(np.mean([v["rev_mean"] for v in vals])),
                    "top1_rep": float(np.mean([v["top1_rep"] for v in vals])),
                    "top1_mean_score": float(np.mean([v["top1_mean_score"] for v in vals])),
                    "top3_jaccard": float(np.mean([v["top3_jaccard"] for v in vals])),
                    "all_model_mse": float(np.mean([v["all_model_mse"] for v in vals])),
                }
            contrasts = {}
            for cmp_e in ["raw", "raw_debiased", "os12_debiased", "bs_plugin"]:
                d_rev = np.array([u["by_ref"][rk]["bs_debiased"]["rev_mean"] - u["by_ref"][rk][cmp_e]["rev_mean"] for u in unit_dicts])
                d_mse = np.array([u["by_ref"][rk]["bs_debiased"]["all_model_mse"] - u["by_ref"][rk][cmp_e]["all_model_mse"] for u in unit_dicts])
                n_u = len(unit_dicts)
                p_rev = float(wilcoxon(d_rev, zero_method="wilcox").pvalue) if np.any(d_rev != 0) else 1.0
                p_mse = float(wilcoxon(d_mse, zero_method="wilcox").pvalue) if np.any(d_mse != 0) else 1.0
                contrasts[f"bs_deb_minus_{cmp_e}"] = {
                    "n_bio_units": n_u,
                    "rev_mean_diff": float(d_rev.mean()),
                    "rev_unit_wins_lt": int(np.sum(d_rev < 0)),
                    "rev_unit_ties": int(np.sum(d_rev == 0)),
                    "rev_wilcoxon_p": p_rev,
                    "mse_mean_diff": float(d_mse.mean()),
                    "mse_rel_pct": float(100.0 * d_mse.mean() / res[rk][cmp_e]["all_model_mse"]),
                    "mse_unit_wins_lt": int(np.sum(d_mse < 0)),
                    "mse_wilcoxon_p": p_mse,
                }
            res[rk]["bio_unit_paired_contrasts"] = contrasts
        return res

    op3_u = list(out["op3_donor_disjoint"]["units"].values())
    sr_u = list(out["srivatsan20_rep_disjoint"]["units"].values())
    out["op3_donor_disjoint"]["agg_6units"] = agg_units(op3_u)
    out["srivatsan20_rep_disjoint"]["agg_6units"] = agg_units(sr_u)
    out["combined_12_bio_units"] = agg_units(op3_u + sr_u)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out, part2_op3_3regimes


def run_part3_trackc_eligibility_manski_and_pcalin():
    t0 = time.time()
    print("\n=== PART 3: Track C Eligibility Decomposition, Fixed-Cohort Manski & Bit-Identical Fresh PCA-Linear ===", flush=True)
    align_info = json.loads(Path(base.ALIGN_PATH).read_text(encoding="utf-8"))
    out = {"per_line": {}}
    rng_boot = np.random.default_rng(20270606)

    for idx_cl, cl in enumerate(base.CELL_LINES):
        base.seed_everything(42)
        rng = np.random.default_rng(42)

        with open(f"{base.TOML_DIR}/{cl}.toml", "rb") as f:
            toml_cfg = tomllib.load(f)
        toml_test = sorted(list(set(toml_cfg["fewshot"][f"replogle.{cl}"]["test"]) - {"non-targeting"}))

        ae_fit = base.fit_ahlmann_eltze_pca_linear(cl, align_info, base.RAW_DIR, base.TOML_DIR, DEVICE, seed=42)
        ae_p2i = {p: i for i, p in enumerate(ae_fit["test_perts"])}

        ar = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
        ap = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        Xr = _to_dense_f32(ar.X)
        Xp = _to_dense_f32(ap.X)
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

        vcr = pd.Series(gr).value_counts().to_dict()
        vcp = pd.Series(gp).value_counts().to_dict()
        test_in_real_pred = sorted([p for p in toml_test if p in vcr and p in vcp])
        common_perts = sorted([p for p in set(gr) & set(gp) & set(p2i) & set(ae_p2i) if p != "non-targeting"])

        elig_decomp = {
            "M_toml_test": len(toml_test),
            "M_test_real_pred": len(test_in_real_pred),
            "M_common_11models": len(common_perts),
            "by_b": {},
        }
        for b in [4, 8, 16, 48]:
            elig_decomp["by_b"][f"b{b}"] = {
                "M_test_ge_b_thm2": int(sum(1 for p in test_in_real_pred if vcr.get(p, 0) >= b)),
                "M_test_ge_2b_disjoint": int(sum(1 for p in test_in_real_pred if vcr.get(p, 0) >= 2 * b)),
                "M_11mod_ge_b": int(sum(1 for p in common_perts if vcr.get(p, 0) >= b)),
                "M_11mod_ge_2b_disjoint": int(sum(1 for p in common_perts if vcr.get(p, 0) >= 2 * b and vcp.get(p, 0) >= b)),
            }

        # Exact Track C fresh paired M48 cohort
        elig = [p for p in common_perts if vcr.get(p, 0) >= 96 and vcp.get(p, 0) >= 48]
        M48 = len(elig)
        Q_st_l = [(Xp[np.where(gp == p)[0]] - cp_m).mean(axis=0) - cc for p in elig]
        ii_e = [p2i[p] for p in elig]
        ae_e = [ae_p2i[p] for p in elig]
        Q_7 = {
            "STATE_Official": torch.tensor(np.vstack(Q_st_l), device=DEVICE, dtype=torch.float64),
            "CrossLine_Ridge": torch.tensor(ind["CrossLine_Ridge"][ii_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
            "CPA_Disentangled_AE": torch.tensor(ind["CPA_Disentangled_AE"][ii_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
            "Energy_SetNN": torch.tensor(ind["Energy_SetNN"][ii_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
            "CrossLine_MLP": torch.tensor(ind["CrossLine_MLP"][ii_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
            "CrossLine_Mean": torch.tensor(ind["CrossLine_Mean"][ii_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
            "AhlmannEltze_PCA_Linear": torch.tensor(ae_fit["preds"][ae_e] - cc[None, :], device=DEVICE, dtype=torch.float64),
        }

        # Replicate EXACT D48/R48 split from run_tcbb_factorial_upgrade.py!
        D48_l, R48_l, Full_l = [], [], []
        for p in elig:
            ir = np.where(gr == p)[0]
            rng.shuffle(ir)
            R48_l.append((Xr[ir[:48]] - cr_m - cc).astype(np.float32))
            D48_l.append((Xr[ir[48:96]] - cd_m - cc).astype(np.float32))
            Full_l.append(torch.tensor((Xr[ir] - cr_m - cc).astype(np.float32), device=DEVICE, dtype=torch.float64))
        D48_t = torch.tensor(np.stack(D48_l, axis=0), device=DEVICE, dtype=torch.float64)
        R48_t = torch.tensor(np.stack(R48_l, axis=0), device=DEVICE, dtype=torch.float64)
        G_r48 = R48_t.mean(dim=1)
        ref48_plug = {mn: float(base.pairwise_win_rate_ext_f64(Q_7[mn], G_r48, "sq_l2").mean().item()) for mn in Q_7}

        # Advance RNG through exact 40 draws of ref12 to remain BIT-IDENTICAL to run_tcbb_factorial_upgrade.py!
        for _ in range(40):
            _ = np.array([rng.choice(48, 12, replace=False) for _ in range(M48)])

        min_gap_ref48 = min(ref48_plug[m] for m in base.ACTIVE_6) - ref48_plug["AhlmannEltze_PCA_Linear"]
        min_gap_raw, min_gap_bsdeb = float("inf"), float("inf")
        added_rev_raw, added_rev_bsdeb = 0, 0
        pca_bsd_reps = []
        for _ in range(20):
            pm = rng.permutation(M48)
            ih = np.zeros(M48, dtype=bool); ih[pm[: M48 // 2]] = True
            pA, pB = [], []
            GA = torch.empty((M48, N_HVG), device=DEVICE, dtype=torch.float64)
            for i in range(M48):
                pi = rng.permutation(48)
                ia = pi[:48] if ih[i] else pi[:12]
                ib = pi[:12] if ih[i] else pi[:48]
                pA.append(D48_t[i, ia]); pB.append(D48_t[i, ib])
                GA[i] = D48_t[i, ia].mean(dim=0)
                _ = rng.permutation(48)
            # Evaluate Raw & BS-Debiased (K=20) on identical arm A
            sc_raw = {mn: float(base.pairwise_win_rate_ext_f64(Q_7[mn], GA, "sq_l2").mean().item()) for mn in Q_7}
            w_bsd = {mn: torch.zeros(M48, device=DEVICE, dtype=torch.float64) for mn in Q_7}
            for _ in range(20):
                sA = [p[rng.choice(p.shape[0], 12, replace=False)] for p in pA]
                gA = torch.stack([p.mean(dim=0) for p in sA], dim=0)
                vA = torch.tensor([float(p.var(dim=0, unbiased=True).sum().item() / 12.0) for p in sA], device=DEVICE, dtype=torch.float64)
                for mn in Q_7:
                    w_bsd[mn] += base.pairwise_win_rate_ext_f64(Q_7[mn], gA, "sq_l2_var_sub", var_diag=vA) / 20.0
            sc_bsd = {mn: float(w_bsd[mn].mean().item()) for mn in Q_7}
            pca_bsd_reps.append(sc_bsd["AhlmannEltze_PCA_Linear"])
            min_gap_raw = min(min_gap_raw, min(sc_raw[m] for m in base.ACTIVE_6) - sc_raw["AhlmannEltze_PCA_Linear"])
            min_gap_bsdeb = min(min_gap_bsdeb, min(sc_bsd[m] for m in base.ACTIVE_6) - sc_bsd["AhlmannEltze_PCA_Linear"])
            for m in base.ACTIVE_6:
                if (sc_raw[m] - sc_raw["AhlmannEltze_PCA_Linear"]) * (ref48_plug[m] - ref48_plug["AhlmannEltze_PCA_Linear"]) < 0:
                    added_rev_raw += 1
                if (sc_bsd[m] - sc_bsd["AhlmannEltze_PCA_Linear"]) * (ref48_plug[m] - ref48_plug["AhlmannEltze_PCA_Linear"]) < 0:
                    added_rev_bsdeb += 1

        # Fixed-M48 cohort multi-budget contrast (CrossLine_Mean - STATE) + sampling-error-inclusive Manski CI
        fixed_cohort_b = {}
        rng_m = np.random.default_rng(8800 + idx_cl)
        p_cov = M48 / len(test_in_real_pred)
        for b in [4, 8, 16, 48]:
            K_u = 30
            w_clm = torch.zeros(M48, device=DEVICE, dtype=torch.float64)
            w_st = torch.zeros(M48, device=DEVICE, dtype=torch.float64)
            for _ in range(K_u):
                G_b = torch.stack([Full_l[u][rng_m.choice(Full_l[u].shape[0], b, replace=False)].mean(dim=0) for u in range(M48)], dim=0)
                w_clm += base.pairwise_win_rate_ext_f64(Q_7["CrossLine_Mean"], G_b, "sq_l2") / K_u
                w_st  += base.pairwise_win_rate_ext_f64(Q_7["STATE_Official"], G_b, "sq_l2") / K_u
            diff_vec = (w_clm - w_st).cpu().numpy()
            obs_d = float(diff_vec.mean())
            b_idx = rng_boot.integers(0, M48, size=(2000, M48))
            b_means = diff_vec[b_idx].mean(axis=1)
            ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
            fixed_cohort_b[f"b{b}"] = {
                "obs_diff_fixed_M48": obs_d,
                "boot95_ci_obs": [ci_lo, ci_hi],
                "manski_point_uncond": [p_cov * obs_d - (1.0 - p_cov), p_cov * obs_d + (1.0 - p_cov)],
                "manski_ci_inclusive_uncond": [p_cov * ci_lo - (1.0 - p_cov), p_cov * ci_hi + (1.0 - p_cov)],
            }

        out["per_line"][cl] = {
            "eligibility_decomposition": elig_decomp,
            "fixed_M48_cohort_multibudget": fixed_cohort_b,
            "fresh_paired_pcalin_check": {
                "M48": M48,
                "pca_ref48_score": float(ref48_plug["AhlmannEltze_PCA_Linear"]),
                "pca_bsdeb_mean": float(np.mean(pca_bsd_reps)),
                "min_gap_active6_minus_pca_ref48": float(min_gap_ref48),
                "min_gap_active6_minus_pca_raw": float(min_gap_raw),
                "min_gap_active6_minus_pca_bsdeb": float(min_gap_bsdeb),
                "added_reversals_across_20splits_raw": int(added_rev_raw),
                "added_reversals_across_20splits_bsdeb": int(added_rev_bsdeb),
            },
        }
        print(f"  [TrackC {cl}] M_test={len(test_in_real_pred)} | b48: ge48={elig_decomp['by_b']['b48']['M_test_ge_b_thm2']} vs ge96={elig_decomp['by_b']['b48']['M_test_ge_2b_disjoint']} vs 11mod_ge96={M48} | "
              f"PCA min_gap(ref/raw/bsd)={min_gap_ref48:+.4f}/{min_gap_raw:+.4f}/{min_gap_bsdeb:+.4f} added_rev={added_rev_raw}/{added_rev_bsdeb}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def _ed_mmd_pair_matrix_gpu_fast(Q_clouds, G_clouds, gamma, mode="u"):
    """
    Fully GPU-vectorized (M, M) ED and RBF MMD^2 matrices in float64!
    Handles heterogeneous cloud lengths cleanly via packed offsets or stacked tensors.
    """
    M = len(Q_clouds)
    q_lens = [q.shape[0] for q in Q_clouds]
    g_lens = [g.shape[0] for g in G_clouds]
    Q_cat = torch.cat(Q_clouds, dim=0)  # (sum_q, d)
    G_cat = torch.cat(G_clouds, dim=0)  # (sum_g, d)
    # Gallery within-sample self terms
    ed_gg = torch.zeros(M, device=DEVICE, dtype=torch.float64)
    mmd_gg = torch.zeros(M, device=DEVICE, dtype=torch.float64)
    for u in range(M):
        Y = G_clouds[u]
        n = Y.shape[0]
        D_yy = torch.cdist(Y, Y, p=2.0)
        K_yy = torch.exp(-gamma * (D_yy ** 2))
        if mode == "u":
            ed_gg[u] = D_yy.sum() / (n * (n - 1))
            mmd_gg[u] = (K_yy.sum() - n) / (n * (n - 1))
        else:
            ed_gg[u] = D_yy.mean()
            mmd_gg[u] = K_yy.mean()

    # Cross distances in ONE batched GPU kernel!
    D_all = torch.cdist(Q_cat, G_cat, p=2.0)  # (sum_q, sum_g)
    K_all = torch.exp(-gamma * (D_all ** 2))

    # Fast segment means via indicator matrices W_q (M, sum_q) and W_g (sum_g, M)
    W_q = torch.zeros((M, Q_cat.shape[0]), device=DEVICE, dtype=torch.float64)
    pos = 0
    for t, ql in enumerate(q_lens):
        W_q[t, pos:pos+ql] = 1.0 / float(ql)
        pos += ql
    W_g = torch.zeros((G_cat.shape[0], M), device=DEVICE, dtype=torch.float64)
    pos = 0
    for u, gl in enumerate(g_lens):
        W_g[pos:pos+gl, u] = 1.0 / float(gl)
        pos += gl

    cross_ed = W_q @ D_all @ W_g      # (M, M)
    cross_k  = W_q @ K_all @ W_g      # (M, M)
    ed_mat = 2.0 * cross_ed - ed_gg[None, :]
    mmd_mat = mmd_gg[None, :] - 2.0 * cross_k
    return ed_mat, mmd_mat


def _win_from_dmat(D_mat):
    M = D_mat.shape[0]
    diag = torch.diag(D_mat)[:, None]
    win = (diag < D_mat).to(torch.float64) + 0.5 * (diag == D_mat).to(torch.float64)
    win.fill_diagonal_(0.0)
    return win.sum(dim=1) / (M - 1)


def _dalloc_from_dmats(D_A, D_B, is_H):
    dA = torch.diag(D_A)[:, None]
    wA = (dA < D_A).to(torch.float64) + 0.5 * (dA == D_A).to(torch.float64)
    dB = torch.diag(D_B)[:, None]
    wB = (dB < D_B).to(torch.float64) + 0.5 * (dB == D_B).to(torch.float64)
    H, L = is_H, ~is_H
    aHL = 0.5 * (wA[H][:, L].mean().item() + wB[L][:, H].mean().item())
    aLH = 0.5 * (wA[L][:, H].mean().item() + wB[H][:, L].mean().item())
    return 100.0 * (aHL - aLH)


def run_part4_disjoint_query_distributional():
    t0 = time.time()
    print("\n=== PART 4: Distributional Independent Query-Cloud Re-Generation Sensitivity (STATE Official) ===", flush=True)
    out = {"per_line": {}}

    for idx_cl, cl in enumerate(base.CELL_LINES):
        rng = np.random.default_rng(9100 + idx_cl)
        ad_real = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_real.h5ad")
        ad_pred = ad.read_h5ad(f"{base.STATE_DIR}/{cl}/adata_pred.h5ad")
        col_g = "gene" if "gene" in ad_real.obs.columns else "perturbation"
        g_real = np.array([str(g) for g in ad_real.obs[col_g].values])
        g_pred = np.array([str(g) for g in ad_pred.obs[col_g].values])
        X_r = _to_dense_f32(ad_real.X)
        X_p = _to_dense_f32(ad_pred.X)
        ctrl_r = np.where(g_real == "non-targeting")[0]
        ctrl_p = np.where(g_pred == "non-targeting")[0]
        c_bw = rng.choice(ctrl_r, min(150, len(ctrl_r)), replace=False)
        C_bw = torch.tensor(X_r[c_bw], device=DEVICE, dtype=torch.float64)
        D_c = torch.cdist(C_bw, C_bw, p=2.0)
        iu = torch.triu_indices(D_c.shape[0], D_c.shape[0], offset=1)
        sigma_oos = float(torch.median(D_c[iu[0], iu[1]]).item())
        gamma_oos = 1.0 / (sigma_oos ** 2)

        cm_r = X_r[ctrl_r].mean(axis=0)
        cm_p = X_p[ctrl_p].mean(axis=0) if len(ctrl_p) > 0 else cm_r
        p2r = pd.Series(np.arange(len(g_real))).groupby(g_real).indices
        p2p = pd.Series(np.arange(len(g_pred))).groupby(g_pred).indices

        elig = sorted([p for p in set(p2r.keys()) & set(p2p.keys()) - {"non-targeting"} if len(p2r[p]) >= 96 and len(p2p[p]) >= 96])
        if len(elig) > 80:
            elig = sorted(list(rng.choice(elig, 80, replace=False)))
        M = len(elig)
        R_pools = [torch.tensor(X_r[p2r[p]] - cm_r, device=DEVICE, dtype=torch.float64) for p in elig]
        Q_pools = [torch.tensor(X_p[p2p[p]] - cm_p, device=DEVICE, dtype=torch.float64) for p in elig]

        Q_disc, Q_ref, G_ref, D_base = [], [], [], []
        for u in range(M):
            qi = rng.choice(Q_pools[u].shape[0], 96, replace=False)
            assert len(set(qi[:48].tolist()) & set(qi[48:].tolist())) == 0
            Q_disc.append(Q_pools[u][qi[:48]])
            Q_ref.append(Q_pools[u][qi[48:]])
            ri = rng.choice(R_pools[u].shape[0], 96, replace=False)
            assert len(set(ri[:48].tolist()) & set(ri[48:].tolist())) == 0
            G_ref.append(R_pools[u][ri[:48]])
            D_base.append(R_pools[u][ri[48:]])

        ed_ref_sh, mmd_ref_sh = _ed_mmd_pair_matrix_gpu_fast(Q_disc, G_ref, gamma_oos, mode="u")
        ed_ref_dj, mmd_ref_dj = _ed_mmd_pair_matrix_gpu_fast(Q_ref, G_ref, gamma_oos, mode="u")
        w_ref = {
            "shared": {"ed": _win_from_dmat(ed_ref_sh), "mmd": _win_from_dmat(mmd_ref_sh)},
            "disjoint": {"ed": _win_from_dmat(ed_ref_dj), "mmd": _win_from_dmat(mmd_ref_dj)},
        }

        n_splits = 15
        K_mc = 15
        meths = ["vstat", "coupled_u", "decoupled_u", "os_48_12", "bs_48_12"]
        mse_rec = {qmode: {mk: {m: [] for m in meths} for mk in ["ed", "mmd"]} for qmode in ["shared", "disjoint"]}
        da_rec = {mk: {m: [] for m in meths} for mk in ["ed", "mmd"]}

        for _ in range(n_splits):
            perm = rng.permutation(M)
            is_H = np.zeros(M, dtype=bool); is_H[perm[: M // 2]] = True
            D_A = [D_base[u] if is_H[u] else D_base[u][:12] for u in range(M)]
            D_B = [D_base[u][:12] if is_H[u] else D_base[u] for u in range(M)]
            Qc_A = [Q_disc[u] if is_H[u] else Q_disc[u][:12] for u in range(M)]
            Qc_B = [Q_disc[u][:12] if is_H[u] else Q_disc[u] for u in range(M)]

            for mname, qA, qB, mode in [
                ("vstat", Qc_A, Qc_B, "v"),
                ("coupled_u", Qc_A, Qc_B, "u"),
                ("decoupled_u", Q_disc, Q_disc, "u"),
            ]:
                edA, mmdA = _ed_mmd_pair_matrix_gpu_fast(qA, D_A, gamma_oos, mode=mode)
                edB, mmdB = _ed_mmd_pair_matrix_gpu_fast(qB, D_B, gamma_oos, mode=mode)
                w_ed = _win_from_dmat(edA)
                w_mm = _win_from_dmat(mmdA)
                da_rec["ed"][mname].append(_dalloc_from_dmats(edA, edB, is_H))
                da_rec["mmd"][mname].append(_dalloc_from_dmats(mmdA, mmdB, is_H))
                for qmode in ["shared", "disjoint"]:
                    mse_rec[qmode]["ed"][mname].append(float(((w_ed - w_ref[qmode]["ed"]) ** 2).mean().item()))
                    mse_rec[qmode]["mmd"][mname].append(float(((w_mm - w_ref[qmode]["mmd"]) ** 2).mean().item()))

            w_ed_bs = torch.zeros(M, device=DEVICE, dtype=torch.float64)
            w_mm_bs = torch.zeros(M, device=DEVICE, dtype=torch.float64)
            da_ed_bs, da_mm_bs = 0.0, 0.0
            for k in range(K_mc):
                sA = [p[rng.choice(p.shape[0], 12, replace=False)] for p in D_A]
                sB = [p[rng.choice(p.shape[0], 12, replace=False)] for p in D_B]
                edA, mmdA = _ed_mmd_pair_matrix_gpu_fast(Q_disc, sA, gamma_oos, mode="u")
                edB, mmdB = _ed_mmd_pair_matrix_gpu_fast(Q_disc, sB, gamma_oos, mode="u")
                we = _win_from_dmat(edA)
                wm = _win_from_dmat(mmdA)
                de = _dalloc_from_dmats(edA, edB, is_H)
                dm = _dalloc_from_dmats(mmdA, mmdB, is_H)
                if k == 0:
                    da_rec["ed"]["os_48_12"].append(de)
                    da_rec["mmd"]["os_48_12"].append(dm)
                    for qmode in ["shared", "disjoint"]:
                        mse_rec[qmode]["ed"]["os_48_12"].append(float(((we - w_ref[qmode]["ed"]) ** 2).mean().item()))
                        mse_rec[qmode]["mmd"]["os_48_12"].append(float(((wm - w_ref[qmode]["mmd"]) ** 2).mean().item()))
                w_ed_bs += we / K_mc; w_mm_bs += wm / K_mc
                da_ed_bs += de / K_mc; da_mm_bs += dm / K_mc
            da_rec["ed"]["bs_48_12"].append(da_ed_bs)
            da_rec["mmd"]["bs_48_12"].append(da_mm_bs)
            for qmode in ["shared", "disjoint"]:
                mse_rec[qmode]["ed"]["bs_48_12"].append(float(((w_ed_bs - w_ref[qmode]["ed"]) ** 2).mean().item()))
                mse_rec[qmode]["mmd"]["bs_48_12"].append(float(((w_mm_bs - w_ref[qmode]["mmd"]) ** 2).mean().item()))

        out["per_line"][cl] = {
            "M": M, "gamma_oos": gamma_oos, "sigma_oos": sigma_oos,
            "dalloc_pp": {mk: {m: float(np.mean(da_rec[mk][m])) for m in meths} for mk in ["ed", "mmd"]},
            "mse": {qm: {mk: {m: float(np.mean(mse_rec[qm][mk][m])) for m in meths} for mk in ["ed", "mmd"]} for qm in ["shared", "disjoint"]},
        }
        sh_ed, dj_ed = out["per_line"][cl]["mse"]["shared"]["ed"], out["per_line"][cl]["mse"]["disjoint"]["ed"]
        sh_mm, dj_mm = out["per_line"][cl]["mse"]["shared"]["mmd"], out["per_line"][cl]["mse"]["disjoint"]["mmd"]
        print(f"  [DistQ {cl} M={M}] ED Dec->BS shared={sh_ed['decoupled_u']:.5f}->{sh_ed['bs_48_12']:.5f}, disjoint={dj_ed['decoupled_u']:.5f}->{dj_ed['bs_48_12']:.5f} | "
              f"MMD shared={sh_mm['decoupled_u']:.5f}->{sh_mm['bs_48_12']:.5f}, disjoint={dj_mm['decoupled_u']:.5f}->{dj_mm['bs_48_12']:.5f}", flush=True)

    out["agg_4line"] = {}
    for qm in ["shared", "disjoint"]:
        out["agg_4line"][qm] = {}
        for mk in ["ed", "mmd"]:
            out["agg_4line"][qm][mk] = {
                m: float(np.mean([out["per_line"][cl]["mse"][qm][mk][m] for cl in base.CELL_LINES]))
                for m in ["vstat", "coupled_u", "decoupled_u", "os_48_12", "bs_48_12"]
            }
            out["agg_4line"][qm][mk]["wins_bs_vs_dec"] = int(sum(
                1 for cl in base.CELL_LINES
                if out["per_line"][cl]["mse"][qm][mk]["bs_48_12"] < out["per_line"][cl]["mse"][qm][mk]["decoupled_u"]
            ))
            out["agg_4line"][qm][mk]["wins_bs_vs_os"] = int(sum(
                1 for cl in base.CELL_LINES
                if out["per_line"][cl]["mse"][qm][mk]["bs_48_12"] < out["per_line"][cl]["mse"][qm][mk]["os_48_12"]
            ))
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def main():
    t_all = time.time()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./outputs/tcbb_r6_bio_and_audits.json")
    p1, p2 = run_part1_external_bio_leaderboards()
    p3 = run_part3_trackc_eligibility_manski_and_pcalin()
    p4 = run_part4_disjoint_query_distributional()
    payload = {
        "experiment": "tcbb_r6_bio_and_audits",
        "device": str(DEVICE),
        "part1_external_bio_leaderboards": p1,
        "part2_op3_3regime_donor_distances": p2,
        "part3_trackc_eligibility_manski_pcalin": p3,
        "part4_disjoint_query_distributional": p4,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
