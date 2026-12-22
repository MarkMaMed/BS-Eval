#!/usr/bin/env python3
"""
Pillar 3 baselines & extended distance kernels for Rebuttal Track C (reb1):
  - AhlmannEltze_PCA_Linear (2025): zero-leakage PCA + Ridge on non-test perturbations
  - EmpBayes_Shrinkage: James-Stein / Empirical Bayes gallery centroid shrinkage using full n_u
  - Extended float64 pairwise win-rate & paired allocation-gap kernels supporting:
      sq_l2, sq_l2_var_sub, cosine, l1, norm_scaled_cos_pds, norm_scaled_cos_dice
"""
import math
import tomllib
import numpy as np
import torch
import torch.nn.functional as F
import anndata as ad

CELL_LINES = ["k562", "rpe1", "hepg2", "jurkat"]


def fit_ahlmann_eltze_pca_linear(cl, align_info, raw_dir, toml_dir, device, seed=42):
    """
    Ahlmann-Eltze et al. (Nature Methods 2025) PCA + Ridge linear baseline, fit STRICTLY
    on non-test perturbations via state_replogle/{cl}.toml + state_hvg2000_alignment.json.
    Matches train_independent_models.py's exact train/val/test & ctrl_train split (zero leakage).
    """
    raw = ad.read_h5ad(f"{raw_dir}/{cl}.h5ad")
    with open(f"{toml_dir}/{cl}.toml", "rb") as f:
        toml_cfg = tomllib.load(f)
    test_perts = sorted(list(set(toml_cfg["fewshot"][f"replogle.{cl}"]["test"]) - {"non-targeting"}))
    test_set = set(test_perts)

    X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    X = np.asarray(X, dtype=np.float32)
    rs = X.sum(axis=1, keepdims=True)
    X_norm_full = np.log1p(X / np.maximum(rs, 1.0) * 1e4).astype(np.float32)
    del X

    hvg_idx = np.array(align_info["per_cell_line"][cl]["raw_col_indices"], dtype=np.int64)
    gene_names_full = [str(g) for g in raw.var["gene_name"].values]
    genes = np.array([str(g) for g in raw.obs["gene"].values])

    rng_c = np.random.default_rng(seed + CELL_LINES.index(cl) * 100)
    ctrl_all = np.where(genes == "non-targeting")[0]
    rng_c.shuffle(ctrl_all)
    n_c = len(ctrl_all)
    ctrl_train_idx = ctrl_all[: int(0.50 * n_c)]
    ctrl_train_hvg = X_norm_full[ctrl_train_idx][:, hvg_idx]
    ctrl_train_mean = ctrl_train_hvg.mean(axis=0).astype(np.float32)

    # Control-derived gene PCA embeddings (zero test-perturbation leakage)
    c_sub = ctrl_train_idx[: min(4000, len(ctrl_train_idx))]
    G_ctrl = X_norm_full[c_sub]
    G_ctrl_c = G_ctrl - G_ctrl.mean(axis=0, keepdims=True)
    G_std = np.maximum(G_ctrl_c.std(axis=0, keepdims=True), 1e-6)
    Gt = torch.tensor(G_ctrl_c / G_std, device=device, dtype=torch.float32)
    _, S_sv, V_sv = torch.svd_lowrank(Gt, q=64, niter=4)
    gene_emb_full = (V_sv * S_sv.unsqueeze(0)).cpu().numpy().astype(np.float32)
    gene_emb_full = gene_emb_full / np.maximum(np.linalg.norm(gene_emb_full, axis=1, keepdims=True), 1e-6)
    del Gt

    name_to_pos = {}
    for idx_g, gname in enumerate(gene_names_full):
        if gname not in name_to_pos:
            name_to_pos[gname] = idx_g

    X_hvg = X_norm_full[:, hvg_idx]
    del X_norm_full
    uniq_p, counts = np.unique(genes, return_counts=True)
    pert_deltas_tr = {}
    train_perts = []
    for p, cnt in zip(uniq_p, counts):
        if p == "non-targeting" or cnt < 20 or p in test_set:
            continue
        idx_p = np.where(genes == p)[0]
        pert_deltas_tr[p] = (X_hvg[idx_p].mean(axis=0) - ctrl_train_mean).astype(np.float32)
        train_perts.append(p)
    train_perts = sorted(train_perts)
    assert len(set(train_perts) & test_set) == 0, "LEAKAGE DETECTED in AhlmannEltze_PCA_Linear!"

    rng_s = np.random.default_rng(seed + 777 + CELL_LINES.index(cl))
    perm_tr = rng_s.permutation(len(train_perts))
    n_va = max(30, int(0.15 * len(train_perts)))
    va_perts = [train_perts[i] for i in perm_tr[:n_va]]
    tr_perts = [train_perts[i] for i in perm_tr[n_va:]]

    def get_emb(p):
        pos = name_to_pos.get(p, None)
        if pos is None:
            return np.zeros(64, dtype=np.float32)
        return gene_emb_full[pos]

    X_tr = np.vstack([get_emb(p) for p in tr_perts])
    X_va = np.vstack([get_emb(p) for p in va_perts])
    X_te = np.vstack([get_emb(p) for p in test_perts])
    Y_tr = np.vstack([pert_deltas_tr[p] for p in tr_perts])
    Y_va = np.vstack([pert_deltas_tr[p] for p in va_perts])
    calib_cent = np.vstack([pert_deltas_tr[p] for p in train_perts]).mean(axis=0).astype(np.float32)

    # Ahlmann-Eltze et al. (2025): PCA of training perturbation responses + Ridge in PCA space
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Yc_tr = Y_tr - y_mean
    _, _, Vt_y = np.linalg.svd(Yc_tr, full_matrices=False)

    Xt = torch.tensor(X_tr, device=device, dtype=torch.float32)
    Xv = torch.tensor(X_va, device=device, dtype=torch.float32)
    Yv = torch.tensor(Y_va - y_mean, device=device, dtype=torch.float32)
    XtX = Xt.T @ Xt
    eye = torch.eye(Xt.shape[1], device=device, dtype=torch.float32)

    best_cfg, best_mse = (16, 10.0), float("inf")
    for K_pca in [10, 20, 32, 64]:
        if K_pca > Vt_y.shape[0]:
            continue
        V_k = torch.tensor(Vt_y[:K_pca].T, device=device, dtype=torch.float32)  # (2000, K)
        Z_tr = torch.tensor(Yc_tr, device=device, dtype=torch.float32) @ V_k
        XtZ = Xt.T @ Z_tr
        for lam in [1.0, 10.0, 50.0, 200.0, 1000.0]:
            W = torch.linalg.solve(XtX + lam * eye, XtZ)
            pred_va = (Xv @ W) @ V_k.T
            mse = float(F.mse_loss(pred_va, Yv).item())
            if mse < best_mse:
                best_mse = mse
                best_cfg = (K_pca, lam)

    K_opt, lam_opt = best_cfg
    # Refit strictly on non-test (tr_perts + va_perts) with (K_opt, lam_opt)
    X_full = torch.cat([Xt, Xv], dim=0)
    Y_full = torch.tensor(np.vstack([Y_tr, Y_va]), device=device, dtype=torch.float32)
    yf_mean = Y_full.mean(dim=0, keepdim=True)
    Yc_full = Y_full - yf_mean
    _, _, Vt_full = np.linalg.svd(Yc_full.cpu().numpy(), full_matrices=False)
    Vk_full = torch.tensor(Vt_full[:K_opt].T, device=device, dtype=torch.float32)
    Z_full = Yc_full @ Vk_full
    W_full = torch.linalg.solve(X_full.T @ X_full + lam_opt * eye, X_full.T @ Z_full)
    Xte_t = torch.tensor(X_te, device=device, dtype=torch.float32)
    pred_te = ((Xte_t @ W_full) @ Vk_full.T + yf_mean).cpu().numpy().astype(np.float32)

    return {
        "test_perts": test_perts,
        "preds": pred_te,
        "calib_centroid": calib_cent,
        "best_K_pca": int(K_opt),
        "best_lam": float(lam_opt),
        "val_mse": float(best_mse),
        "n_train": len(tr_perts),
        "n_val": len(va_perts),
        "n_test": len(test_perts),
    }


@torch.no_grad()
def compute_empirical_bayes_shrinkage(pool_list_t):
    """
    Non-subsampling James-Stein / Empirical Bayes gallery estimator using full unequal n_u:
      bar_Y_u = mean(pool_u), v_u = tr(hat_Sigma_u) / n_u,
      tau^2 = max(0, sum ||bar_Y_u - grand_mean||^2 / (M-1) - mean(v_u)),
      lambda_u = tau^2 / (tau^2 + v_u), hat_mu_u^{EB} = lambda_u * bar_Y_u + (1 - lambda_u) * grand_mean.
    Returns G_eb (M, D) float32 tensor and diagnostics dict.
    """
    M = len(pool_list_t)
    D = pool_list_t[0].shape[1]
    dev = pool_list_t[0].device
    means = torch.empty((M, D), device=dev, dtype=torch.float64)
    v_u = torch.empty(M, device=dev, dtype=torch.float64)
    n_u = np.empty(M, dtype=np.int64)
    for i in range(M):
        sub = pool_list_t[i].to(torch.float64)
        ni = sub.shape[0]
        n_u[i] = ni
        m_i = sub.mean(dim=0)
        means[i] = m_i
        xc = sub - m_i.unsqueeze(0)
        v_u[i] = (xc * xc).sum() / float(max(ni * (ni - 1), 1))
    grand_mean = means.mean(dim=0, keepdim=True)
    total_var = float(((means - grand_mean) ** 2).sum().item()) / float(max(M - 1, 1))
    mean_v = float(v_u.mean().item())
    tau2 = max(0.0, total_var - mean_v)
    if tau2 <= 1e-12:
        lam = torch.zeros(M, device=dev, dtype=torch.float64)
    else:
        lam = tau2 / (tau2 + v_u)
    G_eb = (lam.unsqueeze(1) * means + (1.0 - lam.unsqueeze(1)) * grand_mean).to(torch.float32)
    diag = {
        "tau2": float(tau2),
        "mean_v_u": float(mean_v),
        "lambda_mean": float(lam.mean().item()),
        "lambda_min": float(lam.min().item()),
        "lambda_max": float(lam.max().item()),
    }
    return G_eb, diag


@torch.no_grad()
def compute_dist_matrix_ext_f64(Q, G, metric="sq_l2", var_diag=None):
    """Exact float64 pairwise distance matrix for standard and extended PDS metrics."""
    Q64 = Q.to(torch.float64)
    G64 = G.to(torch.float64)
    v64 = None if var_diag is None else var_diag.to(torch.float64)
    if metric == "sq_l2":
        assert v64 is None
        return torch.cdist(Q64, G64, p=2.0).pow(2)
    elif metric == "sq_l2_var_sub":
        assert v64 is not None
        return torch.cdist(Q64, G64, p=2.0).pow(2) - v64.unsqueeze(0)
    elif metric == "l1":
        assert v64 is None
        return torch.cdist(Q64, G64, p=1.0)
    elif metric in ("cosine", "norm_scaled_cos_pds", "norm_scaled_cos_dice"):
        assert v64 is None
        qn = Q64.norm(dim=1, keepdim=True)
        gn = G64.norm(dim=1, keepdim=True)
        Qn = torch.where(qn > 1e-12, Q64 / qn.clamp(min=1e-12), torch.zeros_like(Q64))
        Gn = torch.where(gn > 1e-12, G64 / gn.clamp(min=1e-12), torch.zeros_like(G64))
        cos_mat = (Qn @ Gn.T).clamp(-1.0, 1.0)
        if metric == "cosine":
            return 1.0 - cos_mat
        elif metric == "norm_scaled_cos_pds":
            q_flat = qn.squeeze(1).unsqueeze(1)
            g_flat = gn.squeeze(1).unsqueeze(0)
            max_n = torch.maximum(q_flat, g_flat)
            min_n = torch.minimum(q_flat, g_flat)
            ratio = torch.where(max_n > 1e-12, min_n / max_n.clamp(min=1e-12), torch.ones_like(max_n))
            return 1.0 - cos_mat * ratio
        else:  # norm_scaled_cos_dice: 1 - 2<q,g>/(||q||^2 + ||g||^2) = ||q-g||^2 / (||q||^2 + ||g||^2)
            q2 = (qn * qn)
            g2 = (gn * gn).T
            denom = q2 + g2
            dot = Q64 @ G64.T
            return torch.where(denom > 1e-12, 1.0 - 2.0 * dot / denom.clamp(min=1e-12), torch.zeros_like(denom))
    else:
        raise ValueError(f"Unknown metric: {metric}")


@torch.no_grad()
def pairwise_win_rate_ext_f64(Q, G, metric="sq_l2", var_diag=None):
    dist = compute_dist_matrix_ext_f64(Q, G, metric=metric, var_diag=var_diag)
    M = dist.shape[0]
    diag = dist.diag().unsqueeze(1)
    diff = dist - diag
    wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
    mask = ~torch.eye(M, dtype=torch.bool, device=Q.device)
    return (wins * mask.to(torch.float64)).sum(dim=1) / float(M - 1)


@torch.no_grad()
def allocation_gap_ext_paired_f64(Q, G_A, G_B, is_high_A, metric="sq_l2", var_A=None, var_B=None):
    def cross_stats(Q_, G_, is_h, v_):
        dist = compute_dist_matrix_ext_f64(Q_, G_, metric=metric, var_diag=v_)
        diag = dist.diag().unsqueeze(1)
        diff = dist - diag
        wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
        h = is_h.to(torch.bool)
        ahl = wins[h.unsqueeze(1) & (~h).unsqueeze(0)].mean().item()
        alh = wins[(~h).unsqueeze(1) & h.unsqueeze(0)].mean().item()
        return ahl, alh

    ahl1, alh1 = cross_stats(Q, G_A, is_high_A, var_A)
    ahl2, alh2 = cross_stats(Q, G_B, ~is_high_A, var_B)
    a_hl = 0.5 * (ahl1 + ahl2)
    a_lh = 0.5 * (alh1 + alh2)
    return a_hl, a_lh, (a_hl - a_lh) * 100.0


@torch.no_grad()
def _pack_padded_pool(pool_list_t):
    M = len(pool_list_t)
    D = pool_list_t[0].shape[1]
    dev = pool_list_t[0].device
    lens = [p.shape[0] for p in pool_list_t]
    max_n = max(lens)
    P_pad = torch.zeros((M, max_n, D), device=dev, dtype=torch.float32)
    valid = torch.zeros((M, max_n), device=dev, dtype=torch.bool)
    for i, p in enumerate(pool_list_t):
        ni = p.shape[0]
        P_pad[i, :ni] = p
        valid[i, :ni] = True
    return P_pad, valid


@torch.no_grad()
def _sample_batch_means_and_vars(P_pad, valid, b, gen):
    M, max_n, D = P_pad.shape
    scores = torch.rand((M, max_n), device=P_pad.device, generator=gen, dtype=torch.float32)
    scores = scores.masked_fill(~valid, -1.0)
    idx = torch.topk(scores, k=b, dim=1).indices
    sub = torch.gather(P_pad, 1, idx.unsqueeze(-1).expand(-1, -1, D))
    G_k = sub.mean(dim=1)
    v_k = sub.var(dim=1, unbiased=True).sum(dim=1) / float(b)
    return G_k, v_k


@torch.no_grad()
def _win_and_cross_from_dist3d(dist_3d, mask_offdiag, mask_hl=None, mask_lh=None):
    K_mod, M, _ = dist_3d.shape
    diag = dist_3d.diagonal(dim1=1, dim2=2).unsqueeze(2)
    diff = dist_3d - diag
    wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
    W = (wins * mask_offdiag.unsqueeze(0)).sum(dim=2) / float(M - 1)
    if mask_hl is None:
        return W, None, None
    ahl = wins[:, mask_hl].mean(dim=1)
    alh = wins[:, mask_lh].mean(dim=1)
    return W, ahl, alh


@torch.no_grad()
def _eval_stacked_models_on_gallery(Q_stack_64, G_64, v_64, metrics, include_debiased_sq_l2, mask_offdiag, mask_hl=None, mask_lh=None):
    K_mod, M, D = Q_stack_64.shape
    Q_flat = Q_stack_64.reshape(K_mod * M, D)
    res = {}

    if "sq_l2" in metrics:
        dist_l2 = torch.cdist(Q_flat, G_64, p=2.0).pow(2).reshape(K_mod, M, M)
        res["sq_l2"] = _win_and_cross_from_dist3d(dist_l2, mask_offdiag, mask_hl, mask_lh)
        if include_debiased_sq_l2:
            dist_deb = dist_l2 - v_64.view(1, 1, M)
            res["sq_l2_bs_debiased"] = _win_and_cross_from_dist3d(dist_deb, mask_offdiag, mask_hl, mask_lh)

    if "l1" in metrics:
        dist_l1 = torch.cdist(Q_flat, G_64, p=1.0).reshape(K_mod, M, M)
        res["l1"] = _win_and_cross_from_dist3d(dist_l1, mask_offdiag, mask_hl, mask_lh)

    cos_reqs = [m for m in metrics if m in ("cosine", "norm_scaled_cos_pds", "norm_scaled_cos_dice")]
    if cos_reqs:
        qn = Q_stack_64.norm(dim=2, keepdim=True)  # (K_mod, M, 1)
        gn = G_64.norm(dim=1, keepdim=True)        # (M, 1)
        Qn_flat = torch.where(qn.reshape(K_mod * M, 1) > 1e-12, Q_flat / qn.reshape(K_mod * M, 1).clamp(min=1e-12), torch.zeros_like(Q_flat))
        Gn = torch.where(gn > 1e-12, G_64 / gn.clamp(min=1e-12), torch.zeros_like(G_64))
        cos_mat = (Qn_flat @ Gn.T).reshape(K_mod, M, M).clamp(-1.0, 1.0)
        if "cosine" in cos_reqs:
            res["cosine"] = _win_and_cross_from_dist3d(1.0 - cos_mat, mask_offdiag, mask_hl, mask_lh)
        if "norm_scaled_cos_pds" in cos_reqs:
            q_flat_n = qn                               # (K_mod, M, 1)
            g_flat_n = gn.squeeze(1).view(1, 1, M)      # (1, 1, M)
            max_n = torch.maximum(q_flat_n, g_flat_n)
            min_n = torch.minimum(q_flat_n, g_flat_n)
            ratio = torch.where(max_n > 1e-12, min_n / max_n.clamp(min=1e-12), torch.ones_like(max_n))
            res["norm_scaled_cos_pds"] = _win_and_cross_from_dist3d(1.0 - cos_mat * ratio, mask_offdiag, mask_hl, mask_lh)
        if "norm_scaled_cos_dice" in cos_reqs:
            q2 = qn * qn                                # (K_mod, M, 1)
            g2 = (gn * gn).squeeze(1).view(1, 1, M)     # (1, 1, M)
            denom = q2 + g2
            dot_mat = (Q_flat @ G_64.T).reshape(K_mod, M, M)
            dist_dice = torch.where(denom > 1e-12, 1.0 - 2.0 * dot_mat / denom.clamp(min=1e-12), torch.zeros_like(denom))
            res["norm_scaled_cos_dice"] = _win_and_cross_from_dist3d(dist_dice, mask_offdiag, mask_hl, mask_lh)
    return res


@torch.no_grad()
def mc_budget_ustat_ext_paired(models_dict, pool_list_t, b, K_mc, metrics, rng, include_debiased_sq_l2=True, pool_B_list_t=None, ih_t=None):
    """Batched GPU-vectorized common-gallery paired MC U-statistic (zero mid-loop syncs)."""
    model_names = list(models_dict.keys())
    Q_stack_64 = torch.stack([models_dict[mn].to(torch.float64) for mn in model_names], dim=0)
    K_mod, M, D = Q_stack_64.shape
    dev = Q_stack_64.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(rng.integers(0, 2**31 - 1)))

    P_pad_A, valid_A = _pack_padded_pool(pool_list_t)
    has_B = (pool_B_list_t is not None) and (ih_t is not None)
    if has_B:
        P_pad_B, valid_B = _pack_padded_pool(pool_B_list_t)
        h = ih_t.to(torch.bool)
        mask_hl_A = h.unsqueeze(1) & (~h).unsqueeze(0)
        mask_lh_A = (~h).unsqueeze(1) & h.unsqueeze(0)
        mask_hl_B = (~h).unsqueeze(1) & h.unsqueeze(0)
        mask_lh_B = h.unsqueeze(1) & (~h).unsqueeze(0)
    else:
        mask_hl_A = mask_lh_A = None

    mask_offdiag = ~torch.eye(M, dtype=torch.bool, device=dev)
    m_keys = list(metrics) + (["sq_l2_bs_debiased"] if (include_debiased_sq_l2 and "sq_l2" in metrics) else [])
    draws = {mk: torch.empty((K_mc, K_mod, M), device=dev, dtype=torch.float64) for mk in m_keys}
    cross_gaps = {mk: torch.zeros(K_mod, device=dev, dtype=torch.float64) for mk in m_keys} if has_B else None

    for k in range(K_mc):
        G_k, v_k = _sample_batch_means_and_vars(P_pad_A, valid_A, b, gen)
        resA = _eval_stacked_models_on_gallery(
            Q_stack_64, G_k.to(torch.float64), v_k.to(torch.float64),
            metrics, include_debiased_sq_l2, mask_offdiag, mask_hl_A, mask_lh_A
        )
        if has_B:
            GB_k, vB_k = _sample_batch_means_and_vars(P_pad_B, valid_B, b, gen)
            resB = _eval_stacked_models_on_gallery(
                Q_stack_64, GB_k.to(torch.float64), vB_k.to(torch.float64),
                metrics, include_debiased_sq_l2, mask_offdiag, mask_hl_B, mask_lh_B
            )
        for mk in m_keys:
            W_A, ahl_A, alh_A = resA[mk]
            draws[mk][k] = W_A
            if has_B:
                _, ahl_B, alh_B = resB[mk]
                cross_gaps[mk] += (0.5 * (ahl_A + ahl_B) - 0.5 * (alh_A + alh_B)) * 100.0 / float(K_mc)

    out = {mk: {} for mk in m_keys}
    for mk in m_keys:
        D_km = draws[mk]  # (K_mc, K_mod, M)
        W_mean = D_km.mean(dim=0).cpu().numpy()
        macro_k = D_km.mean(dim=2)  # (K_mc, K_mod)
        alg_var_macro = (macro_k.var(dim=0, unbiased=True) / float(K_mc)).cpu().numpy()
        alg_var_tmean = (D_km.var(dim=0, unbiased=True) / float(K_mc)).mean(dim=1).cpu().numpy()
        cg_np = cross_gaps[mk].cpu().numpy() if has_B else None
        for idx_m, mn in enumerate(model_names):
            out[mk][mn] = {
                "W": W_mean[idx_m],
                "alg_var_macro": float(alg_var_macro[idx_m]),
                "alg_var_target_mean": float(alg_var_tmean[idx_m]),
            }
            if has_B:
                out[mk][mn]["delta_alloc_cross_pp"] = float(cg_np[idx_m])
    return out
