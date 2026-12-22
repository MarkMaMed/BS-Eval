#!/usr/bin/env python3
"""
Leakage-free single-cell generative neural models for Ticket 159 (reb7):
  1. CellOT_ICNN: Partially Input-Convex Neural Network dual OT gradient map T(x, c) = grad_x psi(x, c).
  2. FlowOT_Velocity: OT-coupled Rectified Flow Matching ODE velocity model (minibatch W2 coupling + midpoint ODE).
  3. scGen_CVAE: Conditional Variational Autoencoder mapping control cells under perturbation conditioning.
All models are trained strictly on non-test perturbations (state_replogle/{cl}.toml)
and strictly disjoint ctrl_train controls from replogle_raw (ZERO test-target or adata_real control leakage).
"""
import math
import time
import tomllib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import anndata as ad
from scipy.optimize import linear_sum_assignment

CELL_LINES = ["k562", "rpe1", "hepg2", "jurkat"]
N_HVG = 2000


def _unbiased_ed_per_pert(x_cloud, y_cloud):
    """Differentiable unbiased Energy Distance per perturbation: (B, S, G) vs (B, S, G) -> (B,)."""
    S1 = x_cloud.shape[1]
    S2 = y_cloud.shape[1]
    d_xy = torch.cdist(x_cloud, y_cloud, p=2.0).mean(dim=(1, 2))
    d_xx = torch.cdist(x_cloud, x_cloud, p=2.0)
    d_yy = torch.cdist(y_cloud, y_cloud, p=2.0)
    w_xx = d_xx.sum(dim=(1, 2)) / float(S1 * (S1 - 1))
    w_yy = d_yy.sum(dim=(1, 2)) / float(S2 * (S2 - 1))
    return 2.0 * d_xy - w_xx - w_yy


class CellOT_ICNN(nn.Module):
    """
    Conditional Partially Input-Convex Neural Network (PICNN).
    Weights on z-path are strictly nonnegative via softplus; quadratic base alpha/2 * ||x||^2
    ensures strict convexity of psi(x, c) in x for every fixed conditioning vector c.
    Transport map is T(x, c) = grad_x psi(x, c).
    """

    def __init__(self, gene_dim=2000, cond_dim=128, hid=256):
        super().__init__()
        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
        )
        self.wx0 = nn.Linear(gene_dim, hid, bias=True)
        self.wc0 = nn.Linear(hid, hid, bias=False)
        self.wz1_raw = nn.Parameter(torch.empty(hid, hid))
        nn.init.normal_(self.wz1_raw, mean=-2.0, std=0.3)
        self.wx1 = nn.Linear(gene_dim, hid, bias=True)
        self.wc1 = nn.Linear(hid, hid, bias=False)
        self.wout_raw = nn.Parameter(torch.empty(hid))
        nn.init.normal_(self.wout_raw, mean=-2.0, std=0.3)
        self.w_lin = nn.Linear(hid, gene_dim, bias=True)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def potential(self, x, c):
        hc = self.cond_net(c)
        z1 = F.softplus(self.wx0(x) + self.wc0(hc))
        wz1_pos = F.softplus(self.wz1_raw) / math.sqrt(float(z1.shape[1]))
        z2 = F.softplus(F.linear(z1, wz1_pos) + self.wx1(x) + self.wc1(hc))
        wout_pos = F.softplus(self.wout_raw) / math.sqrt(float(z2.shape[1]))
        alpha = 0.25 + 0.75 * torch.sigmoid(self.alpha_raw)
        quad = 0.5 * alpha * (x * x).sum(dim=-1)
        lin = (self.w_lin(hc) * x).sum(dim=-1)
        return (z2 * wout_pos.unsqueeze(0)).sum(dim=-1) + quad + lin

    def transport(self, x, c, create_graph=True):
        x_req = x.detach().requires_grad_(True)
        psi = self.potential(x_req, c)
        grad = torch.autograd.grad(psi.sum(), x_req, create_graph=create_graph)[0]
        return grad


class FlowOT_Velocity(nn.Module):
    """OT-coupled Rectified Flow Matching ODE velocity model v_theta(x_t, t, c)."""

    def __init__(self, gene_dim=2000, cond_dim=128, hid=512):
        super().__init__()
        self.t_dim = 64
        self.t_mlp = nn.Sequential(nn.Linear(self.t_dim, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.x_in = nn.Linear(gene_dim, hid)
        self.ln1 = nn.LayerNorm(hid)
        self.block1 = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hid, hid)
        )
        self.ln2 = nn.LayerNorm(hid)
        self.block2 = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hid, hid)
        )
        self.head = nn.Linear(hid, gene_dim)

    def _time_emb(self, t):
        half = self.t_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / float(half))
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x, t, c):
        h = self.x_in(x) + self.t_mlp(self._time_emb(t)) + self.c_mlp(c)
        h = F.silu(self.ln1(h))
        h = h + self.block1(h)
        h = F.silu(self.ln2(h))
        h = h + self.block2(h)
        return self.head(h)

    @torch.no_grad()
    def sample_ode(self, x0, c, n_steps=20):
        x = x0.clone()
        dt = 1.0 / float(n_steps)
        n = x.shape[0]
        for s in range(n_steps):
            t0 = torch.full((n,), float(s) * dt, device=x.device, dtype=x.dtype)
            t_mid = torch.full((n,), (float(s) + 0.5) * dt, device=x.device, dtype=x.dtype)
            v1 = self.forward(x, t0, c)
            x_mid = x + 0.5 * dt * v1
            v2 = self.forward(x_mid, t_mid, c)
            x = x + dt * v2
        return x


class scGen_CVAE(nn.Module):
    """Conditional Variational Autoencoder mapping control cell latents under perturbation conditioning."""

    def __init__(self, gene_dim=2000, cond_dim=128, lat=64, hid=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(gene_dim + cond_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hid, hid // 2),
            nn.LayerNorm(hid // 2),
            nn.GELU(),
        )
        self.mu = nn.Linear(hid // 2, lat)
        self.logvar = nn.Linear(hid // 2, lat)
        self.dec = nn.Sequential(
            nn.Linear(lat + cond_dim, hid // 2),
            nn.LayerNorm(hid // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hid // 2, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, gene_dim),
        )

    def encode(self, x, c):
        h = self.enc(torch.cat([x, c], dim=-1))
        return self.mu(h), self.logvar(h).clamp(-8.0, 4.0)

    def decode(self, z, c):
        return self.dec(torch.cat([z, c], dim=-1))

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        recon = self.decode(z, c)
        return recon, mu, logvar


def match_and_exclude_eval_controls(X_rr_nt_raw_hvg, X_ar_nt_log1p, device):
    """
    Exact expression-vector matching between expm1(adata_real[non-targeting]) and
    replogle_raw[non-targeting] on the aligned 2000 HVGs.
    Excludes all matched evaluation controls (cos > 0.9999) and asserts remaining_max_cos < 0.999.
    """
    A_ex = np.expm1(np.asarray(X_ar_nt_log1p, dtype=np.float32))
    R_raw = np.asarray(X_rr_nt_raw_hvg, dtype=np.float32)

    A_t = torch.tensor(A_ex, device=device, dtype=torch.float32)
    R_t = torch.tensor(R_raw, device=device, dtype=torch.float32)
    A_n = A_t / A_t.norm(dim=1, keepdim=True).clamp(min=1e-12)
    R_n = R_t / R_t.norm(dim=1, keepdim=True).clamp(min=1e-12)
    sim = R_n @ A_n.T
    max_cos_t, best_ar_t = sim.max(dim=1)
    max_cos = max_cos_t.cpu().numpy()
    best_ar = best_ar_t.cpu().numpy()

    matched_mask = max_cos > 0.9999
    n_matched = int(matched_mask.sum())
    n_ar = int(len(A_ex))
    assert n_matched == n_ar, f"Expected exact {n_ar} matched adata_real controls, got {n_matched}"

    disjoint_mask = ~matched_mask
    remaining_max_cos = float(max_cos[disjoint_mask].max())
    assert remaining_max_cos < 0.999, f"Remaining control max_cos={remaining_max_cos} >= 0.999"

    A_n_cpu = A_n.cpu().numpy()
    R_n_cpu = R_n.cpu().numpy()
    l2_max_diff = float(np.max(np.abs(R_n_cpu[matched_mask] - A_n_cpu[best_ar[matched_mask]])))
    A_rel = A_ex / np.maximum(A_ex.sum(axis=1, keepdims=True), 1e-12)
    R_rel = R_raw / np.maximum(R_raw.sum(axis=1, keepdims=True), 1e-12)
    rel_max_diff = float(np.max(np.abs(R_rel[matched_mask] - A_rel[best_ar[matched_mask]])))

    audit = {
        "n_adata_real_nt": n_ar,
        "n_raw_nt_total": int(len(R_raw)),
        "n_matched_excluded": n_matched,
        "n_ctrl_disjoint": int(disjoint_mask.sum()),
        "matched_min_cos": float(max_cos[matched_mask].min()),
        "matched_l2norm_max_diff": l2_max_diff,
        "matched_rel_max_diff": rel_max_diff,
        "remaining_max_cos": remaining_max_cos,
    }
    return disjoint_mask, audit


def load_raw_line_for_training(cl, align_info, raw_dir, toml_dir, state_dir, device, seed=42):
    """
    Loads single-cell training data strictly from non-test perturbations in replogle_raw/{cl}.h5ad
    and strictly disjoint ctrl_train controls (expression-verified 0 overlap with adata_real controls).
    """
    t0 = time.time()
    raw = ad.read_h5ad(f"{raw_dir}/{cl}.h5ad")
    ar = ad.read_h5ad(f"{state_dir}/{cl}/adata_real.h5ad")
    ar_nt_mask = ar.obs["gene"].astype(str).values == "non-targeting"
    X_ar_nt = ar.X[ar_nt_mask]
    if hasattr(X_ar_nt, "toarray"):
        X_ar_nt = X_ar_nt.toarray()
    X_ar_nt = np.asarray(X_ar_nt, dtype=np.float32)
    del ar

    with open(f"{toml_dir}/{cl}.toml", "rb") as f:
        toml_cfg = tomllib.load(f)
    test_perts = sorted(list(set(toml_cfg["fewshot"][f"replogle.{cl}"]["test"]) - {"non-targeting"}))
    test_set = set(test_perts)

    hvg_idx = np.array(align_info["per_cell_line"][cl]["raw_col_indices"], dtype=np.int64)
    gene_names_full = [str(g) for g in raw.var["gene_name"].values]
    genes = np.array([str(g) for g in raw.obs["gene"].values])

    X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    X = np.asarray(X, dtype=np.float32)

    rr_nt_all = np.where(genes == "non-targeting")[0]
    X_rr_nt_raw_hvg = X[rr_nt_all][:, hvg_idx]
    disjoint_local_mask, ctrl_audit = match_and_exclude_eval_controls(X_rr_nt_raw_hvg, X_ar_nt, device)

    rs = X.sum(axis=1, keepdims=True)
    X_norm_full = np.log1p(X / np.maximum(rs, 1.0) * 1e4).astype(np.float32)
    del X

    rng = np.random.default_rng(seed + CELL_LINES.index(cl) * 100)
    ctrl_train_idx = rr_nt_all[disjoint_local_mask].copy()
    rng.shuffle(ctrl_train_idx)
    assert len(ctrl_train_idx) >= 3000, f"Too few disjoint ctrl_train cells on {cl}: {len(ctrl_train_idx)}"

    ctrl_train_hvg = X_norm_full[ctrl_train_idx][:, hvg_idx]
    ctrl_train_mean = ctrl_train_hvg.mean(axis=0).astype(np.float32)
    ctrl_res_pool = (ctrl_train_hvg - ctrl_train_mean[None, :]).astype(np.float32)

    # Control-derived gene embeddings strictly from ctrl_train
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
    pert_deltas_all = {}
    train_pert_cells = {}
    train_perts = []
    for p, cnt in zip(uniq_p, counts):
        if p == "non-targeting" or cnt < 20:
            continue
        idx_p = np.where(genes == p)[0]
        pert_deltas_all[p] = (X_hvg[idx_p].mean(axis=0) - ctrl_train_mean).astype(np.float32)
        if p not in test_set:
            train_perts.append(p)
            sub_idx = idx_p[:96] if len(idx_p) > 96 else idx_p
            train_pert_cells[p] = (X_hvg[sub_idx] - ctrl_train_mean[None, :]).astype(np.float32)

    train_perts = sorted(train_perts)
    assert len(set(train_perts) & test_set) == 0, "LEAKAGE DETECTED: test_perts in train_perts!"
    calib_centroid = np.vstack([pert_deltas_all[p] for p in train_perts]).mean(axis=0).astype(np.float32)

    print(
        f"[REB7 RAW LOAD {cl.upper()}] {time.time()-t0:.1f}s | train_perts={len(train_perts)}, "
        f"test_perts={len(test_perts)}, ctrl_train={len(ctrl_train_idx)} "
        f"(excluded={ctrl_audit['n_matched_excluded']}/{ctrl_audit['n_adata_real_nt']}, "
        f"rem_max_cos={ctrl_audit['remaining_max_cos']:.6f})",
        flush=True,
    )
    return {
        "cl": cl,
        "test_perts": test_perts,
        "train_perts": train_perts,
        "pert_deltas_all": pert_deltas_all,
        "train_pert_cells": train_pert_cells,
        "ctrl_res_pool": ctrl_res_pool,
        "ctrl_train_mean": ctrl_train_mean,
        "calib_centroid": calib_centroid,
        "gene_emb_full": gene_emb_full,
        "name_to_pos": name_to_pos,
        "n_ctrl_train": int(len(ctrl_train_idx)),
        "ctrl_leakage_audit": ctrl_audit,
    }


def build_leakage_free_features(cl, all_lines_data, seed=42):
    """Builds standardized 128-dim conditioning features F_tr, F_va, F_te strictly on non-test splits."""
    d = all_lines_data[cl]
    train_perts = d["train_perts"]
    test_perts = d["test_perts"]
    other_cls = [c for c in CELL_LINES if c != cl]
    calib_cent = d["calib_centroid"]

    rng = np.random.default_rng(seed + 777 + CELL_LINES.index(cl))
    perm_tr = rng.permutation(len(train_perts))
    n_va = max(30, int(0.15 * len(train_perts)))
    va_perts = [train_perts[i] for i in perm_tr[:n_va]]
    tr_perts = [train_perts[i] for i in perm_tr[n_va:]]
    assert len(set(tr_perts) & set(test_perts)) == 0
    assert len(set(va_perts) & set(test_perts)) == 0

    def get_emb(p):
        pos = d["name_to_pos"].get(p, None)
        if pos is None:
            return np.zeros(64, dtype=np.float32)
        return d["gene_emb_full"][pos]

    def get_other_delta(p):
        ds = [all_lines_data[oc]["pert_deltas_all"][p] for oc in other_cls if p in all_lines_data[oc]["pert_deltas_all"]]
        if len(ds) == 0:
            return calib_cent.copy()
        return np.mean(ds, axis=0).astype(np.float32)

    X_emb_tr = np.vstack([get_emb(p) for p in tr_perts])
    X_emb_va = np.vstack([get_emb(p) for p in va_perts])
    X_emb_te = np.vstack([get_emb(p) for p in test_perts])

    X_od_tr = np.vstack([get_other_delta(p) for p in tr_perts])
    X_od_va = np.vstack([get_other_delta(p) for p in va_perts])
    X_od_te = np.vstack([get_other_delta(p) for p in test_perts])

    od_mean = X_od_tr.mean(axis=0, keepdims=True)
    _, _, Vt_od = np.linalg.svd(X_od_tr - od_mean, full_matrices=False)
    V64 = Vt_od[:64].T.astype(np.float32)

    F_tr = np.hstack([(X_od_tr - od_mean) @ V64, X_emb_tr])
    F_va = np.hstack([(X_od_va - od_mean) @ V64, X_emb_va])
    F_te = np.hstack([(X_od_te - od_mean) @ V64, X_emb_te])

    f_mean = F_tr.mean(axis=0, keepdims=True)
    f_std = np.maximum(F_tr.std(axis=0, keepdims=True), 1e-5)
    F_tr = ((F_tr - f_mean) / f_std).astype(np.float32)
    F_va = ((F_va - f_mean) / f_std).astype(np.float32)
    F_te = ((F_te - f_mean) / f_std).astype(np.float32)
    return tr_perts, va_perts, test_perts, F_tr, F_va, F_te


def _pack_cell_pools(pert_list, pert_cells_dict, device):
    max_n = max(len(pert_cells_dict[p]) for p in pert_list)
    M = len(pert_list)
    P_pad = torch.zeros((M, max_n, N_HVG), device=device, dtype=torch.float32)
    counts = np.zeros(M, dtype=np.int64)
    for i, p in enumerate(pert_list):
        arr = pert_cells_dict[p]
        n = len(arr)
        counts[i] = n
        P_pad[i, :n] = torch.tensor(arr, device=device, dtype=torch.float32)
    return P_pad, counts


def _sample_pert_cells(P_pad, counts, idx_b, S, rng, device):
    B = len(idx_b)
    out = torch.empty((B, S, N_HVG), device=device, dtype=torch.float32)
    for bi, pi in enumerate(idx_b):
        ni = int(counts[pi])
        rep = ni < S
        sel = rng.choice(ni, size=S, replace=rep)
        out[bi] = P_pad[pi, torch.tensor(sel, device=device, dtype=torch.long)]
    return out


def train_and_sample_three_neural_models(
    cl,
    d_line,
    tr_perts,
    va_perts,
    eval_perts,
    F_tr,
    F_va,
    F_te_all,
    test_perts_all,
    cc,
    device,
    n_cells_gen=48,
    seed=42,
):
    """
    Trains CellOT_ICNN, FlowOT_Velocity, and scGen_CVAE strictly on (tr_perts, va_perts, ctrl_train)
    and returns 48-cell clouds (M_eval, 48, 2000) in calib_centroid-centered space + training diagnostics.
    """
    rng = np.random.default_rng(seed + 900 + CELL_LINES.index(cl))
    torch.manual_seed(seed + 900 + CELL_LINES.index(cl))

    C_pool = torch.tensor(d_line["ctrl_res_pool"], device=device, dtype=torch.float32)
    n_c = C_pool.shape[0]
    P_tr, cnt_tr = _pack_cell_pools(tr_perts, d_line["train_pert_cells"], device)
    P_va, cnt_va = _pack_cell_pools(va_perts, d_line["train_pert_cells"], device)
    F_tr_t = torch.tensor(F_tr, device=device, dtype=torch.float32)
    F_va_t = torch.tensor(F_va, device=device, dtype=torch.float32)

    p2te_idx = {p: i for i, p in enumerate(test_perts_all)}
    eval_idx = [p2te_idx[p] for p in eval_perts]
    F_eval_t = torch.tensor(F_te_all[eval_idx], device=device, dtype=torch.float32)
    M_eval = len(eval_perts)
    cc_t = torch.tensor(cc, device=device, dtype=torch.float32).view(1, 1, N_HVG)

    # Fixed validation control draws for deterministic early stopping
    S_val = 16
    va_c_idx = torch.tensor(rng.integers(0, n_c, size=(len(va_perts), S_val)), device=device, dtype=torch.long)
    X0_va = C_pool[va_c_idx]
    Y1_va = _sample_pert_cells(P_va, cnt_va, np.arange(len(va_perts)), S_val, rng, device)
    Y1_va_mean = Y1_va.mean(dim=1)

    # Fixed inference control draws strictly from ctrl_train
    ev_c_idx = torch.tensor(rng.integers(0, n_c, size=(M_eval, n_cells_gen)), device=device, dtype=torch.long)
    X0_eval = C_pool[ev_c_idx]

    diag = {}
    clouds_out = {}

    # ------------------------------------------------------------------
    # 1. CellOT_ICNN
    # ------------------------------------------------------------------
    t0 = time.time()
    icnn = CellOT_ICNN(gene_dim=N_HVG, cond_dim=F_tr.shape[1], hid=256).to(device)
    opt = torch.optim.AdamW(icnn.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs_ot = 55
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_ot)
    best_vloss, best_state = float("inf"), None
    B_ot, S_ot = 32, 16
    n_tr = len(tr_perts)
    for ep in range(epochs_ot):
        icnn.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, B_ot):
            ib = perm[s : s + B_ot]
            B = len(ib)
            c_idx = torch.tensor(rng.integers(0, n_c, size=(B, S_ot)), device=device, dtype=torch.long)
            x0 = C_pool[c_idx].reshape(B * S_ot, N_HVG)
            cond = F_tr_t[ib].unsqueeze(1).expand(B, S_ot, -1).reshape(B * S_ot, -1)
            y1 = _sample_pert_cells(P_tr, cnt_tr, ib, S_ot, rng, device)
            pred = icnn.transport(x0, cond, create_graph=True).reshape(B, S_ot, N_HVG)
            ed_loss = _unbiased_ed_per_pert(pred, y1).mean()
            mse_loss = F.mse_loss(pred.mean(dim=1), y1.mean(dim=1))
            loss = ed_loss + 2.0 * mse_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(icnn.parameters(), 5.0)
            opt.step()
        sched.step()

        icnn.eval()
        c_va_flat = F_va_t.unsqueeze(1).expand(len(va_perts), S_val, -1).reshape(-1, F_va.shape[1])
        pred_va = icnn.transport(X0_va.reshape(-1, N_HVG), c_va_flat, create_graph=False).detach().reshape(len(va_perts), S_val, N_HVG)
        v_ed = float(_unbiased_ed_per_pert(pred_va, Y1_va).mean().item())
        v_mse = float(F.mse_loss(pred_va.mean(dim=1), Y1_va_mean).item())
        v_tot = v_ed + 2.0 * v_mse
        if v_tot < best_vloss:
            best_vloss = v_tot
            best_state = {k: v.detach().cpu().clone() for k, v in icnn.state_dict().items()}
            best_ot_metrics = (v_ed, v_mse)

    icnn.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    icnn.eval()
    c_ev_flat = F_eval_t.unsqueeze(1).expand(M_eval, n_cells_gen, -1).reshape(-1, F_eval_t.shape[1])
    pred_ev_icnn = icnn.transport(X0_eval.reshape(-1, N_HVG), c_ev_flat, create_graph=False).detach().reshape(M_eval, n_cells_gen, N_HVG)
    clouds_out["CellOT_ICNN"] = (pred_ev_icnn - cc_t).contiguous()
    diag["CellOT_ICNN"] = {
        "val_ed": best_ot_metrics[0],
        "val_centroid_mse": best_ot_metrics[1],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # ------------------------------------------------------------------
    # 2. FlowOT_Velocity (OT-coupled Rectified Flow Matching)
    # ------------------------------------------------------------------
    t0 = time.time()
    flow = FlowOT_Velocity(gene_dim=N_HVG, cond_dim=F_tr.shape[1], hid=512).to(device)
    opt = torch.optim.AdamW(flow.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs_fm = 80
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_fm)
    best_vloss, best_state = float("inf"), None
    B_fm, S_fm = 32, 16
    for ep in range(epochs_fm):
        flow.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, B_fm):
            ib = perm[s : s + B_fm]
            B = len(ib)
            c_idx = torch.tensor(rng.integers(0, n_c, size=(B, S_fm)), device=device, dtype=torch.long)
            x0 = C_pool[c_idx]  # (B, S, G)
            y1 = _sample_pert_cells(P_tr, cnt_tr, ib, S_fm, rng, device)  # (B, S, G)
            # Exact minibatch W_2 OT pairing per perturbation
            with torch.no_grad():
                cost = torch.cdist(x0, y1, p=2.0).pow(2).cpu().numpy()
                y1_ot = torch.empty_like(y1)
                for bi in range(B):
                    r_ind, c_ind = linear_sum_assignment(cost[bi])
                    # r_ind is 0..S-1 sorted; reorder y1[bi] by c_ind
                    y1_ot[bi, torch.tensor(r_ind, device=device)] = y1[bi, torch.tensor(c_ind, device=device)]

            x0_f = x0.reshape(B * S_fm, N_HVG)
            y1_f = y1_ot.reshape(B * S_fm, N_HVG)
            cond_f = F_tr_t[ib].unsqueeze(1).expand(B, S_fm, -1).reshape(B * S_fm, -1)
            t_u = torch.rand((B * S_fm,), device=device, dtype=torch.float32)
            xt = (1.0 - t_u.unsqueeze(-1)) * x0_f + t_u.unsqueeze(-1) * y1_f
            target_v = y1_f - x0_f
            pred_v = flow(xt, t_u, cond_f)
            loss = F.mse_loss(pred_v, target_v)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs_fm - 1:
            flow.eval()
            c_va_flat = F_va_t.unsqueeze(1).expand(len(va_perts), S_val, -1).reshape(-1, F_va.shape[1])
            pred_va = flow.sample_ode(X0_va.reshape(-1, N_HVG), c_va_flat, n_steps=16).reshape(len(va_perts), S_val, N_HVG)
            v_ed = float(_unbiased_ed_per_pert(pred_va, Y1_va).mean().item())
            v_mse = float(F.mse_loss(pred_va.mean(dim=1), Y1_va_mean).item())
            v_tot = v_ed + 2.0 * v_mse
            if v_tot < best_vloss:
                best_vloss = v_tot
                best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
                best_fm_metrics = (v_ed, v_mse)

    flow.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    flow.eval()
    pred_ev_flow = flow.sample_ode(X0_eval.reshape(-1, N_HVG), c_ev_flat, n_steps=20).reshape(M_eval, n_cells_gen, N_HVG)
    clouds_out["FlowOT_Velocity"] = (pred_ev_flow - cc_t).contiguous()
    diag["FlowOT_Velocity"] = {
        "val_ed": best_fm_metrics[0],
        "val_centroid_mse": best_fm_metrics[1],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # ------------------------------------------------------------------
    # 3. scGen_CVAE
    # ------------------------------------------------------------------
    t0 = time.time()
    cvae = scGen_CVAE(gene_dim=N_HVG, cond_dim=F_tr.shape[1], lat=64, hid=512).to(device)
    opt = torch.optim.AdamW(cvae.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs_va = 65
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_va)
    best_vloss, best_state = float("inf"), None
    B_cv, S_cv = 32, 16
    zero_cond_val = torch.zeros((len(va_perts) * S_val, F_va.shape[1]), device=device, dtype=torch.float32)
    zero_cond_ev = torch.zeros((M_eval * n_cells_gen, F_eval_t.shape[1]), device=device, dtype=torch.float32)

    for ep in range(epochs_va):
        cvae.train()
        beta_kl = 0.005 * min(1.0, float(ep + 1) / 10.0)
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, B_cv):
            ib = perm[s : s + B_cv]
            B = len(ib)
            y1 = _sample_pert_cells(P_tr, cnt_tr, ib, S_cv, rng, device)  # (B, S, G)
            c_idx = torch.tensor(rng.integers(0, n_c, size=(B, S_cv)), device=device, dtype=torch.long)
            x0 = C_pool[c_idx]
            x_cat = torch.cat([y1.reshape(B * S_cv, N_HVG), x0.reshape(B * S_cv, N_HVG)], dim=0)
            c_pert = F_tr_t[ib].unsqueeze(1).expand(B, S_cv, -1).reshape(B * S_cv, -1)
            c_zero = torch.zeros_like(c_pert)
            c_cat = torch.cat([c_pert, c_zero], dim=0)

            recon, mu, logvar = cvae(x_cat, c_cat)
            rec_loss = F.mse_loss(recon, x_cat)
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            # Also match perturbed batch centroids and dispersion from latent control encoding
            mu0, lv0 = cvae.encode(x0.reshape(B * S_cv, N_HVG), c_zero)
            z0 = mu0 + torch.exp(0.5 * lv0) * torch.randn_like(mu0)
            gen_p = cvae.decode(z0, c_pert).reshape(B, S_cv, N_HVG)
            cent_loss = F.mse_loss(gen_p.mean(dim=1), y1.mean(dim=1))
            ed_loss = _unbiased_ed_per_pert(gen_p, y1).mean()
            loss = rec_loss + beta_kl * kl_loss + 2.0 * cent_loss + 0.5 * ed_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cvae.parameters(), 5.0)
            opt.step()
        sched.step()

        cvae.eval()
        with torch.no_grad():
            mu0_va, lv0_va = cvae.encode(X0_va.reshape(-1, N_HVG), zero_cond_val)
            z0_va = mu0_va + torch.exp(0.5 * lv0_va) * torch.randn_like(mu0_va)
            c_va_flat = F_va_t.unsqueeze(1).expand(len(va_perts), S_val, -1).reshape(-1, F_va.shape[1])
            pred_va = cvae.decode(z0_va, c_va_flat).reshape(len(va_perts), S_val, N_HVG)
            v_ed = float(_unbiased_ed_per_pert(pred_va, Y1_va).mean().item())
            v_mse = float(F.mse_loss(pred_va.mean(dim=1), Y1_va_mean).item())
            v_tot = v_ed + 2.0 * v_mse
            if v_tot < best_vloss:
                best_vloss = v_tot
                best_state = {k: v.detach().cpu().clone() for k, v in cvae.state_dict().items()}
                best_cv_metrics = (v_ed, v_mse)

    cvae.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    cvae.eval()
    with torch.no_grad():
        mu0_ev, logvar0_ev = cvae.encode(X0_eval.reshape(-1, N_HVG), zero_cond_ev)
        z0_ev = mu0_ev + torch.exp(0.5 * logvar0_ev) * torch.randn_like(mu0_ev)
        pred_ev_cvae = cvae.decode(z0_ev, c_ev_flat).reshape(M_eval, n_cells_gen, N_HVG)
    clouds_out["scGen_CVAE"] = (pred_ev_cvae - cc_t).contiguous()
    diag["scGen_CVAE"] = {
        "val_ed": best_cv_metrics[0],
        "val_centroid_mse": best_cv_metrics[1],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    print(
        f"[REB7 TRAIN {cl.upper()}] "
        f"CellOT_ICNN(ed={diag['CellOT_ICNN']['val_ed']:.4f}, mse={diag['CellOT_ICNN']['val_centroid_mse']:.5f}, {diag['CellOT_ICNN']['elapsed_sec']}s) | "
        f"FlowOT_Velocity(ed={diag['FlowOT_Velocity']['val_ed']:.4f}, mse={diag['FlowOT_Velocity']['val_centroid_mse']:.5f}, {diag['FlowOT_Velocity']['elapsed_sec']}s) | "
        f"scGen_CVAE(ed={diag['scGen_CVAE']['val_ed']:.4f}, mse={diag['scGen_CVAE']['val_centroid_mse']:.5f}, {diag['scGen_CVAE']['elapsed_sec']}s)",
        flush=True,
    )
    return clouds_out, diag
