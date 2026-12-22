#!/usr/bin/env python3
"""
GPU-vectorized distributional, optimal transport, and donor-block kernels for Ticket 159 (reb7).
Excludes all simplified residual/Gaussian-covariance proxies.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import geomloss
from scipy.optimize import linear_sum_assignment

_W2_POOL = ThreadPoolExecutor(max_workers=8)


@torch.no_grad()
def cross_group_gap_pp(dist_mat, ih_t):
    diag = dist_mat.diag().unsqueeze(1)
    diff = dist_mat - diag
    wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
    ahl = wins[ih_t.unsqueeze(1) & (~ih_t).unsqueeze(0)].mean().item()
    alh = wins[(~ih_t).unsqueeze(1) & ih_t.unsqueeze(0)].mean().item()
    return float((ahl - alh) * 100.0)


def _within_ed_and_mmds(Z64, gammas, vstat=False):
    _, k, _ = Z64.shape
    d = torch.cdist(Z64, Z64, p=2.0)
    d.diagonal(dim1=-2, dim2=-1).zero_()
    div = float(k * k) if vstat else float(k * (k - 1))
    w_ed = d.sum(dim=(1, 2)) / div
    d2 = d.pow(2)
    w_mmds = {}
    for label, g in gammas.items():
        K = torch.exp(-g * d2)
        if vstat:
            K.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        else:
            K.diagonal(dim1=-2, dim2=-1).zero_()
        w_mmds[label] = K.sum(dim=(1, 2)) / div
    return w_ed, w_mmds


def _cross_ed_and_mmds(Xa64, Yb64, gammas, chunk=20):
    na, ba, dim = Xa64.shape
    nb, bb, _ = Yb64.shape
    Yb_flat = Yb64.reshape(nb * bb, dim)
    c_ed = torch.empty((na, nb), device=Xa64.device, dtype=torch.float64)
    c_mmds = {label: torch.empty((na, nb), device=Xa64.device, dtype=torch.float64) for label in gammas}
    for s in range(0, na, chunk):
        e = min(na, s + chunk)
        X_sub = Xa64[s:e].reshape((e - s) * ba, dim)
        d = torch.cdist(X_sub, Yb_flat, p=2.0)
        c_ed[s:e] = d.reshape(e - s, ba, nb, bb).mean(dim=(1, 3))
        d2 = d.pow(2)
        for label, g in gammas.items():
            c_mmds[label][s:e] = torch.exp(-g * d2).reshape(e - s, ba, nb, bb).mean(dim=(1, 3))
    return c_ed, c_mmds


@torch.no_grad()
def compute_ed_and_mmd_equal_batch(X_batch, Y_batch, gammas, vstat=False, chunk=20):
    X64 = X_batch.to(torch.float64)
    Y64 = Y_batch.to(torch.float64)
    wx_ed, wx_mmds = _within_ed_and_mmds(X64, gammas, vstat=vstat)
    wy_ed, wy_mmds = _within_ed_and_mmds(Y64, gammas, vstat=vstat)
    c_ed, c_mmds = _cross_ed_and_mmds(X64, Y64, gammas, chunk=chunk)
    out = {"ed": 2.0 * c_ed - wx_ed.unsqueeze(1) - wy_ed.unsqueeze(0)}
    for label in gammas:
        out[label] = wx_mmds[label].unsqueeze(1) + wy_mmds[label].unsqueeze(0) - 2.0 * c_mmds[label]
    return out


@torch.no_grad()
def compute_ed_and_mmd_unequal_blocks(Xh, Xl, Yh, Yl, hi, li, gammas, vstat=False, chunk=20):
    M = len(hi) + len(li)
    dev = Xh.device
    Xh64, Xl64 = Xh.to(torch.float64), Xl.to(torch.float64)
    Yh64, Yl64 = Yh.to(torch.float64), Yl.to(torch.float64)
    wxh_ed, wxh_m = _within_ed_and_mmds(Xh64, gammas, vstat=vstat)
    wxl_ed, wxl_m = _within_ed_and_mmds(Xl64, gammas, vstat=vstat)
    wyh_ed, wyh_m = _within_ed_and_mmds(Yh64, gammas, vstat=vstat)
    wyl_ed, wyl_m = _within_ed_and_mmds(Yl64, gammas, vstat=vstat)

    keys = ["ed"] + list(gammas.keys())
    mats = {k: torch.empty((M, M), device=dev, dtype=torch.float64) for k in keys}
    ht = torch.as_tensor(hi, device=dev, dtype=torch.long)
    lt = torch.as_tensor(li, device=dev, dtype=torch.long)

    for rows, Xr, wx_e, wx_m in [(ht, Xh64, wxh_ed, wxh_m), (lt, Xl64, wxl_ed, wxl_m)]:
        for cols, Yc, wy_e, wy_m in [(ht, Yh64, wyh_ed, wyh_m), (lt, Yl64, wyl_ed, wyl_m)]:
            c_ed, c_m = _cross_ed_and_mmds(Xr, Yc, gammas, chunk=chunk)
            mats["ed"][rows[:, None], cols[None, :]] = 2.0 * c_ed - wx_e.unsqueeze(1) - wy_e.unsqueeze(0)
            for label in gammas:
                mats[label][rows[:, None], cols[None, :]] = (
                    wx_m[label].unsqueeze(1) + wy_m[label].unsqueeze(0) - 2.0 * c_m[label]
                )
    return mats


@torch.no_grad()
def sinkhorn_matrix(X_batch, Y_batch, blur, debias=True, use_f64=False, chunk=40):
    M1, nx, dim = X_batch.shape
    M2, ny, _ = Y_batch.shape
    dt = torch.float64 if use_f64 else torch.float32
    X = X_batch.to(dt).contiguous()
    Y = Y_batch.to(dt).contiguous()
    loss_fn = geomloss.SamplesLoss("sinkhorn", p=2, blur=float(blur), debias=debias, backend="tensorized")
    out = torch.empty((M1, M2), device=X.device, dtype=torch.float64)
    for s in range(0, M1, chunk):
        e = min(M1, s + chunk)
        Xe = X[s:e, None].expand(e - s, M2, nx, dim).reshape((e - s) * M2, nx, dim).contiguous()
        Ye = Y[None, :].expand(e - s, M2, ny, dim).reshape((e - s) * M2, ny, dim).contiguous()
        out[s:e] = loss_fn(Xe, Ye).reshape(e - s, M2).to(torch.float64)
    return out


@torch.no_grad()
def sinkhorn_unequal_blocks(Xh, Xl, Yh, Yl, hi, li, blur, debias=True, chunk=40):
    M = len(hi) + len(li)
    dev = Xh.device
    dist = torch.empty((M, M), device=dev, dtype=torch.float64)
    ht = torch.as_tensor(hi, device=dev, dtype=torch.long)
    lt = torch.as_tensor(li, device=dev, dtype=torch.long)
    for rows, Xr in [(ht, Xh), (lt, Xl)]:
        for cols, Yc in [(ht, Yh), (lt, Yl)]:
            dist[rows[:, None], cols[None, :]] = sinkhorn_matrix(Xr, Yc, blur=blur, debias=debias, chunk=chunk)
    return dist


@torch.no_grad()
def split_half_floor_sinkhorn(Y_batch, blur, debias=True, S=5, rng=None):
    M, n, dim = Y_batch.shape
    h = n // 2
    assert h >= 2
    Y32 = Y_batch.to(torch.float32).contiguous()
    loss_fn = geomloss.SamplesLoss("sinkhorn", p=2, blur=float(blur), debias=debias, backend="tensorized")
    fl = torch.zeros(M, device=Y_batch.device, dtype=torch.float64)
    for _ in range(S):
        perms = np.stack([rng.permutation(n) for _ in range(M)], axis=0)
        p_t = torch.tensor(perms, device=Y_batch.device, dtype=torch.long)
        Yp = torch.gather(Y32, 1, p_t.unsqueeze(-1).expand(-1, -1, dim))
        fl += loss_fn(Yp[:, :h].contiguous(), Yp[:, h : 2 * h].contiguous()).to(torch.float64) / float(S)
    return fl


@torch.no_grad()
def exact_w2_sq_matrix(X_batch, Y_batch):
    M1, nx, dim = X_batch.shape
    M2, ny, _ = Y_batch.shape
    X64 = X_batch.to(torch.float64)
    Y64 = Y_batch.to(torch.float64)
    if ny < nx:
        assert nx % ny == 0
        Y64 = Y64.repeat_interleave(nx // ny, dim=1)
    elif nx < ny:
        assert ny % nx == 0
        X64 = X64.repeat_interleave(ny // nx, dim=1)
    n = X64.shape[1]
    x2 = (X64 * X64).sum(dim=-1)
    y2 = (Y64 * Y64).sum(dim=-1)
    dot = (X64.reshape(M1 * n, dim) @ Y64.reshape(M2 * n, dim).T).reshape(M1, n, M2, n).permute(0, 2, 1, 3)
    C = (x2[:, None, :, None] + y2[None, :, None, :] - 2.0 * dot).clamp(min=0.0).cpu().numpy()
    out = np.empty((M1, M2), dtype=np.float64)

    def _solve_row(i):
        Ci = C[i]
        row_out = out[i]
        for j in range(M2):
            r, c = linear_sum_assignment(Ci[j])
            row_out[j] = Ci[j, r, c].mean()

    list(_W2_POOL.map(_solve_row, range(M1)))
    return torch.tensor(out, device=X_batch.device, dtype=torch.float64)


@torch.no_grad()
def exact_w2_sq_unequal_blocks(Xh, Xl, Yh, Yl, hi, li):
    M = len(hi) + len(li)
    dev = Xh.device
    dist = torch.empty((M, M), device=dev, dtype=torch.float64)
    ht = torch.as_tensor(hi, device=dev, dtype=torch.long)
    lt = torch.as_tensor(li, device=dev, dtype=torch.long)
    for rows, Xr in [(ht, Xh), (lt, Xl)]:
        for cols, Yc in [(ht, Yh), (lt, Yl)]:
            dist[rows[:, None], cols[None, :]] = exact_w2_sq_matrix(Xr, Yc)
    return dist


@torch.no_grad()
def split_half_floor_w2(Y_batch, S=5, rng=None):
    M, n, dim = Y_batch.shape
    h = n // 2
    assert h >= 2
    Y64 = Y_batch.to(torch.float64)
    fl = np.zeros(M, dtype=np.float64)
    for _ in range(S):
        for i in range(M):
            perm = torch.tensor(rng.permutation(n), device=Y_batch.device, dtype=torch.long)
            A = Y64[i, perm[:h]]
            B = Y64[i, perm[h : 2 * h]]
            C = torch.cdist(A, B, p=2.0).pow(2).cpu().numpy()
            r, c = linear_sum_assignment(C)
            fl[i] += C[r, c].mean() / float(S)
    return torch.tensor(fl, device=Y_batch.device, dtype=torch.float64)


# --- Centroid & Donor-Block Kernels (for OP3, JUMP, Tahoe, Srivatsan20, Jiang24) ---

def _sq_l2_batch_f64(Q64, G64):
    q2 = (Q64 * Q64).sum(dim=-1)
    g2 = (G64 * G64).sum(dim=-1)
    return (q2[:, :, None] + g2[:, None, :] - 2.0 * torch.bmm(Q64, G64.transpose(1, 2))).clamp(min=0.0)


def _cosine_batch_f64(Q64, G64):
    Qn = Q64 / Q64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    Gn = G64 / G64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return 1.0 - torch.bmm(Qn, Gn.transpose(1, 2)).clamp(-1.0, 1.0)


def _l1_batch_f64(Q64, G64):
    B, M, D = Q64.shape
    if B == 1:
        return torch.cdist(Q64[0], G64[0], p=1.0).unsqueeze(0)
    out = torch.empty((B, M, M), device=Q64.device, dtype=torch.float64)
    for k in range(B):
        out[k] = torch.cdist(Q64[k], G64[k], p=1.0)
    return out


def eval_dist_win_and_cross(dist_mat, mask_off, mask_hl=None, mask_lh=None):
    diag = torch.diagonal(dist_mat, dim1=-2, dim2=-1).unsqueeze(-1)
    diff = dist_mat - diag
    wins = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
    M = dist_mat.shape[-1]
    W = (wins * mask_off).sum(dim=-1) / float(M - 1)
    ahl = wins[:, mask_hl].mean(dim=-1) if mask_hl is not None else None
    alh = wins[:, mask_lh].mean(dim=-1) if mask_lh is not None else None
    return W, ahl, alh


@torch.no_grad()
def sample_mc_galleries_from_pools(pool_list, b, K_mc, rng):
    M = len(pool_list)
    D = pool_list[0].shape[1]
    dev = pool_list[0].device
    dtype = pool_list[0].dtype
    counts = np.array([p.shape[0] for p in pool_list], dtype=np.int64)
    max_n = int(counts.max())
    P_pad = torch.zeros((M, max_n, D), device=dev, dtype=dtype)
    valid = torch.zeros((M, max_n), device=dev, dtype=torch.bool)
    for i, p in enumerate(pool_list):
        ni = p.shape[0]
        assert ni >= b, f"Target {i} has {ni} < b={b}"
        P_pad[i, :ni] = p
        valid[i, :ni] = True
    scores = torch.tensor(rng.random((K_mc, M, max_n)), device=dev, dtype=torch.float32)
    scores = scores.masked_fill(~valid.unsqueeze(0), -1.0)
    idx = torch.topk(scores, k=b, dim=2).indices
    sub = torch.gather(P_pad.unsqueeze(0).expand(K_mc, -1, -1, -1), 2, idx.unsqueeze(-1).expand(-1, -1, -1, D))
    G_k = sub.mean(dim=2).to(torch.float64)
    v_k = sub.var(dim=2, unbiased=True).sum(dim=2).to(torch.float64) / float(b)
    return G_k, v_k


@torch.no_grad()
def sample_block_donor_galleries_f64(donor_pools_by_target, r_sample, b_d, K_mc, rng):
    M = len(donor_pools_by_target)
    C = len(donor_pools_by_target[0])
    D = donor_pools_by_target[0][0].shape[1]
    dev = donor_pools_by_target[0][0].device
    dtype = donor_pools_by_target[0][0].dtype

    counts = np.array([[p.shape[0] for p in donor_pools_by_target[u]] for u in range(M)], dtype=np.int64)
    max_m = int(counts.max())
    P_pad = torch.zeros((M, C, max_m, D), device=dev, dtype=dtype)
    valid_cell = torch.zeros((M, C, max_m), device=dev, dtype=torch.bool)
    qual_donor = torch.zeros((M, C), device=dev, dtype=torch.bool)
    for u in range(M):
        for d in range(C):
            m_ud = counts[u, d]
            if m_ud > 0:
                P_pad[u, d, :m_ud] = donor_pools_by_target[u][d]
                valid_cell[u, d, :m_ud] = True
            if m_ud >= b_d:
                qual_donor[u, d] = True

    n_qual = qual_donor.sum(dim=1)
    assert bool((n_qual >= r_sample).all()), f"Some targets have < {r_sample} qualifying donors (min={int(n_qual.min())})"

    d_scores = torch.tensor(rng.random((K_mc, M, C)), device=dev, dtype=torch.float32)
    d_scores = d_scores.masked_fill(~qual_donor.unsqueeze(0), -1.0)
    d_idx = torch.topk(d_scores, k=r_sample, dim=2).indices

    c_scores = torch.tensor(rng.random((K_mc, M, C, max_m)), device=dev, dtype=torch.float32)
    c_scores = c_scores.masked_fill(~valid_cell.unsqueeze(0), -1.0)
    c_idx = torch.topk(c_scores, k=b_d, dim=3).indices

    c_sub = torch.gather(
        P_pad.unsqueeze(0).expand(K_mc, -1, -1, -1, -1),
        3,
        c_idx.unsqueeze(-1).expand(-1, -1, -1, -1, D),
    )
    donor_means = c_sub.mean(dim=3).to(torch.float64)
    donor_vars = c_sub.var(dim=3, unbiased=True).sum(dim=3).to(torch.float64) / float(b_d)

    chosen_means = torch.gather(donor_means, 2, d_idx.unsqueeze(-1).expand(-1, -1, -1, D))
    chosen_vars = torch.gather(donor_vars, 2, d_idx)

    G_k = chosen_means.mean(dim=2)
    v_k = chosen_vars.sum(dim=2) / float(r_sample * r_sample)
    return G_k, v_k


@torch.no_grad()
def eval_models_on_galleries(Q_stack, G_k, v_k=None, metrics=("sq_l2",), include_debiased=True, ih_t=None):
    Q64 = Q_stack.to(torch.float64)
    if Q64.ndim == 2:
        Q64 = Q64.unsqueeze(0)
    G64 = G_k.to(torch.float64)
    if G64.ndim == 2:
        G64 = G64.unsqueeze(0)
    K_mc = G64.shape[0]
    if Q64.shape[0] == 1 and K_mc > 1:
        Q64 = Q64.expand(K_mc, -1, -1)
    M = Q64.shape[1]
    dev = Q64.device
    mask_off = ~torch.eye(M, dtype=torch.bool, device=dev)
    mask_hl = (ih_t.unsqueeze(1) & (~ih_t).unsqueeze(0)) if ih_t is not None else None
    mask_lh = ((~ih_t).unsqueeze(1) & ih_t.unsqueeze(0)) if ih_t is not None else None

    out = {}
    if "sq_l2" in metrics:
        d_l2 = _sq_l2_batch_f64(Q64, G64)
        W, ahl, alh = eval_dist_win_and_cross(d_l2, mask_off, mask_hl, mask_lh)
        out["sq_l2"] = {"W": W, "ahl": ahl, "alh": alh}
        if include_debiased and v_k is not None:
            v64 = v_k.to(torch.float64)
            if v64.ndim == 1:
                v64 = v64.unsqueeze(0)
            d_deb = d_l2 - v64[:, None, :]
            W_d, ahl_d, alh_d = eval_dist_win_and_cross(d_deb, mask_off, mask_hl, mask_lh)
            out["sq_l2_bs_debiased"] = {"W": W_d, "ahl": ahl_d, "alh": alh_d}

    if "cosine" in metrics:
        d_cos = _cosine_batch_f64(Q64, G64)
        W_c, ahl_c, alh_c = eval_dist_win_and_cross(d_cos, mask_off, mask_hl, mask_lh)
        out["cosine"] = {"W": W_c, "ahl": ahl_c, "alh": alh_c}

    if "l1" in metrics:
        d_l1 = _l1_batch_f64(Q64, G64)
        W_1, ahl_1, alh_1 = eval_dist_win_and_cross(d_l1, mask_off, mask_hl, mask_lh)
        out["l1"] = {"W": W_1, "ahl": ahl_1, "alh": alh_1}

    return out


def compute_paired_delta_alloc(resA, resB, ih_np, M):
    cs = 2.0 * (M - 1) / float(M)
    ih_t = torch.tensor(ih_np, dtype=torch.bool, device=resA["sq_l2"]["W"].device)
    cross_out, scaled_out = {}, {}
    for mk in resA:
        a_hl = 0.5 * (resA[mk]["ahl"] + resB[mk]["alh"])
        a_lh = 0.5 * (resA[mk]["alh"] + resB[mk]["ahl"])
        cross_out[mk] = ((a_hl - a_lh) * 100.0).cpu().numpy()

        wA, wB = resA[mk]["W"], resB[mk]["W"]
        d_sc = 0.5 * ((wA[:, ih_t] - wB[:, ih_t]).mean(dim=1) + (wB[:, ~ih_t] - wA[:, ~ih_t]).mean(dim=1)) * 100.0 * cs
        scaled_out[mk] = d_sc.cpu().numpy()
    return cross_out, scaled_out
