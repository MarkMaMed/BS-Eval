#!/usr/bin/env python3
"""
Low-Saturation Publication Figure Generator (Fig. 2, Fig. 3, and Fig. S1).
Design principles:
  - Enclosed theme_bw frames, neutral facet strips, broken y-axes (Figs. 2B and 3B), and minimal schematic cards (Fig. 2C)
  - Ultra-low-saturation Morandi academic palette (HSL S in 14%-28%), colorblind & grayscale safe
  - Minimal text only; zero result prose or percentage callouts inside any figure
"""
import json
from math import comb
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# Ultra-low-saturation Morandi academic palette (HSL S: 14%-28%, distinct luminance)
C_ROSE  = "#B98A82"   # Raw / V-stat / K562-alt / dusty rose clay
C_SAND  = "#C6B598"   # Raw-Deb / Coupled U / DisjointFresh / warm sand
C_SLATE = "#7A95AC"   # BS-Plug / Decoupled U / Unstratified BS / dusty slate
C_SAGE  = "#72998F"   # BS-Deb / Dual BS / dusty sage teal
C_MAUVE = "#9B89A5"   # EmpBayes / Donor Block / KKT / dusty mauve
C_GRAY  = "#8C939B"   # Neutral divider
C_INK   = "#2F353B"   # Soft charcoal ink
C_FRAME = "#4B525A"   # Crisp enclosed box border (theme_bw / theme_test)
C_EDGE  = "#5B636B"   # Subtle bar/marker outline
C_STRIP = "#EFF2F5"   # Soft neutral facet strip fill
C_GRID  = "#E9ECEF"   # Hairline subtle grid

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.5,
    "axes.edgecolor": C_FRAME,
    "axes.linewidth": 0.65,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
MAIN_FIGS = BUNDLE / "paper_source" / "figures"
SUPP_FIGS = BUNDLE / "supplement_source" / "figures"
FR = HERE / "frozen_results"
SR = HERE / "frozen_results"

MAIN_FIGS.mkdir(parents=True, exist_ok=True)
SUPP_FIGS.mkdir(parents=True, exist_ok=True)


def style_bw_box(ax, grid_axis=None):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(C_FRAME)
        ax.spines[sp].set_linewidth(0.65)
    ax.tick_params(direction="out", length=2.6, width=0.60, top=False, right=False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle=":", linewidth=0.45, color=C_GRID, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def add_facet_strip(ax, x0, x1, label, y0=1.0, h=0.11):
    rect = Rectangle((x0, y0), x1 - x0, h, transform=ax.get_xaxis_transform(),
                     facecolor=C_STRIP, edgecolor=C_FRAME, linewidth=0.55, clip_on=False, zorder=5)
    ax.add_patch(rect)
    ax.text((x0 + x1) / 2.0, y0 + h / 2.0, label, transform=ax.get_xaxis_transform(),
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_INK, clip_on=False, zorder=6)


def add_panel_label(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
            color=C_INK, va="bottom", ha="left")


def make_fig2_theory_and_pipeline():
    fig = plt.figure(figsize=(7.16, 2.38))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.12], wspace=0.35,
                          left=0.075, right=0.988, bottom=0.20, top=0.87)

    # Panel A: Continuity barrier (不一样的点线图)
    ax1 = fig.add_subplot(gs[0, 0])
    style_bw_box(ax1, None)
    p = np.linspace(0.0, 1.0, 500)
    p_lo = np.linspace(0.0, 0.499, 200)
    p_hi = np.linspace(0.501, 1.0, 200)
    ax1.plot(p_lo, np.ones_like(p_lo), color=C_INK, lw=1.45, label=r"$R_\infty(p)$", zorder=4)
    ax1.plot(p_hi, np.zeros_like(p_hi), color=C_INK, lw=1.45, zorder=4)
    ax1.plot([0.5, 0.5], [0.0, 1.0], color=C_GRAY, lw=0.85, ls=":", zorder=3)
    ax1.scatter([0.5], [0.5], color=C_INK, s=14, zorder=5)

    for n_val, col, ls in [(4, C_ROSE, "--"), (16, C_SLATE, "-.")]:
        ep = np.zeros_like(p)
        for k in range(n_val + 1):
            w = 1.0 if k < n_val / 2 else (0.5 if k == n_val / 2 else 0.0)
            if w > 0:
                ep += w * comb(n_val, k) * (p ** k) * ((1.0 - p) ** (n_val - k))
        ax1.plot(p, ep, color=col, lw=1.45, ls=ls, label=rf"$n={n_val}$", zorder=3)

    ax1.set_xlim(0, 1)
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel(r"Parameter $p$")
    ax1.set_ylabel("Expected retrieval")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), frameon=False,
               handlelength=1.45, borderpad=0.15, labelspacing=0.22, fontsize=6.5)
    add_panel_label(ax1, "A", x=-0.22, y=1.05)

    # Panel B: Submodel minimax bias frontier (【109】scale_y_break + 不一样的点线图)
    ax2 = fig.add_subplot(gs[0, 1])
    style_bw_box(ax2, "y")
    ns = np.arange(1, 9)
    bias_cheb = 2.0 ** (-(2 * ns + 1))
    ax2.semilogy(ns, bias_cheb, color=C_ROSE, lw=1.50, marker="o", ms=4.2,
                 mfc=C_ROSE, mec=C_EDGE, mew=0.40, label=r"$b = n+1$ ($y_d=\frac{1}{2b}$)", zorder=4)
    ax2.axhspan(2.2e-7, 7.2e-7, color=C_SAGE, alpha=0.18, zorder=1)
    ax2.axhline(4.5e-7, color=C_SAGE, lw=1.05, ls="--", label=r"$n \geq b$ (UMVUE, $0$)", zorder=3)
    # Clean diagonal break marks on both left & right spines
    for xsp in (0.0, 1.0):
        ax2.plot([xsp, xsp], [0.172, 0.218], transform=ax2.transAxes, color="white", lw=2.8, clip_on=False, zorder=5)
        ax2.plot([xsp - 0.026, xsp + 0.026], [0.162, 0.190], transform=ax2.transAxes, color=C_FRAME, lw=0.80, clip_on=False, zorder=6)
        ax2.plot([xsp - 0.026, xsp + 0.026], [0.198, 0.226], transform=ax2.transAxes, color=C_FRAME, lw=0.80, clip_on=False, zorder=6)
    ax2.set_xlim(0.6, 8.4)
    ax2.set_ylim(1.5e-7, 4e-1)
    ax2.set_xticks(ns)
    ax2.set_yticks([4.5e-7, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax2.set_yticklabels(["0", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xlabel(r"Available cell count $n$")
    ax2.set_ylabel("Submodel minimax bias")
    ax2.legend(loc="upper right", frameon=False, handlelength=1.45, borderpad=0.2, labelspacing=0.25, fontsize=6.3)
    add_panel_label(ax2, "B", x=-0.24, y=1.05)

    # Panel C: Ultra-minimal visual flow (visio深度学习模型绘图模板 — crisp pastel pill headers + equations only)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")

    steps = [
        (7.78, "#F5EFEF", C_ROSE,  "1. Gallery",      r"$\{\mathcal{D}_u\}_{u=1}^M,\; n_u \geq b$"),
        (5.28, "#EEF2F6", C_SLATE, "2. Subsample",    r"$S_u^{(k)} \subset [n_u],\; |S_u^{(k)}|=b$"),
        (2.78, "#EEF4F2", C_SAGE,  "3. Scoring",      r"$\rho$  or  $\widehat{D}_u^2 = \|x-\bar{Y}_u\|^2-\hat{v}_u$"),
        (0.28, "#F2EFF5", C_MAUVE, "4. Paired Rank",  r"$\widehat{R}_{b,K_{\mathrm{MC}}},\; \widehat{R}_{b,K_{\mathrm{MC}}}^{\mathrm{deb}},\; \widehat{V}_{\mathrm{alg}}$"),
    ]
    for y, fc, ec, hdr, eq in steps:
        # Outer thin card
        ax3.add_patch(FancyBboxPatch((0.25, y), 9.5, 1.72, boxstyle="round,pad=0.04,rounding_size=0.26",
                                     facecolor=fc, edgecolor=ec, linewidth=0.85))
        # Left pastel badge pill
        ax3.add_patch(FancyBboxPatch((0.36, y + 0.16), 3.30, 1.40, boxstyle="round,pad=0.02,rounding_size=0.20",
                                     facecolor=ec, edgecolor=ec, linewidth=0.3, alpha=0.88))
        ax3.text(2.01, y + 0.86, hdr, ha="center", va="center", fontsize=5.8, fontweight="bold", color="white")
        ax3.text(6.72, y + 0.86, eq, ha="center", va="center", fontsize=6.0, color=C_INK)

    for y_top, y_bot in [(7.70, 7.12), (5.20, 4.62), (2.70, 2.12)]:
        ax3.add_patch(FancyArrowPatch((5.0, y_top), (5.0, y_bot),
                                      arrowstyle="-|>,head_length=3.2,head_width=2.0",
                                      color=C_GRAY, linewidth=0.90))
    add_panel_label(ax3, "C", x=-0.03, y=1.05)

    for ext in ["pdf", "png"]:
        fig.savefig(MAIN_FIGS / f"fig2_theory_pipeline.{ext}", dpi=600)
    plt.close(fig)
    print("Saved fig2_theory_pipeline.{pdf,png}")


def make_fig3_kmc_dist_donor():
    abl2 = json.loads((FR / "abl2_kmc_results.json").read_text(encoding="utf-8"))
    reb7 = json.loads((SR / "reb7_neural_ot_tahoe_op3.json").read_text(encoding="utf-8"))
    h2 = json.loads((FR / "h2_full_results.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.16, 2.74))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.98, 1.44, 0.96], wspace=0.41,
                          left=0.072, right=0.988, bottom=0.20, top=0.77)

    # Panel A: Non-tautological empirical MSE(K_MC) vs Thm 2(d) fit (不一样的点线图)
    ax1 = fig.add_subplot(gs[0, 0])
    style_bw_box(ax1, "y")
    ks = np.array([1, 2, 5, 10, 20, 40, 80], dtype=float)
    for cl, lbl, col, mk in [("k562", "K562", C_SAGE, "o"), ("rpe1", "RPE1", C_SLATE, "s")]:
        c = abl2["track_a_gem"][cl]["curve"]
        mses = np.array([c[f"K{int(k)}"]["deb_mse48"] for k in ks])
        inv_k = 1.0 / ks
        slope, intercept = np.polyfit(inv_k, mses, 1)
        k_dense = np.geomspace(1, 80, 120)
        ax1.plot(k_dense, intercept + slope / k_dense, color=col, lw=1.15, ls="--", alpha=0.88, zorder=2)
        ax1.scatter(ks, mses, color=col, marker=mk, s=22, edgecolors=C_EDGE, linewidths=0.40, label=lbl, zorder=4)

    ax1.axvline(20, color=C_GRAY, lw=0.80, ls=":", zorder=1)
    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 5, 10, 20, 40, 80])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel(r"Monte Carlo draws $K_{\mathrm{MC}}$")
    ax1.set_ylabel("Empirical MSE vs. " + r"$\widehat{R}_{48}$")
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.50), frameon=False, handletextpad=0.3)
    add_panel_label(ax1, "A", x=-0.24, y=1.14)

    # Panel B: 6-Arch x 4-Line ED & RBF MMD^2 (【169】点+误差棒 + 【109】broken y-axis!)
    # Split Panel B vertically into top (V-stat: 0.088-0.138) and bottom (U-stat/BS: 0.015-0.076)
    # so the key Decoupled U vs BS(48,12) separation is visually crystal-clear!
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[0.30, 0.70], hspace=0.07)
    ax2_top = fig.add_subplot(gs_b[0, 0])
    ax2_bot = fig.add_subplot(gs_b[1, 0], sharex=ax2_top)

    p1 = reb7["part1_neural_ot_fm"]
    archs = p1["architectures"]
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    cl_labels = ["K562", "RPE1", "HepG2", "Jurkat"]
    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.2, 5.2, 6.2, 7.2])
    methods = [
        ("vstat_coupled", "V-stat",        C_ROSE,  "s", -0.24),
        ("coupled",       "Coupled U",     C_SAND,  "^", -0.08),
        ("decoupled",     "Decoupled U",   C_SLATE, "D", +0.08),
        ("bs_R48_12",     r"BS ($48,12$)", C_SAGE,  "o", +0.24),
    ]
    for ax_sub in (ax2_top, ax2_bot):
        style_bw_box(ax_sub, "y")
        ax_sub.axvline(3.6, color=C_FRAME, lw=0.55, zorder=2)

    handles, labels = [], []
    for m_key, m_lbl, col, mk, dx in methods:
        means, sds = [], []
        for metric in ["ed", "mmd_1.0"]:
            for cl in cls:
                vals = [p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"][metric][m_key]["mse_vs_R48_48"] for a in archs]
                means.append(np.mean(vals))
                sds.append(np.std(vals, ddof=1))
        for ax_sub in (ax2_top, ax2_bot):
            eb = ax_sub.errorbar(x_pos + dx, means, yerr=sds, fmt=mk, color=col, ecolor=col,
                                 ms=3.6, elinewidth=0.95, capsize=1.6, mfc=col, mec=C_EDGE, mew=0.38,
                                 label=m_lbl, zorder=4)
        handles.append(eb)
        labels.append(m_lbl)

    ax2_top.set_ylim(0.084, 0.136)
    ax2_bot.set_ylim(0.014, 0.078)
    ax2_top.set_yticks([0.10, 0.125])
    ax2_bot.set_yticks([0.02, 0.04, 0.06])
    ax2_top.spines["bottom"].set_visible(False)
    ax2_bot.spines["top"].set_visible(False)
    ax2_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax2_bot.set_xlim(-0.55, 7.75)
    ax2_bot.set_xticks(x_pos)
    ax2_bot.set_xticklabels(cl_labels + cl_labels, rotation=32, ha="right", fontsize=6.7)
    # Clean diagonal break marks on both left & right spines of Panel B
    d = 0.018
    for xsp in (0.0, 1.0):
        ax2_top.plot([xsp - d, xsp + d], [-0.04, 0.04], transform=ax2_top.transAxes, color=C_FRAME, lw=0.75, clip_on=False)
        ax2_bot.plot([xsp - d, xsp + d], [1.0 - 0.02, 1.0 + 0.02], transform=ax2_bot.transAxes, color=C_FRAME, lw=0.75, clip_on=False)

    add_facet_strip(ax2_top, -0.55, 3.6, "ED", y0=1.0, h=0.34)
    add_facet_strip(ax2_top, 3.6, 7.75, r"RBF MMD$^2$", y0=1.0, h=0.34)
    fig.text(0.328, 0.49, "6-Arch. MSE vs. " + r"$R_{48,48}$", rotation=90,
             va="center", ha="center", fontsize=7.8, color=C_INK)
    ax2_top.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.50, 1.40), ncol=2,
                   frameon=False, columnspacing=0.85, handletextpad=0.25, fontsize=6.3)
    ax2_top.text(-0.18, 1.44, "B", transform=ax2_top.transAxes, fontsize=10.2, fontweight="bold",
                 color=C_INK, va="bottom", ha="left")

    # Panel C: OP3 PBMC Donor-Block Trade-Off (分组分面条形图)
    ax3 = fig.add_subplot(gs[0, 2])
    style_bw_box(ax3, "y")
    pt = h2["op3_human_donor_prop2b"]["prop2b_phase_transition"]
    splits = [("mD2_3_vs_mD1_21_b6", "21:3"), ("mD2_6_vs_mD1_18_b6", "18:6"),
              ("mD2_9_vs_mD1_15_b6", "15:9"), ("mD2_12_vs_mD1_12_b6", "12:12")]
    iid_vals = [pt[k]["naive_iid_mse"] for k, _ in splits]
    blk_vals = [pt[k]["block_ustat_mse"] for k, _ in splits]
    xs = np.arange(len(splits))
    w = 0.34
    ax3.bar(xs - w / 2, iid_vals, width=w, color=C_SLATE, edgecolor=C_EDGE, linewidth=0.45,
            label="Unstratified BS", zorder=3)
    ax3.bar(xs + w / 2, blk_vals, width=w, color=C_MAUVE, edgecolor=C_EDGE, linewidth=0.45,
            hatch="///", label="Donor block", zorder=3)
    ax3.set_xticks(xs)
    ax3.set_xticklabels([s for _, s in splits])
    ax3.set_ylim(0.0, 0.062)
    ax3.set_xlabel("Donor ratio (D1:D2)")
    ax3.set_ylabel("MSE vs. 12+12 Ref. " + r"(score $b=6$)")
    ax3.legend(loc="upper right", frameon=False, handlelength=1.35, borderpad=0.2, fontsize=6.3)
    add_panel_label(ax3, "C", x=-0.24, y=1.14)

    for ext in ["pdf", "png"]:
        fig.savefig(MAIN_FIGS / f"fig3_kmc_dist_donor.{ext}", dpi=600)
    plt.close(fig)
    print("Saved fig3_kmc_dist_donor.{pdf,png}")


def make_figS1_cantelli_alloc_deg():
    e2 = json.loads((FR / "e2_full_results.json").read_text(encoding="utf-8"))
    a7 = json.loads((FR / "abl7_kfold_results.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    cl_meta = [
        ("k562",   "K562",   C_SLATE, "o"),
        ("rpe1",   "RPE1",   C_ROSE,  "s"),
        ("hepg2",  "HepG2",  C_SAGE,  "^"),
        ("jurkat", "Jurkat", C_MAUVE, "D"),
    ]

    fig = plt.figure(figsize=(7.16, 2.76))
    gs = fig.add_gridspec(1, 3, wspace=0.34, left=0.075, right=0.988, bottom=0.18, top=0.77)

    # Panel A: Cantelli bounds (dashed) vs empirical misranking (solid) (不一样的点线图)
    ax1 = fig.add_subplot(gs[0, 0])
    style_bw_box(ax1, "y")
    bs = [8, 16, 24]
    for cl, lbl, col, mk in cl_meta:
        s = e2["screens"][cl]
        emp = [s["mean_cantelli_emp_by_b"][f"b{b}"] * 100.0 for b in bs]
        bnd = [s["mean_cantelli_bound_by_b"][f"b{b}"] * 100.0 for b in bs]
        ax1.plot(bs, bnd, color=col, lw=1.20, ls="--", marker=mk, ms=3.9, mfc="white", mec=col, mew=0.95, zorder=3)
        ax1.plot(bs, emp, color=col, lw=1.40, ls="-",  marker=mk, ms=4.1, mfc=col, mec=C_EDGE, mew=0.38, label=lbl, zorder=4)
    ax1.set_xticks(bs)
    ax1.set_ylim(0, 60)
    ax1.set_xlabel(r"Cell budget $b$")
    ax1.set_ylabel("Misranking / bound (%)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False,
               columnspacing=0.65, handlelength=1.3, handletextpad=0.3, fontsize=6.3)
    add_panel_label(ax1, "A", x=-0.22, y=1.14)

    # Panel B: Q1 Equal-Budget Allocation (【169】点+误差棒)
    ax2 = fig.add_subplot(gs[0, 1])
    style_bw_box(ax2, "y")
    nbars = [16, 24, 32]
    policies = [
        ("Natural_Pooled_Raw",             "Natural Raw",   C_ROSE,  "s", "--"),
        ("DisjointFresh_Uniform_Debiased", "DisjointFresh", C_SAND,  "^", ":"),
        ("Uniform_Raw",                    "Uniform Raw",   C_SLATE, "v", "-."),
        ("Uniform_Debiased",               "Uniform Deb.",  C_SAGE,  "o", "-"),
        ("KKT_DualRole_Debiased",          "KKT Deb.",      C_MAUVE, "D", "--"),
    ]
    for pkey, plbl, col, mk, ls in policies:
        avail_keys = list(e2["screens"]["k562"]["mean_alloc_q1_by_nbar"]["nbar16"].keys())
        use_key = pkey if pkey in avail_keys else [k for k in avail_keys if "DisjointFresh" in k][0]
        means, ses = [], []
        for nb in nbars:
            vals = [e2["screens"][cl]["mean_alloc_q1_by_nbar"][f"nbar{nb}"][use_key] * 100.0 for cl in cls]
            means.append(np.mean(vals))
            ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        ax2.errorbar(nbars, means, yerr=ses, color=col, ecolor=col, lw=1.30, ls=ls,
                     marker=mk, ms=4.1, mec=C_EDGE, mew=0.38, capsize=2.1, elinewidth=0.90,
                     label=plbl, zorder=4)
    ax2.set_xticks(nbars)
    ax2.set_ylim(50, 96)
    ax2.set_xlabel(r"Mean budget $\bar{n}$")
    ax2.set_ylabel("Q1 retrieval (%, mean ± SE)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False,
               columnspacing=0.60, handlelength=1.25, handletextpad=0.30, labelspacing=0.40, fontsize=5.8)
    add_panel_label(ax2, "B", x=-0.22, y=1.14)

    # Panel C: Equal-budget K_fold Top-20 DEG RMSE (不一样的点线图)
    ax3 = fig.add_subplot(gs[0, 2])
    style_bw_box(ax3, "y")
    k_labels = ["Naive", "2", "4", "6", "8"]
    x_k = np.arange(len(k_labels))
    for cl, lbl, col, mk in cl_meta:
        sm = a7["screens"][cl]["summary"]
        naive_r = sm["naive_120"]["rmse"]
        k_vals = [sm[f"K{k}_indep"]["rmse"] for k in [2, 4, 6, 8]]
        ax3.scatter([0], [naive_r], color=col, marker="x", s=34, linewidths=1.35, zorder=4)
        ax3.plot(x_k[1:], k_vals, color=col, lw=1.40, marker=mk, ms=4.1,
                 mfc=col, mec=C_EDGE, mew=0.38, label=lbl, zorder=4)
    ax3.set_xticks(x_k)
    ax3.set_xticklabels(k_labels)
    ax3.set_ylim(0.42, 1.26)
    ax3.set_xlabel(r"Scoring folds $K_{\mathrm{fold}}$")
    ax3.set_ylabel("Top-20 DEG RMSE")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False,
               columnspacing=0.65, handlelength=1.3, handletextpad=0.3, fontsize=6.3)
    add_panel_label(ax3, "C", x=-0.22, y=1.14)

    for ext in ["pdf", "png"]:
        fig.savefig(SUPP_FIGS / f"figS1_cantelli_alloc_deg.{ext}", dpi=600)
    plt.close(fig)
    print("Saved figS1_cantelli_alloc_deg.{pdf,png}")


if __name__ == "__main__":
    make_fig2_theory_and_pipeline()
    make_fig3_kmc_dist_donor()
    make_figS1_cantelli_alloc_deg()
