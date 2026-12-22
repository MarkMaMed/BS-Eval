#!/usr/bin/env python3
"""
Low-Saturation Publication Figure Generator (Fig. 1 and Fig. 4).
Design principles:
  - Enclosed theme_bw frames with neutral facet strips and capped error bars
  - Ultra-low-saturation Morandi academic palette (HSL S in 14%-28%), colorblind & grayscale safe
  - Minimal text only (axis titles, ticks, compact legends, panel letters A/B/C)
  - Zero result prose, percentage callouts, or conclusion boxes inside any figure
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Ultra-low-saturation Morandi academic palette (HSL S: 14%-28%, distinct luminance)
C_ROSE  = "#B98A82"   # Raw / V-stat / b=48 (dusty rose clay, S~27%)
C_SAND  = "#C6B598"   # Raw-Debiased / Coupled / DisjointFresh (warm sand, S~27%)
C_SLATE = "#7A95AC"   # BS-PlugIn / Decoupled / b=16 (dusty slate blue, S~23%)
C_SAGE  = "#72998F"   # BS-Debiased / Dual BS / b=4 (dusty sage teal, S~17%)
C_MAUVE = "#9B89A5"   # EmpBayes / Donor Block / KKT (dusty mauve, S~14%)
C_GRAY  = "#8C939B"   # Neutral divider / reference
C_INK   = "#2F353B"   # Soft charcoal ink
C_FRAME = "#4B525A"   # Thin enclosed box frame (theme_bw / theme_test)
C_EDGE  = "#5B636B"   # Subtle bar/marker outline
C_STRIP = "#EFF2F5"   # Soft neutral facet strip fill
C_BAND  = "#F6F8FA"   # Soft alternating band fill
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
FR = HERE / "frozen_results"
MAIN_FIGS.mkdir(parents=True, exist_ok=True)


def style_bw_box(ax, grid_axis=None):
    """Enclosed theme_bw / theme_test frame matching local R-SCI templates."""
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


def add_facet_strip(ax, x0, x1, label, y0=1.0, h=0.105):
    """Subtle top strip banner matching 【169】点+误差棒 & 分组分面条形图."""
    rect = Rectangle((x0, y0), x1 - x0, h, transform=ax.get_xaxis_transform(),
                     facecolor=C_STRIP, edgecolor=C_FRAME, linewidth=0.55, clip_on=False, zorder=5)
    ax.add_patch(rect)
    ax.text((x0 + x1) / 2.0, y0 + h / 2.0, label, transform=ax.get_xaxis_transform(),
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_INK, clip_on=False, zorder=6)


def add_panel_label(ax, letter, x=-0.16, y=1.13):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
            color=C_INK, va="bottom", ha="left")


def make_fig1_factorial_dissociation():
    ab = json.loads((FR / "tcbb_trackab.json").read_text(encoding="utf-8"))
    tc = json.loads((FR / "tcbb_trackc.json").read_text(encoding="utf-8"))
    h2 = json.loads((FR / "h2_full_results.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.16, 2.74))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.06, 0.94], wspace=0.33,
                          left=0.072, right=0.988, bottom=0.21, top=0.76)

    # ── Panel A: 8-Screen Unified Delta_alloc^cross (分组分面条形图 + 【142】) ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_bw_box(ax1, "y")

    ta = ab["track_a_factorial_ols_k100"]
    tb = ab["track_b_factorial"]
    screens = [
        ("K562", ta["k562"]["delta_alloc_cross_pp"]),
        ("RPE1", ta["rpe1"]["delta_alloc_cross_pp"]),
        ("HepG2", ta["hepg2"]["delta_alloc_cross_pp"]),
        ("Jurkat", ta["jurkat"]["delta_alloc_cross_pp"]),
        ("OP3", tb["OP3_PBMC"]["delta_alloc_cross_pp"]),
        ("Sriv20", tb["Srivatsan20_MCF7"]["delta_alloc_cross_pp"]),
        ("Norm19", tb["Norman19_CRISPRa"]["delta_alloc_cross_pp"]),
        ("Fran21", tb["Frangieh21_Melanoma"]["delta_alloc_cross_pp"]),
    ]
    x = np.arange(len(screens))
    w = 0.20
    est_specs = [
        ("raw", "Raw", C_ROSE, -1.5 * w),
        ("raw_debiased", "Raw-Deb", C_SAND, -0.5 * w),
        ("bs_plugin", "BS-Plug", C_SLATE, 0.5 * w),
        ("bs_debiased", "BS-Deb", C_SAGE, 1.5 * w),
    ]
    for key, lbl, col, off in est_specs:
        vals = [d[key] for _, d in screens]
        ax1.bar(x + off, vals, width=w, color=col, edgecolor=C_EDGE, linewidth=0.38,
                label=lbl, zorder=3)
    ax1.axhline(0.0, color=C_FRAME, linewidth=0.65, zorder=4)
    ax1.axvline(3.5, color=C_FRAME, linestyle="-", linewidth=0.55, zorder=2)
    ax1.set_xlim(-0.55, 7.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in screens], rotation=28, ha="right")
    ax1.set_ylabel(r"$\Delta_{\mathrm{alloc}}^{\mathrm{cross}}$ (pp)")
    ax1.set_ylim(-12, 106)
    ax1.set_yticks([-10, 0, 20, 40, 60, 80, 100])
    add_facet_strip(ax1, -0.55, 3.5, "Track A", y0=1.0, h=0.105)
    add_facet_strip(ax1, 3.5, 7.55, "Track B", y0=1.0, h=0.105)
    ax1.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.50, 1.12),
               handlelength=0.95, columnspacing=0.65, handletextpad=0.30, fontsize=6.3)
    add_panel_label(ax1, "A", x=-0.16, y=1.15)

    # ── Panel B: Track C 6-Active Reversals +/- SE vs R48_plug (【169】点+误差棒) ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_bw_box(ax2, "y")
    lines = [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]
    x2 = np.arange(len(lines))
    ests_b = [
        ("raw", "Raw", C_ROSE, "o", -0.28),
        ("raw_debiased", "Raw-Deb", C_SAND, "s", -0.14),
        ("bs_plugin", "BS-Plug", C_SLATE, "^", 0.0),
        ("bs_debiased", "BS-Deb", C_SAGE, "D", 0.14),
        ("emp_bayes", "EmpBayes", C_MAUVE, "v", 0.28),
    ]
    for i in range(len(lines) - 1):
        ax2.axvline(i + 0.5, color=C_FRAME, linewidth=0.50, zorder=2)
    for ek, lbl, col, mk, off in ests_b:
        means, ses = [], []
        for cl, _ in lines:
            st = tc["track_c_per_line"][cl]["sets"]["6_active"]["vs_ref48_plugin"]["estimators"][ek]
            arr = np.asarray(st["rev_per_rep"], dtype=float)
            means.append(arr.mean())
            ses.append(arr.std(ddof=1) / np.sqrt(len(arr)))
        ax2.errorbar(x2 + off, means, yerr=ses, fmt=mk, color=col, ecolor=col,
                     markeredgecolor=C_EDGE, markeredgewidth=0.40, markersize=4.2,
                     elinewidth=1.05, capsize=2.0, capthick=0.80, label=lbl, zorder=4)
    ax2.set_xlim(-0.5, 3.5)
    ax2.set_xticks([])
    for i, (_, ln) in enumerate(lines):
        add_facet_strip(ax2, i - 0.5, i + 0.5, ln, y0=1.0, h=0.105)
    ax2.set_ylabel(r"Active-6 Reversals vs. $R_{48}^{\mathrm{plug}}$")
    ax2.set_xlabel("Cell line")
    ax2.set_ylim(-0.18, 5.05)
    ax2.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.12),
               handlelength=0.85, columnspacing=0.48, handletextpad=0.25, fontsize=5.8)
    add_panel_label(ax2, "B", x=-0.19, y=1.15)

    # ── Panel C: Natural-Pool Multi-Budget tau_b vs R48 (不一样的点线图) ──
    ax3 = fig.add_subplot(gs[0, 2])
    style_bw_box(ax3, None)
    budgets = [8, 12, 16, 24, 32, 48]
    x_b = np.arange(len(budgets))
    prof = h2["state_budget_identifiability_profiles"]
    series_c = [
        ("jurkat", "sq_l2", "Jurkat Plug", C_SLATE, "--", "o"),
        ("jurkat", "sq_l2_bs_debiased", "Jurkat Deb", C_SAGE, "-", "D"),
        ("k562", "sq_l2", "K562 Plug", C_SAND, "--", "s"),
        ("k562", "sq_l2_bs_debiased", "K562 Deb", C_ROSE, "-", "^"),
    ]
    for cl, mkey, lbl, col, ls, mk in series_c:
        taus = [float(prof[cl]["profile"][f"b{b}"][mkey]["kendall_tau_vs_bal48"]) for b in budgets]
        ax3.plot(x_b, taus, linestyle=ls, marker=mk, color=col, linewidth=1.30,
                 markersize=3.9, markeredgecolor=C_EDGE, markeredgewidth=0.38, label=lbl, zorder=4)
    ax3.set_xticks(x_b)
    ax3.set_xticklabels([str(b) for b in budgets])
    ax3.set_xlim(-0.35, len(budgets) - 0.65)
    ax3.set_xlabel(r"Common cell budget $b$")
    ax3.set_ylabel(r"Kendall $\tau_b$ vs. $\widehat{R}_{48}$")
    ax3.set_ylim(0.70, 1.03)
    ax3.legend(frameon=False, loc="lower right", handlelength=1.4, handletextpad=0.35, fontsize=6.2)
    add_panel_label(ax3, "C", x=-0.22, y=1.15)

    for ext in ("pdf", "png"):
        fig.savefig(MAIN_FIGS / f"fig1_factorial_dissociation.{ext}", dpi=600)
    plt.close(fig)
    print("Saved fig1_factorial_dissociation.{pdf,png}")


def make_fig4_refs_ols_manski():
    ab = json.loads((FR / "tcbb_trackab.json").read_text(encoding="utf-8"))
    tc = json.loads((FR / "tcbb_trackc.json").read_text(encoding="utf-8"))
    mk = json.loads((FR / "reb6_manski_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.16, 2.70))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.08, 1.08], wspace=0.36,
                          left=0.075, right=0.988, bottom=0.20, top=0.78)

    # ── Panel A: Track C 6-Active Reversals Across All 4 References (分组分面条形图) ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_bw_box(ax1, "y")
    refs = [
        ("vs_ref48_plugin", r"$R_{48}^{\mathrm{plug}}$"),
        ("vs_ref48_debiased", r"$R_{48}^{\mathrm{deb}}$"),
        ("vs_ref12_plugin", r"$R_{12}^{\mathrm{plug}}$"),
        ("vs_ref12_debiased", r"$R_{12}^{\mathrm{deb}}$"),
    ]
    x = np.arange(len(refs))
    w = 0.195
    ests_a = [
        ("raw", "Raw", C_ROSE, -1.5 * w),
        ("raw_debiased", "Raw-Deb", C_SAND, -0.5 * w),
        ("bs_plugin", "BS-Plug", C_SLATE, 0.5 * w),
        ("bs_debiased", "BS-Deb", C_SAGE, 1.5 * w),
    ]
    for i in range(len(refs) - 1):
        ax1.axvline(i + 0.5, color=C_GRID, linewidth=0.6, zorder=1)
    for ek, lbl, col, off in ests_a:
        means, ci_half = [], []
        for rk, _ in refs:
            pooled = np.concatenate([
                tc["track_c_per_line"][cl]["sets"]["6_active"][rk]["estimators"][ek]["rev_per_rep"]
                for cl in ["k562", "rpe1", "hepg2", "jurkat"]
            ])
            means.append(float(pooled.mean()))
            ci_half.append(1.96 * float(pooled.std(ddof=1)) / np.sqrt(len(pooled)))
        ax1.bar(x + off, means, width=w, yerr=ci_half, color=col, edgecolor=C_EDGE,
                linewidth=0.38, error_kw=dict(ecolor=C_INK, elinewidth=0.70, capsize=1.5, capthick=0.65),
                label=lbl, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[1] for r in refs])
    ax1.set_ylabel("Active-6 Reversals (95% CI)")
    ax1.set_ylim(0, 3.25)
    ax1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.02),
               handlelength=0.95, columnspacing=0.70, handletextpad=0.30, fontsize=6.2)
    add_panel_label(ax1, "A", x=-0.20, y=1.12)

    # ── Panel B: Track A Confounder-Adjusted OLS K_MC=100 Forest Plot (【155】森林图) ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_bw_box(ax2, "x")
    cl_list = [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]
    y_base = np.arange(len(cl_list))[::-1]
    for idx, yb in enumerate(y_base):
        if idx % 2 == 1:
            ax2.axhspan(yb - 0.48, yb + 0.48, color=C_BAND, zorder=0)
    ests_b = [
        ("raw", "Raw", C_ROSE, "o", 0.24),
        ("raw_debiased", "Raw-Deb", C_SAND, "s", 0.08),
        ("bs_plugin", "BS-Plug", C_SLATE, "^", -0.08),
        ("bs_debiased", "BS-Deb", C_SAGE, "D", -0.24),
    ]
    for ek, lbl, col, mk_sym, yoff in ests_b:
        betas, los, his = [], [], []
        for cl, _ in cl_list:
            row = ab["track_a_factorial_ols_k100"][cl]["nat_ols_k100"][ek]
            b_val = row["mean_beta_log_n_pp"]
            se_sens = row["se_sens_nested"]
            betas.append(b_val)
            los.append(1.96 * se_sens)
            his.append(1.96 * se_sens)
        ax2.errorbar(betas, y_base + yoff, xerr=[los, his], fmt=mk_sym, color=col, ecolor=col,
                     markeredgecolor=C_EDGE, markeredgewidth=0.40, markersize=4.0,
                     elinewidth=1.05, capsize=1.8, capthick=0.75, label=lbl, zorder=4)
    ax2.axvline(0.0, color=C_FRAME, linestyle="--", linewidth=0.75, zorder=2)
    ax2.set_yticks(y_base)
    ax2.set_yticklabels([c[1] for c in cl_list])
    ax2.set_xlabel(r"Confounder-adj. $\hat{\beta}_{\log n}$ (pp)")
    ax2.set_xlim(-10.5, 20.5)
    ax2.set_ylim(-0.52, 3.55)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.50, 1.02),
               handlelength=0.90, columnspacing=0.70, handletextpad=0.30, fontsize=6.2)
    add_panel_label(ax2, "B", x=-0.20, y=1.12)

    # ── Panel C: Track C Unconditional M_test Manski Bounds (【169】点+误差棒) ──
    ax3 = fig.add_subplot(gs[0, 2])
    style_bw_box(ax3, "y")
    x3 = np.arange(len(cl_list))
    for i in range(len(cl_list) - 1):
        ax3.axvline(i + 0.5, color=C_GRID, linewidth=0.6, zorder=1)
    b_specs = [
        ("b4", r"$b=4$", C_SAGE, "o", -0.22),
        ("b16", r"$b=16$", C_SLATE, "s", 0.0),
        ("b48", r"$b=48$", C_ROSE, "^", 0.22),
    ]
    for bk, lbl, col, mk_sym, off in b_specs:
        obs_v, lo_e, hi_e = [], [], []
        for cl, _ in cl_list:
            fc = mk[cl]["matched_budget"][bk]["ref_plugin_ipw_manski"]["focus_contrasts"]["CrossLine_Mean_minus_STATE_Official"]
            obs = fc["obs_diff"]
            lo, hi = fc["uncond_M_test"]["worst_case_bounds"]
            obs_v.append(obs)
            lo_e.append(obs - lo)
            hi_e.append(hi - obs)
        ax3.errorbar(x3 + off, obs_v, yerr=[lo_e, hi_e], fmt=mk_sym, color=col, ecolor=col,
                     markeredgecolor=C_EDGE, markeredgewidth=0.40, markersize=4.0,
                     elinewidth=1.25, capsize=2.2, capthick=0.85, label=lbl, zorder=4)
    ax3.axhline(0.0, color=C_FRAME, linestyle="--", linewidth=0.75, zorder=2)
    ax3.set_xlim(-0.5, 3.5)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([c[1] for c in cl_list])
    ax3.set_ylabel(r"Uncond. $M_{\mathrm{test}}$ Contrast ($\Delta$)")
    ax3.set_ylim(-1.02, 1.02)
    ax3.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.02),
               handlelength=0.85, columnspacing=0.60, handletextpad=0.25, fontsize=6.3)
    add_panel_label(ax3, "C", x=-0.22, y=1.12)

    for ext in ("pdf", "png"):
        fig.savefig(MAIN_FIGS / f"fig4_refs_ols_manski.{ext}", dpi=600)
    plt.close(fig)
    print("Saved fig4_refs_ols_manski.{pdf,png}")


if __name__ == "__main__":
    make_fig1_factorial_dissociation()
    make_fig4_refs_ols_manski()
