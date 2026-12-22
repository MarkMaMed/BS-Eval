#!/usr/bin/env python3
"""
End-to-End Automated Table & Claim Consistency Regression Test for IEEE/ACM TCBB Submission.
Parses the compiled LaTeX sources (paper_source/main.tex and supplement_source/supplement.tex)
and asserts that EVERY numerical entry in Main Tables 2, 3, 4 and Supplemental Tables S2, S3, S4,
S5, S6, S9, S10 matches the frozen GPU/CPU JSON artifacts in reproducibility/frozen_results/
within exact rounding tolerance.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
FR = HERE / "frozen_results"
MAIN_TEX = (BUNDLE / "paper_source" / "main.tex").read_text(encoding="utf-8")
SUPP_TEX = (BUNDLE / "supplement_source" / "supplement.tex").read_text(encoding="utf-8")

CHECKS = 0
FAILS = []


def check(label: str, tex_val: float, json_val: float, tol: float):
    global CHECKS
    CHECKS += 1
    if abs(tex_val - json_val) > tol:
        FAILS.append(f"[FAIL] {label}: tex={tex_val} vs json={json_val:.6f} (diff={abs(tex_val-json_val):.6f} > tol={tol})")


def extract_table(tex: str, label: str) -> str:
    idx = tex.find(f"\\label{{{label}}}")
    if idx < 0:
        raise ValueError(f"Table label {label} not found")
    start = tex.rfind("\\begin{table", 0, idx)
    end = tex.find("\\end{table", idx)
    return tex[start:end]


def nums_in_line(line: str):
    # Remove LaTeX font commands and braces, extract signed decimals
    clean = re.sub(r"\\(textbf|mathbf|texttt|textsc|mathrm|text)\b", "", line)
    clean = clean.replace("{", "").replace("}", "").replace("$", "")
    # Extract numbers like +83.41, -3.34, .03839, 0.812, 1.500
    raw = re.findall(r"[+-]?(?:\d+\.\d+|\.\d+|\d+)", clean)
    return [float(x) for x in raw]


def find_row(tbl: str, prefix: str) -> str:
    for line in tbl.splitlines():
        if prefix in line and "&" in line:
            return line
    raise ValueError(f"Row containing {prefix!r} not found in table")


def test_main_table2_and_supp_s2():
    c1 = json.loads((FR / "tcbb_trackc.json").read_text(encoding="utf-8"))
    c2 = json.loads((FR / "tcbb_trackc_r2_ext.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    c1a = c1["track_c_4line_agg"]
    c1p = c1["track_c_per_line"]
    c2p = c2["per_line"]

    # Main Table 2 Panel A (all 8 estimators)
    t2 = extract_table(MAIN_TEX, "tab:trackc_factorial")
    panel_a_rows = [
        (r"\texttt{Raw} (Unequal)",          c1a["6_active"]["vs_ref48_plugin"]["raw"],            c1p, "raw"),
        (r"\texttt{Raw-Deb} (Dist.)",        c1a["6_active"]["vs_ref48_plugin"]["raw_debiased"],   c1p, "raw_debiased"),
        (r"$\mathrm{OS}_{12}$ ($b{=}12",     c1a["6_active"]["vs_ref48_plugin"]["os12"],           c1p, "os12"),
        (r"$\mathrm{OS}_{12}\text{-Deb}$",   c2["agg"]["6_active"]["vs_ref48_plugin"]["os12_debiased"], c2p, "os12_debiased"),
        (r"\textsc{BS-PlugIn} ($12",         c1a["6_active"]["vs_ref48_plugin"]["bs_plugin"],      c1p, "bs_plugin"),
        (r"\textsc{BS-Debiased} ($12",       c1a["6_active"]["vs_ref48_plugin"]["bs_debiased"],    c1p, "bs_debiased"),
        (r"\texttt{EmpBayes} (Iso.",         c1a["6_active"]["vs_ref48_plugin"]["emp_bayes"],      c1p, "emp_bayes"),
        (r"\texttt{EB-Diag} (Per-Gene)",     c2["agg"]["6_active"]["vs_ref48_plugin"]["emp_bayes_diag"], c2p, "emp_bayes_diag"),
    ]
    for prefix, agg_d, per_d, m in panel_a_rows:
        row = find_row(t2, prefix)
        cols = [c.strip() for c in row.split("&")]
        # col 2: act6 |da|, col 3: tau, col 4: rev (q90), col 5: top1 R/M, col 6: top3, col 7: state mse, col 8: all mse
        a6_da = float(np.mean([per_d[cl]["delta_alloc_cross_active6_mean_abs_pp"][m] for cl in cls]))
        check(f"T2A.{m}.act6_da",   nums_in_line(cols[2])[0], a6_da, 0.011)
        check(f"T2A.{m}.tau",       nums_in_line(cols[3])[0], agg_d["mean_tau"], 0.00011)
        rv_nums = nums_in_line(cols[4])
        check(f"T2A.{m}.rev",       rv_nums[0], agg_d["mean_rev"], 0.0011)
        check(f"T2A.{m}.q90",       rv_nums[1], agg_d["mean_q90"], 0.011)
        t1_nums = nums_in_line(cols[5])
        check(f"T2A.{m}.top1_r",    t1_nums[0], agg_d["mean_top1_rep"], 0.0011)
        check(f"T2A.{m}.top1_m",    t1_nums[1], agg_d["mean_top1_score"], 0.011)
        check(f"T2A.{m}.top3",      nums_in_line(cols[6])[0], agg_d["mean_top3_jaccard"], 0.0011)
        check(f"T2A.{m}.state_mse", nums_in_line(cols[7])[0], agg_d["mean_state_mse"], 0.000011)
        check(f"T2A.{m}.all_mse",   nums_in_line(cols[8])[0], agg_d["mean_all_model_mse"], 0.000011)

    # Main Table 2 Panel B (4 refs x 4 estimators x 10p/11p rev & mse)
    panel_b_refs = [
        (r"$R_{48}^{\mathrm{plug}}$", "vs_ref48_plugin"),
        (r"$R_{48}^{\mathrm{deb}}$",  "vs_ref48_debiased"),
        (r"$R_{12}^{\mathrm{plug}}$", "vs_ref12_plugin"),
        (r"$R_{12}^{\mathrm{deb}}$",  "vs_ref12_debiased"),
    ]
    for rpref, rk in panel_b_refs:
        row = find_row(t2, rpref)
        cols = [c.strip() for c in row.split("&")]
        for idx, m in enumerate(["raw", "raw_debiased", "bs_plugin", "bs_debiased"], start=1):
            ns = nums_in_line(cols[idx])
            # Filter out '2' from \multicolumn{2}{c}
            if len(ns) == 5 and ns[0] == 2.0:
                ns = ns[1:]
            check(f"T2B.{rk}.{m}.rev10", ns[0], c1a["10_predictors"][rk][m]["mean_rev"], 0.011)
            check(f"T2B.{rk}.{m}.rev11", ns[1], c1a["11_predictors"][rk][m]["mean_rev"], 0.011)
            check(f"T2B.{rk}.{m}.mse10", ns[2], c1a["10_predictors"][rk][m]["mean_all_model_mse"], 0.0011)
            check(f"T2B.{rk}.{m}.mse11", ns[3], c1a["11_predictors"][rk][m]["mean_all_model_mse"], 0.0011)

    # Supplement Table S2 Panel A1, A2, B
    ts2 = extract_table(SUPP_TEX, "tab:supp_trackc_perline")
    s2_parts = ts2.split(r"\end{tabular}")
    s2_a1, s2_a2, s2_b = s2_parts[0], s2_parts[1], s2_parts[2]
    s2_methods = [
        (r"\texttt{Raw} &", "raw", c1p),
        (r"\texttt{Raw-Deb} &", "raw_debiased", c1p),
        (r"$\mathrm{OS}_{12}$ &", "os12", c1p),
        (r"$\mathrm{OS}_{12}\text{-Deb}$ &", "os12_debiased", c2p),
        (r"\textsc{BS-PlugIn} &", "bs_plugin", c1p),
        (r"\textsc{BS-Debiased} &", "bs_debiased", c1p),
        (r"\texttt{EmpBayes} &", "emp_bayes", c1p),
        (r"\texttt{EB-Diag} &", "emp_bayes_diag", c2p),
    ]
    for pref, m, src in s2_methods:
        r1 = find_row(s2_a1, pref).split("&")
        r2 = find_row(s2_a2, pref).split("&")
        das, r6s, m6s, r10s, m10s = [], [], [], [], []
        for i, cl in enumerate(cls):
            da = src[cl]["delta_alloc_cross_state_pp"][m]
            node6 = src[cl]["sets"]["6_active"]["vs_ref48_plugin"]
            node10 = src[cl]["sets"]["10_predictors"]["vs_ref48_plugin"]
            d6 = node6["estimators"][m] if "estimators" in node6 else node6[m]
            d10 = node10["estimators"][m] if "estimators" in node10 else node10[m]
            das.append(da); r6s.append(d6["rev_mean"]); m6s.append(d6["all_model_mse"])
            r10s.append(d10["rev_mean"]); m10s.append(d10["all_model_mse"])
            check(f"S2A1.{m}.{cl}.da",  nums_in_line(r1[1 + i])[0], da, 0.011)
            check(f"S2A1.{m}.{cl}.r6",  nums_in_line(r1[6 + i])[0], d6["rev_mean"], 0.011)
            check(f"S2A2.{m}.{cl}.m6",  nums_in_line(r2[1 + i])[0], d6["all_model_mse"], 0.00011)
            c10 = nums_in_line(r2[6 + i])
            check(f"S2A2.{m}.{cl}.r10", c10[0], d10["rev_mean"], 0.011)
            check(f"S2A2.{m}.{cl}.m10", c10[1], d10["all_model_mse"], 0.0011)
        check(f"S2A1.{m}.mean_abs_da", nums_in_line(r1[5])[0], float(np.mean(np.abs(das))), 0.011)
        check(f"S2A1.{m}.mean_r6",     nums_in_line(r1[10])[0], float(np.mean(r6s)), 0.0011)
        check(f"S2A2.{m}.mean_m6",     nums_in_line(r2[5])[0], float(np.mean(m6s)), 0.00011)
        c10m = nums_in_line(r2[10])
        check(f"S2A2.{m}.mean_r10", c10m[0], float(np.mean(r10s)), 0.011)
        check(f"S2A2.{m}.mean_m10", c10m[1], float(np.mean(m10s)), 0.0011)

    for rpref, rk in panel_b_refs:
        row = find_row(s2_b, rpref).split("&")
        for idx, m in enumerate(["raw", "raw_debiased", "bs_plugin", "bs_debiased"], start=1):
            ns = nums_in_line(row[idx])
            check(f"S2B.{rk}.{m}.r6", ns[0], c1a["6_active"][rk][m]["mean_rev"], 0.0011)
            check(f"S2B.{rk}.{m}.r7", ns[1], c1a["7_active"][rk][m]["mean_rev"], 0.0011)
            check(f"S2B.{rk}.{m}.m6", ns[2], c1a["6_active"][rk][m]["mean_all_model_mse"], 0.00011)
            check(f"S2B.{rk}.{m}.m7", ns[3], c1a["7_active"][rk][m]["mean_all_model_mse"], 0.00011)


def test_main_table3_and_supp_s10():
    ab = json.loads((FR / "tcbb_trackab.json").read_text(encoding="utf-8"))
    reb6_boot = json.loads((FR / "reb6_gem_lane_bootstrap_summary.json").read_text(encoding="utf-8"))
    t3 = extract_table(MAIN_TEX, "tab:eight_screens")
    ts10 = extract_table(SUPP_TEX, "tab:supp_trackab_ols")

    ta_rows = [("K562 ($220$)", "k562"), ("RPE1 ($220$)", "rpe1"), ("HepG2 ($79$", "hepg2"), ("Jurkat ($220$)", "jurkat")]
    for pref, cl in ta_rows:
        d = ab["track_a_factorial_ols_k100"][cl]
        cols = find_row(t3, pref).split("&")
        for idx, m in enumerate(["raw", "raw_debiased", "bs_plugin", "bs_debiased"], start=1):
            check(f"T3.TA.{cl}.da.{m}", nums_in_line(cols[idx])[0], d["delta_alloc_cross_pp"][m], 0.011)
        for idx, m in enumerate(["raw", "raw_debiased", "os16", "bs_plugin", "bs_debiased"], start=5):
            check(f"T3.TA.{cl}.mseH.{m}", nums_in_line(cols[idx])[0], d["mse_vs_r48"][m], 0.000011)
        ols_nums = nums_in_line(cols[10])
        check(f"T3.TA.{cl}.ols_raw", ols_nums[0], d["nat_ols_k100"]["raw"]["mean_beta_log_n_pp"], 0.011)
        check(f"T3.TA.{cl}.ols_deb", ols_nums[1], d["nat_ols_k100"]["bs_debiased"]["mean_beta_log_n_pp"], 0.011)
        check(f"T3.TA.{cl}.ols_p",   ols_nums[2], d["nat_ols_k100"]["bs_debiased"]["p_sens"], 0.011)

        s10_cols = find_row(ts10, pref).split("&")
        check(f"S10.TA.{cl}.mseL.raw",     nums_in_line(s10_cols[1])[0], d["mse_vs_r16"]["raw"], 0.000011)
        check(f"S10.TA.{cl}.mseL.rdeb",    nums_in_line(s10_cols[2])[0], d["mse_vs_r16"]["raw_debiased"], 0.000011)
        check(f"S10.TA.{cl}.mseL.os16",    nums_in_line(s10_cols[3])[0], d["mse_vs_r16"]["os16"], 0.000011)
        check(f"S10.TA.{cl}.mseL.bs_plug", nums_in_line(s10_cols[5])[0], d["mse_vs_r16"]["bs_plugin"], 0.000011)
        check(f"S10.TA.{cl}.mseL.bs_deb",  nums_in_line(s10_cols[6])[0], d["mse_vs_r16"]["bs_debiased"], 0.000011)
        # Verify GEM-lane bootstrap numbers in S10 col 7
        gb = reb6_boot[cl]["gem_lane_bootstrap_global_500"]["natural_b32"]
        txt = s10_cols[7]
        assert f"{gb['raw']['mean_beta_boot']:+.2f}" in txt, f"S10 GEM boot raw missing for {cl}"
        assert f"{gb['bs_debiased']['mean_beta_boot']:+.2f}" in txt, f"S10 GEM boot deb missing for {cl}"

    tb_rows = [
        (r"\textsc{OP3} PBMC", "OP3_PBMC"),
        (r"\textsc{Sriv20} MCF7", "Srivatsan20_MCF7"),
        (r"\textsc{Norm19}", "Norman19_CRISPRa"),
        (r"\textsc{Fran21}", "Frangieh21_Melanoma"),
    ]
    for pref, key in tb_rows:
        d = ab["track_b_factorial"][key]
        cols = find_row(t3, pref).split("&")
        for idx, m in enumerate(["raw", "raw_debiased", "bs_plugin", "bs_debiased"], start=1):
            check(f"T3.TB.{key}.da.{m}", nums_in_line(cols[idx])[0], d["delta_alloc_cross_pp"][m], 0.011)
        for idx, m in enumerate(["raw", "raw_debiased", "os12", "bs_plugin", "bs_debiased"], start=5):
            check(f"T3.TB.{key}.mseH.{m}", nums_in_line(cols[idx])[0], d["mse_vs_rH"][m], 0.000011)
        s10_cols = find_row(ts10, pref).split("&")
        check(f"S10.TB.{key}.mseL.raw",     nums_in_line(s10_cols[1])[0], d["mse_vs_rL"]["raw"], 0.000011)
        check(f"S10.TB.{key}.mseL.rdeb",    nums_in_line(s10_cols[2])[0], d["mse_vs_rL"]["raw_debiased"], 0.000011)
        check(f"S10.TB.{key}.mseL.os12",    nums_in_line(s10_cols[3])[0], d["mse_vs_rL"]["os12"], 0.000011)
        check(f"S10.TB.{key}.mseL.bs_plug", nums_in_line(s10_cols[5])[0], d["mse_vs_rL"]["bs_plugin"], 0.000011)
        check(f"S10.TB.{key}.mseL.bs_deb",  nums_in_line(s10_cols[6])[0], d["mse_vs_rL"]["bs_debiased"], 0.000011)


def test_main_table4_and_supp_s3():
    d = json.loads((FR / "reb7_neural_ot_tahoe_op3.json").read_text(encoding="utf-8"))
    sk15 = json.loads((FR / "r15_sinkhorn_converged_24pair.json").read_text(encoding="utf-8"))
    p1 = d["part1_neural_ot_fm"]
    archs = p1["architectures"]
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    t4 = extract_table(MAIN_TEX, "tab:dist_6arch")
    ts3 = extract_table(SUPP_TEX, "tab:supp_dist_24")

    # Main Table 4/5 per-line 6-arch means (ED/MMD/W2 from reb7; converged Sinkhorn scaling=0.99 from r15)
    for pref, cl in [("K562 ($100$)", "k562"), ("RPE1 ($100$)", "rpe1"), ("HepG2 ($41$)", "hepg2"), ("Jurkat ($100$)", "jurkat")]:
        cols = find_row(t4, pref).split("&")
        for idx, m in enumerate(["vstat_coupled", "coupled", "decoupled", "bs_R48_12"], start=1):
            val = float(np.mean([p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"]["ed"][m]["mse_vs_R48_48"] for a in archs]))
            check(f"T4.{cl}.ed.{m}", nums_in_line(cols[idx])[0], val, 0.00011)
        for idx, m in enumerate(["vstat_coupled", "coupled", "decoupled", "bs_R48_12"], start=5):
            val = float(np.mean([p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"]["mmd_1.0"][m]["mse_vs_R48_48"] for a in archs]))
            check(f"T4.{cl}.mmd.{m}", nums_in_line(cols[idx])[0], val, 0.00011)
        sk_n = nums_in_line(cols[9])
        check(f"T4.{cl}.sk.cpl", sk_n[0], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["mse_vs_R48_48"] for a in archs])), 0.0011)
        check(f"T4.{cl}.sk.bs",  sk_n[1], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"] for a in archs])), 0.0011)
        w2_n = nums_in_line(cols[10])
        check(f"T4.{cl}.w2.raw", w2_n[0], float(np.mean([p1["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["popfloor_w2_raw"]["mse_vs_R48_48"] for a in archs])), 0.0011)
        check(f"T4.{cl}.w2.bs",  w2_n[1], float(np.mean([p1["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["w2_bs_R48_bg"]["mse_vs_R48_48"] for a in archs])), 0.0011)

    # Main Table 4/5 Mean Dalloc row
    da_cols = find_row(t4, r"Mean $\Dalloc$").split("&")
    for idx, m in enumerate(["vstat_coupled", "coupled", "decoupled", "bs_R48_12"], start=1):
        val = float(np.mean([p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"]["ed"][m]["G_alloc_pp"] for cl in cls for a in archs]))
        check(f"T4.da.ed.{m}", nums_in_line(da_cols[idx])[0], val, 0.11 if abs(val) > 20 else 0.011)
    for idx, m in enumerate(["vstat_coupled", "coupled", "decoupled", "bs_R48_12"], start=5):
        val = float(np.mean([p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"]["mmd_1.0"][m]["G_alloc_pp"] for cl in cls for a in archs]))
        check(f"T4.da.mmd.{m}", nums_in_line(da_cols[idx])[0], val, 0.11 if abs(val) > 20 else 0.011)
    sk_da = nums_in_line(da_cols[9])
    check("T4.da.sk.cpl", sk_da[0], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["G_alloc_pp"] for cl in cls for a in archs])), 0.11)
    check("T4.da.sk.bs",  sk_da[1], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["G_alloc_pp"] for cl in cls for a in archs])), 0.011)
    w2_da = nums_in_line(da_cols[10])
    check("T4.da.w2.raw", w2_da[0], float(np.mean([p1["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["popfloor_w2_raw"]["G_alloc_pp"] for cl in cls for a in archs])), 0.11)
    check("T4.da.w2.bs",  w2_da[1], float(np.mean([p1["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["w2_bs_R48_bg"]["G_alloc_pp"] for cl in cls for a in archs])), 0.011)

    # Supplement Table S3 all 24 architecture x line rows (ED + RBF MMD^2)
    arch_labels = [
        (r"\state{} Official*", "STATE_Official"),
        (r"\textsc{CellOT} ICNN*", "CellOT_ICNN"),
        (r"\textsc{FlowOT}*", "FlowOT_Velocity"),
        (r"\textsc{scGen} CVAE*", "scGen_CVAE"),
        (r"\textsc{CPA} (+NT)", "CPA_Disentangled_AE"),
        (r"Energy SetNN (+NT)", "Energy_SetNN"),
    ]
    cl_blocks = ts3.split(r"\multicolumn{12}{@{}l}{\textbf{")[1:]
    for cl, blk in zip(cls, cl_blocks):
        for apref, akey in arch_labels:
            cols = find_row(blk, apref).split("&")
            ed = p1["cell_lines"][cl]["architectures"][akey]["ed_and_mmd"]["metrics"]["ed"]
            mm = p1["cell_lines"][cl]["architectures"][akey]["ed_and_mmd"]["metrics"]["mmd_1.0"]
            check(f"S3.{cl}.{akey}.ed.v",   nums_in_line(cols[1])[0], ed["vstat_coupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3.{cl}.{akey}.ed.c",   nums_in_line(cols[2])[0], ed["coupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3.{cl}.{akey}.ed.d",   nums_in_line(cols[3])[0], ed["decoupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3.{cl}.{akey}.ed.bs",  nums_in_line(cols[4])[0], ed["bs_R48_12"]["mse_vs_R48_48"], 0.00011)
            eda = nums_in_line(cols[5])
            check(f"S3.{cl}.{akey}.ed.daD", eda[0], ed["decoupled"]["G_alloc_pp"], 0.011)
            check(f"S3.{cl}.{akey}.ed.daB", eda[1], ed["bs_R48_12"]["G_alloc_pp"], 0.011)
            er12 = nums_in_line(cols[6])
            check(f"S3.{cl}.{akey}.ed.r12D", er12[0], ed["decoupled"]["mse_vs_R48_12"], 0.00011)
            check(f"S3.{cl}.{akey}.ed.r12B", er12[1], ed["bs_R48_12"]["mse_vs_R48_12"], 0.00011)
            check(f"S3.{cl}.{akey}.mm.v",   nums_in_line(cols[7])[0], mm["vstat_coupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3.{cl}.{akey}.mm.d",   nums_in_line(cols[8])[0], mm["decoupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3.{cl}.{akey}.mm.bs",  nums_in_line(cols[9])[0], mm["bs_R48_12"]["mse_vs_R48_48"], 0.00011)
            mda = nums_in_line(cols[10])
            check(f"S3.{cl}.{akey}.mm.daD", mda[0], mm["decoupled"]["G_alloc_pp"], 0.011)
            check(f"S3.{cl}.{akey}.mm.daB", mda[1], mm["bs_R48_12"]["G_alloc_pp"], 0.011)
            mr12 = nums_in_line(cols[11])
            check(f"S3.{cl}.{akey}.mm.r12D", mr12[0], mm["decoupled"]["mse_vs_R48_12"], 0.00011)
            check(f"S3.{cl}.{akey}.mm.r12B", mr12[1], mm["bs_R48_12"]["mse_vs_R48_12"], 0.00011)


    # Verify exact RBF bandwidth formula consistency gamma_oos == 1 / sigma_oos^2 & Table S3 headers
    for cl, blk in zip(cls, cl_blocks):
        cl_d = p1["cell_lines"][cl]
        g_val = cl_d["gamma_oos"]
        s_val = cl_d["sigma_oos"]
        check(f"RBF.{cl}.gamma_times_sigma2", g_val * (s_val ** 2), 1.0, 1e-6)
        hdr = blk.splitlines()[0]
        h_nums = nums_in_line(hdr)
        # h_nums contains [M, gamma_oos, sigma_oos]
        check(f"S3hdr.{cl}.gamma", h_nums[-2], g_val, 0.000011)
        check(f"S3hdr.{cl}.sigma", h_nums[-1], s_val, 0.011)

    # Supplement Table S3 Panel B: 3-bandwidth sensitivity + dual-budget (48,12) vs (12,12) + 4-Gen / 2-Mean
    s3_b = ts3.split("Panel B:")[1]
    true_gens = ["STATE_Official", "CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]
    mean_nts = ["CPA_Disentangled_AE", "Energy_SetNN"]
    for pref, mkey in [
        ("Energy Distance", "ed"),
        (r"RBF $0.5\gamma", "mmd_0.5"),
        (r"RBF $1.0\gamma", "mmd_1.0"),
        (r"RBF $2.0\gamma", "mmd_2.0"),
    ]:
        cols = find_row(s3_b, pref).split("&")
        all_rows = [p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"][mkey] for cl in cls for a in archs]
        gen_rows = [p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"][mkey] for cl in cls for a in true_gens]
        mnt_rows = [p1["cell_lines"][cl]["architectures"][a]["ed_and_mmd"]["metrics"][mkey] for cl in cls for a in mean_nts]
        check(f"S3B.{mkey}.dec48",   nums_in_line(cols[1])[0], float(np.mean([r["decoupled"]["mse_vs_R48_48"] for r in all_rows])), 0.000011)
        check(f"S3B.{mkey}.bs48_48", nums_in_line(cols[2])[0], float(np.mean([r["bs_R48_12"]["mse_vs_R48_48"] for r in all_rows])), 0.000011)
        check(f"S3B.{mkey}.bs12_48", nums_in_line(cols[3])[0], float(np.mean([r["bs_R12_12"]["mse_vs_R48_48"] for r in all_rows])), 0.000011)
        r12 = nums_in_line(cols[4])
        check(f"S3B.{mkey}.dec12",   r12[0], float(np.mean([r["decoupled"]["mse_vs_R12_12"] for r in all_rows])), 0.000011)
        check(f"S3B.{mkey}.bs48_12", r12[1], float(np.mean([r["bs_R48_12"]["mse_vs_R12_12"] for r in all_rows])), 0.000011)
        check(f"S3B.{mkey}.bs12_12", r12[2], float(np.mean([r["bs_R12_12"]["mse_vs_R12_12"] for r in all_rows])), 0.000011)
        wins = nums_in_line(cols[5])
        check(f"S3B.{mkey}.w48",     wins[0], float(sum(1 for r in all_rows if r["bs_R48_12"]["mse_vs_R48_48"] < r["decoupled"]["mse_vs_R48_48"])), 0.01)
        check(f"S3B.{mkey}.w48_12",  wins[1], float(sum(1 for r in all_rows if r["bs_R48_12"]["mse_vs_R48_12"] < r["decoupled"]["mse_vs_R48_12"])), 0.01)
        check(f"S3B.{mkey}.w12_12",  wins[2], float(sum(1 for r in all_rows if r["bs_R48_12"]["mse_vs_R12_12"] < r["decoupled"]["mse_vs_R12_12"])), 0.01)
        diff_n = nums_in_line(cols[6])
        check(f"S3B.{mkey}.diff",    diff_n[0], float(np.mean([r["bs_R48_12"]["mse_vs_R48_48"] - r["decoupled"]["mse_vs_R48_48"] for r in all_rows])), 0.000011)
        g2m = nums_in_line(cols[7])
        check(f"S3B.{mkey}.diff4g",  g2m[0], float(np.mean([r["bs_R48_12"]["mse_vs_R48_48"] - r["decoupled"]["mse_vs_R48_48"] for r in gen_rows])), 0.000011)
        check(f"S3B.{mkey}.diff2m",  g2m[1], float(np.mean([r["bs_R48_12"]["mse_vs_R48_48"] - r["decoupled"]["mse_vs_R48_48"] for r in mnt_rows])), 0.000011)


def test_supp_s6_pds_sysproj_and_s7_retention():
    r3 = json.loads((FR / "tcbb_trackc_r3_pds_sysproj.json").read_text(encoding="utf-8"))
    h2 = json.loads((FR / "h2_full_results.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]

    # Table S6 Panel A: Fresh-paired NormScaled PDS + Systema Orthogonal Projection
    ts6 = extract_table(SUPP_TEX, "tab:supp_trackc_reb5")
    s6_a = ts6.split(r"\end{tabularx}")[0]
    for cl, pref in [("k562", "K562 &"), ("rpe1", "RPE1 &"), ("hepg2", "HepG2 &"), ("jurkat", "Jurkat &")]:
        pl = r3["per_line"][cl]
        check(f"S6.{cl}.trans_inv", pl["common_translation_invariance_max_err"], 0.0, 1e-10)
        cols = find_row(s6_a, pref).split("&")
        pds_n = nums_in_line(cols[1])
        pds = pl["norm_scaled_pds"]
        check(f"S6.{cl}.pds.da_raw", pds_n[0], pds["state_dalloc_pp"]["raw"], 0.011)
        check(f"S6.{cl}.pds.da_bs",  pds_n[1], pds["state_dalloc_pp"]["bs_plugin"], 0.011)
        check(f"S6.{cl}.pds.m6_raw", pds_n[2], pds["sets"]["6_active"]["raw"]["all_model_mse"], 0.00011)
        check(f"S6.{cl}.pds.m6_bs",  pds_n[3], pds["sets"]["6_active"]["bs_plugin"]["all_model_mse"], 0.00011)
        sp_n = nums_in_line(cols[2])
        sp = pl["systema_proj_vs_r48_plug"]
        check(f"S6.{cl}.sp.da_raw",  sp_n[0], sp["state_dalloc_pp"]["raw"], 0.011)
        check(f"S6.{cl}.sp.da_rd",   sp_n[1], sp["state_dalloc_pp"]["raw_debiased"], 0.011)
        check(f"S6.{cl}.sp.da_bsd",  sp_n[2], sp["state_dalloc_pp"]["bs_debiased"], 0.011)
        check(f"S6.{cl}.sp.r6_raw",  sp_n[3], sp["sets"]["6_active"]["raw"]["rev_mean"], 0.011)
        check(f"S6.{cl}.sp.r6_bsd",  sp_n[4], sp["sets"]["6_active"]["bs_debiased"]["rev_mean"], 0.011)
        check(f"S6.{cl}.sp.m6_raw",  sp_n[5], sp["sets"]["6_active"]["raw"]["all_model_mse"], 0.00011)
        check(f"S6.{cl}.sp.m6_bsd",  sp_n[6], sp["sets"]["6_active"]["bs_debiased"]["all_model_mse"], 0.00011)
        check(f"S6.{cl}.sp.tau6",    nums_in_line(cols[3])[0], sp["sets"]["6_active"]["bs_debiased"]["tau_obs"], 0.00011)

    m_cols = find_row(s6_a, "4-Line Mean").split("&")
    mpds = nums_in_line(m_cols[1])
    apds = r3["agg"]["norm_scaled_pds"]["6_active"]
    check("S6.mean.pds.da_raw", mpds[0], apds["raw"]["mean_state_dalloc_pp"], 0.011)
    check("S6.mean.pds.da_bs",  mpds[1], apds["bs_plugin"]["mean_state_dalloc_pp"], 0.011)
    # mpds[2] is 6 from '6a rev'
    check("S6.mean.pds.rev_raw", mpds[3], apds["raw"]["mean_rev"], 0.0011)
    check("S6.mean.pds.rev_bs",  mpds[4], apds["bs_plugin"]["mean_rev"], 0.0011)
    check("S6.mean.pds.m6_raw",  mpds[5], apds["raw"]["mean_all_model_mse"], 0.00011)
    check("S6.mean.pds.m6_bs",   mpds[6], apds["bs_plugin"]["mean_all_model_mse"], 0.00011)
    check("S6.mean.pds.m6_os12", mpds[-1], apds["os12"]["mean_all_model_mse"], 0.00011)

    msp = nums_in_line(m_cols[2])
    asp = r3["agg"]["systema_proj_vs_r48_plug"]["6_active"]
    check("S6.mean.sp.da_raw",  msp[0], asp["raw"]["mean_state_dalloc_pp"], 0.011)
    check("S6.mean.sp.da_rd",   msp[1], asp["raw_debiased"]["mean_state_dalloc_pp"], 0.011)
    check("S6.mean.sp.da_bsd",  msp[2], asp["bs_debiased"]["mean_state_dalloc_pp"], 0.011)
    check("S6.mean.sp.rev_raw", msp[4], asp["raw"]["mean_rev"], 0.0011)
    check("S6.mean.sp.rev_rd",  msp[5], asp["raw_debiased"]["mean_rev"], 0.0011)
    check("S6.mean.sp.rev_bsd", msp[6], asp["bs_debiased"]["mean_rev"], 0.0011)
    check("S6.mean.sp.t1_raw_rep",  msp[8],  asp["raw"]["mean_top1_rep"], 0.0011)
    check("S6.mean.sp.t1_raw_scr",  msp[9],  asp["raw"]["mean_top1_score"], 0.011)
    check("S6.mean.sp.t1_bsd_rep",  msp[10], asp["bs_debiased"]["mean_top1_rep"], 0.0011)
    check("S6.mean.sp.t1_bsd_scr",  msp[11], asp["bs_debiased"]["mean_top1_score"], 0.011)
    check("S6.mean.sp.m6_raw",      msp[12], asp["raw"]["mean_all_model_mse"], 0.00011)
    check("S6.mean.sp.m6_rd",       msp[13], asp["raw_debiased"]["mean_all_model_mse"], 0.00011)
    check("S6.mean.sp.m6_bsd",      msp[14], asp["bs_debiased"]["mean_all_model_mse"], 0.00011)
    mtau = nums_in_line(m_cols[3])
    check("S6.mean.sp.tau_plug", mtau[0], asp["bs_debiased"]["mean_tau"], 0.00011)
    check("S6.mean.sp.tau_deb",  mtau[1], r3["agg"]["systema_proj_vs_r48_deb"]["6_active"]["bs_debiased"]["mean_tau"], 0.011)

    # Table S7: Full 6-budget natural-pool tau_b and retention percentages
    ts7 = extract_table(SUPP_TEX, "tab:supp_multibudget")
    budgets = ["b8", "b12", "b16", "b24", "b32", "b48"]
    for cl, pref in [("k562", "K562 ("), ("rpe1", "RPE1 ("), ("hepg2", "HepG2 ("), ("jurkat", "Jurkat (")]:
        cols = find_row(ts7, pref).split("&")
        prof = h2["state_budget_identifiability_profiles"][cl]["profile"]
        mnar = h2["mnar_essentiality_profiles"][cl]
        plug_t = nums_in_line(cols[1])
        deb_t = nums_in_line(cols[2])
        ret_p = nums_in_line(cols[4])
        for i, bk in enumerate(budgets):
            check(f"S7.{cl}.plug_tau.{bk}", plug_t[i], prof[bk]["sq_l2"]["kendall_tau_vs_bal48"], 0.0051)
            check(f"S7.{cl}.deb_tau.{bk}",  deb_t[i],  prof[bk]["sq_l2_bs_debiased"]["kendall_tau_vs_bal48"], 0.0051)
            check(f"S7.{cl}.ret.{bk}",      ret_p[i],  mnar["mnar_curve"][bk]["overall_retained_frac"] * 100.0, 0.11)
        med_n = nums_in_line(cols[5])
        check(f"S7.{cl}.med_ceg",   med_n[0], mnar["mwu_cegv2_vs_other"]["med_cegv2"], 0.11)
        check(f"S7.{cl}.med_other", med_n[1], mnar["mwu_cegv2_vs_other"]["med_other"], 0.11)


def test_supp_s4_manski():
    ms = json.loads((FR / "reb6_manski_summary.json").read_text(encoding="utf-8"))
    ts4 = extract_table(SUPP_TEX, "tab:supp_manski")
    for cl, pref in [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]:
        for b in [4, 8, 16, 48]:
            matched = [l for l in ts4.splitlines() if f"{pref} (" in l and f"& ${b}$ &" in l]
            assert len(matched) == 1, f"Missing S4 row {pref} b={b}"
            cols = matched[0].split("&")
            pl = ms[cl]["matched_budget"][f"b{b}"]["ref_plugin_ipw_manski"]["focus_contrasts"]["CrossLine_Mean_minus_STATE_Official"]
            db = ms[cl]["matched_budget"][f"b{b}"]["ref_debiased_ipw_manski"]["focus_contrasts"]["CrossLine_Mean_minus_STATE_Official"]
            obs = nums_in_line(cols[3])
            check(f"S4.{cl}.b{b}.obsP", obs[0], pl["obs_diff"], 0.00011)
            check(f"S4.{cl}.b{b}.obsD", obs[1], db["obs_diff"], 0.00011)
            cp = nums_in_line(cols[4])
            check(f"S4.{cl}.b{b}.condPlo", cp[0], pl["cond_M_all"]["worst_case_bounds"][0], 0.0011)
            check(f"S4.{cl}.b{b}.condPhi", cp[1], pl["cond_M_all"]["worst_case_bounds"][1], 0.0011)
            up = nums_in_line(cols[5])
            check(f"S4.{cl}.b{b}.uncPlo", up[0], pl["uncond_M_test"]["worst_case_bounds"][0], 0.0011)
            check(f"S4.{cl}.b{b}.uncPhi", up[1], pl["uncond_M_test"]["worst_case_bounds"][1], 0.0011)
            ud = nums_in_line(cols[6])
            check(f"S4.{cl}.b{b}.uncDlo", ud[0], db["uncond_M_test"]["worst_case_bounds"][0], 0.0011)
            check(f"S4.{cl}.b{b}.uncDhi", ud[1], db["uncond_M_test"]["worst_case_bounds"][1], 0.0011)
            dc = nums_in_line(cols[7])
            check(f"S4.{cl}.b{b}.dcP", dc[0], pl["uncond_M_test"]["delta_crit_mag"], 0.0011)
            check(f"S4.{cl}.b{b}.dcD", dc[1], db["uncond_M_test"]["delta_crit_mag"], 0.0011)


def test_supp_s5_all10_and_s9c_deg():
    e1c = json.loads((FR / "e1_full_track_c.json").read_text(encoding="utf-8"))
    e2 = json.loads((FR / "e2_full_results.json").read_text(encoding="utf-8"))
    ts5 = extract_table(SUPP_TEX, "tab:supp_trackc_all10")
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    m_map = [
        (r"\state{} Official", "STATE_Official"),
        ("CrossLine Ridge", "CrossLine_Ridge"),
        (r"\textsc{CPA} AE", "CPA_Disentangled_AE"),
        ("Energy SetNN", "Energy_SetNN"),
        ("CrossLine MLP", "CrossLine_MLP"),
        ("CrossLine Mean", "CrossLine_Mean"),
        (r"\textsc{GEARS} GNN", "GEARS_CoExpr_GNN"),
        ("Linear ZeroShot", "Linear_Ridge_ZeroShot"),
        ("Perturbed Cent.", "Perturbed_Centroid"),
        ("NoPerturb Ctrl", "NoPerturb_Control"),
    ]
    for pref, mkey in m_map:
        cols = find_row(ts5, pref).split("&")
        for i, cl in enumerate(cls):
            d = e1c["track_c_state_4lines_10models"][cl]["metrics"]["sq_l2"]["models"][mkey]
            base = 1 + 4 * i
            check(f"S5.{cl}.{mkey}.r48", nums_in_line(cols[base])[0], d["bal48_macro"], 0.0011)
            check(f"S5.{cl}.{mkey}.raw", nums_in_line(cols[base + 1])[0], d["raw_un_macro"], 0.0011)
            deb_key = [k for k in d if "debiased" in k and "macro" in k and "nat" not in k][0]
            check(f"S5.{cl}.{mkey}.deb", nums_in_line(cols[base + 2])[0], d[deb_key], 0.0011)
            mses = nums_in_line(cols[base + 3])
            check(f"S5.{cl}.{mkey}.mseR", mses[0], d["mse_b48"]["raw"], 0.0011)
            check(f"S5.{cl}.{mkey}.mseD", mses[1], d["mse_b48"]["bs_debiased"], 0.0011)

    # Check Table S9 Panel C shared-control exact empirical vs theoretical (Proposition 5.1)
    ts9 = extract_table(SUPP_TEX, "tab:supp_deg")
    s9c = ts9.split("Panel C:")[1]
    for pref, cl in [("K562", "k562"), ("RPE1", "rpe1"), ("HepG2", "hepg2"), ("Jurkat", "jurkat")]:
        cols = find_row(s9c, pref).split("&")
        mb = e2["screens"][cl]["mean_deg_bias"]
        emp32 = mb["kfold_shared32_ctrl"] - mb["kfold_indep_ctrl"]
        emp128 = mb["kfold_shared128_eq_budget_ctrl"] - mb["kfold_indep_ctrl"]
        n32 = nums_in_line(cols[1])
        if len(n32) == 4 and n32[0] == 2.0:
            n32 = n32[1:]
        check(f"S9C.{cl}.nc32.emp", n32[0], emp32, 0.00011)
        n128 = nums_in_line(cols[2])
        if len(n128) == 4 and n128[0] == 2.0:
            n128 = n128[1:]
        check(f"S9C.{cl}.nc128.emp", n128[0], emp128, 0.00011)


def test_r4_addendum():
    r4 = json.loads((FR / "tcbb_r4_addendum.json").read_text(encoding="utf-8"))
    tc = json.loads((FR / "tcbb_trackc.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]

    # 1. Verify Table S2 Panel C unrounded 11p relative reduction == 21.1%
    r11 = tc["track_c_4line_agg"]["11_predictors"]["vs_ref48_plugin"]
    rel11 = (r11["raw"]["mean_rev"] - r11["bs_debiased"]["mean_rev"]) / r11["raw"]["mean_rev"] * 100.0
    ts2 = extract_table(SUPP_TEX, "tab:supp_trackc_perline")
    s2c_row = find_row(ts2, "Fresh Unified").split("&")
    check("S2C.rel11", abs(nums_in_line(s2c_row[-1])[-1]), rel11, 0.06)

    # 2. Table S2 Panel D: Track C Eligibility Funnel & Disjoint R48 vs R48 Noise Floor
    s2d = ts2.split("Panel D:")[1]
    p2 = r4["part2_trackc_ref_stability_and_funnel"]
    for cl, pref in [("k562", "K562 &"), ("rpe1", "RPE1 &"), ("hepg2", "HepG2 &"), ("jurkat", "Jurkat &")]:
        cols = find_row(s2d, pref).split("&")
        f = p2["per_line"][cl]["funnel"]
        fn = nums_in_line(cols[1])
        check(f"S2D.{cl}.toml",  fn[0], f["M_toml_test"], 0.01)
        check(f"S2D.{cl}.real",  fn[1], f["M_in_real_h5ad"], 0.01)
        check(f"S2D.{cl}.c11",   fn[2], f["M_common_11models"], 0.01)
        check(f"S2D.{cl}.b48",   fn[3], f["M_elig_2x48_b48"], 0.01)
        check(f"S2D.{cl}.ge144", fn[4], f["M_ge144_real"], 0.01)
        pn = nums_in_line(cols[2])
        check(f"S2D.{cl}.ptgt",  pn[0], f["p_target_b48"] * 100.0, 0.11)
        check(f"S2D.{cl}.ppair", pn[1], f["p_ordered_pair_b48"] * 100.0, 0.11)
        rp = nums_in_line(cols[3])
        if len(rp) == 5 and rp[0] == 2.0: rp = rp[1:]
        p48 = p2["per_line"][cl]["r48_plug_vs_r48_plug"]
        check(f"S2D.{cl}.r48p.rev", rp[0], p48["rev_mean"], 0.011)
        check(f"S2D.{cl}.r48p.tau", rp[1], p48["tau_rep_mean"], 0.0011)
        check(f"S2D.{cl}.r48p.t1",  rp[2], p48["top1_agree"], 0.011)
        check(f"S2D.{cl}.r48p.mse", rp[3], p48["all_model_mse"], 0.000011)
        rd = nums_in_line(cols[4])
        if len(rd) == 3 and rd[0] == 2.0: rd = rd[1:]
        d48 = p2["per_line"][cl]["r48_deb_vs_r48_deb"]
        check(f"S2D.{cl}.r48d.rev", rd[0], d48["rev_mean"], 0.011)
        check(f"S2D.{cl}.r48d.mse", rd[1], d48["all_model_mse"], 0.000011)
        rpd = nums_in_line(cols[5])
        pd48 = p2["per_line"][cl]["r48_plug_vs_r48_deb"]
        check(f"S2D.{cl}.r48pd.rev", rpd[0], pd48["rev_mean"], 0.011)
        check(f"S2D.{cl}.r48pd.mse", rpd[1], pd48["all_model_mse"], 0.000011)

    m_cols = find_row(s2d, "4-Line Mean").split("&")
    mp = nums_in_line(m_cols[3])
    if len(mp) == 5 and mp[0] == 2.0: mp = mp[1:]
    a48 = p2["agg_4line"]["r48_plug_vs_r48_plug"]
    check("S2D.mean.r48p.rev", mp[0], a48["rev_mean"], 0.0011)
    check("S2D.mean.r48p.tau", mp[1], a48["tau_rep_mean"], 0.0011)
    check("S2D.mean.r48p.t1",  mp[2], a48["top1_agree"], 0.0011)
    check("S2D.mean.r48p.mse", mp[3], a48["all_model_mse"], 0.000011)

    # 3. Table S3 Panel C: Same-Budget OS(48,12) K=1 vs BS(48,12) K=15 vs Decoupled U
    ts3 = extract_table(SUPP_TEX, "tab:supp_dist_24")
    s3c = ts3.split("Panel C:")[1]
    p3 = r4["part3_dist_os_vs_bs"]["agg_24pair"]
    for pref, mk in [("Energy Dist.", "ed"), (r"RBF $0.5\gamma", "mmd_0.5"), (r"RBF $1.0\gamma", "mmd_1.0"), (r"RBF $2.0\gamma", "mmd_2.0")]:
        cols = find_row(s3c, pref).split("&")
        a = p3[mk]
        check(f"S3C.{mk}.dec", nums_in_line(cols[1])[0], a["dec_48"], 0.000011)
        check(f"S3C.{mk}.os",  nums_in_line(cols[2])[0], a["os_48"], 0.000011)
        check(f"S3C.{mk}.bs",  nums_in_line(cols[3])[0], a["bs_48"], 0.000011)
        da = nums_in_line(cols[4])
        check(f"S3C.{mk}.da_dec", da[0], a["dec_da_pp"], 0.011)
        check(f"S3C.{mk}.da_os",  da[1], a["os_da_pp"], 0.011)
        check(f"S3C.{mk}.da_bs",  da[2], a["bs_da_pp"], 0.011)
        b_os = nums_in_line(cols[5])
        check(f"S3C.{mk}.bs_os",  b_os[0], a["bs_minus_os_48"], 0.000011)
        b_dc = nums_in_line(cols[6])
        check(f"S3C.{mk}.bs_dec", b_dc[0], a["bs_minus_dec_48"], 0.000011)
        wn = nums_in_line(cols[7])
        check(f"S3C.{mk}.w_os_dec", wn[0], float(a["wins_os_vs_dec_48"]), 0.01)
        check(f"S3C.{mk}.w_bs_os",  wn[1], float(a["wins_bs_vs_os_48"]), 0.01)

    # 4. Table S10: 8-Screen OS_b-Deb (R_H / R_L)
    ts10 = extract_table(SUPP_TEX, "tab:supp_trackab_ols")
    p1a = r4["part1_trackab_os_deb"]["track_a"]
    for pref, cl in [("K562 ($220$)", "k562"), ("RPE1 ($220$)", "rpe1"), ("HepG2 ($79$", "hepg2"), ("Jurkat ($220$)", "jurkat")]:
        cols = find_row(ts10, pref).split("&")
        ns = nums_in_line(cols[4])
        check(f"S10.TA.{cl}.osdeb_r48", ns[0], p1a[cl]["mse_vs_r48"]["os16_debiased"], 0.000011)
        check(f"S10.TA.{cl}.osdeb_r16", ns[1], p1a[cl]["mse_vs_r16"]["os16_debiased"], 0.000011)
    p1b = r4["part1_trackab_os_deb"]["track_b"]
    for pref, key in [(r"\textsc{OP3} PBMC", "OP3_PBMC"), (r"\textsc{Sriv20} MCF7", "Srivatsan20_MCF7"), (r"\textsc{Norm19}", "Norman19_CRISPRa"), (r"\textsc{Fran21}", "Frangieh21_Melanoma")]:
        cols = find_row(ts10, pref).split("&")
        ns = nums_in_line(cols[4])
        check(f"S10.TB.{key}.osdeb_rH", ns[0], p1b[key]["mse_vs_rH"]["os12_debiased"], 0.000011)
        check(f"S10.TB.{key}.osdeb_rL", ns[1], p1b[key]["mse_vs_rL"]["os12_debiased"], 0.000011)


    # 5. Table S2 Notes: Paired All-Model MSE Contrasts (BS-Deb - Raw-Deb, 6-Active vs R48^plug)
    s2_notes = ts2.split("Paired All-Model MSE Contrast")[1].split("Per-line $2")[0]
    diffs_rd, ses_rd = [], []
    for cl, lbl in [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]:
        d_rd = tc["track_c_per_line"][cl]["sets"]["6_active"]["vs_ref48_plugin"]["paired_contrasts"]["mse_deb_minus_raw_deb"]
        est_rd = tc["track_c_per_line"][cl]["sets"]["6_active"]["vs_ref48_plugin"]["estimators"]["raw_debiased"]["all_model_mse"]
        diffs_rd.append(d_rd["mean_diff"])
        ses_rd.append(d_rd["se_diff"])
        seg = s2_notes.split(f"{lbl} ")[1].split(")")[0]
        ns = nums_in_line(seg)
        check(f"S2N.{cl}.mse_diff", ns[0], d_rd["mean_diff"], 0.000011)
        check(f"S2N.{cl}.mse_rel",  ns[1], 100.0 * d_rd["mean_diff"] / est_rd, 0.011)
        check(f"S2N.{cl}.mse_lo",   ns[2], d_rd["ci95"][0], 0.000011)
        check(f"S2N.{cl}.mse_hi",   ns[3], d_rd["ci95"][1], 0.000011)
    pooled_d = sum(diffs_rd) / 4.0
    pooled_se = (sum(s * s for s in ses_rd) ** 0.5) / 4.0
    p_nums = nums_in_line(s2_notes.split("4-line mean")[1].split("per-line paired")[0])
    check("S2N.pooled.mse_diff", p_nums[0], pooled_d, 0.000011)
    check("S2N.pooled.mse_se",   p_nums[2], pooled_se, 0.0000011)
    check("S2N.pooled.mse_lo",   p_nums[4], pooled_d - 1.96 * pooled_se, 0.000011)
    check("S2N.pooled.mse_hi",   p_nums[5], pooled_d + 1.96 * pooled_se, 0.000011)


def test_r6_bio_and_audits():
    r6 = json.loads((FR / "tcbb_r6_bio_and_audits.json").read_text(encoding="utf-8"))
    r7 = json.loads((FR / "reb7_neural_ot_tahoe_op3.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]

    # 1. Table S11: External Independent Biological-Unit Real-Model Leaderboards (12 units, 8 estimators)
    ts11 = extract_table(SUPP_TEX, "tab:supp_ext_bio_lb")
    p1 = r6["part1_external_bio_leaderboards"]
    op3_agg = p1["op3_donor_disjoint"]["agg_6units"]["ref36_plug"]
    sr_agg = p1["srivatsan20_rep_disjoint"]["agg_6units"]["ref36_plug"]
    cb_agg = p1["combined_12_bio_units"]["ref36_plug"]
    s11_rows = [
        (r"\texttt{Raw} &", "raw"),
        (r"\texttt{Raw-Deb} &", "raw_debiased"),
        (r"$\mathrm{OS}_{12}$ &", "os12"),
        (r"$\mathrm{OS}_{12}\text{-Deb}$ &", "os12_debiased"),
        (r"\textsc{BS-PlugIn} &", "bs_plugin"),
        (r"\textsc{BS-Debiased} &", "bs_debiased"),
        (r"\texttt{EmpBayes} &", "emp_bayes"),
        (r"\texttt{EB-Diag} &", "emp_bayes_diag"),
    ]
    for pref, m in s11_rows:
        cols = find_row(ts11, pref).split("&")
        # OP3 cols 1,2,3; Sriv20 cols 4,5,6; Combined cols 7,8,9
        n1, n2, n3 = nums_in_line(cols[1]), nums_in_line(cols[2]), nums_in_line(cols[3])
        check(f"S11.op3.{m}.da_s", n1[0], op3_agg[m]["dalloc_act6_signed_pp"], 0.011)
        check(f"S11.op3.{m}.da_a", n1[1], op3_agg[m]["dalloc_act6_abs_pp"], 0.011)
        check(f"S11.op3.{m}.rev",  n2[0], op3_agg[m]["rev_mean"], 0.0011)
        check(f"S11.op3.{m}.tau",  n2[1], op3_agg[m]["tau_mean_score"], 0.0011)
        check(f"S11.op3.{m}.mse",  n3[0], op3_agg[m]["all_model_mse"], 0.000011)

        n4, n5, n6 = nums_in_line(cols[4]), nums_in_line(cols[5]), nums_in_line(cols[6])
        check(f"S11.sr.{m}.da_s", n4[0], sr_agg[m]["dalloc_act6_signed_pp"], 0.011)
        check(f"S11.sr.{m}.da_a", n4[1], sr_agg[m]["dalloc_act6_abs_pp"], 0.011)
        check(f"S11.sr.{m}.rev",  n5[0], sr_agg[m]["rev_mean"], 0.0011)
        check(f"S11.sr.{m}.tau",  n5[1], sr_agg[m]["tau_mean_score"], 0.0011)
        check(f"S11.sr.{m}.mse",  n6[0], sr_agg[m]["all_model_mse"], 0.000011)

        n7, n8, n9 = nums_in_line(cols[7]), nums_in_line(cols[8]), nums_in_line(cols[9])
        check(f"S11.cb.{m}.da_s", n7[0], cb_agg[m]["dalloc_act6_signed_pp"], 0.011)
        check(f"S11.cb.{m}.da_a", n7[1], cb_agg[m]["dalloc_act6_abs_pp"], 0.011)
        check(f"S11.cb.{m}.rev",  n8[0], cb_agg[m]["rev_mean"], 0.0011)
        check(f"S11.cb.{m}.t1r",  n8[1], cb_agg[m]["top1_rep"], 0.0011)
        check(f"S11.cb.{m}.t1m",  n8[2], cb_agg[m]["top1_mean_score"], 0.011)
        check(f"S11.cb.{m}.mse",  n9[0], cb_agg[m]["all_model_mse"], 0.000011)

    # Verify 12/12 negative Raw-Debiased, 12/12 MSE wins vs Raw-Deb across all 4 refs, 11/12 vs BS-PlugIn on ref36_plug,
    # 4/4 canonical non-overlapping cohort wins (-10.00%), and exact 13/16 overall minima vs 14/16 vs Raw-Deb on Tracks A-B!
    all_u_dict = {**p1["op3_donor_disjoint"]["units"], **p1["srivatsan20_rep_disjoint"]["units"]}
    all_units = list(all_u_dict.values())
    check("S11.rawdeb_neg_12of12", float(sum(1 for u in all_units if u["by_ref"]["ref36_plug"]["raw_debiased"]["dalloc_act6_signed_pp"] < 0)), 12.0, 0.01)
    abs_das = [u["by_ref"]["ref36_plug"]["bs_debiased"]["dalloc_act6_abs_pp"] for u in all_units]
    check("S11.bsdeb_da_mean", float(np.mean(abs_das)), 0.48, 0.011)
    check("S11.bsdeb_da_med",  float(np.median(abs_das)), 0.24, 0.011)
    check("S11.bsdeb_da_max",  float(np.max(abs_das)), 1.24, 0.011)
    for rk in ["ref36_plug", "ref36_deb", "ref12_plug", "ref12_deb"]:
        c_rd = p1["combined_12_bio_units"][rk]["bio_unit_paired_contrasts"]["bs_deb_minus_raw_debiased"]
        check(f"S11.{rk}.wins_vs_rd", float(c_rd["mse_unit_wins_lt"]), 12.0, 0.01)
    c_bp36 = p1["combined_12_bio_units"]["ref36_plug"]["bio_unit_paired_contrasts"]["bs_deb_minus_bs_plugin"]
    check("S11.ref36_plug.wins_vs_bp", float(c_bp36["mse_unit_wins_lt"]), 11.0, 0.01)
    canon = ["Donor1->Donor2->Donor3", "a549_rep1->rep2", "k562_rep1->rep2", "mcf7_rep1->rep2"]
    c_rd_m = float(np.mean([all_u_dict[k]["by_ref"]["ref36_plug"]["raw_debiased"]["all_model_mse"] for k in canon]))
    c_bd_m = float(np.mean([all_u_dict[k]["by_ref"]["ref36_plug"]["bs_debiased"]["all_model_mse"] for k in canon]))
    check("S11.canon4.wins_vs_rd", float(sum(all_u_dict[k]["by_ref"]["ref36_plug"]["bs_debiased"]["all_model_mse"] < all_u_dict[k]["by_ref"]["ref36_plug"]["raw_debiased"]["all_model_mse"] for k in canon)), 4.0, 0.01)
    check("S11.canon4.wins_vs_bp", float(sum(all_u_dict[k]["by_ref"]["ref36_plug"]["bs_debiased"]["all_model_mse"] < all_u_dict[k]["by_ref"]["ref36_plug"]["bs_plugin"]["all_model_mse"] for k in canon)), 4.0, 0.01)
    check("S11.canon4.rel_pct", 100.0 * (c_bd_m - c_rd_m) / c_rd_m, -10.00, 0.05)

    # Cross-table logical assertion: Tracks A-B 14/16 vs Raw-Debiased and 13/16 overall minima
    ab = json.loads((FR / "tcbb_trackab.json").read_text(encoding="utf-8"))
    vs_rd_cnt, overall_min_cnt = 0, 0
    for cl in cls:
        for rk in ["mse_vs_r48", "mse_vs_r16"]:
            d0 = ab["track_a_factorial_ols_k100"][cl][rk]
            if d0["bs_debiased"] < d0["raw_debiased"]: vs_rd_cnt += 1
            if d0["bs_debiased"] <= min(d0["raw"], d0["raw_debiased"], d0["os16"], d0["bs_plugin"], d0["bs_debiased"]): overall_min_cnt += 1
    for key in ["OP3_PBMC", "Srivatsan20_MCF7", "Norman19_CRISPRa", "Frangieh21_Melanoma"]:
        for rk in ["mse_vs_rH", "mse_vs_rL"]:
            d0 = ab["track_b_factorial"][key][rk]
            if d0["bs_debiased"] < d0["raw_debiased"]: vs_rd_cnt += 1
            if d0["bs_debiased"] <= min(d0["raw"], d0["raw_debiased"], d0["os12"], d0["bs_plugin"], d0["bs_debiased"]): overall_min_cnt += 1
    check("T3_S10.wins_vs_rawdeb_14of16", float(vs_rd_cnt), 14.0, 0.01)
    check("T3_S10.overall_min_13of16", float(overall_min_cnt), 13.0, 0.01)

    # 2. Table S3 (Continued) Panels D1 & D2: Converged Sinkhorn (r15 sc=0.99), W2 (reb7), 5-Blur (r15), & Disjoint Query Audit (r6)
    sk15 = json.loads((FR / "r15_sinkhorn_converged_24pair.json").read_text(encoding="utf-8"))
    ts3c = extract_table(SUPP_TEX, "tab:supp_dist_24_cont")
    s3_d1 = ts3c.split("Panel D1:")[1].split("Panel D2:")[0]
    s3_d2 = ts3c.split("Panel D2:")[1].split("Panel D3:")[0]
    p7 = r7["part1_neural_ot_fm"]
    archs = p7["architectures"]
    p4 = r6["part4_disjoint_query_distributional"]
    for cl, pref in [("k562", "K562 &"), ("rpe1", "RPE1 &"), ("hepg2", "HepG2 &"), ("jurkat", "Jurkat &")]:
        c1 = find_row(s3_d1, pref).split("&")
        sk_n = nums_in_line(c1[1])
        w2_n = nums_in_line(c1[2])
        ed_n = nums_in_line(c1[3])
        mm_n = nums_in_line(c1[4])
        check(f"S3D1.{cl}.sk_cpl", sk_n[0], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        check(f"S3D1.{cl}.sk_dec", sk_n[1], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_decoupled"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        check(f"S3D1.{cl}.sk_bs",  sk_n[2], float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        check(f"S3D1.{cl}.w2_raw", w2_n[0], float(np.mean([p7["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["popfloor_w2_raw"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        check(f"S3D1.{cl}.w2_hlf", w2_n[1], float(np.mean([p7["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["popfloor_w2_halfsub"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        check(f"S3D1.{cl}.w2_bs",  w2_n[2], float(np.mean([p7["cell_lines"][cl]["architectures"][a]["w2_bg12"]["summary"]["w2_bs_R48_bg"]["mse_vs_R48_48"] for a in archs])), 0.00011)
        dj = p4["per_line"][cl]["mse"]["disjoint"]
        check(f"S3D1.{cl}.dj_ed_dec", ed_n[0], dj["ed"]["decoupled_u"], 0.00011)
        check(f"S3D1.{cl}.dj_ed_bs",  ed_n[1], dj["ed"]["bs_48_12"], 0.00011)
        check(f"S3D1.{cl}.dj_ed_os",  ed_n[2], dj["ed"]["os_48_12"], 0.00011)
        check(f"S3D1.{cl}.dj_mm_dec", mm_n[0], dj["mmd"]["decoupled_u"], 0.00011)
        check(f"S3D1.{cl}.dj_mm_bs",  mm_n[1], dj["mmd"]["bs_48_12"], 0.00011)
        check(f"S3D1.{cl}.dj_mm_os",  mm_n[2], dj["mmd"]["os_48_12"], 0.00011)

        c2 = find_row(s3_d2, pref).split("&")
        sw = sk15["cell_lines"][cl]["architectures"]["STATE_Official"]["sinkhorn_blurs_sc0.99"]
        for bi, bkey in enumerate(["blur_0.10x", "blur_0.25x", "blur_0.50x", "blur_1.00x", "blur_2.00x"], start=1):
            bn = nums_in_line(c2[bi])
            check(f"S3D2.{cl}.{bkey}.dec", bn[0], sw[bkey]["summary"]["sinkhorn_deb_decoupled"]["mse_vs_R48_48"], 0.00011)
            check(f"S3D2.{cl}.{bkey}.bs",  bn[1], sw[bkey]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"], 0.00011)

    # 3. Part 2 OP3 3-Regime Donor Distances & Part 3 Eligibility / Fresh PCA-Linear 80/80 Splits
    p2 = r6["part2_op3_3regime_donor_distances"]["cell_types"]
    for ct in ["T cells", "B cells", "Myeloid cells", "NK cells"]:
        for m0k in ["m0_3", "m0_6", "m0_12"]:
            d0 = p2[ct]["by_m0"][m0k]
            check(f"R6P2.{ct}.{m0k}.cell_vs_within", d0["cell_level_debiased"], d0["within_donor_debiased"], 0.00036)
    p3 = r6["part3_trackc_eligibility_manski_pcalin"]["per_line"]
    for cl in cls:
        pc = p3[cl]["fresh_paired_pcalin_check"]
        check(f"R6P3.{cl}.pca_rev_raw", float(pc["added_reversals_across_20splits_raw"]), 0.0, 0.01)
        check(f"R6P3.{cl}.pca_rev_bs",  float(pc["added_reversals_across_20splits_bsdeb"]), 0.0, 0.01)
        assert pc["min_gap_active6_minus_pca_raw"] > 0.039 and pc["min_gap_active6_minus_pca_bsdeb"] > 0.066

    # 4. Table S11 Panel B: All 12 directed external chemical configurations cell-by-cell
    s11_b = ts11.split("Panel B:")[1]
    p1b_rows = [
        (r"D1$\to$D2$\to$D3*", "Donor1->Donor2->Donor3"),
        (r"D1$\to$D3$\to$D2",  "Donor1->Donor3->Donor2"),
        (r"D2$\to$D1$\to$D3",  "Donor2->Donor1->Donor3"),
        (r"D2$\to$D3$\to$D1",  "Donor2->Donor3->Donor1"),
        (r"D3$\to$D1$\to$D2",  "Donor3->Donor1->Donor2"),
        (r"D3$\to$D2$\to$D1",  "Donor3->Donor2->Donor1"),
        (r"A549 r1$\to$r2*",   "a549_rep1->rep2"),
        (r"A549 r2$\to$r1",    "a549_rep2->rep1"),
        (r"K562 r1$\to$r2*",   "k562_rep1->rep2"),
        (r"K562 r2$\to$r1",    "k562_rep2->rep1"),
        (r"MCF7 r1$\to$r2*",   "mcf7_rep1->rep2"),
        (r"MCF7 r2$\to$r1",    "mcf7_rep2->rep1"),
    ]
    for pref, ukey in p1b_rows:
        u = all_u_dict[ukey]["by_ref"]["ref36_plug"]
        cols = find_row(s11_b, pref).split("&")
        check(f"S11B.{ukey}.rd_da", nums_in_line(cols[1])[0], u["raw_debiased"]["dalloc_act6_signed_pp"], 0.011)
        bd_n = nums_in_line(cols[2])
        check(f"S11B.{ukey}.bd_da", bd_n[0], u["bs_debiased"]["dalloc_act6_signed_pp"], 0.011)
        check(f"S11B.{ukey}.bd_ab", bd_n[1], u["bs_debiased"]["dalloc_act6_abs_pp"], 0.011)
        check(f"S11B.{ukey}.raw_rv", nums_in_line(cols[3])[0], u["raw"]["rev_mean"], 0.011)
        check(f"S11B.{ukey}.rd_rv",  nums_in_line(cols[4])[0], u["raw_debiased"]["rev_mean"], 0.011)
        check(f"S11B.{ukey}.bp_rv",  nums_in_line(cols[5])[0], u["bs_plugin"]["rev_mean"], 0.011)
        check(f"S11B.{ukey}.bd_rv",  nums_in_line(cols[6])[0], u["bs_debiased"]["rev_mean"], 0.011)
        check(f"S11B.{ukey}.raw_ms", nums_in_line(cols[7])[0], u["raw"]["all_model_mse"], 0.000011)
        m8 = nums_in_line(cols[8])
        check(f"S11B.{ukey}.rd_ms",  m8[0], u["raw_debiased"]["all_model_mse"], 0.000011)
        check(f"S11B.{ukey}.os_ms",  m8[1], u["os12_debiased"]["all_model_mse"], 0.000011)
        m9 = nums_in_line(cols[9])
        check(f"S11B.{ukey}.bp_ms",  m9[0], u["bs_plugin"]["all_model_mse"], 0.000011)
        check(f"S11B.{ukey}.bd_ms",  m9[1], u["bs_debiased"]["all_model_mse"], 0.000011)


def test_r8_audits_and_cli():
    import subprocess
    r8 = json.loads((FR / "tcbb_bib_r8_audits.json").read_text(encoding="utf-8"))
    ts12 = extract_table(SUPP_TEX, "tab:supp_r8_audits")
    pA, rest = ts12.split("Panel B:")
    pB, pC = rest.split("Panel C:")

    # Panel A: Natural-count 4 STATE lines + 4-line mean + OP3
    p1 = r8["part1_natural_count_paired_audit"]
    for pref, cl in [("K562 ($214$", "k562"), ("RPE1 ($166$", "rpe1"), ("HepG2 ($75$", "hepg2"), ("Jurkat ($216$", "jurkat")]:
        cols = find_row(pA, pref).split("&")
        est = p1["state_lines"][cl]["estimators"]
        for idx, mk in enumerate(["raw", "raw_debiased", "os12_debiased", "bs12_plugin", "bs12_debiased", "bs24_debiased"], start=1):
            ns = nums_in_line(cols[idx])
            check(f"S12A.{cl}.{mk}.mse", ns[0], est[mk]["all_model_mse"], 0.000011)
            check(f"S12A.{cl}.{mk}.rev", ns[1], est[mk]["rev_mean"], 0.011)
    agg_cols = find_row(pA, r"\textbf{4-Line Mean}").split("&")
    agg = p1["state_4line_agg"]
    for idx, mk in enumerate(["raw", "raw_debiased", "os12_debiased", "bs12_plugin", "bs12_debiased", "bs24_debiased"], start=1):
        ns = nums_in_line(agg_cols[idx])
        check(f"S12A.agg.{mk}.mse", ns[0], agg[mk]["all_model_mse"], 0.000011)
        check(f"S12A.agg.{mk}.rev", ns[1], agg[mk]["rev_mean"], 0.0011)
    op3_cols = find_row(pA, r"\textsc{OP3} D1").split("&")
    oest = p1["op3_canonical"]["estimators"]
    for idx, mk in [(1, "raw"), (2, "raw_debiased"), (4, "bs12_plugin"), (5, "bs12_debiased")]:
        ns = nums_in_line(op3_cols[idx])
        check(f"S12A.op3.{mk}.mse", ns[0], oest[mk]["mse"], 0.000011)
        check(f"S12A.op3.{mk}.rev", ns[1], float(oest[mk]["rev"]), 0.011)

    # Panel B: Deeper R72 vs R48 on fixed M>=144
    p2a = r8["part2_deeper_r72_fixed_m144"]["agg_3line"]
    for pref, rk in [(r"$R_{48}^{\mathrm{plug}}$", "R48_plug"), (r"$R_{72}^{\mathrm{plug}}$", "R72_plug"), (r"$R_{72}^{\mathrm{deb}}$", "R72_deb")]:
        cols = find_row(pB, pref).split("&")
        for idx, mk in enumerate(["raw", "raw_debiased", "os12", "os12_debiased", "bs12_plugin", "bs12_debiased"], start=1):
            ns = nums_in_line(cols[idx])
            check(f"S12B.{rk}.{mk}.mse", ns[0], p2a[rk][mk]["all_model_mse"], 0.000011)
            check(f"S12B.{rk}.{mk}.rev", ns[1], p2a[rk][mk]["rev_mean"], 0.011)

    # Panel C & C2: Unified r12 Same-Cohort Shared-Q & Disjoint-Q Compute-Matched K_MC Frontier INCLUDING K=4 (16 Pairs)
    r12_p2 = json.loads((FR / "tcbb_bib_r12_gap_closure.json").read_text(encoding="utf-8"))["part2_cloud_kmc_with_k4"]
    cls4 = ["k562", "rpe1", "hepg2", "jurkat"]
    gens4 = ["STATE_Official", "CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"]
    for pref, qreg, mk in [
        (r"ED Shared-$\mathcal{Q}$", "shared", "ed"),
        (r"RBF Shared-$\mathcal{Q}$", "shared", "mmd"),
        (r"ED Disjoint-$\mathcal{Q}$", "disjoint", "ed"),
        (r"RBF Disjoint-$\mathcal{Q}$", "disjoint", "mmd"),
    ]:
        cols = find_row(pC, pref).split("&")
        dec_vals = [r12_p2["per_line"][cl]["architectures"][a][qreg][mk]["decoupled_u"] for cl in cls4 for a in gens4]
        check(f"S12C.{qreg}.{mk}.dec", nums_in_line(cols[1])[0], float(np.mean(dec_vals)), 0.000011)
        for idx, k in enumerate(["1", "2", "3", "4", "5", "10", "15"], start=2):
            ns = nums_in_line(cols[idx])
            k_vals = [r12_p2["per_line"][cl]["architectures"][a][qreg][mk]["bs_by_k"][k] for cl in cls4 for a in gens4]
            wins = sum(1 for kv, dv in zip(k_vals, dec_vals) if kv < dv)
            check(f"S12C.{qreg}.{mk}.k{k}.mse", ns[0], float(np.mean(k_vals)), 0.000011)
            check(f"S12C.{qreg}.{mk}.k{k}.win", ns[1], float(wins), 0.01)
        # Verify 4/4 LOLO & 4/4 LOAO strictly negative at K=15
        k15_lolo = [np.mean([r12_p2["per_line"][c]["architectures"][a][qreg][mk]["bs_by_k"]["15"] - r12_p2["per_line"][c]["architectures"][a][qreg][mk]["decoupled_u"] for c in cls4 if c != lo for a in gens4]) for lo in cls4]
        k15_loao = [np.mean([r12_p2["per_line"][c]["architectures"][a][qreg][mk]["bs_by_k"]["15"] - r12_p2["per_line"][c]["architectures"][a][qreg][mk]["decoupled_u"] for c in cls4 for a in gens4 if a != ao]) for ao in gens4]
        check(f"S12C.{qreg}.{mk}.lolo_neg", 1.0 if all(v < 0 for v in k15_lolo) else 0.0, 1.0, 0.01)
        check(f"S12C.{qreg}.{mk}.loao_neg", 1.0 if all(v < 0 for v in k15_loao) else 0.0, 1.0, 0.01)
    # Verify K=4 direct timing & disjoint-Q crossover assertions
    check("S12C.k4_direct_cost_ratio", r12_p2["timing"]["direct_k4_cost_ratio_vs_dec"], 1.57, 0.011)
    check("S12C.k4_linear_cost_ratio", r12_p2["timing"]["linear_k4_cost_ratio_vs_dec"], 1.56, 0.011)
    check("S12C.k4_disj_mmd_wins", float(r12_p2["kmc_frontier_16pair"]["disjoint"]["mmd"]["by_k"]["4"]["wins_vs_dec_of_16"]), 11.0, 0.01)
    check("S12C.k4_disj_ed_wins", float(r12_p2["kmc_frontier_16pair"]["disjoint"]["ed"]["by_k"]["4"]["wins_vs_dec_of_16"]), 8.0, 0.01)
    check("Guard.no_k4_untested_main", 0.0 if ("K=4 untested" in MAIN_TEX or "K{=}4$ untested" in MAIN_TEX) else 1.0, 1.0, 0.01)
    check("Guard.no_k4_untested_supp", 0.0 if ("K=4 untested" in SUPP_TEX or "K{=}4$ untested" in SUPP_TEX) else 1.0, 1.0, 0.01)

    # Panel C2: Complete 16-pair Disjoint-Q matrix (4 lines x 4 true generators x ED & RBF MMD)
    pC2 = pC.split("Panel C2:")[1]
    for pref, cl in [("K562 ($100$", "k562"), ("RPE1 ($100$", "rpe1"), ("HepG2 ($41$", "hepg2"), ("Jurkat ($100$", "jurkat")]:
        cols = find_row(pC2, pref).split("&")
        for idx, akey in enumerate(["STATE_Official", "CellOT_ICNN", "FlowOT_Velocity", "scGen_CVAE"], start=1):
            ns = nums_in_line(cols[idx])
            dj = r12_p2["per_line"][cl]["architectures"][akey]["disjoint"]
            check(f"S12C2.{cl}.{akey}.ed_dec",  ns[0], dj["ed"]["decoupled_u"], 0.00011)
            check(f"S12C2.{cl}.{akey}.ed_bs",   ns[1], dj["ed"]["bs_by_k"]["15"], 0.00011)
            check(f"S12C2.{cl}.{akey}.mmd_dec", ns[2], dj["mmd"]["decoupled_u"], 0.00011)
            check(f"S12C2.{cl}.{akey}.mmd_bs",  ns[3], dj["mmd"]["bs_by_k"]["15"], 0.00011)

    # Cross-document CI consistency check: zero stale -0.488 anywhere in Main or Supp!
    check("CI_consistency.no_stale_0488_main", 0.0 if "-0.488" not in MAIN_TEX else 1.0, 0.0, 0.01)
    check("CI_consistency.no_stale_0488_supp", 0.0 if "-0.488" not in SUPP_TEX else 1.0, 0.0, 0.01)
    check("CI_consistency.has_0500_main", 1.0 if "-0.500" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("CI_consistency.has_0500_supp", 1.0 if "-0.500" in SUPP_TEX else 0.0, 1.0, 0.01)

    # Panel D: Real-Data OP3 CLI artifact & standalone 4-mode CLI smoke assertions (demo + custom NPZ + eps-tie + Sinkhorn)
    p4 = r8["part4_cli_real_data_op3"]
    check("S12D.op3_cli.const", p4["models"]["Constant_Control"]["bs_debiased_macro"], 0.5, 1e-12)
    check("S12D.op3_cli.emp",   p4["models"]["CrossDonor_Empirical"]["bs_debiased_macro"], 0.73564, 0.000011)
    cli_path = HERE / "bseval_cli.py"
    if cli_path.exists():
        import tempfile
        for mode, extra in [
            ("centroid", ["--budget", "12", "--k-mc", "10", "--metric", "sq_l2", "--eps-tie", "1e-6"]),
            ("cloud",    ["--query-budget", "24", "--budget", "12", "--k-mc", "6", "--sinkhorn-blur", "1.0"]),
            ("donor",    ["--n-donors", "3", "--cells-per-donor", "6", "--k-mc", "6"]),
            ("deg",      ["--k-fold", "4", "--top-k-genes", "20"]),
        ]:
            proc = subprocess.run([sys.executable, str(cli_path), "--mode", mode, "--demo", "--seed", "42"] + extra,
                                  capture_output=True, text=True, check=True)
            out = json.loads(proc.stdout)
            check(f"CLI4.{mode}.ok", 1.0 if out.get("mode") == mode else 0.0, 1.0, 0.01)
            if mode == "centroid":
                check("CLI4.centroid.const_deb", out["models"]["Constant_Control"]["bs_debiased_macro"], 0.5, 1e-12)
            elif mode == "cloud":
                check("CLI4.cloud.has_sinkhorn", 1.0 if "entropic_sinkhorn" in out else 0.0, 1.0, 0.01)
            elif mode == "donor":
                check("CLI4.donor.has_anova_icc", 1.0 if "anova_donor_icc" in out else 0.0, 1.0, 0.01)
            elif mode == "deg":
                check("CLI4.deg.decomp_err", out["identity_residual_abs"], 0.0, 1e-12)
                check("CLI4.deg.has_4step", 1.0 if "split_j_plugin_squared_risk_mean" in out else 0.0, 1.0, 0.01)

        # Custom --input-npz round-trip verification across ALL 4 modes!
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rng_c = np.random.default_rng(77)
            # 1. centroid NPZ
            pc = td / "c.npz"
            np.savez(pc, M_total=8, **{f"gallery_{u}": rng_c.normal(0, 1, (16, 10)).astype(np.float32) for u in range(8)},
                     query_M1=rng_c.normal(0, 1, (8, 10)).astype(np.float32), query_Constant_Control=np.zeros((8, 10), dtype=np.float32))
            oc = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "centroid", "--input-npz", str(pc), "--budget", "8", "--k-mc", "5", "--eps-tie", "1e-5"], capture_output=True, text=True, check=True).stdout)
            check("CLI_NPZ.centroid.const", oc["models"]["Constant_Control"]["bs_debiased_macro"], 0.5, 1e-12)
            # 2. cloud NPZ (ED + RBF + native Sinkhorn)
            pcl = td / "cl.npz"
            np.savez(pcl, M_total=6, gamma_oos=np.float64(0.05),
                     **{f"query_{u}": rng_c.normal(0, 1, (12, 8)).astype(np.float32) for u in range(6)},
                     **{f"gallery_{u}": rng_c.normal(0, 1, (12, 8)).astype(np.float32) for u in range(6)})
            ocl = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "cloud", "--input-npz", str(pcl), "--budget", "6", "--query-budget", "6", "--k-mc", "3", "--sinkhorn-blur", "1.0"], capture_output=True, text=True, check=True).stdout)
            check("CLI_NPZ.cloud.sinkhorn_ok", 1.0 if "entropic_sinkhorn" in ocl and ocl["gamma_source"] == "user_supplied_oos" else 0.0, 1.0, 0.01)
            # 3. donor NPZ
            pdn = td / "dn.npz"
            np.savez(pdn, M_total=8, r_donors=3, query_M1=rng_c.normal(0, 1, (8, 10)).astype(np.float32), query_Constant_Control=np.zeros((8, 10), dtype=np.float32),
                     **{f"donor_pool_{u}_{c}": rng_c.normal(0, 1, (8, 10)).astype(np.float32) for u in range(8) for c in range(3)})
            odn = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "donor", "--input-npz", str(pdn), "--cells-per-donor", "4", "--k-mc", "4"], capture_output=True, text=True, check=True).stdout)
            check("CLI_NPZ.donor.const", odn["models"]["Constant_Control"]["matched_donor_block_plugin_macro"], 0.5, 1e-12)
            # 4. deg NPZ
            pdg = td / "dg.npz"
            np.savez(pdg, M_total=6, K_fold=4, pred_deltas=rng_c.normal(0, 0.5, (6, 25)).astype(np.float32),
                     ctrl_disc=rng_c.normal(0, 1, (20, 25)).astype(np.float32),
                     **{f"ctrl_fold_{k}": rng_c.normal(0, 1, (20, 25)).astype(np.float32) for k in range(4)},
                     **{f"disc_{t}": rng_c.normal(0, 1, (12, 25)).astype(np.float32) for t in range(6)},
                     **{f"score_{t}_{k}": rng_c.normal(0, 1, (8, 25)).astype(np.float32) for t in range(6) for k in range(4)})
            odg = json.loads(subprocess.run([sys.executable, str(cli_path), "--mode", "deg", "--input-npz", str(pdg), "--top-k-genes", "10"], capture_output=True, text=True, check=True).stdout)
            check("CLI_NPZ.deg.residual", odg["identity_residual_abs"], 0.0, 1e-12)


def test_r10_comprehensive_audits():
    r10 = json.loads((FR / "tcbb_bib_r10_audits.json").read_text(encoding="utf-8"))
    synth = json.loads((FR / "synthetic_ground_truth_decomp.json").read_text(encoding="utf-8"))

    # 1. Table S11 (Continued) Panel C1: Strict 4-Way Disjoint External Cohorts (Complete 8-Est x 4-Ref Matrix)
    ts11c = extract_table(SUPP_TEX, "tab:supp_ext_bio_lb_cont")
    p11c1 = ts11c.split("Panel C1:")[1].split("Panel C2:")[0]
    tk = r10["part1_strict_4way_external_cohorts"]["tian_kampmann2021_neurons"]
    cui = r10["part1_strict_4way_external_cohorts"]["cui_hacohen2023_cytokines"]
    est8_keys = ["raw", "raw_debiased", "os12", "os12_debiased", "bs_plugin", "bs_debiased", "emp_bayes", "emp_bayes_diag"]
    c1_specs = [
        (r"\textsc{TianKampmann21} ($148$) $R_{24}^{\mathrm{plug}}$", tk["paired_12_vs_24"]["by_ref"]["ref36_plug"], "tk.r24p"),
        (r"\textsc{TianKampmann21} ($148$) $R_{24}^{\mathrm{deb}}$",  tk["paired_12_vs_24"]["by_ref"]["ref36_deb"],  "tk.r24d"),
        (r"\textsc{TianKampmann21} ($148$) $R_{12}^{\mathrm{plug}}$", tk["paired_12_vs_24"]["by_ref"]["ref12_plug"], "tk.r12p"),
        (r"\textsc{TianKampmann21} ($148$) $R_{12}^{\mathrm{deb}}$",  tk["paired_12_vs_24"]["by_ref"]["ref12_deb"],  "tk.r12d"),
        (r"\textsc{CuiHacohen24} ($86$) $R_{48}^{\mathrm{plug}}$",    cui["paired_12_vs_48"]["by_ref"]["ref36_plug"], "cui.r48p"),
        (r"\textsc{CuiHacohen24} ($86$) $R_{48}^{\mathrm{deb}}$",     cui["paired_12_vs_48"]["by_ref"]["ref36_deb"],  "cui.r48d"),
        (r"\textsc{CuiHacohen24} ($86$) $R_{12}^{\mathrm{plug}}$",    cui["paired_12_vs_48"]["by_ref"]["ref12_plug"], "cui.r12p"),
        (r"\textsc{CuiHacohen24} ($86$) $R_{12}^{\mathrm{deb}}$",     cui["paired_12_vs_48"]["by_ref"]["ref12_deb"],  "cui.r12d"),
    ]
    for pref, ref_d, tag in c1_specs:
        cols = find_row(p11c1, pref).split("&")
        for idx, ek in enumerate(est8_keys, start=1):
            check(f"S11C1.{tag}.{ek}.mse", nums_in_line(cols[idx])[0], ref_d[ek]["all_model_mse"], 0.000011)
        rv = nums_in_line(cols[9])
        check(f"S11C1.{tag}.rd_rev",  rv[0], ref_d["raw_debiased"]["rev_mean"], 0.011)
        check(f"S11C1.{tag}.bsd_rev", rv[1], ref_d["bs_debiased"]["rev_mean"], 0.011)

    # 2. Table S9 Panel D: Real-Model Strict 7-Block GEM-Lane-Isolated 4-Step DEG Ablation
    ts9 = extract_table(SUPP_TEX, "tab:supp_deg")
    p9d = ts9.split("Panel D:")[1].split("Panel D2:")[0]
    deg4 = r10["part2_real_model_lane_isolated_deg_4step"]
    for pref, cl in [("K562 ($285", "k562"), ("RPE1 ($287", "rpe1"), ("HepG2 ($249", "hepg2"), ("Jurkat ($314", "jurkat")]:
        cols = find_row(p9d, pref).split("&")
        ms = list(deg4["per_line"][cl]["models"].values())
        check(f"S9D.{cl}.nv_bias", nums_in_line(cols[1])[0], float(np.mean([m["naive_bias"] for m in ms])), 0.0011)
        check(f"S9D.{cl}.sp_bias", nums_in_line(cols[2])[0], float(np.mean([m["split_j_plugin_bias"] for m in ms])), 0.0011)
        check(f"S9D.{cl}.sh_bias", nums_in_line(cols[3])[0], float(np.mean([m["split_j_shared_ctrl_cf_bias"] for m in ms])), 0.0011)
        check(f"S9D.{cl}.cf_bias", nums_in_line(cols[4])[0], float(np.mean([m["full_indep_ctrl_cf_bias"] for m in ms])), 0.0011)
        rmses = nums_in_line(cols[6])
        # cols[6] begins with \multicolumn{2}{c}{...}: [2, nv, sp, shcf, full_cf, 4, 4]
        check(f"S9D.{cl}.nv_rmse", rmses[1], float(np.mean([m["naive_rmse"] for m in ms])), 0.0011)
        check(f"S9D.{cl}.sp_rmse", rmses[2], float(np.mean([m["split_j_plugin_rmse"] for m in ms])), 0.0011)
        check(f"S9D.{cl}.cf_rmse", rmses[4], float(np.mean([m["full_cf_rmse"] for m in ms])), 0.0011)
    agg9 = find_row(p9d, r"\textbf{16-Pair Mean}").split("&")
    check("S9D.agg.nv", nums_in_line(agg9[1])[0], deg4["summary"]["mean_bias_naive"], 0.0011)
    check("S9D.agg.sp", nums_in_line(agg9[2])[0], deg4["summary"]["mean_bias_split_j_plugin"], 0.0011)
    check("S9D.agg.sh", nums_in_line(agg9[3])[0], deg4["summary"]["mean_bias_split_j_shared_ctrl"], 0.0011)
    check("S9D.agg.cf", nums_in_line(agg9[4])[0], deg4["summary"]["mean_bias_full_cf"], 0.0011)

    # 3. Table S12 Panel E: Stage-2 Budget Walkthrough (K562, HepG2, Jurkat + RPE1 overall-only sens. from R10; RPE1 joint b*=32 checked in R12)
    ts12 = extract_table(SUPP_TEX, "tab:supp_r8_audits")
    p12e = ts12.split("Panel E:")[1]
    bw = r10["part4_budget_selection_walkthrough_and_centroid_runtime"]
    for pref, cl in [("K562 ($290", "k562"), ("RPE1 (overall-only sens.)", "rpe1"), ("HepG2 ($272", "hepg2"), ("Jurkat ($322", "jurkat")]:
        cols = find_row(p12e, pref).split("&")
        ba = bw["per_line"][cl]["b_star_audit"]
        check(f"S12E.{cl}.bstar", nums_in_line(cols[1])[0], float(bw["per_line"][cl]["protocol_selected_b_star"]), 0.01)
        ms = nums_in_line(cols[4])
        check(f"S12E.{cl}.rd_mse", ms[0], ba["raw_deb_mse"], 0.000011)
        check(f"S12E.{cl}.bs_mse", ms[1], ba["bs_deb_mse"], 0.000011)
        rv = nums_in_line(cols[5])
        check(f"S12E.{cl}.rd_rev", rv[0], ba["raw_deb_rev"], 0.011)
        check(f"S12E.{cl}.bs_rev", rv[1], ba["bs_deb_rev"], 0.011)
        check(f"S12E.{cl}.dobs",   nums_in_line(cols[6])[0], ba["crossline_minus_state_obs"], 0.00011)
        dc = nums_in_line(cols[7])
        check(f"S12E.{cl}.dc_mag", dc[0], ba["delta_crit_mag"], 0.00011)
        check(f"S12E.{cl}.dc_pr",  dc[1], ba["delta_crit_pair"], 0.00011)

    # 4. Exact OP3 Unbalanced ANOVA Donor ICC (0% zero truncation & classical n_0 vs harmonic <= 0.0024)
    p3_icc = r10["part3_exact_op3_unbalanced_anova_icc"]
    for subk in ["cell_types", "donor_centered_cell_types"]:
        for ct, vals in p3_icc[subk].items():
            check(f"R10.OP3_ICC.{subk}.{ct}.zero_trunc", vals["zero_truncated_frac"], 0.0, 1e-9)
            check(f"R10.OP3_ICC.{subk}.{ct}.n0_vs_hm", abs(vals["icc_classical_n0_mean"] - vals["icc_harmonic_mean"]), 0.0, 0.004)

    # 5. Real-Data 4-Mode CLI outputs in tcbb_bib_r10_audits.json
    p5 = r10["part5_cli_real_data_4modes"]
    check("R10.CLI.k562_centroid.const", p5["centroid_real_k562"]["models"]["Constant_Control"]["bs_debiased_macro"], 0.5, 1e-12)
    check("R10.CLI.k562_cloud.sinkhorn", p5["cloud_real_k562"]["entropic_sinkhorn"]["bs_dual_budget_macro"], 0.565977, 1e-5)
    check("R10.CLI.op3_donor.const",     p5["donor_real_op3"]["models"]["Constant_Control"]["matched_donor_block_plugin_macro"], 0.5, 1e-12)
    check("R10.CLI.k562_deg.residual",   p5["deg_real_k562_lane_isolated"]["identity_residual_abs"], 0.0, 1e-12)

    # 6. Exact ddof=0 Synthetic Ground-Truth Decomposition Closure & LaTeX consistency!
    for reg_name in ["moderate_snr_scRNA_like", "high_snr_well_separated"]:
        reg = synth[reg_name]
        check(f"Synth.{reg_name}.ddof0", float(reg["dgp"]["ddof"]), 0.0, 0.01)
        for ename, ev in reg["estimators"].items():
            check(f"Synth.{reg_name}.{ename}.closure_exact", ev["bias2"] + ev["var_ddof0"], ev["mse_R48_true"], 1e-5)
            check(f"Synth.{reg_name}.{ename}.closure_err", ev["closure_err_abs"], 0.0, 1e-13)
            check(f"Synth.{reg_name}.{ename}.iid_closure", ev["mse_R48_true"] + reg["ref_R48_mse_vs_oracle"] - 2.0 * ev["emp_cross_cov"], ev["mse_iid_R48"], 1e-5)
    # Verify LaTeX Supplement Section S8.1(8) reports the exact JSON values (no stale numbers!)
    check("Synth.latex_mod_bs_mse", 1.0 if ".083566" in SUPP_TEX and ".096032" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("Synth.latex_hi_rd_mse",  1.0 if ".049414" in SUPP_TEX and ".056847" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("Synth.latex_ref_mse_closure", 1.0 if ".054903" in SUPP_TEX and ".015684" in SUPP_TEX else 0.0, 1.0, 0.01)

    # 7. Cross-document arithmetic & precision regression guards (caught by blind R10/R4 audits)
    check("Guard.no_stale_84pct_main", 0.0 if re.search(r"(?<!\d)8\.4(?:\\?%| to 21\.6)", MAIN_TEX) else 1.0, 1.0, 0.01)
    check("Guard.no_strict_lt_083_main", 0.0 if "< 0.83" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("Guard.no_100pct_deg_main", 0.0 if "100.0\\%" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("Guard.no_le_0023_main", 0.0 if (r"\le .0023" in MAIN_TEX or r"\le 0.0023" in MAIN_TEX) else 1.0, 1.0, 0.01)
    check("Guard.no_le_0023_supp", 0.0 if (r"\le .0023" in SUPP_TEX or r"\le 0.0023" in SUPP_TEX) else 1.0, 1.0, 0.01)
    check("Guard.no_60_240_deg_main", 0.0 if "60--240" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("Guard.has_6of6_nat_main", 1.0 if ("6/6" in MAIN_TEX and "18.4" in MAIN_TEX) else 0.0, 1.0, 0.01)
    check("Guard.no_stale_3of3_nat_main", 0.0 if ("3/3 natural" in MAIN_TEX or "3/3$ natural" in MAIN_TEX) else 1.0, 1.0, 0.01)
    check("Guard.no_stale_3of3_nat_supp", 0.0 if ("3/3} audited natural" in SUPP_TEX) else 1.0, 1.0, 0.01)


def test_r12_gap_closure():
    r12_path = FR / "tcbb_bib_r12_gap_closure.json"
    if not r12_path.exists():
        raise FileNotFoundError(f"Missing required R12 gap-closure artifact: {r12_path}")
    r12 = json.loads(r12_path.read_text(encoding="utf-8"))
    r8 = json.loads((FR / "tcbb_bib_r8_audits.json").read_text(encoding="utf-8"))
    r10 = json.loads((FR / "tcbb_bib_r10_audits.json").read_text(encoding="utf-8"))
    synth = json.loads((FR / "synthetic_ground_truth_decomp.json").read_text(encoding="utf-8"))

    # Gap 1: Table S12E RPE1 joint b*=32 primary row + b=48 overall-only sensitivity row
    ts12 = extract_table(SUPP_TEX, "tab:supp_r8_audits")
    p12e = ts12.split("Panel E:")[1]
    p1 = r12["part1_rpe1_b32_vs_b48"]["by_b"]
    for pref, bk in [("RPE1 ($297, 81$, joint)", "b32"), ("RPE1 (overall-only sens.)", "b48")]:
        cols = find_row(p12e, pref).split("&")
        d = p1[bk]
        check(f"R12.S12E.rpe1.{bk}.b", nums_in_line(cols[1])[0], float(d["b"]), 0.01)
        ret = nums_in_line(cols[2])
        check(f"R12.S12E.rpe1.{bk}.ret_b", ret[0], d["ret_ge_b_pct"], 0.11)
        check(f"R12.S12E.rpe1.{bk}.ceg",   ret[1], d["ceg_ret_pct"], 0.11)
        ret2 = nums_in_line(cols[3])
        check(f"R12.S12E.rpe1.{bk}.ret_2b", ret2[0], d["ret_ge_2b_pct"], 0.11)
        check(f"R12.S12E.rpe1.{bk}.m2b",    ret2[1], float(d["M_ge_2b"]), 0.01)
        ms = nums_in_line(cols[4])
        check(f"R12.S12E.rpe1.{bk}.rd_mse", ms[0], d["raw_deb_mse"], 0.000011)
        check(f"R12.S12E.rpe1.{bk}.bs_mse", ms[1], d["bs_deb_mse"], 0.000011)
        rv = nums_in_line(cols[5])
        check(f"R12.S12E.rpe1.{bk}.rd_rev", rv[0], d["raw_deb_rev"], 0.011)
        check(f"R12.S12E.rpe1.{bk}.bs_rev", rv[1], d["bs_deb_rev"], 0.011)
        check(f"R12.S12E.rpe1.{bk}.dobs",   nums_in_line(cols[6])[0], d["crossline_minus_state_obs"], 0.00011)
        dc = nums_in_line(cols[7])
        check(f"R12.S12E.rpe1.{bk}.dc_mag", dc[0], d["delta_crit_mag_Mall"], 0.00011)
        check(f"R12.S12E.rpe1.{bk}.dc_pr",  dc[1], d["delta_crit_pair_Mall"], 0.00011)

    # Gap 2: Table S12C measured K=4 column & zero "K=4 untested" guards
    if "part2_cloud_kmc_with_k4" in r12:
        p2 = r12["part2_cloud_kmc_with_k4"]
        p12c = ts12.split("Panel C:")[1].split("Panel C2:")[0]
        for pref, qm, mk in [
            (r"ED Shared-$\mathcal{Q}$", "shared", "ed"),
            (r"RBF Shared-$\mathcal{Q}$", "shared", "mmd"),
            (r"ED Disjoint-$\mathcal{Q}$", "disjoint", "ed"),
            (r"RBF Disjoint-$\mathcal{Q}$", "disjoint", "mmd"),
        ]:
            cols = find_row(p12c, pref).split("&")
            f4 = p2["kmc_frontier_16pair"][qm][mk]["by_k"]["4"]
            ns4 = nums_in_line(cols[5])
            check(f"R12.S12C.{qm}.{mk}.k4.mse", ns4[0], f4["mse"], 0.000011)
            check(f"R12.S12C.{qm}.{mk}.k4.win", ns4[1], float(f4["wins_vs_dec_of_16"]), 0.01)
        check("R12.Guard.no_k4_untested_main", 0.0 if ("K=4 untested" in MAIN_TEX or "K{=}4$ untested" in MAIN_TEX) else 1.0, 1.0, 0.01)
        check("R12.Guard.no_k4_untested_supp", 0.0 if ("K=4 untested" in SUPP_TEX or "K{=}4$ untested" in SUPP_TEX) else 1.0, 1.0, 0.01)

    # Gap 3: Table S8 Panels B & C (OP3 ANOVA ICC Mean-of-ICCs vs Ratio-of-Means + 4 Hand-Verifiable Single-Drug Rows)
    ts8 = extract_table(SUPP_TEX, "tab:supp_atlases")
    p8b = ts8.split("Panel B:")[1].split("Panel C:")[0]
    p8c = ts8.split("Panel C:")[1]
    p3 = r12["part3_op3_anova_icc_reconstructability"]
    check("R12.OP3.max_diff_dc", p3["max_diff_summary"]["donor_centered"]["max_abs_diff"], 0.002314, 1e-5)
    check("R12.OP3.max_diff_gd", p3["max_diff_summary"]["global_dmso"]["max_abs_diff"], 0.003777, 1e-5)
    for norm_k, norm_lbl in [("donor_centered", r"Donor-Cent.\ /"), ("global_dmso", "Global-DMSO /")]:
        for ct_k, ct_lbl in [("T cells", "T cells"), ("B cells", "B cells"), ("Myeloid cells", "Myeloid"), ("NK cells", "NK cells")]:
            cols = find_row(p8b, f"{norm_lbl} {ct_lbl}").split("&")
            v = p3[norm_k][ct_k]
            check(f"R12.S8B.{norm_k}.{ct_k}.M",      nums_in_line(cols[1])[0], float(v["n_drugs_elig"]), 0.01)
            check(f"R12.S8B.{norm_k}.{ct_k}.n0",     nums_in_line(cols[2])[0], v["mean_n0"], 0.011)
            check(f"R12.S8B.{norm_k}.{ct_k}.mhm",    nums_in_line(cols[2])[1], v["mean_m_hm"], 0.011)
            check(f"R12.S8B.{norm_k}.{ct_k}.msb",    nums_in_line(cols[3])[0], v["mean_MS_between"], 0.11)
            check(f"R12.S8B.{norm_k}.{ct_k}.msw",    nums_in_line(cols[3])[1], v["mean_MS_within"], 0.11)
            check(f"R12.S8B.{norm_k}.{ct_k}.icc_n0", nums_in_line(cols[4])[0], v["mean_of_per_drug_icc_n0"], 0.000011)
            check(f"R12.S8B.{norm_k}.{ct_k}.icc_hm", nums_in_line(cols[5])[0], v["mean_of_per_drug_icc_hm"], 0.000011)
            check(f"R12.S8B.{norm_k}.{ct_k}.diff",   nums_in_line(cols[6])[0], v["abs_diff_mean_n0_vs_hm"], 0.000011)
            check(f"R12.S8B.{norm_k}.{ct_k}.rom",    nums_in_line(cols[7])[0], v["ratio_of_means_icc_n0"], 0.000011)
            check(f"R12.S8B.{norm_k}.{ct_k}.deff",   nums_in_line(cols[8])[0], v["deff36_n0"], 0.0011)
    ex_map = [
        ("donor_centered__T_cells", "Scriptaid"),
        ("global_dmso__T_cells", "Mometasone Furoate"),
        ("donor_centered__Myeloid_cells", "AT 7867"),
        ("global_dmso__Myeloid_cells", "AVL-292"),
    ]
    for ex_k, drug_name in ex_map:
        d = p3["single_drug_examples"][ex_k]["median_icc_drug"]
        cols = find_row(p8c, rf"\texttt{{{drug_name}}}").split("&")
        n0 = nums_in_line(cols[4])[0]
        mhm = nums_in_line(cols[5])[0]
        msb = nums_in_line(cols[6])[0]
        msw = nums_in_line(cols[7])[0]
        icc_n0 = nums_in_line(cols[8])[0]
        icc_hm = nums_in_line(cols[8])[1]
        check(f"R12.S8C.{drug_name}.n0",     n0, d["n0"], 0.00011)
        check(f"R12.S8C.{drug_name}.msb",    msb, d["MS_B"], 0.00011)
        check(f"R12.S8C.{drug_name}.msw",    msw, d["MS_W"], 0.00011)
        check(f"R12.S8C.{drug_name}.icc_n0", icc_n0, d["ICC_n0"], 0.0000011)
        check(f"R12.S8C.{drug_name}.icc_hm", icc_hm, d["ICC_hm"], 0.0000011)
        # Direct hand-verifiable algebraic formula check from printed LaTeX cells!
        calc_n0 = (msb - msw) / (msb + (n0 - 1.0) * msw)
        calc_hm = (msb - msw) / (msb + (mhm - 1.0) * msw)
        check(f"R12.S8C.{drug_name}.formula_n0", icc_n0, calc_n0, 2e-6)
        check(f"R12.S8C.{drug_name}.formula_hm", icc_hm, calc_hm, 2e-6)

    # Gap 4a: Table S11 Panel C2 (Complete 6/6 Natural-Count External Cohorts) + Panel D Isolation Ledger
    ts11c = extract_table(SUPP_TEX, "tab:supp_ext_bio_lb_cont")
    p11c2 = ts11c.split("Panel C2:")[1].split("Panel D:")[0]
    p11d = ts11c.split("Panel D:")[1]
    p4_sr = r12["part4_srivatsan20_natural_count"]
    op3_nat = r8["part1_natural_count_paired_audit"]["op3_canonical"]["estimators"]
    tk_nat = r10["part1_strict_4way_external_cohorts"]["tian_kampmann2021_neurons"]["natural_b12_vs_R36"]
    cu_nat = r10["part1_strict_4way_external_cohorts"]["cui_hacohen2023_cytokines"]["natural_b24_vs_R48"]
    c2_specs = [
        (r"\textsc{OP3} D1$\to$D2$\to$D3", op3_nat["raw"]["mse"], op3_nat["raw_debiased"]["mse"], None, op3_nat["bs12_plugin"]["mse"], op3_nat["bs12_debiased"]["mse"], -19.4, "op3"),
        (r"\textsc{Sriv20} A549 r1$\to$r2", p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["raw"]["mse"], p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["raw_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["os_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["bs_plugin"]["mse"], p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["bs_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["a549"]["natural_b12_vs_R36"]["bs_vs_raw_deb_mse_pct"], "sriv_a549"),
        (r"\textsc{Sriv20} K562 r1$\to$r2", p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["raw"]["mse"], p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["raw_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["os_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["bs_plugin"]["mse"], p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["bs_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["k562"]["natural_b12_vs_R36"]["bs_vs_raw_deb_mse_pct"], "sriv_k562"),
        (r"\textsc{Sriv20} MCF7 r1$\to$r2", p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["raw"]["mse"], p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["raw_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["os_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["bs_plugin"]["mse"], p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["bs_debiased"]["mse"], p4_sr["canonical_rep1_to_rep2"]["mcf7"]["natural_b12_vs_R36"]["bs_vs_raw_deb_mse_pct"], "sriv_mcf7"),
        (r"\textsc{TianKampmann21} ($148$", tk_nat["raw"]["mse"], tk_nat["raw_debiased"]["mse"], tk_nat["os_debiased"]["mse"], tk_nat["bs_plugin"]["mse"], tk_nat["bs_debiased"]["mse"], tk_nat["bs_vs_raw_deb_mse_pct"], "tian"),
        (r"\textsc{CuiHacohen24} ($86$", cu_nat["raw"]["mse"], cu_nat["raw_debiased"]["mse"], cu_nat["os_debiased"]["mse"], cu_nat["bs_plugin"]["mse"], cu_nat["bs_debiased"]["mse"], cu_nat["bs_vs_raw_deb_mse_pct"], "cui"),
    ]
    for pref, raw_m, rd_m, os_m, bsp_m, bsd_m, rel_pct, tag in c2_specs:
        cols = find_row(p11c2, pref).split("&")
        check(f"R12.S11C2.{tag}.raw", nums_in_line(cols[2])[0], raw_m, 0.000011)
        check(f"R12.S11C2.{tag}.rd",  nums_in_line(cols[3])[0], rd_m, 0.000011)
        if os_m is not None:
            check(f"R12.S11C2.{tag}.os", nums_in_line(cols[4])[0], os_m, 0.000011)
        check(f"R12.S11C2.{tag}.bsp", nums_in_line(cols[5])[0], bsp_m, 0.000011)
        check(f"R12.S11C2.{tag}.bsd", nums_in_line(cols[6])[0], bsd_m, 0.000011)
        check(f"R12.S11C2.{tag}.pct", nums_in_line(cols[7])[0], rel_pct, 0.11)
    for ledger_tok in ["Track~A", "Track~B", "Track~C", "Distributional", r"Ext.\ Atlases", r"\textsc{OP3}", r"\textsc{Sriv20}", r"\textsc{TianKampmann21}", r"\textsc{CuiHacohen24}"]:
        check(f"R12.S11D.has_{ledger_tok}", 1.0 if ledger_tok in p11d else 0.0, 1.0, 0.01)

    # Gap 4b: Table S9 Panel D2 (Complete 16-row Model x Line DEG Breakdown + Incremental Paired CIs)
    ts9 = extract_table(SUPP_TEX, "tab:supp_deg")
    p9d2 = ts9.split("Panel D2:")[1]
    p5_deg = r12["part5_deg_16row_incremental_cis"]
    cl_lbls = [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]
    m_lbls = [
        ("STATE_Official", r"\state{}"),
        ("CrossLine_Ridge", "Ridge"),
        ("CPA_Disentangled_AE", r"\textsc{CPA}"),
        ("Energy_SetNN", "SetNN"),
    ]
    for cl, cl_t in cl_lbls:
        for mk, m_t in m_lbls:
            row = find_row(p9d2, f"{cl_t} / {m_t}")
            cols = row.split("&")
            md = p5_deg["per_line"][cl]["models"][mk]
            check(f"R12.S9D2.{cl}.{mk}.nv",   nums_in_line(cols[1])[0], md["naive_bias"], 0.0011)
            check(f"R12.S9D2.{cl}.{mk}.sp",   nums_in_line(cols[2])[0], md["split_j_plugin_bias"], 0.0011)
            check(f"R12.S9D2.{cl}.{mk}.sh",   nums_in_line(cols[3])[0], md["split_j_shared_ctrl_cf_bias"], 0.0011)
            check(f"R12.S9D2.{cl}.{mk}.cf",   nums_in_line(cols[4])[0], md["full_indep_ctrl_cf_bias"], 0.0011)
            rmses = nums_in_line(cols[6])
            check(f"R12.S9D2.{cl}.{mk}.rsp",  rmses[0], md["split_j_plugin_rmse"], 0.00011)
            check(f"R12.S9D2.{cl}.{mk}.rsh",  rmses[1], md["shared_ctrl_cf_rmse"], 0.00011)
            check(f"R12.S9D2.{cl}.{mk}.rcf",  rmses[2], md["full_cf_rmse"], 0.00011)
            d1 = nums_in_line(cols[7])
            check(f"R12.S9D2.{cl}.{mk}.d_sh_sp", d1[0], md["delta_shared_minus_split"]["mean"], 0.0011)
            d2 = nums_in_line(cols[8])
            check(f"R12.S9D2.{cl}.{mk}.d_cf_sh", d2[0], md["delta_full_minus_shared"]["mean"], 0.00011)

    # Gap 4c: Exact 3-Term Finite-T Synthetic Closure + Sinkhorn Parity + CLI --stage5-report / --sinkhorn-iters
    for reg_name in ["moderate_snr_scRNA_like", "high_snr_well_separated"]:
        reg = synth[reg_name]
        for ename, ev in reg["estimators"].items():
            check(f"R12.Synth3.{reg_name}.{ename}.cross_id", ev["emp_cov_centered_ddof0"] + ev["emp_bias_product"], ev["emp_cross_cov"], 2e-6)
            check(f"R12.Synth3.{reg_name}.{ename}.cross_err", ev["cross_identity_err_abs"], 0.0, 1e-13)
            check(f"R12.Synth3.{reg_name}.{ename}.3term_err", ev["finite_ref_closure_err_abs"], 0.0, 1e-13)
    for tok in ["-.001218", "+.000176", "-.001006", "+.000355", "+.000058", "+.000057", "-.000029", "+.000084"]:
        check(f"R12.Synth3.latex_has_{tok}", 1.0 if tok in SUPP_TEX else 0.0, 1.0, 0.01)

    p6_sk = r12["part6_sinkhorn_cli_vs_geomloss_parity"]["by_blur"]
    for bkey, bval in p6_sk.items():
        check(f"R12.Sinkhorn.{bkey}.win_diff_vs_gl99", bval["comparisons"]["sc0.99"]["cli100_vs_gl_macro_win_diff"], 0.0, 1e-12)
        check(f"R12.Sinkhorn.{bkey}.target_win_diff_vs_gl99", bval["comparisons"]["sc0.99"]["cli100_vs_gl_max_target_win_diff"], 0.0, 1e-12)
    check("R12.Sinkhorn.latex_no_stale_scaling09", 0.0 if "scaling=0.9)" in SUPP_TEX else 1.0, 1.0, 0.01)

    cli_path = HERE / "bseval_cli.py"
    if cli_path.exists():
        import subprocess
        import tempfile
        proc_s5 = subprocess.run(
            [sys.executable, str(cli_path), "--mode", "centroid", "--demo", "--budget", "12", "--k-mc", "8", "--stage5-report", "--seed", "42"],
            capture_output=True, text=True, check=True,
        )
        out_s5 = json.loads(proc_s5.stdout)
        s5_demo = out_s5.get("stage5_eligibility_and_manski_report", {})
        check("R12.CLI.stage5_demo_present", 1.0 if len(s5_demo.get("budget_grid_funnel", [])) >= 4 else 0.0, 1.0, 0.01)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rng_s = np.random.default_rng(123)
            p_npz = td / "s5.npz"
            p_ceg = td / "ceg.txt"
            counts = [10, 12, 16, 20, 24, 32, 48, 60, 14, 18, 28, 52]
            np.savez(
                p_npz,
                M_total=len(counts),
                target_names=np.array([f"G{i}" for i in range(len(counts))]),
                **{f"gallery_{i}": rng_s.normal(0, 1, (c, 8)).astype(np.float32) for i, c in enumerate(counts)},
                query_M1=rng_s.normal(0, 1, (len(counts), 8)).astype(np.float32),
                query_Constant_Control=np.zeros((len(counts), 8), dtype=np.float32),
            )
            p_ceg.write_text("G0\nG1\nG2\nG8\nG9\n", encoding="utf-8")
            proc_npz = subprocess.run(
                [
                    sys.executable, str(cli_path), "--mode", "centroid", "--input-npz", str(p_npz),
                    "--budget", "12", "--k-mc", "5", "--stage5-report", "--ceg-file", str(p_ceg),
                    "--budget-grid", "8,12,16,24", "--m-test-total", "20", "--seed", "7",
                ],
                capture_output=True, text=True, check=True,
            )
            onpz = json.loads(proc_npz.stdout)
            s5 = onpz["stage5_eligibility_and_manski_report"]
            check("R12.CLI.stage5_npz_ceg_n", float(s5["cegv2_essentiality_skew"]["n_ceg"]), 5.0, 0.01)
            check("R12.CLI.stage5_npz_mtest", float(s5["M_denominator_manski"]), 20.0, 0.01)
            check("R12.CLI.stage5_npz_manski", 1.0 if "manski_breakdown_at_budget" in s5 else 0.0, 1.0, 0.01)
        proc_sk = subprocess.run(
            [sys.executable, str(cli_path), "--mode", "cloud", "--demo", "--query-budget", "16", "--budget", "8", "--k-mc", "3", "--sinkhorn-blur", "1.0", "--sinkhorn-iters", "100", "--seed", "42"],
            capture_output=True, text=True, check=True,
        )
        osk = json.loads(proc_sk.stdout)
        check("R12.CLI.sinkhorn_iters100", float(osk["entropic_sinkhorn"]["n_iter"]), 100.0, 0.01)


def test_r14_forensic_regression_guards():
    # 1. Theorem 4(a) i.i.d. + fixed-b statement & Prop 2b(a) residual uncorrelatedness
    check("R14.Thm4a.has_iid_fixed_b", 1.0 if ("first $N$ terms of a single i.i.d." in SUPP_TEX and "for every fixed $b \\ge 2$" in SUPP_TEX) else 0.0, 1.0, 0.01)
    check("R14.Prop2ba.has_shared_cluster_residuals", 1.0 if ("shared within cluster $c$" in SUPP_TEX and "within-cluster cell residuals" in SUPP_TEX) else 0.0, 1.0, 0.01)

    # 2. OLS NEGv1 full-rank guard verified against reb2_tracka_ols.json (all 12 screen x partition fits rank=7, n_NEGv1<=1)
    ols = json.loads((FR / "reb2_tracka_ols.json").read_text(encoding="utf-8"))
    for cl in ["k562", "rpe1", "hepg2", "jurkat"]:
        for pi, part in enumerate(ols["track_a_hc3_ols_and_delta_alloc"][cl]["partitions"]):
            r = part["ols_natural_b32_kmc25"]["raw"]
            check(f"R14.OLS.{cl}.p{pi}.negv1_le1", 1.0 if r["n_NEGv1"] <= 1 else 0.0, 1.0, 0.01)
            check(f"R14.OLS.{cl}.p{pi}.rank7", float(len(r["covariates"])), 7.0, 0.01)
            check(f"R14.OLS.{cl}.p{pi}.no_negv1_col", 1.0 if "NEGv1" not in r["covariates"] else 0.0, 1.0, 0.01)
    check("R14.OLS.no_stale_six_confounder_main", 0.0 if "six-confounder HC3 OLS" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R14.OLS.has_rank_guard_supp", 1.0 if "exact full column rank $7$" in SUPP_TEX else 0.0, 1.0, 0.01)

    # 3. Subject attribution (dual-budget BS-Eval vs centroid BS-Debiased), Sinkhorn non-extrapolation, Sriv20 2-rep disclosure
    check("R14.Attr.abstract_dual_bseval", 1.0 if "dual-budget BS-Eval beats decoupled U-statistics on 16/16" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R14.Attr.conclusion_dual_bseval", 1.0 if r"dual-budget \bseval{} beats decoupled U-statistics on $16/16$" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R14.Sinkhorn.no_ed_mmd_sk_conflation", 0.0 if r"ED/$\mathrm{MMD}^2$/Sinkhorn" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R14.TrackB.sriv20_2reps_disclosed", 1.0 if "Sriv20: 2 reps" in MAIN_TEX else 0.0, 1.0, 0.01)

    # 4. Table S9D2 K562 STATE bolding fixed (ShCF won .5500 vs .5502)
    ts9 = extract_table(SUPP_TEX, "tab:supp_deg")
    k562_state_row = find_row(ts9.split("Panel D2:")[1], r"K562 / \state{}")
    check("R14.S9D2.k562_state_bold_shcf", 1.0 if r"\mathbf{.5500} / .5502" in k562_state_row else 0.0, 1.0, 0.01)

    # 5. External document prefix prevents multiply-defined LaTeX labels/citations
    check("R14.LaTeX.extdoc_prefix_S", 1.0 if r"\externaldocument[S-]{../supplement_source/supplement}" in MAIN_TEX else 0.0, 1.0, 0.01)

    # 5b. Post-R14/R8 forensic error-closure guards (Errors A-D)
    check("R14.ErrA.no_stale_plugin_var_main", 0.0 if ("removes plug-in variance" in MAIN_TEX or "eliminates residual plug-in variance" in MAIN_TEX) else 1.0, 1.0, 0.01)
    check("R14.ErrA.no_stale_plugin_var_supp", 0.0 if "within-fold plug-in variance" in SUPP_TEX else 1.0, 1.0, 0.01)
    check("R14.ErrB.s11d_sriv20_each_dir", 1.0 if "shares the reference rep with $R$ in each direction" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R14.ErrB.s11d_dist_s12c_split", 1.0 if "S12C (shared cols.)" in SUPP_TEX and "S12C (disj." in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R14.ErrC.hard_cap_infeasible_and_k1", 1.0 if ("is infeasible" in MAIN_TEX and r"\widehat{V}_{\mathrm{alg}}" in MAIN_TEX) else 0.0, 1.0, 0.01)
    check("R14.ErrD.pds_bs_plugin_explicit", 1.0 if (r"\textsc{BS-PlugIn}" in MAIN_TEX and "Norm-scaled" in MAIN_TEX and ("BS-PlugIn} on Norm-scaled" in MAIN_TEX or "BS-PlugIn} vs." in MAIN_TEX)) else 0.0, 1.0, 0.01)

    # 6. CLI deterministic tie-breaking & Stage-5 edge-case statuses
    cli_path = HERE / "bseval_cli.py"
    if cli_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("bseval_cli_check", str(cli_path))
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)
        rng = np.random.default_rng(9)
        pools = [rng.normal(0, 1, (16, 4)) for _ in range(6)]
        q0 = np.zeros((6, 4))
        o1 = cli_mod.evaluate_bs_eval({"Z_tie": q0, "A_tie": q0}, pools, budget=8, k_mc=4, seed=9)
        o2 = cli_mod.evaluate_bs_eval({"A_tie": q0, "Z_tie": q0}, pools, budget=8, k_mc=4, seed=9)
        check("R14.CLI.det_tie_break", 1.0 if (o1["leaderboard_order"] == ["A_tie", "Z_tie"] == o2["leaderboard_order"]) else 0.0, 1.0, 0.01)
        s5_no = cli_mod.compute_stage5_funnel_and_manski(np.array([10, 12, 14, 16]), is_ceg=None, budget_grid=(8, 12, 48))
        s5_z = cli_mod.compute_stage5_funnel_and_manski(np.array([10, 12, 14, 16]), is_ceg=np.zeros(4, dtype=bool), budget_grid=(8, 12, 48))
        s5_hi = cli_mod.compute_stage5_funnel_and_manski(np.array([4, 5, 6, 7]), is_ceg=np.array([1, 1, 0, 0], dtype=bool), budget_grid=(12, 24, 48))
        check("R14.CLI.s5_no_ceg_status", 1.0 if s5_no["ceg_guard_status"] == "skipped_no_ceg_supplied" else 0.0, 1.0, 0.01)
        check("R14.CLI.s5_zero_ceg_status", 1.0 if s5_z["ceg_guard_status"] == "skipped_zero_ceg_matches" else 0.0, 1.0, 0.01)
        check("R14.CLI.s5_no_feasible_status", 1.0 if (s5_hi["selection_status"] == "no_grid_budget_meets_threshold_fallback_min_viable" and len(s5_hi["warnings"]) >= 1) else 0.0, 1.0, 0.01)


def test_r15_final_upgrades():
    import subprocess
    sk15 = json.loads((FR / "r15_sinkhorn_converged_24pair.json").read_text(encoding="utf-8"))
    deg15 = json.loads((FR / "r15_deg_matched_ablation.json").read_text(encoding="utf-8"))
    cls = ["k562", "rpe1", "hepg2", "jurkat"]
    archs = sk15["architectures"]

    # 1. Upgrade 1: Table S3 (Continued) Panel D3 (0.10x 24-pair converged + exact solver convergence diagnostics)
    ts3c = extract_table(SUPP_TEX, "tab:supp_dist_24_cont")
    s3_d3 = ts3c.split("Panel D3:")[1]
    check("R15.SK.no_future_conv_supp", 0.0 if "remains future convergence validation" in SUPP_TEX else 1.0, 1.0, 0.01)
    check("R15.SK.no_future_conv_main", 0.0 if "remains future convergence validation" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R15.SK.050x_wins_24", float(sk15["aggregate_24pair_0.50x"]["bs_R48_12_vs_decoupled_on_R48_48"]["wins_of_24"]), 24.0, 0.01)
    check("R15.SK.050x_wins_cpl_24", float(sk15["aggregate_24pair_0.50x"]["bs_R48_12_vs_coupled_on_R48_48"]["wins_of_24"]), 24.0, 0.01)
    check("R15.SK.010x_wins_18", float(sk15["aggregate_24pair_0.10x"]["bs_R48_12_vs_decoupled_on_R48_48"]["wins_of_24"]), 18.0, 0.01)
    check("R15.SK.010x_wins_cpl_17", float(sk15["aggregate_24pair_0.10x"]["bs_R48_12_vs_coupled_on_R48_48"]["wins_of_24"]), 17.0, 0.01)
    check("R15.SK.5blur_wins_19", float(sk15["state_5blur_20cells_sc0.99"]["wins_vs_decoupled_of_20"]), 19.0, 0.01)

    for cl, pref in [("k562", "K562 ($100$)"), ("rpe1", "RPE1 ($100$)"), ("hepg2", "HepG2 ($41$)"), ("jurkat", "Jurkat ($100$)")]:
        cols = find_row(s3_d3, pref).split("&")
        ms = nums_in_line(cols[1])
        gs = nums_in_line(cols[2])
        ws = nums_in_line(cols[3])
        c50 = nums_in_line(cols[4])
        c10 = nums_in_line(cols[5])
        cpl_m = float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["mse_vs_R48_48"] for a in archs]))
        dec_m = float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_decoupled"]["mse_vs_R48_48"] for a in archs]))
        bs_m  = float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"] for a in archs]))
        g_dec = float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_decoupled"]["G_alloc_pp"] for a in archs]))
        g_bs  = float(np.mean([sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["G_alloc_pp"] for a in archs]))
        w_dec = sum(1 for a in archs if sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"] < sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_decoupled"]["mse_vs_R48_48"])
        w_cpl = sum(1 for a in archs if sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["mse_vs_R48_48"] < sk15["cell_lines"][cl]["architectures"][a]["sinkhorn_0.10x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["mse_vs_R48_48"])
        check(f"R15.S3D3.{cl}.cpl", ms[0], cpl_m, 0.00011)
        check(f"R15.S3D3.{cl}.dec", ms[1], dec_m, 0.00011)
        check(f"R15.S3D3.{cl}.bs",  ms[2], bs_m,  0.00011)
        check(f"R15.S3D3.{cl}.gdec", gs[0], g_dec, 0.011)
        check(f"R15.S3D3.{cl}.gbs",  gs[1], g_bs,  0.011)
        check(f"R15.S3D3.{cl}.wdec", ws[0], float(w_dec), 0.01)
        check(f"R15.S3D3.{cl}.wcpl", ws[2], float(w_cpl), 0.01)
        dg = sk15["exact_solver_convergence_diagnostics"][cl]["by_blur"]
        check(f"R15.S3D3.{cl}.chg50_05", c50[0], float(dg["blur_0.50x"]["geomloss_vs_exact"]["sc_0.5"]["n_targets_changed_gt_1e-12"]), 0.01)
        check(f"R15.S3D3.{cl}.chg50_99", c50[2], float(dg["blur_0.50x"]["geomloss_vs_exact"]["sc_0.99"]["n_targets_changed_gt_1e-12"]), 0.01)
        check(f"R15.S3D3.{cl}.dw50_99",  dg["blur_0.50x"]["geomloss_vs_exact"]["sc_0.99"]["max_abs_win_delta"], 0.0, 1e-12)
        check(f"R15.S3D3.{cl}.chg10_05", c10[0], float(dg["blur_0.10x"]["geomloss_vs_exact"]["sc_0.5"]["n_targets_changed_gt_1e-12"]), 0.01)
        check(f"R15.S3D3.{cl}.chg10_99", c10[2], float(dg["blur_0.10x"]["geomloss_vs_exact"]["sc_0.99"]["n_targets_changed_gt_1e-12"]), 0.01)
        check(f"R15.S3D3.{cl}.dw10_99",  dg["blur_0.10x"]["geomloss_vs_exact"]["sc_0.99"]["max_abs_win_delta"], 0.0, 1e-12)

    # 2. Upgrade 2: Table S9 Panel D3 (Matched-Size & Lane-Stratified Prop. 5.1) + Part B 20-shuffle exact decomposition
    ts9 = extract_table(SUPP_TEX, "tab:supp_deg")
    s9_d3 = ts9.split("Panel D3:")[1]
    pA = deg15["partA_matched_size_lane_stratified"]["pooled_16pair_by_nc"]
    for nc in [32, 64, 128, 256, 512]:
        v = pA[str(nc)]
        cols = find_row(s9_d3, f"$n_c = {nc}$").split("&")
        check(f"R15.S9D3.nc{nc}.sh",   nums_in_line(cols[1])[0], v["mean_shared_bias"], 0.00011)
        check(f"R15.S9D3.nc{nc}.ind",  nums_in_line(cols[2])[0], v["mean_indep_bias"],  0.00011)
        dn = nums_in_line(cols[3])
        if len(dn) == 4 and dn[0] == 2.0: dn = dn[1:]
        check(f"R15.S9D3.nc{nc}.emp",  dn[0], v["mean_emp_shared_minus_indep"], 0.00011)
        check(f"R15.S9D3.nc{nc}.lo",   dn[1], v["boot95_ci_16pairs"][0], 0.00011)
        check(f"R15.S9D3.nc{nc}.hi",   dn[2], v["boot95_ci_16pairs"][1], 0.00011)
        check(f"R15.S9D3.nc{nc}.theo", nums_in_line(cols[4])[0], v["mean_theo_prop51_tr_sigma_c"], 0.00011)
        check(f"R15.S9D3.nc{nc}.rerr", nums_in_line(cols[5])[0], v["rel_theo_err_pct"], 0.011)
        rm = nums_in_line(cols[6])
        check(f"R15.S9D3.nc{nc}.rsh",  rm[0], v["mean_shared_rmse"], 0.00011)
        check(f"R15.S9D3.nc{nc}.rind", rm[1], v["mean_indep_rmse"],  0.00011)
        wn = nums_in_line(cols[7])
        check(f"R15.S9D3.nc{nc}.wpos", wn[0], float(v["wins_emp_gt_0_of_16"]), 0.01)
        check(f"R15.S9D3.nc{nc}.wrms", wn[2], float(v["wins_indep_rmse_lt_shared_of_16"]), 0.01)

    pB = deg15["partB_20shuffle_7block_decomposition"]
    pBp = pB["pooled_16pair"]
    check("R15.DEG_B.closure_pooled", pBp["theo_shared_noise_pos"] + pBp["net_lane_shift_neg"], pBp["shared_minus_full_mean"], 2e-5)
    for cl in cls:
        m4 = pB["per_line"][cl]["models"]
        for mk, mv in m4.items():
            check(f"R15.DEG_B.{cl}.{mk}.s0_closure", mv["r12_seed_shuffle0"]["closure_max_err"], 0.0, 1e-11)
    for tok in ["-.00320", "-.00508", "-.00354", "-.00761"]:
        check(f"R15.DEG_B.latex_4m_mean_{tok}", 1.0 if tok in SUPP_TEX else 0.0, 1.0, 0.01)

    # 3. Upgrade 3: Runnable E2E Raw/AnnData-to-NPZ-to-Stage-5 Tutorial + CLI K_MC=1 null v_alg & Sinkhorn warning
    tut_path = HERE / "run_e2e_anndata_tutorial.py"
    check("R15.Tutorial.exists", 1.0 if tut_path.exists() else 0.0, 1.0, 0.01)
    if tut_path.exists():
        proc_t = subprocess.run([sys.executable, str(tut_path)], capture_output=True, text=True, check=True)
        tout = json.loads(proc_t.stdout)
        check("R15.Tutorial.pass", 1.0 if tout.get("tutorial_status") == "PASS" else 0.0, 1.0, 0.01)
        check("R15.Tutorial.mtest", float(tout["pre_filter_ledger"]["M_test"]), 60.0, 0.01)
        check("R15.Tutorial.mall",  float(tout["pre_filter_ledger"]["M_all_common_models"]), 50.0, 0.01)
        check("R15.Tutorial.scored_b", float(tout["scored_vs_recommended_budgets"]["scored_budget_b"]), 12.0, 0.01)
        check("R15.Tutorial.bstar_ov", float(tout["scored_vs_recommended_budgets"]["selected_b_star_overall_only"]), 24.0, 0.01)
        check("R15.Tutorial.bstar_jt", float(tout["scored_vs_recommended_budgets"]["selected_b_star_joint_ceg_guard"]), 16.0, 0.01)
        check("R15.Tutorial.const", tout["constant_control_bs_debiased"], 0.5, 1e-12)
        check("R15.Tutorial.k1_null", 1.0 if (tout["edge_case_checks"]["k_mc_1_v_alg_value"] is None and tout["edge_case_checks"]["k_mc_1_v_alg_status"] == "undefined_requires_k_mc_ge_2") else 0.0, 1.0, 0.01)
        check("R15.Tutorial.sk_warn", 1.0 if tout["edge_case_checks"]["cloud_sinkhorn_tight_blur_warning_triggered"] else 0.0, 1.0, 0.01)

    # 4. Upgrade 4: Minor Audit Notes (S2D ref-only 2-pool, Fig 3C b=6/12+12, S12D M=30 vs M=20)
    check("R15.Note.S2D_ref_only", 1.0 if (r"\emph{reference-only} pools" in SUPP_TEX and "3$-pool" in SUPP_TEX) else 0.0, 1.0, 0.01)
    check("R15.Note.Fig3C_b6_12_12", 1.0 if ("12{+}12" in MAIN_TEX and "b=6" in MAIN_TEX) else 0.0, 1.0, 0.01)
    check("R15.Note.S12D_M30_vs_M20", 1.0 if ("M{=}30$ CPU CLI demo subset" in SUPP_TEX and "M{=}20$ 50-D PCA" in SUPP_TEX) else 0.0, 1.0, 0.01)


def test_r16_skeptical_audit_fixes():
    r16 = json.loads((FR / "r16_sinkhorn_precision_audit.json").read_text(encoding="utf-8"))
    deg15 = json.loads((FR / "r15_deg_matched_ablation.json").read_text(encoding="utf-8"))

    # 1. R16 Active-Set High-Precision Sinkhorn Audit (< 1e-4 dual residual everywhere)
    a50 = r16["aggregate_0.50x_all24_R48_48"]
    a10s = r16["aggregate_0.10x_state4_R48_48"]
    a10j = r16["aggregate_0.10x_jurkat6_R48_and_rep0_disc"]
    check("R16.SK.050x_targets", float(a50["total_targets"]), 2046.0, 0.01)
    check("R16.SK.050x_pairs", float(a50["total_ordered_pairs"]), 188040.0, 0.01)
    check("R16.SK.050x_flips_sc99", float(a50["total_pair_flips_sc99"]), 1.0, 0.01)
    check("R16.SK.050x_flips_sc05", float(a50["total_pair_flips_sc05"]), 734.0, 0.01)
    check("R16.SK.050x_dual_lt_1e7", 1.0 if a50["max_dual_err"] < 1e-7 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_state_pairs", float(a10s["total_ordered_pairs"]), 31340.0, 0.01)
    check("R16.SK.010x_state_flips", float(a10s["total_pair_flips_sc99"]), 0.0, 0.01)
    check("R16.SK.010x_state_dual_lt_1e4", 1.0 if a10s["max_dual_err"] < 1e-4 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_state_marg_lt_1e6", 1.0 if a10s["max_primal_marg_err"] < 1e-6 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_jk6_pairs", float(a10j["total_ordered_pairs"]), 59400.0, 0.01)
    check("R16.SK.010x_jk6_flips", float(a10j["total_pair_flips_sc99"]), 0.0, 0.01)
    check("R16.SK.010x_jk6_dual_r48_lt_1e4", 1.0 if a10j["max_dual_err_r48"] < 1e-4 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_jk6_dual_disc_lt_1e4", 1.0 if a10j["max_dual_err_disc"] < 1e-4 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_jk6_disc_mse_parity", 1.0 if a10j["disc_rep0_max_abs_mse_diff_f64_vs_sc99"] <= 5e-5 else 0.0, 1.0, 0.01)
    check("R16.SK.010x_jk6_disc_win_parity", float(a10j["disc_rep0_f64_bs_wins_vs_dec_of_6"]), float(a10j["disc_rep0_sc99_bs_wins_vs_dec_of_6"]), 0.01)
    for tok in ["188{,}040", r"3.74{\times}10^{-5}", r"1.29{\times}10^{-5}"]:
        check(f"R16.SK.main_has_{tok}", 1.0 if tok in MAIN_TEX else 0.0, 1.0, 0.01)
        check(f"R16.SK.supp_has_{tok}", 1.0 if tok in SUPP_TEX else 0.0, 1.0, 0.01)

    # 2. Bug 2: No erroneous "matching Table S3D1" cross-cohort wording
    check("R16.NoMatchingS3D1", 0.0 if r"matching Table~\ref{S-tab:supp_dist_24}D1" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R16.SeparateReplS3D1", 1.0 if r"separately replicating on Table~\ref{S-tab:supp_dist_24}D1" in MAIN_TEX else 0.0, 1.0, 0.01)

    # 3. Bug 3: Disambiguated Sigma_{0,J}^{strat} & exact 20-shuffle sample/expectation algebraic closure
    pBp = deg15["partB_20shuffle_7block_decomposition"]["pooled_16pair"]
    check("R16.DEG.sample_closure", pBp["quad_lane_offset_term"] + pBp["cross_e_b_term"], pBp["shared_minus_full_mean"], 2e-5)
    check("R16.DEG.no_sigma_cj_overload_main", 0.0 if r"+\tr\Sigma_{C,J}/n_c" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R16.DEG.no_sigma_cj_overload_supp", 0.0 if r"+\tr\Sigma_{C,J}/n_c" in SUPP_TEX else 1.0, 1.0, 0.01)
    check("R16.DEG.sigma0_strat_main", 1.0 if r"\Sigma_{0,J}^{\mathrm{strat}}" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R16.DEG.sigma0_strat_supp", 1.0 if r"\Sigma_{0,J}^{\mathrm{strat}}" in SUPP_TEX else 0.0, 1.0, 0.01)
    for tok in ["-0.00677", "0.00323", "11/16"]:
        check(f"R16.DEG.main_has_{tok}", 1.0 if tok in MAIN_TEX else 0.0, 1.0, 0.01)
        check(f"R16.DEG.supp_has_{tok}", 1.0 if tok in SUPP_TEX else 0.0, 1.0, 0.01)

    # 4. Bug 5 & 6 & 7: Alg. 1 K_MC>=1 + without replacement; Thm 2(c) non-tie proof; Tracks A-B 6 estimators
    check("R16.Alg1.k_mc_ge_1", 1.0 if (r"K_{\mathrm{MC}} \ge 1" in MAIN_TEX or r"K_{\mathrm{MC}}\ge 1" in MAIN_TEX) else 0.0, 1.0, 0.01)
    check("R16.Alg1.without_repl_indep", 1.0 if "without replacement, independently across $k$ and $u$" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R16.DEG.pool_direction_clean", 1.0 if "pooling shifts $-0.0014$" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R16.DEG.sufficiently_when", 1.0 if ("sufficiently when" in SUPP_TEX and "superpopulation i.i.d." in SUPP_TEX) else 0.0, 1.0, 0.01)
    fig3_src = (HERE / "generate_figs_2_3_S1.py").read_text(encoding="utf-8")
    check("R16.Fig3C.ylabel_12plus12_score_b6", 1.0 if 'MSE vs. 12+12 Ref. " + r"(score $b=6$)"' in fig3_src else 0.0, 1.0, 0.01)
    check("R16.Thm2c.nontie_proof", 1.0 if ("never lies on the positive ray of $y_d$" in SUPP_TEX and "not arbitrary Borel" in SUPP_TEX) else 0.0, 1.0, 0.01)
    check("R16.TracksAB.six_est", 1.0 if ("six factorial estimators" in MAIN_TEX and "$6$ factorial estimators" in SUPP_TEX) else 0.0, 1.0, 0.01)

    # 5. Bug 1: CLI unified M_test_total Manski denominator parity + single-model & non-centroid --stage5-report
    cli_path = HERE / "bseval_cli.py"
    if cli_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("bseval_cli_r16", str(cli_path))
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)
        rng = np.random.default_rng(16)
        pools = [rng.normal(0, 1, (6 if i < 2 else 24, 4)) for i in range(10)]
        q1 = rng.normal(0, 1, (10, 4))
        q2 = np.zeros((10, 4))
        res_u = cli_mod.evaluate_bs_eval({"M1": q1, "M2": q2}, pools, budget=12, k_mc=5, seed=16, stage5_report=True, m_test_total=15)
        t2 = res_u["top2_manski_diagnostic"]
        s5_sg = res_u["stage5_eligibility_and_manski_report"]["manski_breakdown_at_budget"]["single_gallery_n_ge_b"]
        check("R16.CLI.unified_mtest_denom", float(t2["M_denominator"]), 15.0, 0.01)
        check("R16.CLI.top2_vs_s5_pobs", float(t2["p_elig"]), float(s5_sg["p_obs"]), 1e-9)
        check("R16.CLI.top2_vs_s5_dmag", float(t2["delta_crit_mag"]), float(s5_sg["delta_crit_mag"]), 1e-9)
        check("R16.CLI.top2_vs_s5_ppair", float(t2["p_pair"]), float(s5_sg["p_pair"]), 1e-9)
        res_1m = cli_mod.evaluate_bs_eval({"M1": q1}, pools, budget=12, k_mc=3, seed=16, stage5_report=True, m_test_total=15)
        check("R16.CLI.single_model_status", 1.0 if res_1m["stage5_eligibility_and_manski_report"]["manski_status"] == "skipped_requires_at_least_2_models" else 0.0, 1.0, 0.01)
        q_c = [rng.normal(0, 1, (16, 4)) for _ in range(6)]
        g_c = [rng.normal(0, 1, (12, 4)) for _ in range(6)]
        res_cl = cli_mod.evaluate_cloud_bs_eval(q_c, g_c, b_q=8, b_g=6, k_mc=2, seed=16, stage5_report=True, m_test_total=10)
        check("R16.CLI.cloud_stage5_summary", 1.0 if res_cl.get("stage5_eligibility_summary", {}).get("M_denominator") == 10 else 0.0, 1.0, 0.01)


def test_r18_final_polish_guards():
    """R18 final surgical polish guards (Fixes 1-4 from isolated blind Gemini Pro + R17/R11 sol_high)."""
    # 1. Fix 1: Zero internal filename/revision leaks in Main and in Supp Sections S1-S9
    main_clean = re.sub(r"\\(?:label|ref|cref|Cref)\{[^}]*\}", "", MAIN_TEX)
    leak_pat = re.compile(r"(reb\d+|r1[0256]_|tcbb_r\d|tcbb_bib_r|tcbb_track)", re.I)
    check("R18.Hygiene.main_no_internal_tags", 0.0 if leak_pat.search(main_clean) else 1.0, 1.0, 0.01)
    check("R18.Hygiene.main_no_reb7_json", 0.0 if "reb7_neural_ot_tahoe_op3.json" in MAIN_TEX else 1.0, 1.0, 0.01)
    check("R18.Hygiene.main_no_r15_json", 0.0 if "r15_sinkhorn_converged_24pair.json" in MAIN_TEX else 1.0, 1.0, 0.01)
    supp_s1_s9 = SUPP_TEX.split(r"\section{Standalone Numerical Identity Verification")[0]
    supp_s1_s9_clean = re.sub(r"\\(?:label|ref|cref|Cref)\{[^}]*\}", "", supp_s1_s9)
    check("R18.Hygiene.supp_s1_s9_no_internal_tags", 0.0 if leak_pat.search(supp_s1_s9_clean) else 1.0, 1.0, 0.01)

    # 2. Fix 2: Table S3D1 per-line + 24-pair mean 0.50\sigma SK & W2^2 \Delta_alloc backed directly from frozen JSONs
    r15 = json.loads((FR / "r15_sinkhorn_converged_24pair.json").read_text(encoding="utf-8"))
    r7 = json.loads((FR / "reb7_neural_ot_tahoe_op3.json").read_text(encoding="utf-8"))
    ts3c = extract_table(SUPP_TEX, "tab:supp_dist_24_cont")
    d1_block = ts3c.split("Panel D2:")[0]
    sk_cpl_all, sk_dec_all, sk_bs_all = [], [], []
    w2_raw_all, w2_half_all, w2_bs_all = [], [], []
    for cl_key, cl_lbl in [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat")]:
        sk_archs = r15["cell_lines"][cl_key]["architectures"]
        sk_cpl = float(np.mean([v["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_coupled"]["G_alloc_pp"] for v in sk_archs.values()]))
        sk_dec = float(np.mean([v["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_decoupled"]["G_alloc_pp"] for v in sk_archs.values()]))
        sk_bs = float(np.mean([v["sinkhorn_0.50x_bg12_sc0.99"]["summary"]["sinkhorn_deb_bs_R48_bg"]["G_alloc_pp"] for v in sk_archs.values()]))
        sk_cpl_all.append(sk_cpl); sk_dec_all.append(sk_dec); sk_bs_all.append(sk_bs)
        w2_archs = r7["part1_neural_ot_fm"]["cell_lines"][cl_key]["architectures"]
        w2_raw = float(np.mean([v["w2_bg12"]["summary"]["popfloor_w2_raw"]["G_alloc_pp"] for v in w2_archs.values()]))
        w2_half = float(np.mean([v["w2_bg12"]["summary"]["popfloor_w2_halfsub"]["G_alloc_pp"] for v in w2_archs.values()]))
        w2_bs = float(np.mean([v["w2_bg12"]["summary"]["w2_bs_R48_bg"]["G_alloc_pp"] for v in w2_archs.values()]))
        w2_raw_all.append(w2_raw); w2_half_all.append(w2_half); w2_bs_all.append(w2_bs)

        cols = find_row(d1_block, cl_lbl + " &").split("&")
        sk_nums = nums_in_line(cols[5])
        w2_nums = nums_in_line(cols[6])
        check(f"R18.S3D1.{cl_lbl}.sk_cpl_da", sk_nums[0], sk_cpl, 0.011)
        check(f"R18.S3D1.{cl_lbl}.sk_dec_da", sk_nums[1], sk_dec, 0.011)
        check(f"R18.S3D1.{cl_lbl}.sk_bs_da", sk_nums[2], sk_bs, 0.011)
        check(f"R18.S3D1.{cl_lbl}.w2_raw_da", w2_nums[0], w2_raw, 0.011)
        check(f"R18.S3D1.{cl_lbl}.w2_half_da", w2_nums[1], w2_half, 0.011)
        check(f"R18.S3D1.{cl_lbl}.w2_bs_da", w2_nums[2], w2_bs, 0.011)

    sum_cols = find_row(d1_block, "Summary &").split("&")
    sk_s = nums_in_line(sum_cols[5])
    w2_s = nums_in_line(sum_cols[6])
    check("R18.S3D1.Summary.sk_cpl_da", sk_s[0], float(np.mean(sk_cpl_all)), 0.011)
    check("R18.S3D1.Summary.sk_dec_da", sk_s[1], float(np.mean(sk_dec_all)), 0.011)
    check("R18.S3D1.Summary.sk_bs_da", sk_s[2], float(np.mean(sk_bs_all)), 0.011)
    check("R18.S3D1.Summary.w2_raw_da", w2_s[0], float(np.mean(w2_raw_all)), 0.011)
    check("R18.S3D1.Summary.w2_half_da", w2_s[1], float(np.mean(w2_half_all)), 0.011)
    check("R18.S3D1.Summary.w2_bs_da", w2_s[2], float(np.mean(w2_bs_all)), 0.011)

    # POPFLOOR HalfSub formula in §S8.1
    check("R18.PopFloor.halfsub_formula", 1.0 if (r"\widetilde{W}_{2,\mathrm{HalfSub}}^2" in SUPP_TEX and r"\widehat{F}_{\mathrm{half}}(Y_u)" in SUPP_TEX) else 0.0, 1.0, 0.01)

    # 3. Fix 3: Notation collision closed (r_k^ind replaces e_k^ind), Rao-Blackwell equality, Lemma 2.1(C2) S_n-invariance
    check("R18.Notation.rk_ind_present", 1.0 if r"r_k^{\mathrm{ind}} := \hat{\mu}_J - \bar{S}_k^{\mathrm{ind}}" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R18.Notation.no_ek_ind_collision", 0.0 if (r"e_k^{\mathrm{ind}}" in SUPP_TEX or r"e_a^{\mathrm{ind}}" in SUPP_TEX) else 1.0, 1.0, 0.01)
    check("R18.Proof.rao_blackwell_eq", 1.0 if (r"\Var_P(T^*)=\Var_P(T)" in SUPP_TEX and r"T = T^*" in SUPP_TEX) else 0.0, 1.0, 0.01)
    check("R18.Proof.lemma21_sn_inv", 1.0 if r"all $|\Sym_{\bm{n}}|=\prod_u n_u!$ permuted integrals are equal" in SUPP_TEX else 0.0, 1.0, 0.01)

    # 4. Fix 4: Fig 3C Unstratified BS, 9/10 distinct datasets, Pearson 1-\rho_cos, OP3 r=3 Q role, S4/S12E & S3D1/S12C2 notes, full bib authors
    fig3_src = (HERE / "generate_figs_2_3_S1.py").read_text(encoding="utf-8")
    check("R18.Fig3C.unstratified_legend", 1.0 if ('"Unstratified BS"' in fig3_src and '"i.i.d. BS"' not in fig3_src) else 0.0, 1.0, 0.01)
    check("R18.Fig3C.unstratified_caption", 1.0 if "6$ unstratified" in MAIN_TEX else 0.0, 1.0, 0.01)
    ts8_pa = extract_table(SUPP_TEX, "tab:supp_atlases").split("Panel B:")[0]
    check("R18.S8A.unstratified_no_iid", 1.0 if ("vs.\\ unstratified" in ts8_pa and "vs.\\ i.i.d." not in ts8_pa and "block$-$i.i.d." not in ts8_pa) else 0.0, 1.0, 0.01)
    check("R18.Supp.distinct_theHtable_cont", 1.0 if SUPP_TEX.count(r"\renewcommand{\theHtable}{\arabic{table}cont}") == 2 else 0.0, 1.0, 0.01)
    check("R18.PopFloor.no_double_negative", 0.0 if r"removes $-\widehat{F}_{\mathrm{half}}" in SUPP_TEX else 1.0, 1.0, 0.01)
    check("R18.Meta.9_of_10_main", 1.0 if "9/10" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.9_of_10_supp", 1.0 if "9/10" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.pearson_main", 1.0 if r"r_{\mathrm{Pearson}}(x,y)=1-\rhofun_{\cos}" in MAIN_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.pearson_supp", 1.0 if r"r_{\mathrm{Pearson}}(x,y)=1-\rhofun_{\cos}" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.op3_r3_q_role", 1.0 if ("$4$/$12$/$12$" in SUPP_TEX and "4/12/12" in SUPP_TEX) else 0.0, 1.0, 0.01)
    check("R18.Meta.s12e_vs_s4_note", 1.0 if r"n_{D,u}=n_u-b^*\ge b^*" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.s3d1_vs_s12c2_note", 1.0 if r"M\in\{80,80,60,80\}" in SUPP_TEX else 0.0, 1.0, 0.01)
    check("R18.Meta.single_vs_dual_gal_main", 1.0 if (r"89.0\%$--$98.0\%" in MAIN_TEX and r"37.5\%$--$64.0\%" in MAIN_TEX) else 0.0, 1.0, 0.01)
    for bib_rel in ["paper_source/references.bib", "supplement_source/references.bib"]:
        bib_txt = (HERE.parent / bib_rel).read_text(encoding="utf-8")
        c_ent = bib_txt.split("@article{chandrasekaran2024")[1].split("\n}")[0]
        z_ent = bib_txt.split("@article{zhang2025tahoe")[1].split("\n}")[0]
        check(f"R18.Bib.{bib_rel}.chandrasekaran_full", 0.0 if "and others" in c_ent else 1.0, 1.0, 0.01)
        check(f"R18.Bib.{bib_rel}.zhang2025_full", 0.0 if "and others" in z_ent else 1.0, 1.0, 0.01)


def main():
    test_main_table2_and_supp_s2()
    test_main_table3_and_supp_s10()
    test_main_table4_and_supp_s3()
    test_supp_s6_pds_sysproj_and_s7_retention()
    test_supp_s4_manski()
    test_supp_s5_all10_and_s9c_deg()
    test_r4_addendum()
    test_r6_bio_and_audits()
    test_r8_audits_and_cli()
    test_r10_comprehensive_audits()
    test_r12_gap_closure()
    test_r14_forensic_regression_guards()
    test_r15_final_upgrades()
    test_r16_skeptical_audit_fixes()
    test_r18_final_polish_guards()
    print(f"Total automated LaTeX-vs-JSON cell assertions executed: {CHECKS}")
    if FAILS:
        print(f"FAILURES ({len(FAILS)}):")
        for f in FAILS[:40]:
            print(" ", f)
        sys.exit(1)
    print("ALL TABLE-TO-JSON CONSISTENCY ASSERTIONS PASSED (0 FAILURES).")


if __name__ == "__main__":
    main()
