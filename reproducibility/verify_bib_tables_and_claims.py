#!/usr/bin/env python3
"""
End-to-End Automated Table, CLI & Claim Consistency Regression Test for Briefings in Bioinformatics (OUP).
Parses BS_Eval_BiB Main (paper_source/main.tex) and Supplementary Data (supplement_source/supplement.tex)
and asserts that EVERY numerical entry in Main Tables 3, 4, 5 (including Table 3 Panel C External 12-Bio-Unit
Leaderboard) and Supplementary Tables S2–S11 matches frozen_results/*.json within rounding tolerance,
plus executes bseval_cli.py --demo invariance checks.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Reuse the full verified TCBB/BiB parser & table assertions (identical table labels!)
import verify_all_tables_and_claims as base


def test_bib_table3_panel_c_and_cli():
    r6 = json.loads((base.FR / "tcbb_r6_bio_and_audits.json").read_text(encoding="utf-8"))
    p1 = r6["part1_external_bio_leaderboards"]
    op3 = p1["op3_donor_disjoint"]["agg_6units"]["ref36_plug"]
    sr = p1["srivatsan20_rep_disjoint"]["agg_6units"]["ref36_plug"]
    cb = p1["combined_12_bio_units"]["ref36_plug"]

    t3 = base.extract_table(base.MAIN_TEX, "tab:trackc_factorial")
    panel_c = t3.split("Panel C:")[1]
    rows = [
        (r"\texttt{Raw} &", "raw"),
        (r"\texttt{Raw-Deb} &", "raw_debiased"),
        (r"$\mathrm{OS}_{12}\text{-Deb}$ &", "os12_debiased"),
        (r"\textsc{BS-PlugIn} &", "bs_plugin"),
        (r"\textsc{BS-Debiased} &", "bs_debiased"),
        (r"\texttt{EmpBayes} &", "emp_bayes"),
        (r"\texttt{EB-Diag} &", "emp_bayes_diag"),
    ]
    for pref, m in rows:
        cols = base.find_row(panel_c, pref).split("&")
        base.check(f"BiB.T3C.{m}.op3_da",   base.nums_in_line(cols[1])[0], op3[m]["dalloc_act6_signed_pp"], 0.011)
        base.check(f"BiB.T3C.{m}.sr_da",    base.nums_in_line(cols[2])[0], sr[m]["dalloc_act6_signed_pp"], 0.011)
        base.check(f"BiB.T3C.{m}.cb_abs",   base.nums_in_line(cols[3])[0], cb[m]["dalloc_act6_abs_pp"], 0.011)
        base.check(f"BiB.T3C.{m}.cb_tau",   base.nums_in_line(cols[4])[0], cb[m]["tau_mean_score"], 0.00011)
        base.check(f"BiB.T3C.{m}.cb_rev",   base.nums_in_line(cols[5])[0], cb[m]["rev_mean"], 0.0011)
        t1 = base.nums_in_line(cols[6])
        base.check(f"BiB.T3C.{m}.cb_t1r",   t1[0], cb[m]["top1_rep"], 0.0011)
        base.check(f"BiB.T3C.{m}.cb_t1m",   t1[1], cb[m]["top1_mean_score"], 0.011)
        ms = base.nums_in_line(cols[7])
        base.check(f"BiB.T3C.{m}.op3_mse",  ms[0], op3[m]["all_model_mse"], 0.000011)
        base.check(f"BiB.T3C.{m}.sr_mse",   ms[1], sr[m]["all_model_mse"], 0.000011)
        base.check(f"BiB.T3C.{m}.cb_mse",   base.nums_in_line(cols[8])[0], cb[m]["all_model_mse"], 0.000011)

    # Verify standalone CLI bseval_cli.py --demo works across all 3 metrics and enforces constant-predictor 0.5 invariance
    for metric in ["sq_l2", "cosine", "l1"]:
        proc = subprocess.run(
            [sys.executable, str(HERE / "bseval_cli.py"), "--demo", "--budget", "12", "--k-mc", "10", "--metric", metric, "--seed", "42"],
            capture_output=True, text=True, check=True
        )
        res = json.loads(proc.stdout)
        cc = res["models"]["Constant_Control"]
        base.check(f"CLI.{metric}.const_raw", cc["raw_macro"], 0.5, 1e-12)
        base.check(f"CLI.{metric}.const_bs_plug", cc["bs_plugin_macro"], 0.5, 1e-12)
        if metric == "sq_l2":
            base.check("CLI.sq_l2.const_bs_deb", cc["bs_debiased_macro"], 0.5, 1e-12)
            base.check("CLI.sq_l2.elig_ge_b", float(res["eligibility"]["M_elig_ge_b"]), 56.0, 0.01)
            base.check("CLI.sq_l2.elig_ge_2b", float(res["eligibility"]["M_elig_ge_2b_disjoint"]), 30.0, 0.01)


def test_bib_r8_specific_guards():
    import re
    # 1. BiB §2.3 Bernoulli asymptotic limit explicitly states n_H -> infty
    base.check("BiB.R8.bernoulli_nh_inf", 1.0 if r"n_H\to\infty" in base.MAIN_TEX else 0.0, 1.0, 0.01)
    # 2. Stage 2 same-gallery MC pilot explicitly mandates discarding pilot draws
    base.check("BiB.R8.stage2_discard_pilot", 1.0 if "discard the pilot draws" in base.MAIN_TEX else 0.0, 1.0, 0.01)
    # 3. Table 1 explicitly warns that Decoupled U changes the estimand and notes Sinkhorn b>=2 is CLI software floor
    base.check("BiB.R8.table1_estimand_change", 1.0 if "changes the estimand" in base.MAIN_TEX else 0.0, 1.0, 0.01)
    base.check("BiB.R8.table1_sinkhorn_sw_floor", 1.0 if "CLI software floor" in base.MAIN_TEX else 0.0, 1.0, 0.01)
    # 4. BiB Abstract <= 250 words
    m_abs = re.search(r"\\abstract\{((?:[^{}]|\{[^{}]*\})*)\}", base.MAIN_TEX, re.S)
    abs_words = len(m_abs.group(1).strip().split()) if m_abs else 999
    base.check("BiB.R8.abstract_le_250", 1.0 if abs_words <= 250 else 0.0, 1.0, 0.01)
    # 5. Graphical Abstract script is top-journal vector SVG, zero result-prose boxes, data-driven from frozen JSONs, refined editorial palette
    ga_src = (HERE / "generate_bib_graphical_abstract.py").read_text(encoding="utf-8")
    base.check("BiB.R8.ga_no_garbled_untested", 0.0 if "(untested);" in ga_src else 1.0, 1.0, 0.01)
    base.check("BiB.R8.ga_data_driven_jsons", 1.0 if ("tcbb_trackab.json" in ga_src and "reb6_manski_summary.json" in ga_src) else 0.0, 1.0, 0.01)
    base.check("BiB.R8.ga_low_sat_morandi", 1.0 if ("#1E7F74" in ga_src and "#D46252" in ga_src and "#3E6FA0" in ga_src) else 0.0, 1.0, 0.01)
    base.check("BiB.R10.ga_no_prose_walls", 0.0 if ("16/16 disj." in ga_src or "24/24 $0.5" in ga_src or "OLS ≈ 0" in ga_src or "Step A:" in ga_src) else 1.0, 1.0, 0.01)
    base.check("BiB.R10.ga_outputs_space_named", 1.0 if ("BS Eval BiB Graphical Abstract.pdf" in ga_src and "BS Eval BiB Graphical Abstract.png" in ga_src and "BS Eval BiB Graphical Abstract.tif" in ga_src and "BS Eval BiB Graphical Abstract.jpg" in ga_src and "BS Eval BiB Graphical Abstract.eps" in ga_src) else 0.0, 1.0, 0.01)
    # 6. BiB R10 Table 3C OS_12 footnote & Stage-2 biological pilot disambiguation & §2.1 paired-contrast quantifier
    base.check("BiB.R10.table3c_os12_note", 1.0 if (r"omitting single-draw plug-in $\mathrm{OS}_{12}$ [$0.67$~pp comb.\ $|\Dalloc|$, signed $+0.17$~pp" in base.MAIN_TEX) else 0.0, 1.0, 0.01)
    base.check("BiB.R10.rpe1_mtest_manski", 1.0 if (r"$M_{\mathrm{all}}$-cond.\ $\Delta_{\mathrm{crit}}^{\mathrm{mag}}{=}0.1829$ vs.\ $0.0077$ at $b{=}48$, or $0.0847$ vs.\ $0.0047$ on $M_{\mathrm{test}}$" in base.MAIN_TEX) else 0.0, 1.0, 0.01)
    base.check("BiB.R10.stage2_bio_pilot", 1.0 if "never reuse biological pilot cells in Stage-2 cell-count allocation" in base.MAIN_TEX else 0.0, 1.0, 0.01)
    base.check("BiB.R10.sec21_quantifier", 1.0 if "worst-case paired contrasts" in base.MAIN_TEX else 0.0, 1.0, 0.01)


def test_bib_r12_final_polish_guards():
    # 1. BiB Table 4 footnote defines * marker on +11.95*, +9.21*, +12.28*
    t4 = base.extract_table(base.MAIN_TEX, "tab:eight_screens")
    base.check("BiB.R12.table4_star_footnote", 1.0 if (r"$^*$Nested sensitivity $95\%$ CI strictly excludes $0$" in t4) else 0.0, 1.0, 0.01)
    # 2. BiB Table 1 clarifies 18/24 vs. Dec., 17/24 vs. Cpl., W_2^2 blur-free
    t1 = base.extract_table(base.MAIN_TEX, "tab:decision_matrix")
    base.check("BiB.R12.table1_ot_clarified", 1.0 if (r"$18/24$ vs.\ Dec., $17/24$ vs.\ Cpl.\ at $0.10\sigma_{\mathrm{oos}}$; $W_2^2$ blur-free" in t1) else 0.0, 1.0, 0.01)
    # 3. BiB Stage 2 broken into crisp numbered items (i)-(iv)
    for item_tok in [r"\item[(i)]", r"\item[(ii)]", r"\item[(iii)]", r"\item[(iv)]"]:
        base.check(f"BiB.R12.stage2_{item_tok}", 1.0 if item_tok in base.MAIN_TEX else 0.0, 1.0, 0.01)
    # 4. BiB Graphical Abstract top-journal 3-act visual storytelling check (zero result prose)
    ga_src = (HERE / "generate_bib_graphical_abstract.py").read_text(encoding="utf-8")
    base.check("BiB.R12.ga_four_cards", 1.0 if ("Unequal Single-Cell Pools" in ga_src and "BS-Eval Protocol" in ga_src and "Fair Virtual Cell Leaderboard" in ga_src and "Four Unified Evaluation Modalities" in ga_src) else 0.0, 1.0, 0.01)
    base.check("BiB.R12.ga_no_prose_cards", 0.0 if ("OLS n.s." in ga_src or "Stage 1:" in ga_src or "Step A:" in ga_src) else 1.0, 1.0, 0.01)
    base.check("BiB.R12.ga_multi_chart_idioms", 1.0 if ("Rank Reversals" in ga_src and "Paired U-Statistic" in ga_src and "Stabilized Model Ranking" in ga_src) else 0.0, 1.0, 0.01)
    base.check("BiB.R12.ga_manski_and_bias_plots", 1.0 if ("8-Screen Bias Collapse" in ga_src and "Eligibility" in ga_src and "Manski CI" in ga_src) else 0.0, 1.0, 0.01)


def main():
    base.test_main_table2_and_supp_s2()
    base.test_main_table3_and_supp_s10()
    base.test_main_table4_and_supp_s3()
    base.test_supp_s6_pds_sysproj_and_s7_retention()
    base.test_supp_s4_manski()
    base.test_supp_s5_all10_and_s9c_deg()
    base.test_r4_addendum()
    base.test_r6_bio_and_audits()
    base.test_r8_audits_and_cli()
    base.test_r10_comprehensive_audits()
    base.test_r12_gap_closure()
    base.test_r14_forensic_regression_guards()
    base.test_r15_final_upgrades()
    base.test_r16_skeptical_audit_fixes()
    base.test_r18_final_polish_guards()
    test_bib_table3_panel_c_and_cli()
    test_bib_r8_specific_guards()
    test_bib_r12_final_polish_guards()
    print(f"Total BiB automated LaTeX-vs-JSON & CLI assertions executed: {base.CHECKS}")
    if base.FAILS:
        print(f"FAILURES ({len(base.FAILS)}):")
        for f in base.FAILS[:40]:
            print(" ", f)
        sys.exit(1)
    print("ALL BIB TABLE-TO-JSON & CLI CONSISTENCY ASSERTIONS PASSED (0 FAILURES).")


if __name__ == "__main__":
    main()
