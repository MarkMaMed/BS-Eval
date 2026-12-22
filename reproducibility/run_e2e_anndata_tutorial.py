#!/usr/bin/env python3
"""
run_e2e_anndata_tutorial.py — Minimal Runnable End-to-End Raw/AnnData -> NPZ -> Stage-5 Tutorial.

Demonstrates the complete BS-Eval Problem Solving Protocol from a raw single-cell matrix and
prespecified test target manifest through Stage 1 (disjoint F/Q/D/R lane splitting), Stage 2
(budget selection & CEGv2 essentiality guard), Stage 3 (paired common-gallery CLI scoring), and
Stage 5 (full pre-filtering eligibility funnel & fixed-distractor / full-pair Manski breakdown):

  1. Constructs an AnnData-structured single-cell perturbation dataset (uses `anndata.AnnData`
     natively when installed, or a zero-dependency AnnData-compatible `obs/var/X` container) with:
       - M_test = 60 prespecified test perturbations (including 10 targets missing predictions in
         one candidate model -> explicit `missing_model_prediction` exclusions, leaving M_all = 50);
       - 15 CEGv2-style essential targets among M_all with lower cell counts (including targets
         below b=12 and below b=24) to mirror real Perturb-seq essentiality skew (e.g., RPE1);
       - 4 technical GEM lanes (L0=F, L1=Q/train, L2=D, L3=R) with non-targeting (NT) controls.
  2. Executes strict 0%-overlap Stage-1 splitting across F/Q/D/R (verifying zero cell-ID and zero
     control overlap), selects top-40 HVGs strictly on F, fits/freezes predictors strictly on Q,
     and centers D and R using strictly disjoint lane-specific NT controls.
  3. Packages `gallery.npz` (preserving BOTH `M_test_total=60` and `M_total=M_all=50` before
     gallery filtering, plus `target_names` and `cegv2.txt`) and invokes `bseval_cli.py` as a
     real subprocess with `--mode centroid --budget 12 --k-mc 20 --ceg-file ... --stage5-report`.
  4. Explicitly verifies:
       - Distinction between scored `--budget` (12) vs. Stage-2 recommended `b*_overall` and
         `b*_joint_ceg_guard`;
       - Pre-filtering M_test (60) vs. M_all (50) vs. M_elig (n >= b) & M_elig_2b (n >= 2b)
         denominators and both fixed-distractor & full-pair Manski breakdown thresholds;
       - All mandatory edge-case safeguards: missing CEG file, zero-match CEG file, empty/
         unscorable target set (`M_elig < 2`), `k_mc=1` (`v_alg=null`), and Sinkhorn residual check.

Usage:
  python run_e2e_anndata_tutorial.py
  python run_e2e_anndata_tutorial.py --work-dir ./tutorial_out --keep-files
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

HERE = Path(__file__).resolve().parent
CLI_PATH = HERE / "bseval_cli.py"


class _MinimalAnnData:
    """Lightweight AnnData-compatible container used only if `anndata` is not installed."""

    def __init__(self, X: np.ndarray, obs: Dict[str, np.ndarray], var_names: List[str]):
        self.X = X
        self.obs = obs
        self.var_names = np.asarray(var_names, dtype=str)
        self.shape = X.shape


def _build_raw_perturbation_anndata(seed: int = 2027) -> Tuple[object, str, Dict]:
    """Synthesize a realistic raw-count single-cell perturbation dataset across 4 GEM lanes."""
    rng = np.random.default_rng(seed)
    n_genes_raw = 80
    m_test = 60
    all_test_targets = [f"PERT_{i:03d}" for i in range(m_test)]
    # 10 targets lack predictions from Model_B (recorded BEFORE gallery filtering!)
    missing_pred_targets = set(all_test_targets[50:60])
    # 15 CEGv2-style essential genes inside the 50 common-model targets
    ceg_targets = set(all_test_targets[:15])

    # True sparse transcriptional shift per perturbation (80 raw genes; first 40 are informative HVGs)
    true_shift = np.zeros((m_test, n_genes_raw), dtype=np.float32)
    true_shift[:, :40] = rng.normal(0.0, 0.55, size=(m_test, 40)).astype(np.float32)
    true_shift[:, 40:] = rng.normal(0.0, 0.05, size=(m_test, 40)).astype(np.float32)
    base_expr = np.full(n_genes_raw, 1.5, dtype=np.float32)
    base_expr[:40] += rng.uniform(0.5, 1.5, size=40).astype(np.float32)

    X_blocks: List[np.ndarray] = []
    obs_gene: List[str] = []
    obs_lane: List[str] = []
    obs_cell_id: List[str] = []
    cell_counter = 0

    # Lane roles: L0=F (HVG selection), L1=Q (predictor training), L2=D (discovery), L3=R (reference)
    lanes = ["L0_F", "L1_Q", "L2_D", "L3_R"]
    # Add 120 NT control cells per lane (480 total NT cells, strictly isolated by lane)
    for ln in lanes:
        n_ctrl = 120
        ctrl_x = base_expr[None, :] + rng.normal(0.0, 0.9, size=(n_ctrl, n_genes_raw)).astype(np.float32)
        X_blocks.append(ctrl_x)
        obs_gene.extend(["non-targeting"] * n_ctrl)
        obs_lane.extend([ln] * n_ctrl)
        obs_cell_id.extend([f"CELL_{cell_counter + j:06d}" for j in range(n_ctrl)])
        cell_counter += n_ctrl

    # Add perturbed cells across L1_Q (training), L2_D (discovery with realistic CEGv2 skew), and L3_R (ref)
    for idx, pname in enumerate(all_test_targets):
        is_ess = pname in ceg_targets
        # Discovery counts mimic RPE1 essentiality skew:
        #   - Essential genes (15): 3 have n=6 (<12), 5 have n=16 (12<=n<24), 4 have n=28, 3 have n=48
        #     => at b=32: CEG retention = 3/15 (20% < 70%); at b=16: CEG retention = 12/15 (80% >= 70%)!
        #   - Non-essential common targets (35): 30 have n=52 (>=32), 5 have n=20
        #     => overall retention at b=32: 33/50 = 66% (<70%), at b=24: 37/50 = 74% (>=70% overall,
        #        but CEG only 7/15 = 46.7% < 70%!), at b=16: 47/50 = 94% overall & 12/15 = 80% CEG!
        #   So b*_overall = 24 while b*_joint_ceg_guard = 16!
        if idx < 3:
            n_d = 6
        elif idx < 8:
            n_d = 16
        elif idx < 12:
            n_d = 28
        elif idx < 15:
            n_d = 48
        elif idx < 20:
            n_d = 20
        elif idx < 50:
            n_d = 52
        else:
            n_d = 40  # missing-prediction targets still present in raw matrix!

        lane_counts = [("L1_Q", 24), ("L2_D", n_d), ("L3_R", 48)]
        for ln, n_c in lane_counts:
            mu = base_expr + true_shift[idx]
            cells = mu[None, :] + rng.normal(0.0, 0.9, size=(n_c, n_genes_raw)).astype(np.float32)
            X_blocks.append(cells)
            obs_gene.extend([pname] * n_c)
            obs_lane.extend([ln] * n_c)
            obs_cell_id.extend([f"CELL_{cell_counter + j:06d}" for j in range(n_c)])
            cell_counter += n_c

    X_all = np.vstack(X_blocks)
    var_names = [f"GENE_{g:03d}" for g in range(n_genes_raw)]
    obs_dict = {
        "cell_id": np.asarray(obs_cell_id, dtype=str),
        "gene": np.asarray(obs_gene, dtype=str),
        "gem_group": np.asarray(obs_lane, dtype=str),
    }

    try:
        import importlib.metadata
        import anndata as ad
        import pandas as pd

        adata = ad.AnnData(
            X=X_all,
            obs=pd.DataFrame(obs_dict).set_index("cell_id", drop=False),
            var=pd.DataFrame(index=var_names),
        )
        backend = f"anndata {importlib.metadata.version('anndata')}"
    except ImportError:
        adata = _MinimalAnnData(X=X_all, obs=obs_dict, var_names=var_names)
        backend = "minimal_numpy_anndata_fallback"

    manifest = {
        "M_test": m_test,
        "test_targets": all_test_targets,
        "missing_pred_targets": sorted(missing_pred_targets),
        "ceg_targets": sorted(ceg_targets),
    }
    return adata, backend, manifest


def run_tutorial(work_dir: Path, seed: int = 2027) -> Dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    adata, backend, manifest = _build_raw_perturbation_anndata(seed=seed)

    # Extract arrays uniformly whether `adata` is real `anndata.AnnData` or fallback
    X = np.asarray(adata.X, dtype=np.float64)
    cell_ids = np.asarray(adata.obs["cell_id"], dtype=str)
    genes = np.asarray(adata.obs["gene"], dtype=str)
    lanes = np.asarray(adata.obs["gem_group"], dtype=str)

    # =========================================================================
    # STAGE 1: Strict Disjoint F / Q / D / R Partitioning & 0%-Overlap Guard
    # =========================================================================
    idx_F = np.where(lanes == "L0_F")[0]
    idx_Q = np.where(lanes == "L1_Q")[0]
    idx_D = np.where(lanes == "L2_D")[0]
    idx_R = np.where(lanes == "L3_R")[0]

    sets_cid = {
        "F": set(cell_ids[idx_F].tolist()),
        "Q": set(cell_ids[idx_Q].tolist()),
        "D": set(cell_ids[idx_D].tolist()),
        "R": set(cell_ids[idx_R].tolist()),
    }
    for a in ["F", "Q", "D", "R"]:
        for b in ["F", "Q", "D", "R"]:
            if a < b:
                assert len(sets_cid[a] & sets_cid[b]) == 0, f"Cell overlap between {a} and {b}!"

    # Select top-40 HVGs strictly on F-lane controls (0% leakage into D/R)
    f_ctrl = X[idx_F[genes[idx_F] == "non-targeting"]]
    hvg_idx = np.argsort(-f_ctrl.var(axis=0))[:40]

    # Disjoint lane-specific control means for Q, D, and R
    ctrl_Q_mean = X[idx_Q[genes[idx_Q] == "non-targeting"]][:, hvg_idx].mean(axis=0)
    ctrl_D_mean = X[idx_D[genes[idx_D] == "non-targeting"]][:, hvg_idx].mean(axis=0)
    ctrl_R_mean = X[idx_R[genes[idx_R] == "non-targeting"]][:, hvg_idx].mean(axis=0)

    # =========================================================================
    # STAGE 1b: Pre-Filtering Target Audit Ledger & NPZ Packaging
    # =========================================================================
    rng_pred = np.random.default_rng(seed + 11)
    test_targets = manifest["test_targets"]
    missing_set = set(manifest["missing_pred_targets"])
    ceg_set = set(manifest["ceg_targets"])

    # Freeze predictions on Q-lane (disjoint from D and R); Model_B omits 10 targets
    model_preds_raw: Dict[str, Dict[str, np.ndarray]] = {
        "Model_Strong": {},
        "Model_Moderate": {},
        "Constant_Control": {},
    }
    for pname in test_targets:
        q_cells = X[idx_Q[genes[idx_Q] == pname]][:, hvg_idx]
        q_delta = q_cells.mean(axis=0) - ctrl_Q_mean
        model_preds_raw["Model_Strong"][pname] = q_delta + rng_pred.normal(0.0, 0.10, size=40)
        if pname not in missing_set:
            model_preds_raw["Model_Moderate"][pname] = 0.65 * q_delta + rng_pred.normal(0.0, 0.22, size=40)
        model_preds_raw["Constant_Control"][pname] = np.zeros(40, dtype=np.float64)

    # Record explicit pre-intersection exclusion reasons BEFORE any gallery count filtering
    common_targets: List[str] = []
    excluded_missing_pred: List[str] = []
    for pname in test_targets:
        if all(pname in model_preds_raw[m] for m in model_preds_raw):
            common_targets.append(pname)
        else:
            excluded_missing_pred.append(pname)

    m_test = len(test_targets)
    m_all = len(common_targets)
    assert m_test == 60 and m_all == 50 and len(excluded_missing_pred) == 10

    # Build Discovery gallery pools and Disjoint Reference centroids on common_targets (M_all = 50)
    npz_payload: Dict[str, object] = {
        "M_total": np.int64(m_all),
        "M_test_total": np.int64(m_test),
        "target_names": np.asarray(common_targets, dtype=str),
    }
    d_counts = []
    ref_centroids = np.zeros((m_all, 40), dtype=np.float32)
    for u, pname in enumerate(common_targets):
        d_cells = (X[idx_D[genes[idx_D] == pname]][:, hvg_idx] - ctrl_D_mean).astype(np.float32)
        r_cells = (X[idx_R[genes[idx_R] == pname]][:, hvg_idx] - ctrl_R_mean).astype(np.float32)
        npz_payload[f"gallery_{u}"] = d_cells
        d_counts.append(int(d_cells.shape[0]))
        ref_centroids[u] = r_cells.mean(axis=0)

    for mname in model_preds_raw:
        npz_payload[f"query_{mname}"] = np.vstack(
            [model_preds_raw[mname][p] for p in common_targets]
        ).astype(np.float32)

    npz_path = work_dir / "tutorial_gallery.npz"
    ceg_path = work_dir / "tutorial_cegv2.txt"
    out_json_path = work_dir / "tutorial_stage5_out.json"
    np.savez(npz_path, **npz_payload)
    ceg_path.write_text("\n".join(sorted(ceg_set)) + "\n", encoding="utf-8")

    # =========================================================================
    # STAGE 2-5: Real CLI Subprocess Execution (Scored --budget 12 + Stage 5)
    # =========================================================================
    cmd_main = [
        sys.executable, str(CLI_PATH),
        "--mode", "centroid",
        "--input-npz", str(npz_path),
        "--budget", "12",
        "--k-mc", "20",
        "--metric", "sq_l2",
        "--ceg-file", str(ceg_path),
        "--budget-grid", "8,12,16,24,32,48",
        "--stage5-report",
        "--seed", "42",
        "--output", str(out_json_path),
    ]
    proc_main = subprocess.run(cmd_main, capture_output=True, text=True, check=True)
    res_main = json.loads(proc_main.stdout)
    s5 = res_main["stage5_eligibility_and_manski_report"]

    # Verify key protocol invariants:
    #   (a) Constant_Control == 0.500000 exactly
    assert abs(res_main["models"]["Constant_Control"]["bs_debiased_macro"] - 0.5) < 1e-12
    #   (b) Pre-filtering denominators preserved: M_all = 50, M_denominator_manski = M_test = 60
    assert s5["M_all"] == 50 and s5["M_denominator_manski"] == 60
    #   (c) Scored budget (12) explicitly distinguished from recommended b*_overall (24) & b*_joint (16)
    assert s5["scored_budget_b"] == 12
    assert s5["selected_b_star_overall_only"] == 24
    assert s5["selected_b_star_joint_ceg_guard"] == 16
    assert s5["selected_b_star_dual_gallery_2b_overall"] == 12
    assert s5["ceg_guard_status"] == "applied"
    assert s5["cegv2_essentiality_skew"]["n_ceg"] == 15
    assert s5["manski_status"] == "computed"
    assert "manski_breakdown_at_budget" in s5
    assert s5["manski_breakdown_at_budget"]["budget_b"] == 12
    #   (d) Top-level top2_manski_diagnostic and Stage-5 single-gallery Manski agree bit-for-bit on M_test=60
    t2m = res_main["top2_manski_diagnostic"]
    s5m = s5["manski_breakdown_at_budget"]["single_gallery_n_ge_b"]
    assert t2m["M_denominator"] == 60 and t2m["p_elig"] == s5m["p_obs"]
    assert t2m["delta_crit_mag"] == s5m["delta_crit_mag"]
    assert t2m["delta_crit_shift"] == s5m["delta_crit_shift"]
    assert t2m["p_pair"] == s5m["p_pair"]
    row_b12 = next(r for r in s5["budget_grid_funnel"] if r["b"] == 12)
    assert "ret_ge_b_of_M_test_pct" in row_b12 and "ordered_pair_cov_ge_b_of_M_all_pct" in row_b12

    # =========================================================================
    # EDGE-CASE SAFEGUARDS CHECKLIST (all run via real CLI subprocesses)
    # =========================================================================
    # Edge Case 1: Missing CEG file -> clean fallback & warning
    proc_no_ceg = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "centroid", "--input-npz", str(npz_path),
            "--budget", "12", "--k-mc", "5", "--stage5-report", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    out_no_ceg = json.loads(proc_no_ceg.stdout)
    assert out_no_ceg["stage5_eligibility_and_manski_report"]["ceg_guard_status"] == "skipped_no_ceg_supplied"
    assert len(out_no_ceg["stage5_eligibility_and_manski_report"]["warnings"]) >= 1

    # Edge Case 2: Zero-match CEG file -> clean fallback & warning
    empty_ceg_path = work_dir / "empty_ceg.txt"
    empty_ceg_path.write_text("NONEXISTENT_GENE_1\nNONEXISTENT_GENE_2\n", encoding="utf-8")
    proc_zero_ceg = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "centroid", "--input-npz", str(npz_path),
            "--budget", "12", "--k-mc", "5", "--ceg-file", str(empty_ceg_path), "--stage5-report", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    out_zero_ceg = json.loads(proc_zero_ceg.stdout)
    assert out_zero_ceg["stage5_eligibility_and_manski_report"]["ceg_guard_status"] == "skipped_zero_ceg_matches"

    # Edge Case 3: Unscorable / empty eligible target set (budget=9999 > max n_u) -> clean explicit error
    proc_empty = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "centroid", "--input-npz", str(npz_path),
            "--budget", "9999", "--k-mc", "5", "--seed", "42",
        ],
        capture_output=True, text=True,
    )
    assert proc_empty.returncode != 0 and "Fewer than 2 eligible perturbations" in proc_empty.stderr

    # Edge Case 4: k_mc = 1 -> v_alg explicitly null + undefined_requires_k_mc_ge_2
    proc_k1 = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "centroid", "--input-npz", str(npz_path),
            "--budget", "12", "--k-mc", "1", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    out_k1 = json.loads(proc_k1.stdout)
    m_k1 = out_k1["models"]["Model_Strong"]
    assert m_k1["bs_plugin_v_alg"] is None and m_k1["bs_debiased_v_alg"] is None
    assert m_k1["v_alg_status"] == "undefined_requires_k_mc_ge_2"

    # Edge Case 5: Cloud Sinkhorn dual-residual convergence diagnostic (both converged & tight-blur warning)
    proc_sk_ok = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "cloud", "--demo",
            "--budget", "8", "--query-budget", "16", "--k-mc", "2",
            "--sinkhorn-blur", "4.0", "--sinkhorn-iters", "100", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    sk_ok = json.loads(proc_sk_ok.stdout)["entropic_sinkhorn"]
    assert sk_ok["converged_tol_1e4"] is True and "convergence_warning" not in sk_ok

    proc_sk_warn = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "cloud", "--demo",
            "--budget", "8", "--query-budget", "16", "--k-mc", "2",
            "--sinkhorn-blur", "1.0", "--sinkhorn-iters", "100", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    sk_warn = json.loads(proc_sk_warn.stdout)["entropic_sinkhorn"]
    assert sk_warn["converged_tol_1e4"] is False and "convergence_warning" in sk_warn

    # Edge Case 6: Single-model --stage5-report emits explicit manski_status (never silently omits)
    single_npz = work_dir / "tutorial_single_model.npz"
    single_payload = {k: v for k, v in npz_payload.items() if not k.startswith("query_")}
    single_payload["query_Model_Strong"] = npz_payload["query_Model_Strong"]
    np.savez(single_npz, **single_payload)
    proc_single = subprocess.run(
        [
            sys.executable, str(CLI_PATH), "--mode", "centroid", "--input-npz", str(single_npz),
            "--budget", "12", "--k-mc", "5", "--stage5-report", "--seed", "42",
        ],
        capture_output=True, text=True, check=True,
    )
    out_single = json.loads(proc_single.stdout)
    assert out_single["top2_manski_status"] == "skipped_requires_at_least_2_models"
    assert out_single["stage5_eligibility_and_manski_report"]["manski_status"] == "skipped_requires_at_least_2_models"

    # Edge Case 7: Non-centroid --stage5-report emits explicit stage5_eligibility_summary (never silent)
    non_centroid_stage5 = {}
    for m_other, extra in [
        ("cloud", ["--budget", "8", "--query-budget", "16", "--k-mc", "2"]),
        ("donor", ["--n-donors", "3", "--cells-per-donor", "6", "--k-mc", "2"]),
        ("deg", ["--k-fold", "4", "--top-k-genes", "10"]),
    ]:
        p_o = subprocess.run(
            [sys.executable, str(CLI_PATH), "--mode", m_other, "--demo", "--stage5-report", "--seed", "42", *extra],
            capture_output=True, text=True, check=True,
        )
        o_res = json.loads(p_o.stdout)
        assert "stage5_eligibility_summary" in o_res
        non_centroid_stage5[m_other] = o_res["stage5_eligibility_summary"]["mode_scope"]

    summary = {
        "tutorial_status": "PASS",
        "anndata_backend": backend,
        "stage1_disjoint_split_cell_counts": {k: len(v) for k, v in sets_cid.items()},
        "stage1_cross_block_cell_overlap": 0,
        "pre_filter_ledger": {
            "M_test": m_test,
            "M_excluded_missing_model_pred": len(excluded_missing_pred),
            "M_all_common_models": m_all,
            "M_elig_ge_12": res_main["eligibility"]["M_elig_ge_b"],
            "M_elig_ge_24_disjoint": res_main["eligibility"]["M_elig_ge_2b_disjoint"],
        },
        "scored_vs_recommended_budgets": {
            "scored_budget_b": s5["scored_budget_b"],
            "selected_b_star_overall_only": s5["selected_b_star_overall_only"],
            "selected_b_star_joint_ceg_guard": s5["selected_b_star_joint_ceg_guard"],
        },
        "leaderboard_order": res_main["leaderboard_order"],
        "constant_control_bs_debiased": res_main["models"]["Constant_Control"]["bs_debiased_macro"],
        "manski_at_scored_b12_mtest60": s5["manski_breakdown_at_budget"],
        "edge_case_checks": {
            "missing_ceg_status": out_no_ceg["stage5_eligibility_and_manski_report"]["ceg_guard_status"],
            "zero_match_ceg_status": out_zero_ceg["stage5_eligibility_and_manski_report"]["ceg_guard_status"],
            "empty_eligible_set_returncode": proc_empty.returncode,
            "k_mc_1_v_alg_status": m_k1["v_alg_status"],
            "k_mc_1_v_alg_value": m_k1["bs_debiased_v_alg"],
            "cloud_sinkhorn_converged_max_dual_residual": sk_ok["max_dual_residual"],
            "cloud_sinkhorn_tight_blur_warning_triggered": bool("convergence_warning" in sk_warn),
            "top2_vs_stage5_manski_denominator_parity": bool(t2m["M_denominator"] == 60 and t2m["delta_crit_mag"] == s5m["delta_crit_mag"]),
            "single_model_stage5_manski_status": out_single["stage5_eligibility_and_manski_report"]["manski_status"],
            "non_centroid_stage5_scopes": non_centroid_stage5,
        },
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description="End-to-End Raw/AnnData -> NPZ -> Stage-5 BS-Eval Tutorial")
    ap.add_argument("--work-dir", type=str, default=None, help="Optional directory to write tutorial NPZ/JSON files")
    ap.add_argument("--keep-files", action="store_true", help="Keep generated NPZ/CEG/JSON artifacts in --work-dir")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if args.work_dir:
        res = run_tutorial(Path(args.work_dir), seed=args.seed)
    else:
        with tempfile.TemporaryDirectory() as td:
            res = run_tutorial(Path(td), seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
