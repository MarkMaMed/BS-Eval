"""Compare the printed values in Table 3C with the saved experiment output."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "frozen_results"
METHODS = {
    "Raw": "raw",
    "Raw-Deb": "raw_debiased",
    "OS12-Deb": "os12_debiased",
    "BS-PlugIn": "bs_plugin",
    "BS-Debiased": "bs_debiased",
    "EmpBayes": "emp_bayes",
    "EB-Diag": "emp_bayes_diag",
}


def verify_results():
    manifest = json.loads((HERE / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    entries = {item["path"]: item for item in manifest["files"]
               if item["path"].startswith("reproducibility/frozen_results/")}
    if len(entries) != 29:
        raise SystemExit("Expected 29 result files in the manifest.")
    for name, item in entries.items():
        path = HERE.parent / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(f"Missing or changed result file: {name}")
    print(f"Verified {len(entries)} result files (SHA-256).")


def check_panel():
    data = json.loads((RESULTS / "tcbb_r6_bio_and_audits.json").read_text(encoding="utf-8"))
    panel = data["part1_external_bio_leaderboards"]
    op3 = panel["op3_donor_disjoint"]["agg_6units"]["ref36_plug"]
    sriv = panel["srivatsan20_rep_disjoint"]["agg_6units"]["ref36_plug"]
    both = panel["combined_12_bio_units"]["ref36_plug"]
    with (HERE / "table3c.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["method"] for row in rows] != list(METHODS):
        raise SystemExit("Check the method labels and row order in table3c.csv.")
    checked = 0
    errors = []
    for row in rows:
        label = row["method"]
        key = METHODS[label]
        a, b, c = op3[key], sriv[key], both[key]
        values = {
            "op3_gap_pp": a["dalloc_act6_signed_pp"],
            "sriv20_gap_pp": b["dalloc_act6_signed_pp"],
            "combined_abs_gap_pp": c["dalloc_act6_abs_pp"],
            "tau_b": c["tau_mean_score"],
            "reversals": c["rev_mean"],
            "top1_rep": c["top1_rep"],
            "top1_mean": c["top1_mean_score"],
            "op3_mse": a["all_model_mse"],
            "sriv20_mse": b["all_model_mse"],
            "combined_mse": c["all_model_mse"],
        }
        for column, measured in values.items():
            printed = row[column]
            decimals = len(printed.partition(".")[2])
            tolerance = 0.5 * 10 ** (-decimals) + 1e-12
            if not math.isclose(measured, float(printed), rel_tol=0, abs_tol=tolerance):
                errors.append(f"{label} {column}: printed {printed}, saved {measured}")
            checked += 1
        print(f"{label:12}  |gap| = {values['combined_abs_gap_pp']:5.2f} pp"
              f"    reversals = {values['reversals']:.3f}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Table 3C: {checked} values agree at the reported precision.")


if __name__ == "__main__":
    verify_results()
    check_panel()
