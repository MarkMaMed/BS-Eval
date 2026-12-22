# BS-Eval

How much does a model's rank depend on the number of cells measured for each perturbation? BS-Eval scores predictions at a common cell count. You can then compare those scores with the ranking you get from all available cells.

This repository accompanies *BS-Eval: A Cell-Budget-Standardized Evaluation Protocol and Statistical Audit for Virtual Cell Perturbation Leaderboards* by Ziang Ma and Kunpeng Liu.

## Check Table 3C

Run these commands with Python 3.12. The first check uses only the standard library.

```sh
git clone https://github.com/MarkMaMed/BS-Eval.git
cd BS-Eval/reproducibility
python check_results.py
```

The script verifies the SHA-256 hashes of 29 saved result files. It then compares [70 values from Table 3C](reproducibility/table3c.csv) with the [experiment output](reproducibility/frozen_results/tcbb_r6_bio_and_audits.json), allowing for rounding in each column.

Two rows show why we report the allocation gap and rank reversals separately. Across the 12 directed comparisons in this panel, BS-Debiased reduced the mean absolute gap from 81.41 to 0.48 percentage points. Mean reversals rose from 0.608 to 0.650. A smaller gap can still leave the ranking farther from the reference.

## Run a small example

From the same directory, install NumPy and SciPy in a fresh Python environment.

```sh
python -m pip install -r requirements-cli.txt
python bseval_cli.py --mode centroid --demo --budget 12 --k-mc 20 --metric sq_l2 --seed 42 --stage5-report --output audit.json
```

The example generates 60 targets. In `audit.json`, look under `eligibility`. There are 56 targets with at least 12 cells, and 30 with enough cells for two disjoint samples of 12. The constant predictor provides a check on the scoring rule. Its `bs_debiased_macro` score should be 0.5.

For cell clouds, matched donors, differential expression and your own input files, see the [input guide](reproducibility/README.md).

## Reproduce the checks and figures

Run the commands below from `reproducibility/`. They use synthetic examples and saved results. A CPU is sufficient.

```sh
python -m pip install -r requirements-experiments.txt
python test_invariances.py
python verify_math_identities_v3.py
python run_e2e_anndata_tutorial.py
python generate_figs_1_4.py
python generate_figs_2_3_S1.py
```

The two figure scripts write Figures 1–4 to `paper_source/figures/` and Figure S1 to `supplement_source/figures/`, relative to the repository root.

The [reproduction notes](reproducibility/README.md#checking-the-manuscript) explain how to run the full manuscript checks with the source files supplied for review. Running the original benchmarks also requires the study datasets, model predictions and split definitions. Those inputs remain with their original providers.

[MIT license](LICENSE)
