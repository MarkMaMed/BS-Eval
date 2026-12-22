# Inputs and reproduction notes

Run commands from this directory. Use Python 3.12. The [first example](../README.md#run-a-small-example) covers the centroid score and the meaning of the cell budget.

## Try the other scores

The four CLI modes share the dependencies in [requirements-cli.txt](requirements-cli.txt). The examples below generate their own inputs.

```sh
python bseval_cli.py --mode cloud --demo --query-budget 24 --budget 12 --k-mc 10 --seed 42
python bseval_cli.py --mode donor --demo --n-donors 3 --cells-per-donor 6 --k-mc 10 --seed 42
python bseval_cli.py --mode deg --demo --k-fold 4 --top-k-genes 20 --seed 42
```

Use `python bseval_cli.py --help` for the full option list. With a single Monte Carlo draw, the program reports the estimated variance across draws as `null`.

## Supply an NPZ file

Use `--input-npz path/to/file.npz` in place of `--demo`. Supply `M_total` as an integer scalar in every file. It counts targets. In the examples below, `M` denotes this count and `d` is the number of features. All indices start at zero. Keep target and feature order consistent across arrays. Store each pool as a separate numeric array so that NumPy can load the file with pickling disabled.

| Mode | Required arrays in addition to `M_total` |
| --- | --- |
| `centroid` | One `gallery_{u}` matrix of shape `(n_u, d)` per target and a `query_{model}` matrix of shape `(M, d)` per model. |
| `cloud` | A pair of matrices, `query_{u}` and `gallery_{u}`, per target. Each row represents one cell. You may also supply a scalar `gamma_oos` for the RBF kernel. |
| `donor` | Integer `r_donors`, a pool `donor_pool_{u}_{c}` for every target and donor, and a `query_{model}` matrix of shape `(M, d)` per model. Use the same donor order across targets. |
| `deg` | Integer `K_fold`, predictions `pred_deltas` of shape `(M, d)`, control pools `ctrl_disc` and `ctrl_fold_{k}`, and target pools `disc_{t}` and `score_{t}_{k}` for each target and fold. |

For example, the first two gallery keys are `gallery_0` and `gallery_1`. A model named Ridge has the key `query_Ridge`.

### Inspect a working input file

Install [requirements.txt](requirements.txt) for the AnnData tutorial. The tutorial generates a small dataset and keeps track of which cells it uses at each step.

```sh
python -m pip install -r requirements.txt
python run_e2e_anndata_tutorial.py --work-dir tutorial-output --keep-files
python bseval_cli.py --mode centroid --input-npz tutorial-output/tutorial_gallery.npz --budget 12 --k-mc 20 --stage5-report --seed 42 --output tutorial-output/rescored.json
```

The tutorial starts with 60 targets. Ten lack a prediction from at least one model. Of the 50 remaining targets, 47 meet the 12-cell budget and 37 have at least 24 cells. The report keeps these denominators separate. Use `M_test_total` to retain the original test count when you supply a filtered dataset. The scored budget stays at 12 even if the report recommends a different budget.

## Checking the manuscript

[check_results.py](check_results.py) compares the printed numbers in Table 3C with the saved JSON. The CSV retains the decimal places in the Word table. The combined absolute gap and mean reversals come from `combined_12_bio_units.ref36_plug` within `part1_external_bio_leaderboards`. The six OP3 donor permutations and six Srivatsan20 replicate comparisons reuse cohorts.

The full checker reads the LaTeX source and bibliographies supplied separately in the review package. If you have that package, copy these four files into the indicated locations relative to the repository root. Leave the repository's `reproducibility/` directory in place.

```text
paper_source/main.tex
paper_source/references.bib
supplement_source/supplement.tex
supplement_source/references.bib
```

With the dependencies in `requirements.txt` installed, run `python verify_bib_tables_and_claims.py`. This checks table entries, selected manuscript statements and CLI behavior. The matching source bundle produced 3,324 passing assertions. No LaTeX installation is needed.

## Experiments and figures

The scripts retain their study filenames so that you can trace each output to its driver. Install [requirements-experiments.txt](requirements-experiments.txt) for the benchmark imports and plots.

| Question | Starting point |
| --- | --- |
| How are retrieval scores calculated? | [bs_eval_common.py](bs_eval_common.py) and [bs_eval_methods.py](bs_eval_methods.py) |
| How did the genetic leaderboard change? | [run_tcbb_factorial_upgrade.py](run_tcbb_factorial_upgrade.py) and [tcbb_trackc.json](frozen_results/tcbb_trackc.json) |
| How were the external comparisons in Table 3C computed? | [run_tcbb_r6_bio_and_audits.py](run_tcbb_r6_bio_and_audits.py) |
| How sensitive were the cloud scores to numerical precision? | [run_r16_sinkhorn_precision_audit.py](run_r16_sinkhorn_precision_audit.py) and [its output](frozen_results/r16_sinkhorn_precision_audit.json) |
| What changed when the discovery and scoring pools had matched sizes? | [run_r15_deg_matched_ablation.py](run_r15_deg_matched_ablation.py) |

The [saved outputs](frozen_results/) support the figure scripts and the numerical checks. To rerun a benchmark from raw data, consult the dataset ledger in the supplementary material for the accessions and split definitions. Several drivers also read precomputed predictions, feature alignments or a training manifest. Some runs require a GPU.

The main drivers look under `./data` by default. Set `BS_EVAL_DATA_ROOT` to change the base directory. The individual overrides are `BS_EVAL_RAW_DIR`, `BS_EVAL_PB_DIR`, `BS_EVAL_STATE_DIR`, `BS_EVAL_PRED_DIR` and `BS_EVAL_TOML_DIR`. For external cohorts and alignment files, set `BS_EVAL_SCPERTURB_DIR` and `BS_EVAL_ALIGN_PATH` explicitly. The three `reb7_*.py` modules are included here so the cloud drivers can import them locally.

The graphical abstract has a separate renderer. It uses Pillow and Playwright with Chromium, plus `pdftops` for EPS output. The scripts for Figures 1–4 and S1 use Matplotlib.

[BUNDLE_MANIFEST.json](BUNDLE_MANIFEST.json) lists the byte count and SHA-256 digest of each published file except the manifest itself. Paths start at the repository root.
