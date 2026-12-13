# How Wide Is Enough?

This project studies how network width and depth affect the approximation of one-dimensional target functions. It also compares Adam and BFGS at width 16.

## Setup

Use Python 3 and install the project dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Run the experiments

From the repository root:

```bash
python3 -u scripts/run_width_study.py
python3 -u scripts/run_depth_study.py
python3 -u scripts/run_adam_study.py
```

Each script runs independently with fixed target functions, grids, seeds, and optimiser settings. The scripts write summaries and per-seed metrics to `results/tables/`. The width and depth scripts also save the test grid, actual values, and predictions for each model selected by training MSE in `results/predictions/`. The Adam script saves the loss histories.

All three scripts accept `--output-dir` to keep a fresh run separate. Use the same directory for all studies when preparing one set of report results.

## Generate the figures and tables

Run the notebooks in Jupyter. They use the saved results from the three scripts.

- `01_width_results.ipynb` displays the width comparisons and galleries. It exports a PDF for every target and width to `results/figures/width/predictions/`.
- `02_depth_results.ipynb` displays the depth comparisons and galleries. It exports individual fits, including the width-64 sigmoid baselines, to `results/figures/depth/predictions/`.
- `03_adam_study.ipynb` displays the report's three Adam tables and saves them as CSVs in `results/tables/`. The comparison uses the width-16 BFGS runs from the width study.

The displayed figures also save as PDFs. Generate the Blancmange zoom separately with `python3 scripts/plot_blancmange_zoom.py`.

The notebooks read `results/` by default. To open another run, set `RESULTS_DIR` to its absolute path before launching Jupyter:

```bash
RESULTS_DIR="$PWD/results/overnight" python3 -m notebook
```
