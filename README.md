# How Wide Is Enough?

This project studies how network width and depth affect the approximation of one-dimensional target functions. It also includes an independent study of training with Adam.

## Setup

Use Python 3 and install the project dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Run the experiments

From the project root, generate the saved result tables with:

```bash
python3 scripts/run_width_study.py
python3 scripts/run_depth_study.py
python3 scripts/run_adam_study.py
```

The scripts write CSV files to `results/tables/`. The notebooks in `notebooks/` load those files, create plots, and save figures to `results/figures/`:

- `01_width_results.ipynb` presents the width study.
- `02_depth_results.ipynb` presents the depth and activation study.
- `03_adam_study.ipynb` presents Adam training results.

Run the experiment scripts before opening the corresponding notebooks. The scripts use fixed target definitions, data grids, and random seeds so the experiments can be reproduced.
