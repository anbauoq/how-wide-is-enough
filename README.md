# Universal Approximation by Shallow Networks

This project studies how well neural networks approximate ten one-dimensional functions on `[-1, 1]`. Inspired by the universal approximation theorem, it examines how approximation error changes with network width, depth, and the choice of optimiser.

For the maths, experiment details, and results, see our technical report, *Universal Approximation by Shallow Networks*.

## Experiments

- **Width** — Train shallow sigmoid networks at widths from 1 to 512 and measure the maximum absolute error on a test grid.
- **Depth** — Compare deeper sigmoid and ReLU networks with a shallow sigmoid baseline at a similar parameter count.
- **Optimisation** — Compare BFGS and Adam at width 16 using matched initial weights.

## Reproduce the results

The studies run on **CPU**. Install the dependencies and run the scripts from the repository root.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_width_study.py
python3 scripts/run_depth_study.py
python3 scripts/run_adam_study.py
```

The scripts save numerical results in `results/tables/` and fitted values for the width and depth studies in `results/predictions/`.

Open the notebooks in Jupyter and run them in order.

1. `01_width_results.ipynb` generates the width-study figures.
2. `02_depth_results.ipynb` generates the depth-study fitted curves.
3. `03_adam_study.ipynb` generates the optimiser comparison tables.

The notebooks use the saved results. Figures are exported as PDFs to `results/figures/`, and the optimiser tables are saved as CSVs in `results/tables/`.
