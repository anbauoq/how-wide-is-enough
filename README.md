# Universal Approximation by Shallow Networks

Shared experiment code lives in `src/`. Each person should copy `notebooks/blueprint.ipynb` to a new notebook for their target and parameter setting, then run the experiment in that copy.

## Workflow

1. Copy `notebooks/blueprint.ipynb` to a new notebook, for example `notebooks/exponential_amp1_rate1_offset0.ipynb`.
2. At the start of the copied notebook, set a unique `run_name`, choose one target function, and enter its parameter values. Use a different notebook and run name for each parameter setting.
3. Run the notebook cells in order. Tables and figures are saved under `results/<run_name>/` with filenames prefixed by the run name.

Example run names include `exponential_amp1_rate1_offset0` and `sinusoidal_amp2_frequency3_offset1`.

## Setup

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

## Shared protocol

- Generate 1,000 equally spaced training points and 10,000 equally spaced test points on `[-1, 1]`.
- Train one-hidden-layer logistic-sigmoid networks with BFGS to minimize training MSE.
- Use widths 1, 2, 4, 8, 16, 32, 64, 128, and 256, with 10 random initializations per width. Report the mean and standard deviation of the test maximum error across initializations; do not select the best initialization. The prediction and residual figures show the first seed as a representative fit.
- Use a BFGS gradient-norm tolerance of `1e-12` and a maximum of 1,500 iterations per initialization. The tolerance applies to the gradient, not to MSE.
- Measure maximum absolute error on the test points. The notebook also reports the smallest tested width meeting each selected error tolerance.

## Source files

- `functions.py` defines the affine, polynomial, sinusoidal, and exponential targets.
- `model.py` defines the shallow network and prediction helpers.
- `training.py` trains networks across random initializations.
- `experiment.py` generates data, evaluates test error, and provides a minimum-width search.
- `plots.py` contains the experiment visualizations.
