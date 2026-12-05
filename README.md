# Universal Approximation by Shallow Networks

Shared experiment code lives in `src/`. The four experiment notebooks use that code to compare two parameter settings for each target family. Copy `notebooks/blueprint.ipynb` when you want to run a different target or parameter setting.

## Experiment notebooks

- `notebooks/affine_experiments.ipynb` compares the constant function 2 with 2x + 1.
- `notebooks/exponential_experiments.ipynb` compares exp(x) with exp(5x).
- `notebooks/polynomial_experiments.ipynb` compares x cubed minus x with 2x squared minus 1.
- `notebooks/sinusoidal_experiments.ipynb` compares sin(pi x) with sin(8 pi x).

Each run is identified by its run name. The notebooks display the tables and plots inline and save a per-width summary table, per-seed results, minimum-width table, and figures under `results/<run_name>/`.

## Setup

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

## Shared protocol

- Generate 1,000 equally spaced training points and 10,000 equally spaced test points on `[-1, 1]`.
- Train one-hidden-layer logistic-sigmoid networks with BFGS to minimize training MSE.
- Test widths 1, 2, 4, 8, 16, 32, 64, 128, 256, and 512, with 10 initializations per width using seeds 21 through 30.
- The network has no final output bias, so it has 3N trainable parameters at width N.
- Initialize the input weights, hidden biases, and output weights independently from a normal distribution with mean 0 and standard deviation 1.
- Allow up to 5,000 BFGS iterations per initialization, with a gradient tolerance of `1e-8`. This tolerance is for the gradient, not the MSE.
- At each width, select the initialization with the lowest final training MSE. Report its maximum absolute test error, alongside the median, minimum, and maximum test errors across all seeds and the optimizer success rate. The selected initialization is chosen using training MSE, not test error.
- The minimum-width table reports the first tested width whose selected fit has test maximum error below each chosen epsilon.
- The exponential target is defined as amplitude times exp(rate times x plus offset); the offset is inside the exponent.

## Plots

The experiment notebooks save the maximum test error by width on log-log axes, predictions versus target for each width, signed residuals, and training MSE by BFGS iteration. A single-width prediction plot uses a red curve; multi-width plots use distinct categorical colors and a legend. The training-MSE plot uses a logarithmic iteration axis and omits the initial value at iteration zero.

## Source files

- `functions.py` defines the affine, polynomial, sinusoidal, and exponential targets.
- `model.py` defines the shallow network and prediction helpers.
- `training.py` trains one model for each initialization seed.
- `experiment.py` generates data, evaluates every width and seed, and searches for minimum width.
- `plots.py` contains the experiment visualizations.
