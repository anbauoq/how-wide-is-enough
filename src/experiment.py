"""Data generation and evaluation across network widths and seeds."""

import numpy as np
import pandas as pd

from .functions import (
    absolute,
    affine,
    blanc_manger,
    exponential,
    polynomial,
    sinusoidal,
)
from .model import predict
from .training import train_model


def generate_data(target, n_train=1000, n_test=10000,
                  low=-1.0, high=1.0, target_params=None):
    """Generate equally spaced training and test data for one target function.

    Args:
        target: One of the affine, exponential, polynomial, or sinusoidal functions.
        n_train: Positive integer number of training points.
        n_test: Positive integer number of test points.
        low: Lower endpoint of the input interval.
        high: Upper endpoint of the input interval.
        target_params: Optional dictionary of parameters for target.

    Returns:
        A dictionary with train and test entries. Each entry contains an
        input and target array, both with shape (number_of_points,).

    Example:
        data = generate_data(
            sinusoidal,
            target_params={"amplitude": 2.0, "frequency": 3.0, "offset": 1.0},
        )
    """
    allowed_targets = (
        affine, exponential, polynomial, sinusoidal, absolute, blanc_manger
    )
    if not any(target is function for function in allowed_targets):
        raise ValueError("target must be one of the supported target functions")

    if target_params is None:
        target_params = {}
    elif not isinstance(target_params, dict):
        raise TypeError("target_params must be a dictionary")

    counts = (n_train, n_test)
    if any(
        not isinstance(count, (int, np.integer))
        or isinstance(count, (bool, np.bool_))
        or count < 1
        for count in counts
    ):
        raise ValueError("n_train and n_test must be positive integers")
    if high <= low:
        raise ValueError("high must be greater than low")

    data = {}
    for name, count in (("train", n_train), ("test", n_test)):
        x = np.linspace(low, high, count)
        y = np.asarray(target(x, **target_params), dtype=float)
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError(
                "target must return finite values with the same shape as x"
            )
        data[name] = (x, y)

    return data


def evaluate_model(parameters, x_test, y_test, hidden_sizes=None,
                   activation="sigmoid"):
    """Calculate the largest absolute prediction error on test data.

    Args:
        parameters: Trained network parameters used by predict.
        x_test: Test input values.
        y_test: Correct target values for x_test.
        hidden_sizes: Hidden layer sizes of the network; None means one layer.

    Returns:
        The largest absolute prediction error as a float.
    """
    predictions = predict(
        parameters, x_test, activation=activation, hidden_sizes=hidden_sizes
    )
    y_test = np.asarray(y_test, dtype=float).ravel()
    if predictions.size == 0 or predictions.shape != y_test.shape:
        raise ValueError("predictions and y_test must have the same nonempty shape")
    if not np.isfinite(predictions).all():
        raise ValueError("predictions must contain only finite values")
    if not np.isfinite(y_test).all():
        raise ValueError("y_test must contain only finite values")
    return float(np.max(np.abs(predictions - y_test)))


def _seed_values(seeds):
    """Return a nonempty tuple of seeds for reuse across all widths."""
    try:
        values = tuple(seeds)
    except TypeError:
        raise ValueError("seeds must contain at least one seed") from None
    if not values:
        raise ValueError("seeds must contain at least one seed")
    return values


def _select_widths(widths):
    """Validate and return a nonempty sequence of unique positive widths."""
    try:
        values = tuple(widths)
    except TypeError:
        raise ValueError("widths must contain positive integers") from None
    if not values:
        raise ValueError("widths must contain at least one value")
    if any(
        not isinstance(width, (int, np.integer))
        or isinstance(width, (bool, np.bool_))
        or width < 1
        for width in values
    ):
        raise ValueError("widths must contain positive integers")
    values = tuple(int(width) for width in values)
    if len(set(values)) != len(values):
        raise ValueError("widths must not contain duplicates")
    return values


def _select_architectures(architectures):
    """Validate and return unique hidden-layer size tuples."""
    try:
        values = tuple(tuple(architecture) for architecture in architectures)
    except TypeError:
        raise ValueError(
            "architectures must contain tuples of positive integers"
        ) from None
    if not values:
        raise ValueError("architectures must contain at least one value")
    if any(
        not architecture
        or any(
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size < 1
            for size in architecture
        )
        for architecture in values
    ):
        raise ValueError(
            "architectures must contain tuples of positive integers"
        )
    values = tuple(
        tuple(int(size) for size in architecture) for architecture in values
    )
    if len(set(values)) != len(values):
        raise ValueError("architectures must not contain duplicates")
    return values


def evaluate_widths(
    x_train,
    y_train,
    x_test,
    y_test,
    widths,
    target_name="target",
    run_name="run",
    seeds=range(21, 31),
    max_iterations=5000,
    tolerance_grad=1e-8,
    activation="sigmoid",
    initialization="normal",
    record_diagnostics=False,
):
    """Train and evaluate every seed for each requested hidden-layer width.

    The reported test_max_error and fitted model at each width come from the
    initialization with the lowest training MSE. The returned seed-level
    table and summary columns also show the spread of test errors across all
    initializations and the optimizer success rate.

    Args:
        x_train: Training input values.
        y_train: Target values corresponding to x_train.
        x_test: Test input values.
        y_test: Target values corresponding to x_test.
        widths: Positive hidden-layer widths to evaluate.
        target_name: Descriptive name for the target function.
        run_name: Unique label for this parameter setting.
        seeds: Seeds used for random parameter initializations.
        max_iterations: Maximum BFGS iterations for each initialization.
        tolerance_grad: Gradient tolerance for BFGS stopping.
        activation: Hidden-layer activation function.
        initialization: Parameter initialization method passed to train_model.
        record_diagnostics: Record gradient and saturation histories when true.

    Returns:
        A tuple containing the per-width summary DataFrame, the per-seed
        results DataFrame, and a dictionary of selected fitted models keyed
        by width.
    """
    widths = _select_widths(widths)
    seeds = _seed_values(seeds)
    rows = []
    seed_rows = []
    fitted_models = {}

    for width in widths:
        fits = train_model(
            x_train, y_train, hidden_sizes=(width,), seeds=seeds,
            max_iterations=max_iterations, tolerance_grad=tolerance_grad,
            activation=activation, initialization=initialization,
            record_diagnostics=record_diagnostics,
        )
        test_errors = []
        for fit in fits:
            test_error = evaluate_model(
                fit["parameters"], x_test, y_test,
                hidden_sizes=(width,), activation=activation,
            )
            test_errors.append(test_error)
            seed_rows.append({
                "target": target_name,
                "run_name": run_name,
                "model": f"{activation} network",
                "activation": activation,
                "initialization": initialization,
                "width": width,
                "seed": fit["seed"],
                "train_mse": fit["final_train_mse"],
                "converged": fit["converged"],
                "gradient_norm": fit["gradient_norm"],
                "test_max_error": test_error,
            })

        best_index = min(
            range(len(fits)),
            key=lambda index: fits[index]["final_train_mse"],
        )
        best_fit = fits[best_index]
        fitted_models[width] = best_fit
        rows.append({
            "target": target_name,
            "run_name": run_name,
            "model": f"{activation} network",
            "activation": activation,
            "initialization": initialization,
            "width": width,
            "best_seed": best_fit["seed"],
            "train_mse": best_fit["final_train_mse"],
            "gradient_norm": best_fit["gradient_norm"],
            "test_max_error": test_errors[best_index],
            "test_max_error_median": float(np.median(test_errors)),
            "test_max_error_min": float(np.min(test_errors)),
            "test_max_error_max": float(np.max(test_errors)),
            "convergence_rate": float(
                np.mean([fit["converged"] for fit in fits])
            ),
        })

    return pd.DataFrame(rows), pd.DataFrame(seed_rows), fitted_models


def evaluate_depths(
    x_train,
    y_train,
    x_test,
    y_test,
    architectures,
    target_name="target",
    run_name="run",
    seeds=range(21, 31),
    max_iterations=5000,
    tolerance_grad=1e-8,
    activation="sigmoid",
    initialization="normal",
    record_diagnostics=False,
):
    """Train and evaluate each supplied hidden-layer architecture.

    Returns:
        A tuple containing the per-depth summary DataFrame, the per-seed
        DataFrame, and a dictionary of selected fits keyed by architecture.
    """
    architectures = _select_architectures(architectures)
    seeds = _seed_values(seeds)
    rows, seed_rows, fitted_models = [], [], {}

    for hidden_sizes in architectures:
        depth = len(hidden_sizes)
        total_neurons = sum(hidden_sizes)
        label = "x".join(str(h) for h in hidden_sizes)
        fits = train_model(
            x_train, y_train, hidden_sizes, seeds=seeds,
            max_iterations=max_iterations, tolerance_grad=tolerance_grad,
            activation=activation, initialization=initialization,
            record_diagnostics=record_diagnostics,
        )
        test_errors = [
            evaluate_model(
                fit["parameters"], x_test, y_test,
                hidden_sizes, activation=activation,
            )
            for fit in fits
        ]
        for fit, test_error in zip(fits, test_errors):
            seed_rows.append({
                "target": target_name,
                "run_name": run_name,
                "activation": activation,
                "initialization": initialization,
                "total_neurons": total_neurons,
                "depth": depth,
                "hidden_sizes": label,
                "n_parameters": fit["parameters"].size,
                "seed": fit["seed"],
                "train_mse": fit["final_train_mse"],
                "converged": fit["converged"],
                "gradient_norm": fit["gradient_norm"],
                "test_max_error": test_error,
            })

        best_index = min(
            range(len(fits)), key=lambda i: fits[i]["final_train_mse"]
        )
        best_fit = fits[best_index]
        best_fit["depth"] = depth
        fitted_models[hidden_sizes] = best_fit
        rows.append({
            "target": target_name,
            "run_name": run_name,
            "activation": activation,
            "initialization": initialization,
            "total_neurons": total_neurons,
            "depth": depth,
            "hidden_sizes": label,
            "n_parameters": best_fit["parameters"].size,
            "best_seed": best_fit["seed"],
            "train_mse": best_fit["final_train_mse"],
            "gradient_norm": best_fit["gradient_norm"],
            "test_max_error": test_errors[best_index],
            "test_max_error_median": float(np.median(test_errors)),
            "test_max_error_min": float(np.min(test_errors)),
            "test_max_error_max": float(np.max(test_errors)),
            "convergence_rate": float(np.mean([f["converged"] for f in fits])),
        })

    return pd.DataFrame(rows), pd.DataFrame(seed_rows), fitted_models


def find_minimum_width_from_results(results, epsilon):
    """Return the smallest tested width whose selected fit has error below epsilon."""
    try:
        epsilon = float(epsilon)
    except (TypeError, ValueError):
        raise ValueError("epsilon must be a positive finite number") from None
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number")
    required = {"width", "test_max_error"}
    if not required.issubset(results.columns):
        raise ValueError("results must contain width and test_max_error")
    passing = results.loc[results["test_max_error"] < epsilon, "width"]
    return int(passing.min()) if not passing.empty else None
