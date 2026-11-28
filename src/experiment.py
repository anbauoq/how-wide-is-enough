"""Data generation and test evaluation."""

import numpy as np

from .functions import affine, exponential, polynomial, sinusoidal
from .model import predict
from .training import train_model


def generate_data(target, n_train=1000, n_test=10000,
                  low=-1.0, high=1.0, target_params=None):
    """Generate equally spaced training and test data for one target function.

    Args:
        target: One of the four functions from src.functions.
        n_train: Positive integer specifying the number of training points.
        n_test: Positive integer specifying the number of test points.
        low: Lower endpoint of the interval, as a number.
        high: Upper endpoint of the interval, as a number.
        target_params: Optional dictionary mapping parameter names to values
            for target.

    Returns:
        A dictionary with train and test entries. Each entry contains a pair
        of NumPy arrays, (x, y), each with shape (number_of_points,).

    Example:
        data = generate_data(
            sinusoidal,
            target_params={"amplitude": 2.0, "frequency": 3.0, "offset": 1.0},
        )
    """
    allowed_targets = (affine, exponential, polynomial, sinusoidal)
    if not any(target is function for function in allowed_targets):
        raise ValueError(
            "target must be affine, exponential, polynomial, or sinusoidal"
        )

    if target_params is None:
        target_params = {}
    elif not isinstance(target_params, dict):
        raise TypeError("target_params must be a dictionary")

    data = {}

    for name, count in (
        ("train", n_train),
        ("test", n_test),
    ):
        # Generate equally spaced points over the interval.
        x = np.linspace(low, high, count)
        data[name] = (x, np.asarray(target(x, **target_params), dtype=float))

    return data


def evaluate_model(parameters, x_test, y_test):
    """Calculate the largest absolute prediction error on test data.

    Args:
        parameters: Trained model parameters used by predict.
        x_test: NumPy array of test input values.
        y_test: NumPy array of correct target values for x_test.

    Returns:
        The largest absolute difference between a prediction and its
        corresponding target value, as a float.
    """
    predictions = predict(parameters, x_test)
    return float(np.max(np.abs(predictions - y_test)))


def find_minimum_width(x_train, y_train, x_test, y_test, epsilon, max_width,
                       seeds=range(21, 41), max_iterations=1500,
                       tolerance_grad=1e-12):
    """Find the first network width with test error below a target tolerance.

    The function trains networks at power-of-two widths from 1 up to
    max_width, evaluates each initialization on the supplied test data, and
    averages the maximum absolute errors across seeds. It returns the first
    tested width whose mean maximum absolute error is less than epsilon.

    Args:
        x_train: Training input values.
        y_train: Target values corresponding to x_train.
        x_test: Test input values used to calculate the maximum error.
        y_test: Target values corresponding to x_test.
        epsilon: Positive target for the maximum absolute test error.
        max_width: Largest width to try; must be a positive integer.
        seeds: Seeds used for random parameter initializations at each width.
        max_iterations: Maximum number of BFGS iterations for each start.
        tolerance_grad: Gradient tolerance for BFGS stopping.

    Returns:
        The smallest tested power-of-two width with mean maximum absolute
        test error across seeds below epsilon, or None if no tested width
        meets the target.

    Raises:
        ValueError: If epsilon or max_width is invalid, or seeds is empty.
    """
    try:
        epsilon = float(epsilon)
    except (TypeError, ValueError):
        raise ValueError("epsilon must be a positive finite number") from None
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number")
    if (not isinstance(max_width, (int, np.integer))
            or isinstance(max_width, (bool, np.bool_)) or max_width < 1):
        raise ValueError("max_width must be a positive integer")
    max_width = int(max_width)

    try:
        seeds = tuple(seeds)
    except TypeError:
        raise ValueError("seeds must contain at least one seed") from None
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    for width in (2 ** exponent for exponent in range(max_width.bit_length())):
        fits = train_model(
            x_train, y_train, width=width, seeds=seeds,
            max_iterations=max_iterations, tolerance_grad=tolerance_grad,
        )
        mean_test_error = np.mean([
            evaluate_model(fit["parameters"], x_test, y_test)
            for fit in fits
        ])
        if mean_test_error < epsilon:
            return width

    return None
