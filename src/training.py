"""BFGS training routines for the shallow network."""

import numpy as np
import torch
from scipy.optimize import minimize

from .model import (
    ShallowNetwork,
    _as_tensor,
    _parameter_values,
    _set_parameters,
)


def train_model(x_train, y_train, width, seeds=range(21, 41),
                max_iterations=1500, tolerance_grad=1e-12):
    """Train one network for each random initialization seed.

    Args:
        x_train: Training input values.
        y_train: Target values corresponding to x_train.
        width: Number of hidden neurons in each network.
        seeds: Seeds used to create random parameter initializations.
        max_iterations: Maximum number of BFGS iterations for each start.
        tolerance_grad: Gradient tolerance for BFGS stopping.

    Returns:
        A list of dictionaries, one per seed. Each dictionary contains the
        fitted parameters, gradient norm, training mean squared error history,
        and initialization seed.

    Raises:
        ValueError: If seeds contains no values.

    Example output:
        [
            {"parameters": ..., "gradient_norm": ..., "training_mse_history": ..., "seed": 21},
            {"parameters": ..., "gradient_norm": ..., "training_mse_history": ..., "seed": 22},
        ]
    """
    fits = []
    for seed in seeds:
        # Initialize a sigmoid network with a reproducible random parameter vector.
        rng = np.random.default_rng(seed)
        initial = rng.normal(0, 0.5, 3 * width + 1) # SUBJECT TO CHANGE, may think of more advanced initialization methods
        network = ShallowNetwork(width).double()
        x_tensor = _as_tensor(x_train).reshape(-1, 1)
        y_tensor = _as_tensor(y_train).reshape(-1, 1)
        training_mse_history = []

        def loss_and_gradient(parameters):
            """Calculate mean squared error and its parameter gradient."""
            _set_parameters(network, parameters)
            network.zero_grad(set_to_none=True)
            residual = network(x_tensor) - y_tensor
            loss = torch.mean(residual ** 2)
            loss.backward()
            return float(loss.detach()), _parameter_values(network, "grad")

        def record_training_mse(parameters):
            """Append the current training mean squared error to the history."""
            loss, _ = loss_and_gradient(parameters)
            training_mse_history.append(loss)

        starting_loss, _ = loss_and_gradient(initial)
        training_mse_history.append(starting_loss)

        # gtol controls the gradient norm
        result = minimize(
            loss_and_gradient, initial, method="BFGS", jac=True,
            callback=record_training_mse,
            options={"maxiter": max_iterations, "gtol": tolerance_grad},
        )

        if result.nit >= max_iterations:
            status = (
                "converged at the limit"
                if result.success else "did not converge before the limit"
            )
            print(
                f"BFGS reached the {max_iterations}-iteration limit for "
                f"width {width}, seed {seed}; it {status}."
            )

        fits.append({
            "parameters": result.x,
            "gradient_norm": float(np.linalg.norm(result.jac)),
            "training_mse_history": training_mse_history,
            "seed": seed,
        })

    if not fits:
        raise ValueError("seeds must contain at least one seed")
    return fits
