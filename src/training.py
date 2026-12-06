"""BFGS training routines for the shallow network."""

import numpy as np
import torch
from scipy.optimize import minimize

from .model import (
    NeuralNetwork,
    _as_tensor,
    _parameter_values,
    _set_parameters,
)


def train_model(x_train, y_train, hidden_sizes, seeds=range(21, 31),
                max_iterations=5000, tolerance_grad=1e-8):
    """Train one network for each random initialization seed.

    Args:
        x_train: Training input values.
        y_train: Target values corresponding to x_train.
        hidden_sizes: Sizes of the hidden layers.
        seeds: Seeds used to create random parameter initializations.
        max_iterations: Maximum number of BFGS iterations for each start.
        tolerance_grad: Gradient tolerance for BFGS stopping.

    Returns:
        A list of dictionaries, one per seed. Each dictionary contains the
        fitted parameters, final training MSE, optimizer success flag,
        gradient norm, training MSE history, and initialization seed.

    Raises:
        ValueError: If seeds contains no values.
    """
    try:
        seeds = tuple(seeds)
    except TypeError:
        raise ValueError("seeds must contain at least one seed") from None
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    x_tensor = _as_tensor(x_train).reshape(-1, 1)
    y_tensor = _as_tensor(y_train).reshape(-1, 1)
    fits = []

    for seed in seeds:
        network = NeuralNetwork(hidden_sizes).double()
        rng = np.random.default_rng(seed)
        initial = np.concatenate([
            rng.normal(0.0, 1.0, parameter.numel())
            for parameter in network.parameters()
        ])
        training_mse_history = []

        def loss_only(parameters):
            """Calculate MSE without building a gradient graph."""
            _set_parameters(network, parameters)
            with torch.no_grad():
                residual = network(x_tensor) - y_tensor
                return float(torch.mean(residual ** 2).item())

        def loss_and_gradient(parameters):
            """Calculate MSE and its gradient with respect to parameters."""
            _set_parameters(network, parameters)
            network.zero_grad(set_to_none=True)
            residual = network(x_tensor) - y_tensor
            loss = torch.mean(residual ** 2)
            loss.backward()
            return float(loss.detach()), _parameter_values(network, "grad")

        def record_training_mse(parameters):
            """Record the MSE after a BFGS update without computing gradients."""
            training_mse_history.append(loss_only(parameters))

        training_mse_history.append(loss_only(initial))
        result = minimize(
            loss_and_gradient,
            initial,
            method="BFGS",
            jac=True,
            callback=record_training_mse,
            options={"maxiter": max_iterations, "gtol": tolerance_grad},
        )

        if result.nit >= max_iterations:
            sizes = network.hidden_sizes
            architecture = str(sizes[0]) if len(sizes) == 1 else str(sizes)
            status = (
                "converged at the limit"
                if result.success else "did not converge before the limit"
            )
            print(
                f"BFGS reached the {max_iterations}-iteration limit for "
                f"hidden sizes {architecture}, seed {seed}; it {status}."
            )

        fits.append({
            "parameters": result.x,
            "final_train_mse": float(result.fun),
            "converged": bool(result.success),
            "gradient_norm": float(np.linalg.norm(result.jac)),
            "training_mse_history": training_mse_history,
            "hidden_sizes": network.hidden_sizes,
            "seed": seed,
        })

    return fits
