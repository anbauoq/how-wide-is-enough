"""BFGS training for fully connected networks."""

import numpy as np
import torch
from scipy.optimize import minimize

from .model import (
    NeuralNetwork,
    _as_tensor,
    _parameter_values,
    _set_parameters,
    network_saturation,
)


def _initialize_network(network, seed, initialization):
    """Set network parameters from the selected seeded distribution."""
    rng = np.random.default_rng(seed)
    initial_parts = []
    hidden_layer_count = len(network.hidden_sizes)
    linear_layer_index = 0

    for layer in network.network:
        if not isinstance(layer, torch.nn.Linear):
            continue

        is_hidden_layer = linear_layer_index < hidden_layer_count
        if initialization == "kaiming" and is_hidden_layer:
            weight_std = np.sqrt(2.0 / layer.weight.shape[1])
        else:
            weight_std = 1.0
        initial_parts.append(rng.normal(0.0, weight_std, layer.weight.numel()))
        if layer.bias is not None:
            initial_parts.append(rng.normal(0.0, 1.0, layer.bias.numel()))
        linear_layer_index += 1

    initial = np.concatenate(initial_parts)
    _set_parameters(network, initial)
    return initial


def train_model_adam(
    x_train,
    y_train,
    hidden_sizes,
    seeds=range(21, 31),
    learning_rate=0.01,
    epochs=2000,
    activation="sigmoid",
    initialization="normal",
):
    """Train one network per seed with full-batch Adam.

    The training history contains the MSE after each update, starting with
    the initial MSE at epoch zero.
    """
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if initialization not in {"normal", "kaiming"}:
        raise ValueError("initialization must be 'normal' or 'kaiming'")
    if initialization == "kaiming" and activation != "relu":
        raise ValueError("kaiming initialization is only supported with ReLU")
    try:
        seeds = tuple(seeds)
    except TypeError:
        raise ValueError("seeds must contain at least one seed") from None
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    x_values = np.asarray(x_train, dtype=float).ravel()
    y_values = np.asarray(y_train, dtype=float).ravel()
    if x_values.size == 0 or x_values.shape != y_values.shape:
        raise ValueError("x_train and y_train must have the same nonempty shape")
    if not np.isfinite(x_values).all() or not np.isfinite(y_values).all():
        raise ValueError("training data must contain only finite values")

    x_tensor = _as_tensor(x_values).reshape(-1, 1)
    y_tensor = _as_tensor(y_values).reshape(-1, 1)
    fits = []

    for seed in seeds:
        network = NeuralNetwork(hidden_sizes, activation=activation).double()
        _initialize_network(network, seed, initialization)
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        with torch.no_grad():
            initial_loss = torch.mean((network(x_tensor) - y_tensor) ** 2)
        training_mse_history = [float(initial_loss.item())]

        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((network(x_tensor) - y_tensor) ** 2)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                loss = torch.mean((network(x_tensor) - y_tensor) ** 2)
            training_mse_history.append(float(loss.item()))

        optimizer.zero_grad(set_to_none=True)
        final_loss = torch.mean((network(x_tensor) - y_tensor) ** 2)
        final_loss.backward()

        fits.append({
            "parameters": _parameter_values(network, "data"),
            "final_train_mse": float(final_loss.detach()),
            "gradient_norm": float(
                np.linalg.norm(_parameter_values(network, "grad"))
            ),
            "training_mse_history": training_mse_history,
            "hidden_sizes": network.hidden_sizes,
            "activation": activation,
            "initialization": initialization,
            "seed": seed,
        })

    return fits


def train_model(
    x_train,
    y_train,
    hidden_sizes,
    seeds=range(21, 31),
    max_iterations=5000,
    tolerance_grad=1e-8,
    activation="sigmoid",
    initialization="normal",
    record_diagnostics=False,
):
    """Train one network for each random initialization seed.

    Args:
        x_train: Training input values.
        y_train: Target values corresponding to x_train.
        hidden_sizes: Sizes of the hidden layers.
        activation: Hidden-layer activation function.
        initialization: Parameter initialization method. ``"normal"`` draws
            weights and biases from N(0, 1). ``"kaiming"`` uses
            Kaiming-normal initialization for ReLU hidden-layer weights;
            output weights and biases use N(0, 1) in both methods.
        seeds: Seeds used to create random parameter initializations.
        max_iterations: Maximum number of BFGS iterations for each start.
        tolerance_grad: Gradient tolerance for BFGS stopping.
        record_diagnostics: Record gradient and activation histories when true.

    Returns:
        A list of dictionaries, one per seed. Each dictionary contains the
        fitted parameters, final training MSE, optimizer success flag,
        gradient norm, training MSE history, and initialization seed. The
        gradient and saturation histories are empty unless diagnostics are on.

    Raises:
        ValueError: If seeds contains no values.
    """
    if initialization not in {"normal", "kaiming"}:
        raise ValueError("initialization must be 'normal' or 'kaiming'")
    if initialization == "kaiming" and activation != "relu":
        raise ValueError("kaiming initialization is only supported with ReLU")

    try:
        seeds = tuple(seeds)
    except TypeError:
        raise ValueError("seeds must contain at least one seed") from None
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    x_values = np.asarray(x_train, dtype=float).ravel()
    y_values = np.asarray(y_train, dtype=float).ravel()
    if x_values.size == 0 or x_values.shape != y_values.shape:
        raise ValueError("x_train and y_train must have the same nonempty shape")
    if not np.isfinite(x_values).all() or not np.isfinite(y_values).all():
        raise ValueError("training data must contain only finite values")

    x_tensor = _as_tensor(x_values).reshape(-1, 1)
    y_tensor = _as_tensor(y_values).reshape(-1, 1)
    fits = []

    for seed in seeds:
        network = NeuralNetwork(hidden_sizes, activation=activation).double()
        initial = _initialize_network(network, seed, initialization)
        training_mse_history = []
        gradient_norm_history = []
        saturation_history = []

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
            gradient = np.concatenate(
                [
                    parameter.grad.detach().cpu().numpy().ravel()
                    for parameter in network.parameters()
                ]
            )
            return float(loss.detach()), gradient

        def record_training_mse(parameters):
            """Record the training MSE and optional diagnostics."""
            if record_diagnostics:
                loss, gradient = loss_and_gradient(parameters)
                gradient_norm_history.append(float(np.linalg.norm(gradient)))
                saturation_history.append(network_saturation(network, x_train))
            else:
                loss = loss_only(parameters)
            training_mse_history.append(loss)

        record_training_mse(initial)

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
            "gradient_norm_history": gradient_norm_history,
            "saturation_history": saturation_history,
            "hidden_sizes": network.hidden_sizes,
            "activation": activation,
            "initialization": initialization,
            "seed": seed,
        })

    return fits
