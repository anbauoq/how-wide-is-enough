"""Network definition and prediction for the shallow network."""

import numpy as np
import torch
from torch import nn

def split_into_depth(total_neurons, depth):
    """Distribute total_neurons across depth layers as evenly as possible."""
    if depth < 1 or depth > total_neurons:
        raise ValueError("depth must be between 1 and total_neurons")
    base, extra = divmod(total_neurons, depth)
    return tuple(base + (1 if i < extra else 0) for i in range(depth))


class NeuralNetwork(nn.Module):
    """Fully connected network: scalar input -> hidden layers -> scalar output."""

    def __init__(self, hidden_sizes=(32,), activation="sigmoid"):
        super().__init__()
        if isinstance(hidden_sizes, int):
            hidden_sizes = (hidden_sizes,)
        hidden_sizes = tuple(hidden_sizes)
        if not hidden_sizes or any(
            not isinstance(h, int) or h < 1 for h in hidden_sizes
        ):
            raise ValueError("hidden_sizes must be positive integers")
        activations = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError("activation must be 'sigmoid' or 'relu'")

        layers, in_features = [], 1
        for h in hidden_sizes:
            layers += [nn.Linear(in_features, h), activations[activation]()]
            in_features = h
        layers.append(nn.Linear(in_features, 1, bias=False))
        self.hidden_sizes = hidden_sizes
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ShallowNetwork(NeuralNetwork):
    """Map one scalar input to one output through width hidden neurons.

    The activation function is either sigmoid or ReLU. Input and output
    tensors have shape (number_of_points, 1). """
    def __init__(self, width=32, activation="sigmoid"):
        if not isinstance(width, int) or width < 1:
            raise ValueError("width must be a positive integer")
        super().__init__((width,), activation)


def _set_parameters(network, parameters):
    """Copy a flat NumPy parameter vector into the network.

    Args:
        network: ShallowNetwork whose weights and biases will be updated.
        parameters: One-dimensional array of parameter values in network order.
    """
    parameters = np.asarray(parameters, dtype=float).ravel()
    expected_size = sum(parameter.numel() for parameter in network.parameters())
    if parameters.size != expected_size:
        raise ValueError(
            f"expected {expected_size} parameters, received {parameters.size}"
        )

    offset = 0
    with torch.no_grad():
        for parameter in network.parameters():
            size = parameter.numel()
            values = torch.as_tensor(parameters[offset:offset + size])
            parameter.copy_(values.reshape_as(parameter))
            offset += size


def _parameter_values(network, attribute):
    """Return flattened parameter values or gradients in network order.

    Args:
        network: Network whose parameters will be read.
        attribute: Parameter attribute to collect, such as data or grad.

    Returns:
        One-dimensional NumPy array containing the collected values.
    """
    values = [
        getattr(parameter, attribute).detach().cpu().numpy().ravel()
        for parameter in network.parameters()
    ]
    return np.concatenate(values)


def _as_tensor(values):
    """Convert values to a PyTorch tensor using double precision.

    Args:
        values: Array-like numeric input.

    Returns:
        A double-precision PyTorch tensor.
    """
    return torch.as_tensor(np.asarray(values), dtype=torch.float64)


def predict(parameters, x, activation="sigmoid", hidden_sizes=None):
    """Evaluate the network at the supplied input values.

    Args:
        parameters: Flat NumPy array of trained weights and biases, or a
            network instance. (ShallowNetwork or NeuralNetwork)
        x: Array-like input values.
        activation: Activation to use when parameters is a flat array.
        hidden_sizes: Sizes of the hidden layers. If None, a single hidden layer is assumed.

    Returns:
        One-dimensional NumPy array of predictions.
    """
    if isinstance(parameters, nn.Module):
        network = parameters
    else:
        parameters = np.asarray(parameters, dtype=float).ravel()
        if hidden_sizes is None:
            if parameters.size == 0 or parameters.size % 3 != 0:
                raise ValueError(
                    "parameters must contain three values per hidden neuron"
                )
            hidden_sizes = (parameters.size // 3,)
        network = NeuralNetwork(hidden_sizes, activation=activation).double()
        _set_parameters(network, parameters)

    network.eval()
    parameter = next(network.parameters())
    x_tensor = _as_tensor(x).reshape(-1, 1).to(
        device=parameter.device, dtype=parameter.dtype
    )
    with torch.no_grad():
        return network(x_tensor).cpu().numpy().ravel()


def network_saturation(network, x, low=0.02, high=0.98):
    """Return saturation statistics during training. 
       This analysis is mainly used for deep networks.

    Sigmoid: saturated means activation outside [low, high].
    ReLU: saturated means activation <= 0 (inactive).
    """
    h = _as_tensor(x).reshape(-1, 1)
    flags = []
    with torch.no_grad():
        for module in network.network:
            h = module(h)
            if isinstance(module, nn.Sigmoid):
                flags.append((h < low) | (h > high))
            elif isinstance(module, nn.ReLU):
                flags.append(h <= 0)
    saturated = torch.cat(flags, dim=1)  
    return {
        "saturated_fraction": saturated.double().mean().item(),
        "always_saturated_neurons": saturated.all(dim=0).double().mean().item(),
    }