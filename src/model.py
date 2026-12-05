"""Network definition and prediction for the shallow network."""

import numpy as np
import torch
from torch import nn


class ShallowNetwork(nn.Module):
    """Map one scalar input to one output through width hidden neurons.

    The activation function is either sigmoid or tanh. Input and output
    tensors have shape (number_of_points, 1).
    """

    def __init__(self, width=32, activation="sigmoid"):
        """Create a network with the requested width and activation.

        Args:
            width: Positive integer number of hidden neurons.
            activation: Activation function name: sigmoid or tanh.
        """
        super().__init__()
        if not isinstance(width, int) or width < 1:
            raise ValueError("width must be a positive integer")
        activations = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError("activation must be 'sigmoid' or 'tanh'")
        self.network = nn.Sequential(
            nn.Linear(1, width), activations[activation](),
            nn.Linear(width, 1, bias=False)
        )

    def forward(self, x):
        """Compute the network output for a batch of scalar inputs.

        Args:
            x: Input tensor with shape (number_of_points, 1).

        Returns:
            Output tensor with shape (number_of_points, 1).
        """
        return self.network(x)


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


def predict(parameters, x, activation="sigmoid"):
    """Evaluate the network at the supplied input values.

    Args:
        parameters: Flat NumPy array of trained weights and biases, or a
            ShallowNetwork instance.
        x: Array-like input values.
        activation: Activation to use when parameters is a flat array.

    Returns:
        One-dimensional NumPy array of predictions.
    """
    if isinstance(parameters, ShallowNetwork):
        network = parameters
    else:
        parameters = np.asarray(parameters, dtype=float).ravel()
        if parameters.size == 0 or parameters.size % 3 != 0:
            raise ValueError(
                "parameters must contain three values per hidden neuron"
            )
        width = parameters.size // 3
        network = ShallowNetwork(width, activation=activation).double()
        _set_parameters(network, parameters)

    network.eval()
    parameter = next(network.parameters())
    x_tensor = _as_tensor(x).reshape(-1, 1).to(
        device=parameter.device, dtype=parameter.dtype
    )
    with torch.no_grad():
        return network(x_tensor).cpu().numpy().ravel()
