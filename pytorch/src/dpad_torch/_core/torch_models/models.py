"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

from dataclasses import dataclass, field
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from typing import Callable, List, Union, Tuple, Optional


class Exp(nn.Module):
    """Applies the element-wise exponential function."""

    def __init__(self):
        super(Exp, self).__init__()

    def forward(self, x):
        return torch.exp(x)


class StableExp(nn.Module):
    """Exponential rate link with finite outputs and nonzero boundary gradients."""

    def __init__(self, min_log_rate=-20.0, max_log_rate=15.0):
        super().__init__()
        self.min_log_rate = float(min_log_rate)
        self.max_log_rate = float(max_log_rate)

    def forward(self, x):
        clipped = torch.clamp(x, min=self.min_log_rate, max=self.max_log_rate)
        safe_x = x + (clipped - x).detach()
        return torch.exp(safe_x)


class MLP(nn.Module):
    """Multilayer Perceptron model.

    Args:
      dense_config: DenseConfig.

    Exmple usage:
      input_size, output_size, hidden_layers = 10, 1, [128]
      dense_config = DenseConfig(input_size, output_size, hidden_layers)
      mlp = MLP(dense_config)
    """

    def __init__(self, dense_config):
        super(MLP, self).__init__()
        self.config = dense_config
        self.mlp = dense_layers(dense_config)

    def forward(self, x):
        return self.mlp(x)

    def get_regularization_loss(self):
        """Calculates and returns the L1/L2 regularization penalty for this MLP."""
        reg_loss = 0.0
        if self.config.kernel_regularizer is None:
            return reg_loss
        reg_type, lambda_val = self.config.kernel_regularizer
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                if reg_type == "L1":
                    reg_loss += lambda_val * torch.sum(torch.abs(layer.weight))
                elif reg_type == "L2":
                    reg_loss += lambda_val * torch.sum(torch.square(layer.weight))
        return reg_loss


@dataclass
class DenseConfig:
    """Config for construction dense (fully-connected) network.

    Example usage:
      # If using single-elements for activation, etc.
      input_size, output_size, hidden_layers = 10, 1, [128]
      num_layers = len(hidden_layers) + 1
      activations = nn.ReLU
      dense_config = DenseConfig(input_size, output_size, hidden_layers,
                                 activation=activations)

      # If providing lists, identical to above use.
      input_size, output_size, hidden_layers = 10, 1, [128]
      num_layers = len(hidden_layers) + 1
      activations = [nn.ReLU for _ in range(num_layers - 1)]
      activations.append(None) # no activation for last layer
      dense_config = DenseConfig(input_size, output_size, hidden_layers,
                                 activation=activations)

    Args:
      input_size: int. Input dimension.
      output_size: int. Output dimension.
      hidden_layers: list of ints. Each integer corresonds to the size of the
        corresponding hidden layer.
      activations: single callabe or list of callable activation methods. Must
        correspond to a no argument callable activation function. If None then there
        is no activation for the corresponding layer (i.e., linear only). If list,
        must match the number of total layers. Default is no activation (i.e.,
        linear only all layers). See PyTorch examples: https://pytorch.org/docs/stable/nn.html
      init_funcs: list of no argument callable weight initialization functions. If
        None then PyTorch's default initialization will be used. Default is None for
        all layers.
      init_kwargs: list of dictionaries. These must be valid keyword arguments for
        the provided init_funcs. Must also match in length if provided. Default is
        no keyword arguments will be used.
      output_activation: callable. The final layer's activation function, otherwise
        none/linear (Default).
      bias: bool. All linear layers will fit a bias term. Default True.

    Returns:
      PyTorch nn.Sequential model.
    """

    input_size: int
    output_size: int
    hidden_layers: list = field(default_factory=list)
    activation: Union[Callable, list] = None
    init_func: Union[Callable, list] = None
    init_kwargs: Union[dict, list] = field(default_factory=dict)
    output_activation: Callable = None
    bias: bool = True
    dropout: Union[float, list] = None
    norm: bool = False
    kernel_regularizer: tuple = None
    input_dropout: float = 0.0
    input_norm: bool = False

    def __post_init__(self):
        self.io_pairs = construct_io_pairs(
            self.input_size, self.output_size, self.hidden_layers
        )
        if self.dropout and isinstance(self.dropout, float):
            self.dropout = [self.dropout for _ in range(len(self.io_pairs) - 1)]
            self.dropout.append(0.0)
        if self.activation and isinstance(self.activation, Callable):
            self.activation = [self.activation for _ in range(len(self.io_pairs) - 1)]
            self.activation.append(self.output_activation)
        elif self.activation is None and self.output_activation is not None:
            self.activation = [None for _ in range(len(self.io_pairs) - 1)]
            self.activation.append(self.output_activation)
        elif isinstance(self.activation, list):
            self.activation = list(self.activation)
            if len(self.activation) != len(self.io_pairs):
                raise ValueError(
                    "activation list length must match the number of dense layers"
                )
            if self.output_activation is not None:
                self.activation[-1] = self.output_activation
        if isinstance(self.init_func, Callable):
            self.init_func = [self.init_func for _ in range(len(self.io_pairs))]
        if isinstance(self.init_kwargs, dict):
            self.init_kwargs = [self.init_kwargs for _ in range(len(self.io_pairs))]

    def update_input_output_dims(self, input_size: int, output_size: int):
        self.input_size, self.output_size = (input_size, output_size)
        self.__post_init__()
        return self


def dense_layers(dense_config: DenseConfig):
    """Creates dense MLP with optional activations after each layer.

    Example usage:
      input_size, output_size, hidden_layers = 10, 1, [128]
      dense_config = DenseConfig(input_size, output_size, hidden_layers, activation=nn.ReLU)
      network = dense_layers(dense_config)

    Args:
      dense_config: DenseConfig. Configuration for dense network.

    Returns:
      PyTorch nn.Sequential model.
    """
    layers = []
    if dense_config.input_norm:
        layers.append(nn.LayerNorm(normalized_shape=dense_config.input_size))
    if dense_config.input_dropout and dense_config.input_dropout > 0.0:
        layers.append(nn.Dropout(dense_config.input_dropout))
    for ind, io_pair in enumerate(dense_config.io_pairs):
        input_size, output_size = io_pair
        this_layer = nn.Linear(input_size, output_size, bias=dense_config.bias)
        if dense_config.init_func:
            dense_config.init_func[ind](
                this_layer.weight, **dense_config.init_kwargs[ind]
            )
        layers.append(this_layer)
        if dense_config.activation and dense_config.activation[ind]:
            layers.append(dense_config.activation[ind]())
        if dense_config.dropout and dense_config.dropout[ind] > 0.0:
            layers.append(nn.Dropout(dense_config.dropout[ind]))
    if dense_config.norm:
        layers.append(nn.LayerNorm(normalized_shape=output_size))
    return nn.Sequential(*layers)


def construct_io_pairs(input_size, output_size, hidden_layers=[]):
    """
    Args:
      input_size: int. Network input size.
      output_size: int. Network output size.
      hidden_layers: list of ints. Dimension of hidden layers. Default [].

    Returns:
      Layer input-output pairs as np.ndarray of size (num_layers, 2). Number of
      layers corresponds to len(hidden_layers) + 1.
    """
    if not isinstance(hidden_layers, list):
        hidden_layers = list(hidden_layers)
    hidden_layers = [input_size] + hidden_layers + [output_size]
    return np.vstack((hidden_layers[:-1], hidden_layers[1:])).T
