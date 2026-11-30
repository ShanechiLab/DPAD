"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import copy
from collections import defaultdict
from .torch_models import models
from .torch_models import model_helpers
import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple


class RNNCell(nn.Module):
    """Customized RNN which has the following formula:
      x_{k+1} = f(A(x_k) + K(y_k))

    x is the hidden (latent) state.
    y is the input to the RNN cell.
    f(.) is a cell activation as per the user's choice. Default f(.) = I(.).
    """

    def __init__(
        self,
        A_dense_config: model_helpers.DenseConfig,
        device: str = "cuda",
        cell_activation=nn.Identity,
        stateful=False,
        state_norm=None,
        learn_initial_state: bool = True,
        step_ahead: bool = False,
    ):
        super(RNNCell, self).__init__()
        if A_dense_config.input_size != A_dense_config.output_size:
            raise ValueError("A_config input_size must equal output_size.")
        self.state_size = A_dense_config.input_size
        self.stateful = stateful
        self.learn_initial_state = learn_initial_state
        self.A = models.MLP(A_dense_config)
        self.step_ahead = step_ahead
        if step_ahead:
            self.A_f = models.MLP(A_dense_config)
        self.cell_activation = cell_activation
        self.state = None
        self.device = torch.device(device)
        if self.learn_initial_state:
            self.initial_state = nn.Parameter(
                torch.zeros(1, self.state_size), requires_grad=True
            )
        else:
            self.register_buffer("initial_state", torch.zeros(1, self.state_size))
        self.state_norm = state_norm
        if self.state_norm == "bn":
            self.norm_layer = nn.BatchNorm1d(num_features=self.state_size)
        elif self.state_norm == "ln":
            self.norm_layer = nn.LayerNorm(normalized_shape=self.state_size)
        else:
            self.norm_layer = None

    def forward(self, y):
        if self.norm_layer:
            self.state = self.cell_activation()(self.norm_layer(self.A(self.state) + y))
        else:
            self.state = self.cell_activation()(self.A(self.state) + y)
        return self.state

    def set_state(self, x_init, batch_size, new_state=None):
        if new_state is not None:
            self.state = new_state
        elif x_init or not self.stateful or self.state is None:
            self.state = self.initial_state.expand(batch_size, -1).clone()
        else:
            self.state = self.state[:batch_size]
        self.state.to(self.device)


class LSTMCell(nn.Module):
    """Customized LSTM cell based on the original formulation with combined weights.

    Implements the following equations:
        i_t = σ(W_i * [h_{t-1}, y_t] + b_i)
        f_t = σ(W_f * [h_{t-1}, y_t] + b_f)
        g_t = tanh(W_g * [h_{t-1}, y_t] + b_g)
        o_t = σ(W_o * [h_{t-1}, y_t] + b_o)

        c_t = f_t * c_{t-1} + i_t * g_t
        h_t = o_t * tanh(c_t)

    h is the hidden state.
    c is the cell state.
    y is the input to the LSTM cell.
    """

    def __init__(
        self,
        A_dense_config: model_helpers.DenseConfig,
        device: str = "cuda",
        cell_activation=nn.Identity,
        stateful=False,
        state_norm=None,
        learn_initial_state: bool = True,
        step_ahead: bool = False,
        num_layers: int = 1,
    ):
        super(LSTMCell, self).__init__()
        self.state_size = int(A_dense_config.output_size / 4)
        self.stateful = stateful
        self.learn_initial_state = learn_initial_state
        self.device = torch.device(device)
        self.step_ahead = step_ahead
        self.num_layers = num_layers
        if step_ahead:
            self.A_f = models.MLP(A_dense_config)
        self.cell_activation = cell_activation
        self.state = None
        self.state_norm = state_norm
        self.device = torch.device(device)
        if self.state_norm == "bn":
            self.norm_layer = nn.BatchNorm1d(num_features=self.state_size)
        elif self.state_norm == "ln":
            self.norm_layer = nn.LayerNorm(normalized_shape=self.state_size)
        else:
            self.norm_layer = None
        self.A = nn.ModuleList()
        y_input_size = A_dense_config.input_size - self.state_size
        for i in range(num_layers):
            current_input_size = y_input_size if i == 0 else self.state_size
            layer_config = copy.deepcopy(A_dense_config)
            layer_config.update_input_output_dims(
                self.state_size + current_input_size, 4 * self.state_size
            )
            self.A.append(models.MLP(layer_config))
        if self.learn_initial_state:
            self.initial_hidden_state = nn.Parameter(
                torch.zeros(self.num_layers, 1, self.state_size), requires_grad=True
            )
            self.initial_cell_state = nn.Parameter(
                torch.zeros(self.num_layers, 1, self.state_size), requires_grad=True
            )
            nn.init.xavier_uniform_(self.initial_hidden_state.data)
            nn.init.xavier_uniform_(self.initial_cell_state.data)
        else:
            self.register_buffer(
                "initial_hidden_state", torch.zeros(self.num_layers, 1, self.state_size)
            )
            self.register_buffer(
                "initial_cell_state", torch.zeros(self.num_layers, 1, self.state_size)
            )
        self.state = None
        self.cell_state = None

    def forward(self, y):
        if self.state is None or self.cell_state is None:
            self.set_state(x_init=True, batch_size=y.shape[0])
        h_out = y
        new_h = []
        new_c = []
        for layer_idx, A_layer in enumerate(self.A):
            h_prev = self.state[layer_idx]
            c_prev = self.cell_state[layer_idx]
            combined_input = torch.cat((h_prev, h_out), dim=1)
            i_t, f_t, g_t, o_t = A_layer(combined_input).chunk(4, dim=1)
            i_t = torch.sigmoid(i_t)
            f_t = torch.sigmoid(f_t)
            g_t = torch.tanh(g_t)
            o_t = torch.sigmoid(o_t)
            c_t = f_t * c_prev + i_t * g_t
            h_t = o_t * torch.tanh(c_t)
            new_h.append(h_t)
            new_c.append(c_t)
            h_out = h_t
        self.state = torch.stack(new_h, dim=0)
        self.cell_state = torch.stack(new_c, dim=0)
        return h_out

    def set_state(self, x_init, batch_size, new_state=None):
        """
        Manage hidden/cell state initialization/reset.
        """
        if new_state is not None:
            self.state, self.cell_state = new_state
        elif x_init or not self.stateful or self.state is None:
            self.state = self.initial_hidden_state.expand(-1, batch_size, -1).clone()
            self.cell_state = self.initial_cell_state.expand(-1, batch_size, -1).clone()
        else:
            self.state = self.state[:, :batch_size]
            self.cell_state = self.cell_state[:, :batch_size]
        self.state = self.state.to(self.device)
        self.cell_state = self.cell_state.to(self.device)


class GRUCell(nn.Module):
    """
    Customized GRU cell implementing the standard GRU formulation.

    Implements the following equations:
        r_t = σ(W_r * [h_{t-1}, y_t] + b_r)      # Reset gate
        z_t = σ(W_z * [h_{t-1}, y_t] + b_z)      # Update gate
        n_t = tanh(W_n * [r_t * h_{t-1}, y_t] + b_n) # Candidate hidden state
        h_t = (1 - z_t) * n_t + z_t * h_{t-1}    # Final hidden state
    """

    def __init__(
        self,
        A_dense_config: model_helpers.DenseConfig,
        device: str = "cuda",
        stateful=False,
        learn_initial_state: bool = True,
    ):
        super(GRUCell, self).__init__()
        self.state_size = A_dense_config.input_size
        self.stateful = stateful
        self.learn_initial_state = learn_initial_state
        self.device = torch.device(device)
        self.state = None
        y_input_size = A_dense_config.input_size
        gate_config = copy.deepcopy(A_dense_config)
        gate_config.update_input_output_dims(
            self.state_size + y_input_size, 2 * self.state_size
        )
        self.A = models.MLP(gate_config)
        candidate_config = copy.deepcopy(A_dense_config)
        candidate_config.update_input_output_dims(
            self.state_size + y_input_size, self.state_size
        )
        self.A_n = models.MLP(candidate_config)
        if self.learn_initial_state:
            self.initial_state = nn.Parameter(
                torch.zeros(1, self.state_size), requires_grad=True
            )
            nn.init.xavier_uniform_(self.initial_state.data)
        else:
            self.register_buffer("initial_state", torch.zeros(1, self.state_size))

    def forward(self, y):
        combined_input_rz = torch.cat((self.state, y), dim=1)
        r_t, z_t = self.A(combined_input_rz).chunk(2, dim=1)
        reset_gate = torch.sigmoid(r_t)
        update_gate = torch.sigmoid(z_t)
        gated_hidden_state = reset_gate * self.state
        combined_input_n = torch.cat((gated_hidden_state, y), dim=1)
        candidate_state = torch.tanh(self.A_n(combined_input_n))
        self.state = (1 - update_gate) * candidate_state + update_gate * self.state
        return self.state

    def set_state(self, x_init, batch_size, new_state=None):
        if new_state is not None:
            self.state = new_state
        elif x_init or not self.stateful or self.state is None:
            self.state = self.initial_state.expand(batch_size, -1).clone()
        else:
            self.state = self.state[:batch_size]
        self.state = self.state.to(self.device)
