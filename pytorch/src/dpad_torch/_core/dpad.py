"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import copy
import re
import numpy as np
from . import custom_cells
import time
import torch
import torch.nn as nn
from .torch_models import models
from .torch_models import model_helpers
from .forward_prediction import AutonomousForwardTransition

_TIME_TESTS = False


class _BidirectionalReadout(nn.Module):
    """Separate directional readouts, summed or multiplied in output space."""

    def __init__(self, config, observation_model):
        super().__init__()
        if observation_model not in ("gaussian", "image_gaussian", "poisson"):
            raise ValueError(
                "Separate bidirectional readouts require Gaussian or Poisson observations"
            )
        self.config = copy.deepcopy(config)
        self.multiply = observation_model == "poisson"
        directional_config = copy.deepcopy(config).update_input_output_dims(
            config.input_size // 2, config.output_size
        )
        self.forward_readout = models.MLP(directional_config)
        self.backward_readout = models.MLP(copy.deepcopy(directional_config))

    def forward(self, states):
        if states.shape[-1] != self.config.input_size:
            raise ValueError(
                "Bidirectional readout expects concatenated directional states"
            )
        forward_state, backward_state = states.chunk(2, dim=-1)
        forward = self.forward_readout(forward_state)
        backward = self.backward_readout(backward_state)
        return forward * backward if self.multiply else forward + backward

    def get_regularization_loss(self):
        return (
            self.forward_readout.get_regularization_loss()
            + self.backward_readout.get_regularization_loss()
        )


class DPAD(nn.Module):
    """This class is the full DPAD model (with stage 1 and stage 2 submodels as
    defined by used)."""

    def __init__(
        self,
        A_config,
        K_config,
        Cy_config,
        nx: int,
        Cz_config: model_helpers.DenseConfig = None,
        n1: int = 0,
        fit_Cz2: bool = True,
        cell_type: str = "rnn",
        bidirectional: bool = False,
        Cy_observation_model: str = "gaussian",
        Cz_observation_model: str = "gaussian",
        posthoc_config: dict = None,
        forward_steps=None,
        forward_loss_weights=None,
        forward_cell_type: str = None,
        separate_Cy_fw: bool = False,
        separate_Cz_fw: bool = False,
        Cy_fw_config: model_helpers.DenseConfig = None,
        Cz_fw_config: model_helpers.DenseConfig = None,
        separate_K_fw: bool = False,
        joint_stage1_loss2_forward: bool = False,
        stage1_loss3_forward: bool = False,
        detach_forward_start: bool = False,
        forward_within: bool = False,
        fp_side_task: bool = False,
        device: str = "cuda",
        bidir_joint_readout: bool = True,
        **rnncell_kwargs,
    ):
        super(DPAD, self).__init__()
        if nx <= 0:
            raise ValueError("Invalid nx input, must be greater than 0.")
        if n1 and (not Cz_config):
            raise ValueError(f"n1={n1} > 0 but no Cz_config provided")
        self.device = torch.device(device)
        self.nx = nx
        self.n1 = min(n1, self.nx)
        self.fit_Cz2 = fit_Cz2
        self.bidirectional = bidirectional
        if not isinstance(bidir_joint_readout, (bool, np.bool_)):
            raise ValueError("bidir_joint_readout must be a boolean")
        self.bidir_joint_readout = bool(bidir_joint_readout)
        self.Cy_observation_model = Cy_observation_model
        self.Cz_observation_model = Cz_observation_model
        self.cell_type = cell_type
        base_cell_type = re.sub("\\d+$", "", cell_type.lower())
        self.forward_cell_type = (
            forward_cell_type
            if forward_cell_type is not None
            else "mlp" if base_cell_type == "rnn" else base_cell_type
        )
        self.forward_steps = tuple(sorted(set(forward_steps or [])))
        self.forward_loss_weights = tuple(
            (
                float(weight)
                for weight in forward_loss_weights or [1.0] * len(self.forward_steps)
            )
        )
        if len(self.forward_loss_weights) != len(self.forward_steps):
            raise ValueError(
                f"forward_loss_weights must have one value per forward step; got {len(self.forward_loss_weights)} weights for {len(self.forward_steps)} steps"
            )
        if any(
            (
                not np.isfinite(weight) or weight < 0
                for weight in self.forward_loss_weights
            )
        ):
            raise ValueError("forward_loss_weights must be finite and nonnegative")
        self.separate_Cy_fw = separate_Cy_fw
        self.separate_Cz_fw = separate_Cz_fw
        self.separate_K_fw = separate_K_fw
        self.joint_stage1_loss2_forward = joint_stage1_loss2_forward
        self.stage1_loss3_forward = stage1_loss3_forward
        self.detach_forward_start = detach_forward_start
        self.forward_within = forward_within
        self.fp_side_task = fp_side_task
        if self.separate_K_fw and (not 0 < self.n1 < self.nx):
            raise ValueError(
                f"sepKFw requires a two-stage model with 0 < n1 < nx; got n1={self.n1}, nx={self.nx}"
            )
        if self.joint_stage1_loss2_forward:
            if not self.forward_steps:
                raise ValueError("jointFwL2 requires forward-prediction horizons")
            if self.n1 <= 0:
                raise ValueError("jointFwL2 requires a stage-1 model (n1 > 0)")
            if not self.separate_Cy_fw or not self.separate_Cz_fw:
                raise ValueError(
                    "jointFwL2 requires both sepCyFw and sepCzFw so base readouts remain frozen"
                )
        if self.stage1_loss3_forward:
            if not self.forward_steps:
                raise ValueError("stage1_loss3 requires forward-prediction horizons")
            if self.n1 <= 0:
                raise ValueError("stage1_loss3 requires a stage-1 model (n1 > 0)")
            if not any((weight > 0 for weight in self.forward_loss_weights)):
                raise ValueError(
                    "stage1_loss3 requires at least one positive forward loss weight"
                )
            if self.joint_stage1_loss2_forward:
                raise ValueError(
                    "stage1_loss3 and jointFwL2 are alternative forward-training schedules and cannot be enabled together"
                )
        self.stage_1, self.stage_2 = (None, None)
        if self.n1 > 0:
            self.stage_1 = DPAD_SingleStage(
                n1,
                A_config,
                K_config,
                Cz_config,
                Cy_config,
                self.device,
                self.cell_type,
                self.bidirectional,
                posthoc_config,
                bidir_joint_readout=self.bidir_joint_readout,
                observation_model=self.Cz_observation_model,
                forward_steps=self.forward_steps,
                forward_loss_weights=self.forward_loss_weights,
                forward_cell_type=self.forward_cell_type,
                separate_C=separate_Cz_fw,
                separate_decoder=separate_Cy_fw,
                forward_C_config=Cz_fw_config,
                forward_decoder_config=Cy_fw_config,
                separate_K=False,
                forward_input_size=0,
                force_forward_readout_bias=self.stage1_loss3_forward,
                **rnncell_kwargs,
            )
        self.n2 = self.nx - self.n1
        if self.n2 > 0:
            Cz2_config = Cz_config if self.fit_Cz2 and Cz_config else None
            K_stg2_config = copy.deepcopy(K_config)
            if self.n1 > 0:
                stage1_state_width = self.n1 * (2 if self.bidirectional else 1)
                K_stg2_input = K_config.input_size + stage1_state_width
                K_stg2_config = K_stg2_config.update_input_output_dims(
                    K_stg2_input, self.n2
                )
            self.stage_2 = DPAD_SingleStage(
                self.n2,
                A_config,
                K_stg2_config,
                Cy_config,
                Cz2_config,
                self.device,
                self.cell_type,
                self.bidirectional,
                posthoc_config,
                bidir_joint_readout=self.bidir_joint_readout,
                observation_model=self.Cy_observation_model,
                forward_steps=self.forward_steps,
                forward_loss_weights=self.forward_loss_weights,
                forward_cell_type=self.forward_cell_type,
                separate_C=separate_Cy_fw,
                separate_decoder=separate_Cz_fw,
                forward_C_config=Cy_fw_config,
                forward_decoder_config=Cz_fw_config,
                separate_K=separate_K_fw and self.n1 > 0,
                forward_input_size=self.n1,
                **rnncell_kwargs,
            )

    def _combine_stages(self, stage1_out, stage2_out, observation_model):
        if observation_model == "gaussian":
            return torch.add(stage1_out, stage2_out)
        if observation_model == "image_gaussian":
            return torch.add(stage1_out, stage2_out)
        else:
            return torch.multiply(stage1_out, stage2_out)
        raise ValueError(f"Unsupported observations type: {observation_model}")

    def forward(self, y, x_init=False):
        out = {}
        if self.n1 > 0:
            if _TIME_TESTS:
                stg1_start = time.time()
            z1_pred, x1_pred, y1_pred, z1p_pred = self.stage_1(y, x_init)
            if _TIME_TESTS:
                stg1_end = time.time()
        if self.n2 > 0:
            y_stg2 = y
            if self.n1 > 0:
                y_stg2 = torch.cat((y_stg2, x1_pred.detach()), -1)
            if _TIME_TESTS:
                stg2_start = time.time()
            stg2_out = self.stage_2(y_stg2, x_init)
            z2_pred = None
            if self.fit_Cz2:
                y2_pred, x2_pred, z2_pred, y2f_pred = stg2_out
            else:
                y2_pred, x2_pred, y2f_pred = stg2_out
            if _TIME_TESTS:
                stg2_end = time.time()
        if self.n1 > 0 and self.n2 > 0:
            out["x"] = torch.cat((x1_pred, x2_pred), -1)
            out["y"] = self._combine_stages(y1_pred, y2_pred, self.Cy_observation_model)
            out["z"] = (
                self._combine_stages(z1_pred, z2_pred, self.Cz_observation_model)
                if z2_pred is not None
                else z1_pred
            )
            out["zp"] = z1p_pred
            out["zf"] = y2f_pred
            out["yf"] = y2f_pred
            if _TIME_TESTS:
                print(f"stg1: {stg1_end - stg1_start}, stg2: {stg2_end - stg2_start}")
        elif self.n1 > 0:
            out["y"], out["x"], out["z"], out["zp"], out["zf"], out["yf"] = (
                y1_pred,
                x1_pred,
                z1_pred,
                z1p_pred,
                {},
                {},
            )
            if _TIME_TESTS:
                print(f"stg1: {stg1_end - stg1_start}")
        else:
            out["y"], out["x"], out["z"], out["zf"], out["yf"] = (
                y2_pred,
                x2_pred,
                z2_pred,
                {},
                y2f_pred,
            )
            if _TIME_TESTS:
                print(f"stg2: {stg2_end - stg2_start}")
        if self.training:
            if self.n1 > 0:
                out["y1"], out["x1"], out["z1"] = (y1_pred, x1_pred, z1_pred)
            if self.n2 > 0:
                out["y2"], out["x2"], out["z2"] = (y2_pred, x2_pred, z2_pred)
        return out


class DPAD_SingleStage(nn.Module):

    def __init__(
        self,
        nx,
        A_config,
        K_config,
        C_config,
        decoder_config: model_helpers.DenseConfig = None,
        device: str = "cuda",
        cell_type: str = "rnn",
        bidirectional: bool = False,
        posthoc_config=None,
        step_ahead_prediction: np.ndarray = None,
        indep_msa: bool = False,
        bidir_joint_readout: bool = True,
        observation_model: str = "gaussian",
        **rnncell_kwargs,
    ):
        """Joint multi-modal model used in DPAD. Can be used for either stage 1
        or stage 2. The different observations have different trainable parameters
        associated with them. With the primary modality wrapped with the RNN and the
        secondary modality having a different decoder parameter.

        The primary modality is different depending on stage 1 vs stage 2. For example,
        in stage one Cz is wrapped with the RNN whereas for stage 2 Cy is wrapped with
        the RNN.

        With bidirectional inference, the primary readout uses concatenated states
        by default. Set bidir_joint_readout=False for separate directional readouts;
        secondary decoders continue to use the concatenated states.
        """
        super(DPAD_SingleStage, self).__init__()
        self.device = torch.device(device)
        self.nx = nx
        self.cell_type = cell_type.lower()
        base_cell_type = self.cell_type
        num_layers = 1
        match = re.match("([a-z]+)(\\d+)", self.cell_type)
        if match:
            base_cell_type, num_layers_str = match.groups()
            num_layers = int(num_layers_str)
        if base_cell_type == "lstm":
            cell_class = custom_cells.LSTMCell
            self.A_config = A_config.update_input_output_dims(nx + nx, 4 * nx)
        elif base_cell_type == "gru":
            cell_class = custom_cells.GRUCell
            self.A_config = A_config.update_input_output_dims(nx, nx)
        else:
            cell_class = custom_cells.RNNCell
            self.A_config = A_config.update_input_output_dims(nx, nx)
        self.bidirectional = bidirectional
        self.bidir_joint_readout = bidir_joint_readout
        forward_steps = rnncell_kwargs.pop("forward_steps", step_ahead_prediction)
        forward_loss_weights = rnncell_kwargs.pop("forward_loss_weights", None)
        forward_cell_type = rnncell_kwargs.pop("forward_cell_type", None)
        separate_C = rnncell_kwargs.pop("separate_C", False)
        separate_decoder = rnncell_kwargs.pop("separate_decoder", False)
        forward_C_config = rnncell_kwargs.pop("forward_C_config", None)
        forward_decoder_config = rnncell_kwargs.pop("forward_decoder_config", None)
        separate_K = rnncell_kwargs.pop("separate_K", False)
        forward_input_size = int(rnncell_kwargs.pop("forward_input_size", 0))
        force_forward_readout_bias = bool(
            rnncell_kwargs.pop("force_forward_readout_bias", False)
        )
        self.forward_steps = tuple(sorted(set(forward_steps or [])))
        self.forward_loss_weights = tuple(
            forward_loss_weights or [1.0] * len(self.forward_steps)
        )
        self.step_ahead_prediction = self.forward_steps or None
        base_forward_cell_type = re.sub("\\d+$", "", self.cell_type)
        self.forward_cell_type = (
            forward_cell_type
            if forward_cell_type is not None
            else "mlp" if base_forward_cell_type == "rnn" else base_forward_cell_type
        )
        self.indep_multiple_steps_ahead = indep_msa
        self.K_config = K_config.update_input_output_dims(K_config.input_size, nx)
        self.K = models.MLP(K_config)
        self.K_fw = None
        if self.forward_steps and separate_K:
            if forward_input_size <= 0:
                raise ValueError("separate K_fw requires positive forward_input_size")
            K_fw_config = copy.deepcopy(K_config)
            K_fw_config.update_input_output_dims(forward_input_size, nx)
            self.K_fw = models.MLP(K_fw_config)
        if base_cell_type == "lstm":
            rnncell_kwargs = {**rnncell_kwargs, "num_layers": num_layers}
        self.rnn_fwd = cell_class(
            A_config, device=torch.device(device), **rnncell_kwargs
        )
        self.A_fw = (
            AutonomousForwardTransition(
                self.rnn_fwd.state_size,
                A_config,
                self.forward_cell_type,
                has_forward_input=self.K_fw is not None,
            )
            if self.forward_steps
            else None
        )
        if self.bidirectional:
            nx *= 2
            self.rnn_bwd = cell_class(
                A_config,
                device=torch.device(device),
                learn_initial_state=False,
                **rnncell_kwargs,
            )
        self.C_config = C_config.update_input_output_dims(nx, C_config.output_size)
        self.C = (
            _BidirectionalReadout(C_config, observation_model)
            if self.bidirectional and not self.bidir_joint_readout
            else models.MLP(C_config)
        )
        self.C_fw = None
        if self.forward_steps and separate_C:
            C_fw_config = copy.deepcopy(forward_C_config or C_config)
            C_fw_config.update_input_output_dims(
                self.rnn_fwd.state_size, C_config.output_size
            )
            if force_forward_readout_bias:
                C_fw_config.bias = True
            self.C_fw = models.MLP(C_fw_config)
        self.decoder = None
        if decoder_config is not None:
            self.decoder_config = decoder_config.update_input_output_dims(
                nx, decoder_config.output_size
            )
            self.decoder = models.MLP(decoder_config)
            self.decoder_fw = None
            if self.forward_steps and separate_decoder:
                decoder_fw_config = copy.deepcopy(
                    forward_decoder_config or decoder_config
                )
                decoder_fw_config.update_input_output_dims(
                    self.rnn_fwd.state_size, decoder_config.output_size
                )
                if force_forward_readout_bias:
                    decoder_fw_config.bias = True
                self.decoder_fw = models.MLP(decoder_fw_config)
        else:
            self.decoder_fw = None
        self.Cp = None
        if posthoc_config:
            ph_method = posthoc_config.get("posthoc_method")
            ph_args = posthoc_config.get("args", {})
            output_dim_ph = C_config.output_size
            if ph_method == "MLP":
                trial_length = posthoc_config.get("trial_length", 40)
                mlp_input_dim = nx * trial_length
                mlp_output_dim = output_dim_ph * trial_length
                self.Cp = models.MLP(
                    models.DenseConfig(
                        bias=True,
                        input_size=mlp_input_dim,
                        output_size=mlp_output_dim,
                        activation=nn.ReLU,
                        hidden_layers=[ph_args["units"]] * ph_args["hidden_layers"],
                        dropout=ph_args["dropout_p"],
                        output_activation=ph_args["output_activation"],
                    )
                )
            elif ph_method == "Attention":
                self.Cp = models.SelfAttentionDecoder(
                    latent_dim=nx,
                    output_dim=output_dim_ph,
                    num_heads=ph_args["num_heads"],
                    embedding_dim=ph_args["embedding_dim"],
                    dropout_p=ph_args["dropout_p"],
                    output_activation=ph_args["output_activation"],
                    pos_embedding_type="concat",
                )

    def _forward_impl(
        self,
        y,
        x_init=False,
        forward_inputs=None,
        detach_forward_start=False,
        detach_forward_dynamics=False,
        compute_forward=True,
    ):
        """Run the observed encoder and optional autonomous forward rollout."""
        recur_len = y.shape[1]
        self.rnn_fwd.set_state(x_init, y.shape[0])
        if _TIME_TESTS:
            rnn_start = time.time()
        y = self.K(y)
        forward_filtered = []
        forward_cells = []
        causal_base = []
        for i in range(recur_len):
            if not self.bidirectional:
                prior_state = self.rnn_fwd.state
                if isinstance(prior_state, torch.Tensor) and prior_state.ndim == 3:
                    prior_state = prior_state[-1]
                causal_base.append(prior_state)
            filtered = self.rnn_fwd(y[:, i, :])
            forward_filtered.append(filtered)
            if "lstm" in self.cell_type:
                forward_cells.append(self.rnn_fwd.cell_state[-1])
        x_fwd = torch.stack(forward_filtered, dim=1)
        x_fwd_cell = torch.stack(forward_cells, dim=1) if forward_cells else None
        x_pred = x_fwd if self.bidirectional else torch.stack(causal_base, dim=1)
        if self.bidirectional:
            if not "lstm" in self.cell_type:
                self.rnn_bwd.set_state(False, y.shape[0], self.rnn_fwd.state)
            else:
                self.rnn_bwd.set_state(
                    False, y.shape[0], (self.rnn_fwd.state, self.rnn_fwd.cell_state)
                )
            backward_states = [None] * recur_len
            for i in range(recur_len):
                index = recur_len - 1 - i
                backward_states[index] = self.rnn_bwd(y[:, index, :])
            x_pred = torch.cat((x_fwd, torch.stack(backward_states, dim=1)), dim=-1)
        C_pred = self.C(x_pred)
        Cp_pred = None
        if self.Cp is not None:
            if isinstance(self.Cp, models.MLP):
                x_in_ph = x_pred.view(x_pred.shape[0], -1)
            else:
                x_in_ph = x_pred
            Cp_pred = self.Cp(x_in_ph)
        C_forward, decoder_forward, forward_states = ({}, {}, {})
        if self.forward_steps and compute_forward:
            detach_start = self.indep_multiple_steps_ahead or detach_forward_start
            rollout_start = x_fwd.detach() if detach_start else x_fwd
            rollout_cell = x_fwd_cell
            if rollout_cell is not None and detach_start:
                rollout_cell = rollout_cell.detach()
            mapped_forward_inputs = None
            if self.K_fw is not None:
                if not forward_inputs:
                    raise ValueError(
                        "sepKFw requires stage-1 forward states during stage-2 rollout"
                    )
                mapped_forward_inputs = {
                    step: self.K_fw(values.detach() if detach_forward_start else values)
                    for step, values in forward_inputs.items()
                }
            all_forward_states = self.A_fw.rollout(
                rollout_start,
                max(self.forward_steps),
                cell_state=rollout_cell,
                forward_inputs=mapped_forward_inputs,
            )
            for step in self.forward_steps:
                readout_state = (
                    all_forward_states[step].detach()
                    if detach_forward_dynamics
                    else all_forward_states[step]
                )
                forward_states[step] = readout_state
                C_forward[step] = self._apply_forward_readout(
                    self.C, self.C_fw, readout_state, self.C_config.input_size
                )
                if self.decoder is not None:
                    decoder_forward[step] = self._apply_forward_readout(
                        self.decoder,
                        self.decoder_fw,
                        readout_state,
                        self.decoder_config.input_size,
                    )
        if _TIME_TESTS:
            rnn_end = time.time()
            print(f"RNN time: {rnn_end - rnn_start}")
        if self.decoder is None:
            base = (C_pred, x_pred, Cp_pred)
            return (base, C_forward, decoder_forward, forward_states)
        if _TIME_TESTS:
            decoder_start = time.time()
        decoder_pred = self.decoder(x_pred.detach())
        if _TIME_TESTS:
            decoder_end = time.time()
            print(f"decoder time: {decoder_end - decoder_start}")
        base = (C_pred, x_pred, decoder_pred, Cp_pred)
        return (base, C_forward, decoder_forward, forward_states)

    @staticmethod
    def _apply_forward_readout(base_readout, forward_readout, state, input_size):
        """Apply a separate head, a directional head, or a zero-padded joint head."""
        if forward_readout is not None:
            return forward_readout(state)
        if isinstance(base_readout, _BidirectionalReadout):
            return base_readout.forward_readout(state)
        if input_size == state.shape[-1]:
            return base_readout(state)
        if input_size == 2 * state.shape[-1]:
            return base_readout(torch.cat((state, torch.zeros_like(state)), dim=-1))
        raise ValueError(
            f"Forward state width {state.shape[-1]} is incompatible with shared readout input width {input_size}"
        )

    def forward(self, y, x_init=False):
        """Backward-compatible base forward; auxiliary outputs use ``forward_aux``."""
        return self._forward_impl(y, x_init, compute_forward=False)[0]

    def forward_aux(
        self,
        y,
        x_init=False,
        forward_inputs=None,
        detach_forward_start=False,
        detach_forward_dynamics=False,
        compute_forward=True,
    ):
        """Return ``(base, primary_forward, secondary_forward, states_forward)``."""
        return self._forward_impl(
            y,
            x_init,
            forward_inputs=forward_inputs,
            detach_forward_start=detach_forward_start,
            detach_forward_dynamics=detach_forward_dynamics,
            compute_forward=compute_forward,
        )
