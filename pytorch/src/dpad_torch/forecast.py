"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

A separately fitted autonomous forecaster with separate forward readouts.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from ._core.forward_prediction import AutonomousForwardTransition
from ._core.downstream import fit_cached_downstream
from ._core.torch_models.models import MLP
from ._core.datasets.timeseries_dataset import create_dataloader_from_trials
from .model import (
    DPADModel,
    _Trainer,
    aligned,
    as_trials,
    clear_states,
    dense,
    run_training,
    set_seed,
    split_indices,
    trial_stack,
)


class DownstreamForecaster:
    """Train A_fw, Cy_fw and Cz_fw on a frozen copy of a fitted DPAD model.

    Both forward readouts are always separate; base decoders are never reused.
    Forecasting uses stage-1 forward states, with 0 < n1 <= nx.
    """

    def __init__(
        self,
        base_model,
        *,
        horizons=tuple(range(1, 11)),
        horizon_weights=None,
        cell_type=None,
        A_fw_args=None,
        Cy_fw_args=None,
        Cz_fw_args=None,
        seed=42,
    ):
        base_model._check_fitted()
        if not 0 < base_model.n1 <= base_model.nx:
            raise ValueError("Downstream forecasting requires 0 < n1 <= nx")
        raw_steps = tuple(horizons)
        steps = tuple(int(v) for v in raw_steps)
        if (
            not steps
            or any(a != b for a, b in zip(raw_steps, steps))
            or any(v < 1 for v in steps)
            or len(set(steps)) != len(steps)
            or steps != tuple(sorted(steps))
        ):
            raise ValueError("horizons must be unique, increasing positive integers")
        clear_states(base_model.core)
        self.base = copy.deepcopy(base_model)
        if hasattr(self.base, "downstream_forecaster"):
            del self.base.downstream_forecaster
        self.seed = int(seed)
        self.horizons = steps
        weights = (
            np.ones(len(steps))
            if horizon_weights is None
            else np.asarray(horizon_weights)
        )
        if (
            weights.shape != (len(steps),)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError(
                "Require nonnegative finite horizon weights with positive sum"
            )
        cell_type = cell_type or self.base.config_["cell_type"]
        cell_type = "mlp" if cell_type == "rnn" else cell_type
        A_fw_args = copy.deepcopy(
            self.base.config_["A_args"] if A_fw_args is None else A_fw_args
        )
        Cy_fw_args = copy.deepcopy(
            self.base.config_["Cy_args"] if Cy_fw_args is None else Cy_fw_args
        )
        Cz_fw_args = copy.deepcopy(
            self.base.config_["Cz_args"] if Cz_fw_args is None else Cz_fw_args
        )
        for readout in (Cy_fw_args, Cz_fw_args):
            readout.pop("use_bias", None)
            readout["bias"] = True
        self.config_ = dict(
            horizons=list(steps),
            horizon_weights=weights.tolist(),
            cell_type=cell_type,
            A_fw_args=A_fw_args,
            Cy_fw_args=Cy_fw_args or {},
            Cz_fw_args=Cz_fw_args or {},
            seed=self.seed,
        )
        self.history_ = {}
        self.fitted_ = False
        set_seed(self.seed)
        for parameter in self.base.core.parameters():
            parameter.requires_grad_(False)
        stage = self.base.core.stage_1
        self.base.core.forward_steps = steps
        self.base.core.forward_loss_weights = tuple(weights)
        self.base.core.stage1_loss3_forward = True
        self.base.core.separate_Cy_fw = True
        self.base.core.separate_Cz_fw = True
        stage.forward_steps = steps
        stage.forward_loss_weights = tuple(weights)
        stage.A_fw = AutonomousForwardTransition(
            stage.rnn_fwd.state_size,
            dense(A_fw_args, self.base.n1, self.base.n1, bias=False),
            cell_type,
        )
        stage.decoder_fw = MLP(
            dense(
                Cy_fw_args,
                self.base.n1,
                self.base.ny,
                bias=True,
                observation=self.base.config_["YType"],
            )
        )
        stage.C_fw = MLP(
            dense(
                Cz_fw_args,
                self.base.n1,
                self.base.nz,
                bias=True,
                observation=self.base.config_["ZType"],
            )
        )
        self.base.core.to(self.base.device)

    def fit(
        self,
        Y,
        Z,
        Y_forward=None,
        Z_forward=None,
        *,
        epochs=350,
        batch_size=64,
        optimizer_name="AdamW",
        optimizer_args=None,
        learning_rate=1e-3,
        weight_decay=1e-4,
        n_restarts=1,
        context_length=64,
        stride=None,
        Y_validation=None,
        Z_validation=None,
        Y_forward_validation=None,
        Z_forward_validation=None,
        validation_set_ratio=0.2,
        early_stopping_patience=128,
        include_within_trial=False,
        verbose=False,
    ):
        """Fit forward components only; every input array is time first.

        Y_forward and Z_forward are loss-only labels from the same trials.
        No observed sequence is extended with these labels.
        """
        if epochs < 1 or batch_size < 1 or early_stopping_patience < 1:
            raise ValueError("epochs, batch_size and patience must be positive")
        if (Y_forward is None) != (Z_forward is None):
            raise ValueError("Provide both future arrays or neither")
        if Y_forward is None:
            from dpad_shared import forecast_windows

            Y, Z, Y_forward, Z_forward = forecast_windows(
                Y,
                Z,
                context_length=context_length,
                stride=stride,
                horizons=self.horizons,
            )
            if Y_validation is not None:
                (
                    Y_validation,
                    Z_validation,
                    Y_forward_validation,
                    Z_forward_validation,
                ) = forecast_windows(
                    Y_validation,
                    Z_validation,
                    context_length=context_length,
                    stride=stride,
                    horizons=self.horizons,
                )
        y, z = as_trials(Y, name="Y"), as_trials(Z, name="Z")
        yf, zf = as_trials(Y_forward, name="Y_forward"), as_trials(
            Z_forward, name="Z_forward"
        )
        aligned(y, z, "Y/Z")
        aligned(yf, zf, "Y_forward/Z_forward")
        if (
            len(y) != len(yf)
            or yf[0].shape[1] != self.base.ny
            or zf[0].shape[1] != self.base.nz
        ):
            raise ValueError(
                "Future labels must match observed trials and feature dimensions"
            )
        if any(v.shape[0] < max(self.horizons) for v in yf):
            raise ValueError("Future labels do not cover every requested horizon")
        if self.base.config_["YType"] == "poisson" and any(np.any(v < 0) for v in yf):
            raise ValueError("Poisson forward labels must be nonnegative")
        if self.base.config_["ZType"] == "poisson" and any(np.any(v < 0) for v in zf):
            raise ValueError("Poisson forward labels must be nonnegative")
        arrays = (y, z, yf, zf)
        if Y_validation is None:
            train_idx, val_idx = split_indices(len(y), validation_set_ratio)
            train = tuple([v[i] for i in train_idx] for v in arrays)
            val = tuple([v[i] for i in val_idx] for v in arrays)
        else:
            val_values = (
                Y_validation,
                Z_validation,
                Y_forward_validation,
                Z_forward_validation,
            )
            if any(v is None for v in val_values):
                raise ValueError("Provide all four validation arrays")
            train = arrays
            val = tuple(as_trials(v) for v in val_values)
            aligned(val[0], val[1], "validation Y/Z")
            aligned(val[2], val[3], "validation future Y/Z")
            if len(val[0]) != len(val[2]) or any(
                v.shape[0] < max(self.horizons) for v in val[2]
            ):
                raise ValueError(
                    "Validation future labels must match trials and horizons"
                )

        def loader(arrays, shuffle):
            ys, zs, future_y, future_z = arrays
            return create_dataloader_from_trials(
                trial_stack(self.base._encode_inputs(ys), "Y"),
                z=trial_stack(self.base._scale_z(zs), "Z"),
                y_target=trial_stack(self.base._scale_y(ys), "Y_target"),
                y_forward=trial_stack(self.base._scale_y(future_y), "Y_forward"),
                z_forward=trial_stack(self.base._scale_z(future_z), "Z_forward"),
                batch_size=batch_size,
                shuffle=shuffle,
            )

        if optimizer_name != "AdamW":
            raise ValueError("Downstream fitting uses AdamW")
        self.base.core.forward_within = bool(include_within_trial)
        opt = {
            "lr": learning_rate,
            "weight_decay": weight_decay,
            **(optimizer_args or {}),
        }
        trainer = _Trainer(
            self.base.core,
            stage_1=True,
            stage_2=False,
            downstream_only=True,
            optimizer=getattr(torch.optim, optimizer_name),
            optim_kwargs=opt,
            stage1_loss3_optim_kwargs=opt,
            verbose=1 if verbose else 1000000,
        )
        trainer._configure_phase_trainability("stage_1_loss3")
        histories = fit_cached_downstream(
            trainer,
            loader(train, False),
            loader(val, False),
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            learning_rate=opt["lr"],
            weight_decay=opt["weight_decay"],
            seed=self.seed,
            n_restarts=n_restarts,
        )
        self.history_ = {
            key: histories[f"{key}_stage_1_loss3"].tolist()
            for key in ("loss", "val_loss", "gradient_norm")
        }
        self.training_config_ = self.base.core.downstream_training_config_
        self.restart_records_ = self.base.core.downstream_restart_records_
        self.selected_restart_seed_ = self.base.core.downstream_selected_seed_
        self.best_epoch_ = self.base.core.downstream_best_epoch_
        self.fitted_ = True
        return self

    def predict(self, Y, *, n_steps=None, batch_size=64):
        """Return future predictions {'y': ..., 'z': ...} without future labels.

        Trial inputs return arrays of shape trials x horizon x features. A
        single 2-D sequence returns horizon x features.
        """
        if not self.fitted_:
            raise RuntimeError("Fit or load the forecaster first")
        requested_steps = n_steps
        selected = (
            self.horizons if n_steps is None else tuple(range(1, int(n_steps) + 1))
        )
        n_steps = max(self.horizons) if n_steps is None else int(n_steps)
        if n_steps < 1 or batch_size < 1:
            raise ValueError("n_steps and batch_size must be positive")
        single = isinstance(Y, np.ndarray) and Y.ndim == 2
        trials = self.base._encode_inputs(as_trials(Y, name="Y"))
        result = {"y": [], "z": []}
        stage = self.base.core.stage_1
        self.base.core.eval()
        with torch.no_grad():
            for start in range(0, len(trials), batch_size):
                chunk = trials[start : start + batch_size]
                if len({v.shape for v in chunk}) != 1:
                    for trial in as_trials(Y)[start : start + batch_size]:
                        predicted = self.predict(
                            trial, n_steps=requested_steps, batch_size=1
                        )
                        for name in result:
                            result[name].append(predicted[name][None])
                    continue
                inputs = torch.as_tensor(np.stack(chunk), device=self.base.device)
                stage.rnn_fwd.set_state(True, len(inputs))
                mapped = stage.K(inputs)
                for time in range(inputs.shape[1]):
                    stage.rnn_fwd(mapped[:, time])
                state = stage.rnn_fwd.state
                cell = getattr(stage.rnn_fwd, "cell_state", None)
                state = state[-1] if state.ndim == 3 else state
                if cell is not None:
                    cell = cell[-1]
                states = stage.A_fw.rollout(state, n_steps, cell_state=cell)
                ys = torch.stack([stage.decoder_fw(states[h]) for h in selected], dim=1)
                zs = torch.stack([stage.C_fw(states[h]) for h in selected], dim=1)
                result["y"].append(ys.cpu().numpy())
                result["z"].append(zs.cpu().numpy())
        clear_states(self.base.core)
        result = {k: np.concatenate(v) for k, v in result.items()}
        result["y"] = np.asarray(self.base._scale_y(list(result["y"]), inverse=True))
        result["z"] = np.asarray(self.base._scale_z(list(result["z"]), inverse=True))
        if any(not np.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("Non-finite forward prediction")
        return {k: v[0] if single else v for k, v in result.items()}

    def _payload(self):
        if not self.fitted_:
            raise RuntimeError("Fit the forecaster before saving")
        base_payload = self.base._payload()
        prefixes = ("stage_1.A_fw.", "stage_1.C_fw.", "stage_1.decoder_fw.")
        base_payload["state_dict"] = {
            k: v
            for k, v in base_payload["state_dict"].items()
            if not k.startswith(prefixes)
        }
        return dict(
            format_version=1,
            kind="forecast",
            config=self.config_,
            base=base_payload,
            training_config=self.training_config_,
            history=self.history_,
            restart_records=getattr(self, "restart_records_", []),
            best_epoch=getattr(self, "best_epoch_", None),
            selected_restart_seed=getattr(self, "selected_restart_seed_", self.seed),
            state_dict={
                k: v.detach().cpu() for k, v in self.base.core.state_dict().items()
            },
        )

    def save(self, path):
        payload = self._payload()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path, *, device="cpu"):
        payload = torch.load(path, map_location=device, weights_only=True)
        return cls._from_payload(payload, device)

    @classmethod
    def _from_payload(cls, payload, device="cpu"):
        if payload.get("kind") != "forecast" or payload.get("format_version") != 1:
            raise ValueError("Unsupported forecast checkpoint")
        obj = cls(DPADModel._from_payload(payload["base"], device), **payload["config"])
        obj.base.core.load_state_dict(payload["state_dict"])
        obj.history_, obj.training_config_ = (
            payload["history"],
            payload["training_config"],
        )
        obj.base.core.forward_within = obj.training_config_["include_within_trial"]
        obj.fitted_ = True
        obj.restart_records_ = payload.get("restart_records", [])
        obj.best_epoch_ = payload.get("best_epoch")
        obj.selected_restart_seed_ = payload.get("selected_restart_seed", obj.seed)
        return obj
