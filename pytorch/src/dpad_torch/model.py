"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

A fit/predict interface around the original PyTorch DPAD primitives.
"""
from __future__ import annotations

import copy
import io
import math
import random
from contextlib import nullcontext, redirect_stderr
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ._core.dpad import DPAD
from ._core.dpad_trainer import DPADTrainer
from ._core.datasets.timeseries_dataset import create_dataloader_from_trials
from ._core.gaussian_smoother import GaussianSmoother
from ._core.torch_models.models import DenseConfig, StableExp


def as_trials(values, *, time_first=True, name="data"):
    """Convert one sequence, a trial stack, or a list into time-first trials."""
    if isinstance(values, (list, tuple)):
        trials = [np.asarray(v, dtype=np.float32) for v in values]
    else:
        values = np.asarray(values, dtype=np.float32)
        trials = [values] if values.ndim == 2 else list(values)
    if not trials or any(v.ndim != 2 or min(v.shape) == 0 for v in trials):
        raise ValueError(f"{name} must contain nonempty 2-D sequences")
    if not time_first:
        trials = [v.T for v in trials]
    if any(v.shape[1] != trials[0].shape[1] for v in trials):
        raise ValueError(f"{name} feature dimensions must agree across trials")
    if any(not np.isfinite(v).all() for v in trials):
        raise ValueError(f"{name} contains non-finite values")
    return trials


def trial_stack(trials, name):
    if len({v.shape for v in trials}) != 1:
        raise ValueError(f"{name}: training requires equal-length trials")
    return np.stack(trials)


def aligned(y, z, name):
    if len(y) != len(z) or any(a.shape[0] != b.shape[0] for a, b in zip(y, z)):
        raise ValueError(f"{name}: trial counts and time lengths must agree")


def split_indices(count, fraction, seed=42):
    if not 0 < fraction < 1 or count < 2:
        raise ValueError("Internal validation needs >=2 trials and a fraction in (0,1)")
    order = np.random.RandomState(seed).permutation(count)
    n_val = math.ceil(count * fraction)
    if n_val == count:
        raise ValueError("Validation split leaves no training trials")
    return order[n_val:], order[:n_val]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def observation_type(value):
    aliases = {"cont": "gaussian", "continuous": "gaussian", "count_process": "poisson"}
    value = aliases.get(value, value)
    if value not in ("gaussian", "poisson"):
        raise ValueError(
            "Observation type must be gaussian/cont or poisson/count_process"
        )
    return value


def dense(args, n_in, n_out, *, bias, observation=None):
    args = copy.deepcopy(args or {})
    if "use_bias" in args:
        args["bias"] = args.pop("use_bias")
    if "units" in args:
        if "hidden_layers" in args:
            raise ValueError("Use units or hidden_layers, not both")
        args["hidden_layers"] = args.pop("units")
    if isinstance(args.get("hidden_layers"), int):
        args["hidden_layers"] = [args["hidden_layers"]]
    activation = args.pop("activation", "relu")
    activations = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "linear": None,
    }
    if activation not in activations:
        raise ValueError(f"activation must be one of {tuple(activations)}")
    allowed = {
        "hidden_layers",
        "bias",
        "dropout",
        "norm",
        "kernel_regularizer",
        "input_dropout",
        "input_norm",
    }
    unknown = set(args) - allowed
    if unknown:
        raise ValueError(f"Unsupported network options: {sorted(unknown)}")
    args.setdefault("bias", bias)
    return DenseConfig(
        n_in,
        n_out,
        activation=activations[activation],
        output_activation=StableExp if observation == "poisson" else None,
        **args,
    )


def clear_states(core):
    for module in core.modules():
        for attribute in ("state", "cell_state"):
            if hasattr(module, attribute):
                setattr(module, attribute, None)


class _Trainer(DPADTrainer):
    def __init__(self, *args, downstream_only=False, **kwargs):
        self.downstream_only = downstream_only
        # The retained trainer constructs an unused decoder optimizer even when
        # stage 2 has no secondary decoder. Build only its real optimizer here.
        core = args[0]
        stage2_without_decoder = kwargs.get("stage_2", False) and not core.fit_Cz2
        if stage2_without_decoder:
            kwargs["stage_2"] = False
        super().__init__(*args, **kwargs)
        if stage2_without_decoder:
            import itertools

            self.stage_2 = True
            stage = core.stage_2
            modules = [stage.rnn_fwd, stage.C, stage.K]
            if core.bidirectional:
                modules.append(stage.rnn_bwd)
            modules += [
                module
                for module in (stage.A_fw, stage.C_fw, stage.K_fw)
                if module is not None
            ]
            self.optimizer_stg2_loss1 = kwargs["optimizer"](
                itertools.chain.from_iterable(
                    module.parameters() for module in modules
                ),
                **kwargs["optim_kwargs"],
            )
            self.optimizer_stg2_loss1.zero_grad(set_to_none=True)

    def _all_losses(self):
        if self.downstream_only:
            return [(self._stage_1_loss3, "stage_1_loss3")]
        return super()._all_losses()


def run_training(
    trainer, train_loader, val_loader, *, epochs, device, patience, verbose
):
    with nullcontext() if verbose else redirect_stderr(io.StringIO()):
        history = trainer._fit_sequential(
            epochs,
            train_loader,
            val_loader,
            device=torch.device(device),
            early_stopping_measure="val_loss" if val_loader is not None else "loss",
            early_stopping_patience=patience,
            start_from_epoch=0,
            restore_best_weights=True,
        )
    clear_states(trainer.model)
    return {key: np.asarray(value).tolist() for key, value in history.items()}


class DPADModel:
    """Causal or bidirectional DPAD with the established four-stage training.

    ``fit`` follows TensorFlow DPAD's default feature-by-time convention.
    Set ``time_first=True`` to fit time-by-feature sequences. ``predict`` always
    takes and returns time-by-feature sequences, as in TensorFlow DPAD.

    With ``bidirectional=True``, ``bidir_joint_readout=True`` retains the joint
    readout on concatenated states. Set it to False to train separate primary
    readouts, summed for Gaussian observations or multiplied for Poisson rates.
    """

    def __init__(self, *, device="cpu", seed=42):
        self.device = str(device)
        self.seed = int(seed)
        self.core = None
        self.history_ = {}

    @staticmethod
    def prepare_args(methodCode):
        """Parse the shared DPAD method-code syntax into supported fit options."""
        import inspect
        from dpad_shared.methods import prepare_args

        options = prepare_args(methodCode)
        defaults = prepare_args("DPAD")
        supported = inspect.signature(DPADModel.fit).parameters
        for key in list(options):
            if key not in supported:
                if options[key] != defaults.get(key):
                    raise ValueError(
                        f"PyTorch does not support method-code option {key}"
                    )
                del options[key]
        if options.get("batch_size") is None:
            options.pop("batch_size", None)
        if options.get("optimizer_args") is not None:
            opt = options["optimizer_args"]
            if "learning_rate" in opt:
                opt["lr"] = opt.pop("learning_rate")
        cz = options.setdefault("Cz_args", {})
        if "bias" not in cz and "use_bias" not in cz:
            cz["bias"] = False
        return options

    def _build(self, config):
        self.config_ = copy.deepcopy(config)
        c = self.config_
        c.setdefault("bidir_joint_readout", True)
        self.nx, self.n1 = c["nx"], c["n1"]
        self.ny, self.nz = c["ny"], c["nz"]
        self.bidirectional = c["bidirectional"]
        self.bidir_joint_readout = c["bidir_joint_readout"]
        self.core = DPAD(
            dense(
                {
                    **c["A_args"],
                    **(
                        {"bias": True, "use_bias": True}
                        if c.get("initialization") == "tensorflow"
                        and c["cell_type"] == "lstm"
                        else {}
                    ),
                },
                self.nx,
                self.nx,
                bias=False,
            ),
            dense(c["K_args"], self.ny, self.nx, bias=False),
            dense(c["Cy_args"], self.nx, self.ny, bias=False, observation=c["YType"]),
            self.nx,
            Cz_config=(
                dense(c["Cz_args"], self.nx, self.nz, bias=True, observation=c["ZType"])
                if self.nz
                else None
            ),
            n1=self.n1,
            fit_Cz2=bool(self.nz and c["allow_nonzero_Cz2"]),
            cell_type=c["cell_type"],
            bidirectional=c["bidirectional"],
            bidir_joint_readout=c["bidir_joint_readout"],
            Cy_observation_model=c["YType"],
            Cz_observation_model=c["ZType"],
            device=self.device,
        ).to(self.device)
        if c.get("initialization") == "tensorflow":
            self._initialize_base()

    def _initialize_base(self):
        """Use TF DPAD's initialization rules, not its random-number stream."""
        from ._core.custom_cells import LSTMCell, RNNCell

        with torch.no_grad():
            for module in self.core.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            for stage in (self.core.stage_1, self.core.stage_2):
                if stage is None:
                    continue
                for network in (stage.K, stage.C):
                    for layer in network.modules():
                        if isinstance(layer, nn.Linear):
                            nn.init.uniform_(layer.weight, -0.05, 0.05)
                for cell in (stage.rnn_fwd, getattr(stage, "rnn_bwd", None)):
                    if isinstance(cell, RNNCell):
                        for layer in cell.A.modules():
                            if isinstance(layer, nn.Linear):
                                nn.init.uniform_(layer.weight, -0.05, 0.05)
                        cell.initial_state.zero_()
                    elif isinstance(cell, LSTMCell):
                        cell.initial_hidden_state.zero_()
                        cell.initial_cell_state.zero_()
                        for layer in cell.A:
                            linears = [
                                m for m in layer.modules() if isinstance(m, nn.Linear)
                            ]
                            if len(linears) != 1:
                                raise ValueError(
                                    "TF-style LSTM initialization requires a linear gate map"
                                )
                            gate = linears[0]
                            nn.init.orthogonal_(gate.weight[:, : cell.state_size])
                            nn.init.xavier_uniform_(gate.weight[:, cell.state_size :])
                            if gate.bias is not None:
                                gate.bias[cell.state_size : 2 * cell.state_size].fill_(
                                    1
                                )

    def _smooth(self, trials):
        c = self.config_
        if c["smoothing_ms"] is None:
            return trials
        result = []
        for trial in trials:
            max_filter = max(0, int((len(trial) - 4) / 6))
            smoother = GaussianSmoother(
                std=c["smoothing_ms"] / 1000,
                Fs=1000 / c["bin_ms"],
                causal=c["smoothing_causal"],
                max_filterLen=max_filter,
            )
            result.append(smoother.apply(trial, axis=0).astype(np.float32))
        return result

    def _encode_inputs(self, trials):
        mean = np.asarray(self.normalization_["y_mean"], dtype=np.float32)
        scale = np.asarray(self.normalization_["y_scale"], dtype=np.float32)
        return [(v - mean) / scale for v in self._smooth(trials)]

    def _scale_z(self, trials, inverse=False):
        if trials is None:
            return None
        mean = np.asarray(self.normalization_["z_mean"], dtype=np.float32)
        scale = np.asarray(self.normalization_["z_scale"], dtype=np.float32)
        return [v * scale + mean if inverse else (v - mean) / scale for v in trials]

    def _scale_y(self, trials, inverse=False):
        if not self.config_.get("y_target_normalized", False):
            return trials
        mean = np.asarray(self.normalization_["y_mean"], dtype=np.float32)
        scale = np.asarray(self.normalization_["y_scale"], dtype=np.float32)
        return [v * scale + mean if inverse else (v - mean) / scale for v in trials]

    def fit(
        self,
        Y,
        Z=None,
        *,
        nx,
        n1=None,
        epochs=2500,
        batch_size=64,
        LSTM_cell=False,
        bidirectional=False,
        bidir_joint_readout=True,
        cell_type=None,
        A_args=None,
        K_args=None,
        Cy_args=None,
        Cz_args=None,
        YType="gaussian",
        ZType="gaussian",
        time_first=False,
        optimizer_name="AdamW",
        optimizer_args=None,
        Y_validation=None,
        Z_validation=None,
        Y_target=None,
        Y_target_validation=None,
        validation_set_ratio=0.2,
        early_stopping_patience=128,
        zscore_inputs=True,
        zscore_per_dim=False,
        normalize_poisson_inputs=False,
        allow_nonzero_Cz2=True,
        smoothing_ms=None,
        bin_ms=20,
        smoothing_causal=None,
        verbose=False,
        initialization="pytorch",
        block_samples=128,
        stage1_loss3_forward=False,
        downstream_args=None,
        Y_forward=None,
        Z_forward=None,
        Y_forward_validation=None,
        Z_forward_validation=None,
    ):
        if stage1_loss3_forward:
            from dpad_shared.forecast import fit_base_and_forward

            return fit_base_and_forward(self, locals())
        if (
            int(nx) != nx
            or nx < 1
            or epochs < 1
            or batch_size < 1
            or early_stopping_patience < 1
        ):
            raise ValueError("nx, epochs, batch_size and patience must be positive")
        if initialization not in ("pytorch", "tensorflow"):
            raise ValueError("initialization must be pytorch or tensorflow")
        if not isinstance(bidir_joint_readout, (bool, np.bool_)):
            raise ValueError("bidir_joint_readout must be a boolean")
        y = as_trials(Y, time_first=time_first, name="Y")
        z = as_trials(Z, time_first=time_first, name="Z") if Z is not None else None
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            from dpad_shared.tutorial_data import sequence_blocks

            if Y_validation is None:
                end = round(len(y[0]) * (1 - validation_set_ratio))
                Y_validation = y[0][end:] if time_first else y[0][end:].T
                if z is not None:
                    Z_validation = z[0][end:] if time_first else z[0][end:].T
                y = [y[0][:end]]
                z = [z[0][:end]] if z is not None else None
            y = list(sequence_blocks(y[0], block_samples)[0])
            z = list(sequence_blocks(z[0], block_samples)[0]) if z is not None else None
            if Y_target is not None:
                raise ValueError(
                    "Continuous Y_target should be supplied as aligned training blocks"
                )
            yv = as_trials(Y_validation, time_first=time_first)[0]
            Y_validation = sequence_blocks(yv, block_samples)[0]
            if Z_validation is not None:
                zv = as_trials(Z_validation, time_first=time_first)[0]
                Z_validation = sequence_blocks(zv, block_samples)[0]
            if not time_first:
                Y_validation = Y_validation.swapaxes(-1, -2)
                if Z_validation is not None:
                    Z_validation = Z_validation.swapaxes(-1, -2)
        if z is not None:
            aligned(y, z, "Y/Z")
        n1 = (int(nx) if z is not None else 0) if n1 is None else n1
        if int(n1) != n1 or not 0 <= n1 <= nx or (n1 and z is None):
            raise ValueError("Require 0 <= n1 <= nx, and Z when n1 > 0")
        y_type, z_type = observation_type(YType), observation_type(ZType)
        if y_type == "poisson" and any(np.any(v < 0) for v in y):
            raise ValueError("Poisson Y must be nonnegative spike counts")
        if z_type == "poisson" and z is not None and any(np.any(v < 0) for v in z):
            raise ValueError("Poisson Z must be nonnegative spike counts")
        cell_type = cell_type or ("lstm" if LSTM_cell else "rnn")
        if cell_type not in ("rnn", "lstm", "gru"):
            raise ValueError("cell_type must be rnn, lstm or gru")
        if smoothing_ms is not None and (smoothing_ms <= 0 or bin_ms <= 0):
            raise ValueError("smoothing_ms and bin_ms must be positive")
        target = (
            as_trials(Y_target, time_first=time_first, name="Y_target")
            if Y_target is not None
            else y
        )
        aligned(y, target, "Y/Y_target")
        if any(a.shape != b.shape for a, b in zip(y, target)):
            raise ValueError("Y_target must have the same shape as Y")
        if Y_validation is None:
            train_idx, val_idx = split_indices(len(y), validation_set_ratio)
            y_val = [y[i] for i in val_idx]
            target_val = [target[i] for i in val_idx]
            z_val = [z[i] for i in val_idx] if z is not None else None
            y = [y[i] for i in train_idx]
            target = [target[i] for i in train_idx]
            z = [z[i] for i in train_idx] if z is not None else None
        else:
            y_val = as_trials(Y_validation, time_first=time_first, name="Y_validation")
            if z is not None and Z_validation is None:
                raise ValueError("Z_validation is required with Y_validation")
            z_val = (
                as_trials(Z_validation, time_first=time_first, name="Z_validation")
                if z is not None
                else None
            )
            target_val = (
                as_trials(Y_target_validation, time_first=time_first)
                if Y_target_validation is not None
                else y_val
            )
            aligned(y_val, target_val, "validation target")
            if z_val is not None:
                aligned(y_val, z_val, "validation Y/Z")
        set_seed(self.seed)
        cz_options = copy.deepcopy(Cz_args or {})
        if "bias" not in cz_options and "use_bias" not in cz_options:
            cz_options["bias"] = True
        config = dict(
            nx=int(nx),
            n1=int(n1),
            ny=y[0].shape[1],
            nz=z[0].shape[1] if z is not None else 0,
            cell_type=cell_type,
            bidirectional=bool(bidirectional),
            bidir_joint_readout=bool(bidir_joint_readout),
            YType=y_type,
            ZType=z_type,
            A_args=A_args or {},
            K_args=K_args or {},
            Cy_args=Cy_args or {},
            Cz_args=cz_options,
            allow_nonzero_Cz2=allow_nonzero_Cz2,
            smoothing_ms=smoothing_ms,
            bin_ms=bin_ms,
            smoothing_causal=(
                not bidirectional
                if smoothing_causal is None
                else bool(smoothing_causal)
            ),
            y_target_normalized=y_type == "gaussian",
            normalize_poisson_inputs=bool(normalize_poisson_inputs),
            initialization=initialization,
        )
        self._build(config)
        smoothed = np.concatenate(self._smooth(y))
        normalize_y = zscore_inputs and (
            y_type == "gaussian" or normalize_poisson_inputs
        )
        y_mean = smoothed.mean(axis=0) if normalize_y else np.zeros(self.ny)
        y_scale = (
            smoothed.std(axis=0)
            if zscore_per_dim
            else np.full(self.ny, (smoothed - y_mean).std())
        )
        y_scale = (
            np.where(y_scale > 1e-8, y_scale, 1) if normalize_y else np.ones(self.ny)
        )
        z_cat = np.concatenate(z) if z is not None else np.empty((1, 0))
        z_mean = (
            z_cat.mean(axis=0)
            if self.nz and z_type == "gaussian" and zscore_inputs
            else np.zeros(self.nz)
        )
        z_scale = (
            np.maximum(
                (
                    z_cat.std(axis=0)
                    if zscore_per_dim
                    else np.full(self.nz, (z_cat - z_mean).std())
                ),
                1e-8,
            )
            if self.nz and z_type == "gaussian" and zscore_inputs
            else np.ones(self.nz)
        )
        self.normalization_ = {
            k: np.asarray(v).tolist()
            for k, v in dict(
                y_mean=y_mean, y_scale=y_scale, z_mean=z_mean, z_scale=z_scale
            ).items()
        }

        def loader(ys, zs, targets, shuffle):
            return create_dataloader_from_trials(
                trial_stack(self._encode_inputs(ys), "Y"),
                z=trial_stack(self._scale_z(zs), "Z") if zs is not None else None,
                y_target=trial_stack(self._scale_y(targets), "Y_target"),
                batch_size=batch_size,
                shuffle=shuffle,
            )

        if optimizer_name not in ("Adam", "AdamW"):
            raise ValueError("optimizer_name must be Adam or AdamW")
        optim_args = {"lr": 1e-3, "weight_decay": 1e-6, **(optimizer_args or {})}
        trainer = _Trainer(
            self.core,
            stage_1=self.n1 > 0,
            stage_2=self.n1 < self.nx,
            optimizer=getattr(torch.optim, optimizer_name),
            optim_kwargs=optim_args,
            verbose=1 if verbose else 1000000,
        )
        self.training_config_ = dict(
            epochs=epochs,
            batch_size=batch_size,
            optimizer_name=optimizer_name,
            optimizer_args=optim_args,
            early_stopping_patience=early_stopping_patience,
            seed=self.seed,
            validation_set_ratio=validation_set_ratio,
        )
        self.history_ = run_training(
            trainer,
            loader(y, z, target, True),
            loader(y_val, z_val, target_val, False),
            epochs={name: int(epochs) for _, name in trainer._all_losses()},
            device=self.device,
            patience=early_stopping_patience,
            verbose=verbose,
        )
        return self

    def predict(self, Y, *, batch_size=64):
        """Return (z_prediction, y_prediction, states), always time first."""
        self._check_fitted()
        single = isinstance(Y, np.ndarray) and Y.ndim == 2
        stacked = isinstance(Y, np.ndarray) and Y.ndim == 3
        trials = as_trials(Y, time_first=True, name="Y")
        if trials[0].shape[1] != self.ny:
            raise ValueError(f"Expected {self.ny} input features")
        self.core.eval()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        yp, zp, xp = [None] * len(trials), [None] * len(trials), [None] * len(trials)
        encoded = self._encode_inputs(trials)
        groups = {}
        for index, values in enumerate(encoded):
            groups.setdefault(values.shape, []).append(index)
        with torch.no_grad():
            for indices in groups.values():
                for start in range(0, len(indices), batch_size):
                    subset = indices[start : start + batch_size]
                    values = np.stack([encoded[i] for i in subset])
                    out = self.core(torch.as_tensor(values, device=self.device), True)
                    for local, index in enumerate(subset):
                        yp[index] = out["y"][local].cpu().numpy()
                        xp[index] = out["x"][local].cpu().numpy()
                        if self.nz:
                            zp[index] = out["z"][local].cpu().numpy()
        zp = self._scale_z(zp, inverse=True) if self.nz else None
        yp = self._scale_y(yp, inverse=True)
        clear_states(self.core)

        def restore(values):
            return (
                None
                if values is None
                else values[0] if single else np.stack(values) if stacked else values
            )

        return restore(zp), restore(yp), restore(xp)

    def _check_fitted(self):
        if self.core is None or not hasattr(self, "normalization_"):
            raise RuntimeError("Fit or load the model first")

    def fit_forward(
        self, Y, Z, Y_forward=None, Z_forward=None, *, model_args=None, **kwargs
    ):
        """Fit autonomous dynamics and separate readouts on frozen stage-1 states."""
        from .forecast import DownstreamForecaster

        forecaster = DownstreamForecaster(self, **(model_args or {}))
        forecaster.fit(Y, Z, Y_forward, Z_forward, **kwargs)
        self.downstream_forecaster = forecaster
        return forecaster

    def predict_forward(self, Y, **kwargs):
        """Predict beyond the last observation; future labels are never inputs."""
        if not hasattr(self, "downstream_forecaster"):
            raise RuntimeError("Call fit_forward before predict_forward")
        return self.downstream_forecaster.predict(Y, **kwargs)

    def _payload(self):
        self._check_fitted()
        payload = dict(
            format_version=1,
            kind="dpad",
            config=self.config_,
            seed=self.seed,
            normalization=self.normalization_,
            training_config=self.training_config_,
            history=self.history_,
            state_dict={k: v.detach().cpu() for k, v in self.core.state_dict().items()},
        )
        if getattr(self, "downstream_forecaster", None) is not None:
            payload["downstream"] = self.downstream_forecaster._payload()
        return payload

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._payload(), path)
        return path

    saveToFile = save

    @classmethod
    def _from_payload(cls, payload, device="cpu"):
        if payload.get("format_version") != 1 or payload.get("kind") != "dpad":
            raise ValueError("Unsupported DPAD checkpoint")
        model = cls(device=device, seed=payload["seed"])
        config = copy.deepcopy(payload["config"])
        cz = config.setdefault("Cz_args", {})
        if "bias" not in cz and "use_bias" not in cz:
            cz["bias"] = "y_target_normalized" not in config
        model._build(config)
        model.normalization_ = payload["normalization"]
        model.training_config_ = payload["training_config"]
        model.history_ = payload["history"]
        model.core.load_state_dict(payload["state_dict"])
        if "downstream" in payload:
            from .forecast import DownstreamForecaster

            model.downstream_forecaster = DownstreamForecaster._from_payload(
                payload["downstream"], device
            )
        return model

    @classmethod
    def load(cls, path, *, device="cpu"):
        return cls._from_payload(
            torch.load(path, map_location=device, weights_only=True), device
        )

    loadFromFile = load
