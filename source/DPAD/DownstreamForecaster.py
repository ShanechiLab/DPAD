"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Autonomous forecasting from frozen forward DPAD states.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import tensorflow as tf


def _trials(values, time_first=True, name="data"):
    if values is None:
        raise ValueError(f"{name} is required")
    if isinstance(values, (list, tuple)):
        arrays = [np.asarray(v, dtype=np.float32) for v in values]
    else:
        value = np.asarray(values, dtype=np.float32)
        arrays = [value] if value.ndim == 2 else list(value)
    if not time_first:
        arrays = [v.T for v in arrays]
    if not arrays or any(v.ndim != 2 or min(v.shape) < 1 for v in arrays):
        raise ValueError(f"{name} must contain nonempty time-by-feature trials")
    if len({v.shape for v in arrays}) != 1:
        raise ValueError(f"{name} requires equal-length trials")
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError(f"{name} contains non-finite values")
    return np.stack(arrays)


def _kind(value):
    value = {None: "gaussian", "cont": "gaussian", "count_process": "poisson"}.get(
        value, value
    )
    if value not in ("gaussian", "poisson"):
        raise ValueError("Forecast observations must be Gaussian or Poisson")
    return value


def base_signature(base):
    """Hash actual fitted base weights, excluding all downstream objects."""
    if base is None:
        return None
    digest = hashlib.sha256()

    def add(value):
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())

    for name in ("model1", "model1_Cy", "model1_FCy", "model2", "model2_Cz"):
        part = getattr(base, name, None)
        if part is not None:
            for weight in part.model.get_weights():
                add(weight)
    # Both encoding and readout units depend on the saved normalization.
    for field in ("YPrepMap", "ZPrepMap"):
        prep = getattr(base, field, None)
        for mapping in getattr(prep, "maps", [prep]):
            if mapping is not None:
                for name in (
                    "W",
                    "b",
                    "removed_inds",
                    "replacement_vals",
                    "to_replace_vals",
                ):
                    value = getattr(mapping, name, None)
                    if value is not None:
                        add(value)
    prep_model = getattr(base, "yPrepModel", None)
    if prep_model is not None:
        for weight in prep_model.model.get_weights():
            add(weight)
    return digest.hexdigest()


class _Dense(tf.keras.layers.Layer):
    """Torch-compatible dense ordering and numerically safe Poisson link."""

    def __init__(self, n_in, n_out, args, bias, poisson=False, **kwargs):
        super().__init__(**kwargs)
        args = copy.deepcopy(args or {})
        units = args.pop("units", args.pop("hidden_layers", []))
        units = [units] if isinstance(units, int) else list(units)
        activation = args.pop("activation", "relu")
        if activation not in ("relu", "tanh", "sigmoid", "linear"):
            raise ValueError(f"Unsupported activation {activation}")
        bias = args.pop("use_bias", args.pop("bias", bias))
        dropout = args.pop("dropout", 0.0)
        dropout = (
            [float(dropout)] * len(units) + [0.0]
            if isinstance(dropout, (int, float))
            else list(dropout)
        )
        if len(dropout) != len(units) + 1 or any(
            not 0 <= value < 1 for value in dropout
        ):
            raise ValueError("dropout must be a probability or one per dense layer")
        norm = args.pop("norm", None)
        input_norm = args.pop("input_norm", None)
        input_dropout = args.pop("input_dropout", 0.0)
        if args:
            raise ValueError(f"Unsupported forward network options: {sorted(args)}")
        if norm not in (None, False, True, "ln") or input_norm not in (
            None,
            False,
            True,
            "ln",
        ):
            raise ValueError("Forward normalization supports None/False or True/'ln'")
        self.blocks, self.linears = [], []
        self.poisson = poisson
        self.output_dropout = (
            tf.keras.layers.Dropout(dropout[-1]) if dropout[-1] else None
        )
        self.output_norm = (
            tf.keras.layers.LayerNormalization(epsilon=1e-5) if norm else None
        )
        if input_norm:
            self.blocks.append(tf.keras.layers.LayerNormalization(epsilon=1e-5))
        if input_dropout:
            self.blocks.append(tf.keras.layers.Dropout(input_dropout))
        width = n_in
        for index, size in enumerate(units + [n_out]):
            # nn.Linear's default Kaiming-uniform(a=sqrt(5)) equals this bound.
            limit = 1 / np.sqrt(width)
            layer = tf.keras.layers.Dense(
                size,
                use_bias=bias,
                kernel_initializer=tf.keras.initializers.RandomUniform(-limit, limit),
                bias_initializer=tf.keras.initializers.RandomUniform(-limit, limit),
            )
            self.blocks.append(layer)
            self.linears.append(layer)
            if index < len(units):
                if activation != "linear":
                    self.blocks.append(tf.keras.layers.Activation(activation))
            if index < len(units) and dropout[index]:
                self.blocks.append(tf.keras.layers.Dropout(dropout[index]))
            width = size

    def call(self, values, training=False):
        for block in self.blocks:
            values = block(values, training=training)
        if self.poisson:
            clipped = tf.clip_by_value(values, -20.0, 15.0)
            values = tf.exp(values + tf.stop_gradient(clipped - values))
        if self.output_dropout is not None:
            values = self.output_dropout(values, training=training)
        if self.output_norm is not None:
            values = self.output_norm(values)
        return values


class _ForecastNetwork(tf.keras.Model):
    def __init__(self, config):
        super().__init__(name="downstream_forecaster")
        # Keras otherwise wraps nested dictionaries in Trackable containers,
        # mutating metadata that must remain plain/JSON-serializable.
        self.config = self._no_dependency(copy.deepcopy(config))
        nx = config["nx"]
        self.A_fw = _Dense(
            nx,
            4 * nx if config["cell_type"] == "lstm" else nx,
            config["A_fw_args"],
            False,
            name="A_fw",
        )
        self.Cy_fw = _Dense(
            nx,
            config["ny"],
            config["Cy_fw_args"],
            True,
            config["YType"] == "poisson",
            name="Cy_fw",
        )
        self.Cz_fw = _Dense(
            nx,
            config["nz"],
            config["Cz_fw_args"],
            True,
            config["ZType"] == "poisson",
            name="Cz_fw",
        )
        self([tf.zeros((1, 1, nx)), tf.zeros((1, 1, nx))])

    def call(self, inputs, training=False):
        h, c = inputs
        y, z = [], []
        for step in range(1, max(self.config["horizons"]) + 1):
            proposal = self.A_fw(h, training=training)
            if self.config["cell_type"] == "lstm":
                i, f, g, o = tf.split(proposal, 4, axis=-1)
                c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(g)
                h = tf.sigmoid(o) * tf.tanh(c)
            elif self.config["cell_type"] == "gru":
                h = 0.5 * h + 0.5 * tf.tanh(proposal)
            else:
                h = proposal
            if step in self.config["horizons"]:
                y.append(self.Cy_fw(h, training=training))
                z.append(self.Cz_fw(h, training=training))
        return {"y": tf.stack(y, axis=-2), "z": tf.stack(z, axis=-2)}


class DownstreamForecaster:
    """Fit fresh autonomous dynamics and separate readouts on a frozen DPAD.

    fit/predict take time-first trial arrays. fit_cached additionally permits
    matched-framework experiments with identical frozen h/c tensors. The base
    uses stage-1 forward states, with 0 < n1 <= nx.
    """

    def __init__(
        self,
        base_model=None,
        *,
        nx=None,
        ny=None,
        nz=None,
        cell_type=None,
        YType=None,
        ZType=None,
        horizons=range(1, 11),
        horizon_weights=None,
        A_fw_args=None,
        Cy_fw_args=None,
        Cz_fw_args=None,
        seed=42,
    ):
        self.base_model = base_model
        if base_model is not None:
            if not 0 < base_model.n1 <= base_model.nx:
                raise ValueError("Downstream forecasting requires 0 < n1 <= nx")
            if getattr(base_model, "nu", 0) or getattr(base_model, "has_Dyz", False):
                raise ValueError(
                    "Downstream forecasting does not accept external/feedthrough inputs"
                )
            nx, ny, nz = base_model.n1, base_model.ny, base_model.nz
            YType, ZType = base_model.YType, base_model.ZType
            cell_type = cell_type or ("lstm" if base_model.LSTM_cell else "mlp")
            allowed = {
                "units",
                "hidden_layers",
                "use_bias",
                "bias",
                "activation",
                "dropout",
                "norm",
                "input_norm",
                "input_dropout",
            }

            def inherited(name, fallback, readout=False):
                args = getattr(base_model, name, None) or getattr(
                    base_model, fallback, {}
                )
                result = {
                    key: copy.deepcopy(value)
                    for key, value in args.items()
                    if key in allowed
                }
                if readout:
                    result.pop("bias", None)
                    result["use_bias"] = True
                return result

            if A_fw_args is None:
                A_fw_args = inherited("A1_args", "A_args")
            if Cy_fw_args is None:
                Cy_fw_args = inherited("Cy1_args", "Cy_args", True)
            if Cz_fw_args is None:
                Cz_fw_args = inherited("Cz1_args", "Cz_args", True)
        if any(v is None or int(v) != v or v < 1 for v in (nx, ny, nz)):
            raise ValueError("Require positive nx, ny and nz, or a fitted base model")
        steps = list(horizons)
        if (
            not steps
            or any(int(v) != v or v < 1 for v in steps)
            or steps != sorted(set(steps))
        ):
            raise ValueError("horizons must be increasing unique positive integers")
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
                "Provide finite nonnegative horizon weights, with at least one positive"
            )
        cell_type = {None: "mlp", "rnn": "mlp"}.get(cell_type, cell_type)
        if cell_type not in ("mlp", "lstm", "gru"):
            raise ValueError("Forward cell_type must be mlp/rnn, lstm or gru")
        self.config_ = dict(
            nx=int(nx),
            ny=int(ny),
            nz=int(nz),
            cell_type=cell_type,
            YType=_kind(YType),
            ZType=_kind(ZType),
            horizons=[int(v) for v in steps],
            horizon_weights=weights.astype(float).tolist(),
            A_fw_args=copy.deepcopy(A_fw_args or {}),
            Cy_fw_args=copy.deepcopy(Cy_fw_args or {}),
            Cz_fw_args=copy.deepcopy(Cz_fw_args or {}),
            seed=int(seed),
        )
        tf.keras.utils.set_random_seed(seed)
        self.network = _ForecastNetwork(self.config_)
        self.history_ = {}
        self.fitted_ = False

    def encode(self, Y):
        """Return forward filtered h/c after every observed sample, never backward states."""
        if self.base_model is None:
            raise RuntimeError(
                "No encoder attached; use fit_cached/predict_from_states"
            )
        y = _trials(Y, name="Y")
        base = self.base_model
        if y.shape[-1] != base.ny:
            raise ValueError("Y feature count does not match the fitted encoder")
        prepared = []
        for trial in y:
            value = trial.copy()
            if getattr(base, "yPrepModel", None) is not None:
                value = base.yPrepModel.predict(value)
            if getattr(base, "YPrepMap", None) is not None:
                value = base.YPrepMap.apply(value.T).T
            prepared.append(value)
        values = tf.convert_to_tensor(np.stack(prepared), dtype=tf.float32)
        cell = base.model1.get_cells()["fw"]
        state = cell.get_initial_state(batch_size=len(values), dtype=tf.float32)
        if isinstance(state, (list, tuple)):
            state = state[0]
        h, c = [], []
        # applyRecursion, unlike predict(), returns the filtered state after y_t.
        # In particular, the final observed sample must be assimilated once.
        for time in range(values.shape[1]):
            state, hidden = cell.applyRecursion(state, values[:, time])
            h.append(hidden.numpy())
            c.append(
                state[:, self.config_["nx"] :].numpy()
                if base.LSTM_cell
                else np.zeros_like(hidden.numpy())
            )
        return {"h": np.stack(h, axis=1), "c": np.stack(c, axis=1)}

    def _prepare(self, states, Y, Z, Y_forward, Z_forward, include_within):
        y, z = _trials(Y, name="Y"), _trials(Z, name="Z")
        yf, zf = _trials(Y_forward, name="Y_forward"), _trials(
            Z_forward, name="Z_forward"
        )
        h = np.asarray(states["h"], dtype=np.float32)
        c = np.asarray(states.get("c", np.zeros_like(h)), dtype=np.float32)
        if (
            h.ndim != 3
            or h.shape != c.shape
            or h.shape[:2] != y.shape[:2]
            or h.shape[-1] != self.config_["nx"]
        ):
            raise ValueError(
                "States must be trial x observed-time x nx and align with Y"
            )
        if not np.isfinite(h).all() or not np.isfinite(c).all():
            raise ValueError("Cached states contain non-finite values")
        if (
            z.shape[:2] != y.shape[:2]
            or yf.shape[:2] != zf.shape[:2]
            or len(yf) != len(y)
        ):
            raise ValueError(
                "Observed and future arrays must match trials/time within each window"
            )
        if (y.shape[-1], z.shape[-1], yf.shape[-1], zf.shape[-1]) != (
            self.config_["ny"],
            self.config_["nz"],
            self.config_["ny"],
            self.config_["nz"],
        ):
            raise ValueError("Target feature dimensions do not match the readouts")
        if yf.shape[1] < max(self.config_["horizons"]):
            raise ValueError(
                "Future window is shorter than the largest requested horizon"
            )
        for kind, a, b in (
            (self.config_["YType"], y, yf),
            (self.config_["ZType"], z, zf),
        ):
            if kind == "poisson" and (np.any(a < 0) or np.any(b < 0)):
                raise ValueError("Poisson targets must be nonnegative spike counts")
        y, yf = self._transform(y, "y"), self._transform(yf, "y")
        z, zf = self._transform(z, "z"), self._transform(zf, "z")
        observed, future = np.concatenate([y, z], axis=-1), np.concatenate(
            [yf, zf], axis=-1
        )
        available = np.concatenate([observed, future], axis=1)
        sources = (
            np.arange(y.shape[1]) if include_within else np.array([y.shape[1] - 1])
        )
        target = np.zeros(
            (len(y), len(sources), len(self.config_["horizons"]), available.shape[-1]),
            np.float32,
        )
        mask = np.zeros((1, len(sources), len(self.config_["horizons"]), 1), np.float32)
        for index, step in enumerate(self.config_["horizons"]):
            indices = sources + step
            valid = indices < available.shape[1]
            target[:, valid, index] = available[:, indices[valid]]
            mask[:, valid, index] = 1
        return (h[:, sources], c[:, sources], target, np.repeat(mask, len(y), axis=0))

    def _transform(self, values, signal, inverse=False):
        if self.base_model is None:
            return values
        mapping = getattr(self.base_model, signal.upper() + "PrepMap", None)
        if mapping is None:
            return values
        apply = mapping.apply_inverse if inverse else mapping.apply
        return np.stack([apply(v.T).T for v in values]).astype(np.float32)

    def loss(self, arrays, training=False):
        h, c, target, mask = [tf.convert_to_tensor(v, dtype=tf.float32) for v in arrays]
        out = self.network([h, c], training=training)
        pieces = []
        offset = 0
        for key, width, kind in (
            ("y", self.config_["ny"], self.config_["YType"]),
            ("z", self.config_["nz"], self.config_["ZType"]),
        ):
            pred, true = out[key], target[..., offset : offset + width]
            tf.debugging.assert_all_finite(pred, "Non-finite forward prediction")
            if kind == "poisson":
                value = pred - true * tf.math.log(pred + 1e-8)
            else:
                value = tf.square(pred - true)
            pieces.append(value)
            offset += width
        elements = tf.concat(pieces, axis=-1) * mask
        means = tf.reduce_sum(elements, axis=[0, 1, 3]) / (
            tf.reduce_sum(mask, axis=[0, 1, 3]) * offset
        )
        weights = tf.constant(self.config_["horizon_weights"], dtype=tf.float32)
        return tf.reduce_sum(weights * means) / tf.reduce_sum(
            tf.cast(weights > 0, tf.float32)
        )

    def fit(
        self,
        Y,
        Z,
        Y_forward=None,
        Z_forward=None,
        *,
        Y_validation=None,
        Z_validation=None,
        Y_forward_validation=None,
        Z_forward_validation=None,
        context_length=64,
        stride=None,
        **kwargs,
    ):
        if (Y_forward is None) != (Z_forward is None):
            raise ValueError("Provide both future arrays or neither")
        if Y_forward is None:
            from dpad_shared import forecast_windows

            Y, Z, Y_forward, Z_forward = forecast_windows(
                Y,
                Z,
                context_length=context_length,
                stride=stride,
                horizons=self.config_["horizons"],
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
                    horizons=self.config_["horizons"],
                )
        signature = base_signature(self.base_model)
        states = self.encode(Y)
        val_states = self.encode(Y_validation) if Y_validation is not None else None
        self.fit_cached(
            states,
            Y,
            Z,
            Y_forward,
            Z_forward,
            states_validation=val_states,
            Y_validation=Y_validation,
            Z_validation=Z_validation,
            Y_forward_validation=Y_forward_validation,
            Z_forward_validation=Z_forward_validation,
            **kwargs,
        )
        if signature != base_signature(self.base_model):
            raise RuntimeError("Frozen base weights changed during downstream fitting")
        self.base_signature_ = signature
        return self

    def fit_cached(self, *args, n_restarts=1, restart_seeds=None, **kwargs):
        """Fit one or more fresh forecasting initializations; select on val NLL.

        Encoder states and the trial holdout stay fixed across restarts. The
        first initialization is preserved for explicit cross-backend weight
        comparisons. No official evaluation targets are used for selection.
        """
        if int(n_restarts) != n_restarts or n_restarts < 1:
            raise ValueError("n_restarts must be a positive integer")
        seeds = (
            list(restart_seeds)
            if restart_seeds is not None
            else [self.config_["seed"] + 10 * i for i in range(int(n_restarts))]
        )
        if (
            not seeds
            or any(int(seed) != seed or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("restart_seeds must be unique nonnegative integers")
        if restart_seeds is not None and n_restarts != 1 and len(seeds) != n_restarts:
            raise ValueError("n_restarts and restart_seeds disagree")
        config = copy.deepcopy(self.config_)
        best_score, best_weights, best_state = np.inf, None, None
        records = []
        for index, seed in enumerate(seeds):
            candidate = (
                self
                if index == 0 and seed == config["seed"]
                else DownstreamForecaster(
                    self.base_model, **{**config, "seed": int(seed)}
                )
            )
            candidate._fit_cached_once(*args, **kwargs)
            value = float(min(candidate.history_["val_loss"]))
            records.append(
                {
                    "seed": int(seed),
                    "validation_nll": value,
                    "best_epoch": candidate.best_epoch_,
                    "history": copy.deepcopy(candidate.history_),
                }
            )
            if value < best_score:
                best_score, best_weights = value, candidate.network.get_weights()
                best_state = {
                    key: copy.deepcopy(getattr(candidate, key))
                    for key in (
                        "config_",
                        "history_",
                        "best_epoch_",
                        "initial_loss_",
                        "initial_val_loss_",
                        "training_config_",
                        "fitted_",
                    )
                }
        self.__dict__.update(best_state)
        self.network.set_weights(best_weights)
        self.network.config["seed"] = self.config_["seed"]
        self.restart_records_ = records
        self.selected_restart_seed_ = self.config_["seed"]
        self.training_config_.update(
            n_restarts=len(seeds), restart_seeds=[int(v) for v in seeds]
        )
        return self

    def _fit_cached_once(
        self,
        states,
        Y,
        Z,
        Y_forward,
        Z_forward,
        *,
        states_validation=None,
        Y_validation=None,
        Z_validation=None,
        Y_forward_validation=None,
        Z_forward_validation=None,
        epochs=350,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=1e-4,
        epsilon=1e-8,
        early_stopping_patience=128,
        include_within_trial=False,
        validation_set_ratio=0.2,
        initialize_bias=True,
        shuffle=True,
    ):
        if (
            min(epochs, batch_size, early_stopping_patience) < 1
            or learning_rate <= 0
            or weight_decay < 0
        ):
            raise ValueError("Invalid downstream training settings")
        train = self._prepare(states, Y, Z, Y_forward, Z_forward, include_within_trial)
        if states_validation is None:
            order = np.random.RandomState(42).permutation(len(train[0]))
            n_val = int(np.ceil(len(order) * validation_set_ratio))
            if not 0 < n_val < len(order):
                raise ValueError("Validation split requires at least two trials")
            val = tuple(v[order[:n_val]] for v in train)
            train = tuple(v[order[n_val:]] for v in train)
        else:
            val = self._prepare(
                states_validation,
                Y_validation,
                Z_validation,
                Y_forward_validation,
                Z_forward_validation,
                include_within_trial,
            )
        if initialize_bias:
            # Train-only statistics, weighted exactly as Torch loss3 initialization.
            weights = np.asarray(self.config_["horizon_weights"])
            per_horizon = (train[2] * train[3]).sum(axis=(0, 1)) / train[3].sum(
                axis=(0, 1)
            )
            mean = np.sum(per_horizon * weights[:, None], axis=0) / weights.sum()
            offset = 0
            for readout, width, kind in (
                (self.network.Cy_fw, self.config_["ny"], self.config_["YType"]),
                (self.network.Cz_fw, self.config_["nz"], self.config_["ZType"]),
            ):
                bias = readout.linears[-1].bias
                if bias is None:
                    raise ValueError(
                        "Forward readouts need bias parameters for train-mean initialization"
                    )
                value = mean[offset : offset + width]
                bias.assign(
                    np.log(np.maximum(value, 1e-5)) if kind == "poisson" else value
                )
                offset += width
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=weight_decay, epsilon=epsilon
        )
        optimizer.exclude_from_weight_decay(
            var_list=[v for v in self.network.trainable_variables if v.shape.rank < 2]
        )
        variables = self.network.trainable_variables

        @tf.function
        def update(h, c, target, mask):
            with tf.GradientTape() as tape:
                loss = self.loss((h, c, target, mask), training=True)
            gradients = tape.gradient(loss, variables)
            if any(g is None for g in gradients):
                raise RuntimeError(
                    "A downstream parameter is disconnected from the forecasting loss"
                )
            for gradient in gradients:
                tf.debugging.assert_all_finite(
                    gradient, "Non-finite downstream gradient"
                )
            clipped, norm = tf.clip_by_global_norm(gradients, 1.0)
            optimizer.apply_gradients(zip(clipped, variables))
            return loss, norm

        self.history_ = {"loss": [], "val_loss": [], "gradient_norm": []}
        self.initial_loss_ = float(self.loss(train))
        self.initial_val_loss_ = float(self.loss(val))
        best, stale, best_weights = np.inf, 0, None
        rng = np.random.RandomState(self.config_["seed"])
        for epoch in range(int(epochs)):
            order = (
                rng.permutation(len(train[0])) if shuffle else np.arange(len(train[0]))
            )
            norms = []
            for start in range(0, len(order), int(batch_size)):
                batch = tuple(v[order[start : start + batch_size]] for v in train)
                _, norm = update(*batch)
                norms.append(float(norm))
            loss, val_loss = float(self.loss(train)), float(self.loss(val))
            if not np.isfinite([loss, val_loss, *norms]).all():
                raise FloatingPointError("Non-finite downstream loss/gradient")
            self.history_["loss"].append(loss)
            self.history_["val_loss"].append(val_loss)
            self.history_["gradient_norm"].append(float(np.mean(norms)))
            if val_loss < best:
                best, stale = val_loss, 0
                best_weights = self.network.get_weights()
                self.best_epoch_ = epoch
            else:
                stale += 1
            if stale >= early_stopping_patience:
                break
        self.network.set_weights(best_weights)
        self.fitted_ = True
        self.training_config_ = dict(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epsilon=epsilon,
            include_within_trial=include_within_trial,
            early_stopping_patience=early_stopping_patience,
            validation_set_ratio=validation_set_ratio,
            shuffle=shuffle,
        )
        return self

    def predict_from_states(self, states):
        h = np.asarray(states["h"], dtype=np.float32)
        c = np.asarray(states.get("c", np.zeros_like(h)), dtype=np.float32)
        if h.ndim == 2:
            h, c = h[:, None], c[:, None]
        if h.ndim != 3 or h.shape != c.shape or h.shape[-1] != self.config_["nx"]:
            raise ValueError("Expected aligned forward hidden/cell states")
        if not np.isfinite(h).all() or not np.isfinite(c).all():
            raise ValueError("Non-finite prediction state")
        outputs = self.network(
            [tf.constant(h[:, -1:]), tf.constant(c[:, -1:])], training=False
        )
        result = {
            key: self._transform(value.numpy()[:, 0], key, inverse=True)
            for key, value in outputs.items()
        }
        if not all(np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Non-finite forward prediction")
        return result

    def predict(self, Y):
        if not self.fitted_:
            raise RuntimeError("Fit or load the forecaster first")
        if hasattr(self, "base_signature_") and self.base_signature_ != base_signature(
            self.base_model
        ):
            raise RuntimeError(
                "The base model changed after downstream fitting; refit the forecaster"
            )
        result = self.predict_from_states(self.encode(Y))
        return (
            {key: value[0] for key, value in result.items()}
            if isinstance(Y, np.ndarray) and Y.ndim == 2
            else result
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_saved_weights"] = self.network.get_weights()
        state.pop("network")
        return state

    def __setstate__(self, state):
        weights = state.pop("_saved_weights")
        self.__dict__.update(state)
        self.network = _ForecastNetwork(self.config_)
        self.network.set_weights(weights)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            config=self.config_,
            history=self.history_,
            training=getattr(self, "training_config_", {}),
            fitted=self.fitted_,
            base_signature=getattr(self, "base_signature_", None),
            best_epoch=getattr(self, "best_epoch_", None),
            restart_records=getattr(self, "restart_records_", []),
            selected_restart_seed=getattr(self, "selected_restart_seed_", None),
        )
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                metadata=np.array(json.dumps(metadata)),
                **{f"weight_{i}": v for i, v in enumerate(self.network.get_weights())},
            )

    @classmethod
    def load(cls, path, base_model=None):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if base_model is not None and metadata.get("base_signature") not in (
                None,
                base_signature(base_model),
            ):
                raise ValueError(
                    "The supplied base model does not match this forecaster"
                )
            config = dict(metadata["config"])
            model = cls(base_model, **config)
            model.network.set_weights(
                [
                    archive[f"weight_{i}"]
                    for i in range(len(model.network.get_weights()))
                ]
            )
        model.history_, model.training_config_, model.fitted_ = (
            metadata["history"],
            metadata["training"],
            metadata["fitted"],
        )
        model.base_signature_ = metadata.get("base_signature")
        model.best_epoch_ = metadata.get("best_epoch")
        model.restart_records_ = metadata.get("restart_records", [])
        model.selected_restart_seed_ = metadata.get(
            "selected_restart_seed", model.config_["seed"]
        )
        return model
