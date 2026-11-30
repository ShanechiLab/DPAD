"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Validation-fitted convex ensembles of future firing-rate predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ensemble_weights import fit_simplex_weights


def bits_per_spike(rates, spikes):
    """Poisson improvement over each neuron's constant empirical mean rate."""
    rates, spikes = np.asarray(rates, dtype=np.float64), np.asarray(
        spikes, dtype=np.float64
    )
    if rates.shape != spikes.shape or rates.ndim < 2:
        raise ValueError("rates and spikes must have matching sample-by-neuron shapes")
    if (
        not np.isfinite(rates).all()
        or not np.isfinite(spikes).all()
        or np.any(rates < 0)
        or np.any(spikes < 0)
    ):
        raise ValueError("Rates and spike counts must be finite and nonnegative")
    rate = np.maximum(rates, 1e-9)
    mean = np.maximum(spikes.reshape(-1, spikes.shape[-1]).mean(axis=0), 1e-9)
    total = spikes.sum()
    if total <= 0:
        raise ValueError("bits_per_spike is undefined for zero total spikes")
    return float(
        np.sum(spikes * (np.log(rate) - np.log(mean)) - rate + mean)
        / (total * np.log(2))
    )


class ForecastEnsemble:
    """Fit model weights using validation predictions and targets only.

    The same model weight applies to all neurons and to held-in/held-out
    outputs. Different inclusive, one-based horizon groups may have different
    weight vectors. predict() never accepts targets.
    """

    def fit(
        self,
        validation_predictions,
        validation_targets,
        *,
        model_names=None,
        top_k=40,
        ranking="fp_bps",
        validation_co_bps=None,
        horizon_groups=None,
        max_iterations=300,
        tolerance=1e-10,
    ):
        predictions = list(validation_predictions)
        if not predictions or top_k < 1 or max_iterations < 1 or tolerance <= 0:
            raise ValueError("Provide candidates and positive optimization settings")
        target_y, target_z = (
            np.asarray(validation_targets[k], dtype=np.float64) for k in ("y", "z")
        )
        if (
            target_y.ndim != 3
            or target_z.ndim != 3
            or target_y.shape[:2] != target_z.shape[:2]
        ):
            raise ValueError("Targets must be trial x horizon x features")
        targets = np.concatenate([target_y, target_z], axis=-1)
        arrays = []
        for candidate in predictions:
            y, z = (np.asarray(candidate[k], dtype=np.float64) for k in ("y", "z"))
            if y.shape != target_y.shape or z.shape != target_z.shape:
                raise ValueError("Every candidate must match the target shapes")
            arrays.append(np.concatenate([y, z], axis=-1))
        scores = np.asarray([bits_per_spike(v, targets) for v in arrays])
        if ranking == "joint":
            co = np.asarray(validation_co_bps, dtype=np.float64)
            if co.shape != scores.shape or not np.isfinite(co).all():
                raise ValueError(
                    "joint ranking requires one finite validation co-bps per candidate"
                )
            scores += co
        elif ranking != "fp_bps":
            raise ValueError("ranking must be fp_bps or joint")
        self.names_ = (
            list(model_names)
            if model_names is not None
            else [f"model_{i}" for i in range(len(arrays))]
        )
        if len(self.names_) != len(arrays) or len(set(self.names_)) != len(self.names_):
            raise ValueError("model_names must be unique and match the candidates")
        self.indices_ = np.argsort(-scores, kind="stable")[:top_k]
        self.horizon_count_ = targets.shape[1]
        self.groups_ = (
            [tuple(v) for v in horizon_groups]
            if horizon_groups is not None
            else [(1, self.horizon_count_)]
        )
        covered = [i for a, b in self.groups_ for i in range(a, b + 1)]
        if covered != list(range(1, self.horizon_count_ + 1)):
            raise ValueError(
                "horizon_groups must partition 1..H in order, without overlap"
            )
        self.weights_, self.optimization_ = [], []
        for start, end in self.groups_:
            x = np.stack(
                [arrays[i][:, start - 1 : end].reshape(-1) for i in self.indices_]
            )
            target = targets[:, start - 1 : end].reshape(-1)
            weight, info, _ = fit_simplex_weights(
                x, target, max_iterations, tolerance, 0.0
            )
            self.weights_.append(weight)
            self.optimization_.append(info)
        self.weights_ = np.asarray(self.weights_)
        self.ranking_ = ranking
        self.validation_scores_ = scores.tolist()
        return self

    def predict(self, predictions):
        """Apply fixed weights to an ordered list, or a name-keyed dictionary."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("Fit or load ensemble weights first")
        if isinstance(predictions, dict):
            predictions = [predictions[name] for name in self.names_]
        if len(predictions) != len(self.names_):
            raise ValueError("Pass the same ordered candidate list used during fit")
        result = {}
        for key in ("y", "z"):
            values = np.stack(
                [
                    np.asarray(predictions[i][key], dtype=np.float64)
                    for i in self.indices_
                ]
            )
            if (
                values.ndim != 4
                or values.shape[2] != self.horizon_count_
                or not np.isfinite(values).all()
                or np.any(values < 0)
            ):
                raise ValueError(
                    "Predicted rates must be finite, nonnegative, and trial x H x neurons"
                )
            output = np.empty(values.shape[1:], dtype=np.float64)
            for weights, (start, end) in zip(self.weights_, self.groups_):
                output[:, start - 1 : end] = np.tensordot(
                    weights, values[:, :, start - 1 : end], axes=(0, 0)
                )
            result[key] = output
        return result

    def combine_within_trial(self, predictions):
        """Combine ordinary model outputs using horizon-length-averaged weights."""
        weights = sum(
            (b - a + 1) / self.horizon_count_ * w
            for w, (a, b) in zip(self.weights_, self.groups_)
        )
        return np.tensordot(
            weights, np.stack([predictions[i] for i in self.indices_]), axes=(0, 0)
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            format_version=1,
            names=self.names_,
            groups=self.groups_,
            ranking=self.ranking_,
            horizon_count=self.horizon_count_,
            validation_scores=self.validation_scores_,
            optimization=self.optimization_,
        )
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                weights=self.weights_,
                indices=self.indices_,
                metadata=json.dumps(metadata),
            )
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(str(archive["metadata"]))
            if info.get("format_version") != 1:
                raise ValueError("Unsupported ensemble format")
            obj = cls()
            obj.names_ = info["names"]
            obj.groups_ = [tuple(v) for v in info["groups"]]
            obj.horizon_count_ = info["horizon_count"]
            obj.ranking_, obj.validation_scores_ = (
                info["ranking"],
                info["validation_scores"],
            )
            obj.optimization_ = info["optimization"]
            obj.weights_, obj.indices_ = archive["weights"], archive["indices"]
        return obj
