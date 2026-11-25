"""Load and score the original public DPAD simulation without TF dependencies."""

import json
from pathlib import Path

import numpy as np


def load_public_sample(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    values["provenance"] = json.loads(str(values["provenance"]))
    return values


def sequence_blocks(values, length=128):
    """Nonoverlapping contiguous blocks; return blocks and the retained count."""
    values = np.asarray(values)
    if values.ndim != 2 or int(length) != length or length < 1:
        raise ValueError(
            "Require a time-by-feature array and positive integer block length"
        )
    length = int(length)
    count = len(values) // length * length
    if count == 0:
        raise ValueError("Sequence is shorter than a training block")
    return values[:count].reshape(-1, length, values.shape[-1]), count


def original_sample_split(data, max_samples=None, block_length=128):
    """Original 90%/10% outer split, with the last 20% of training for validation."""
    count = (
        len(data["y"]) if max_samples is None else min(int(max_samples), len(data["y"]))
    )
    if count < 1 or any(len(data[key]) != len(data["y"]) for key in ("z", "x")):
        raise ValueError("Require aligned arrays and a positive sample count")
    train_end = round(0.9 * count)
    fit_end = round(0.8 * train_end)
    result = {}
    for split, a, b in (
        ("train", 0, fit_end),
        ("val", fit_end, train_end),
        ("test", train_end, count),
    ):
        for signal in ("y", "z", "x"):
            result[f"{split}_{signal}_continuous"] = data[signal][a:b]
            result[f"{split}_{signal}"], _ = sequence_blocks(
                data[signal][a:b], block_length
            )
    result["split_info"] = dict(
        samples=count, train_end=train_end, fit_end=fit_end, block_length=block_length
    )
    return result


def ideal_predictions(values, data):
    """The original true-model *causal* predictor, implemented in NumPy.

    This uses the same A-KC/K recursion and nonlinear Cz mapping as the original
    sample's trueModel.predict. It is not a smoothed reference or an upper bound
    for a bidirectional model, which can also condition on future observations.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        results = [ideal_predictions(trial, data) for trial in values]
        return tuple(np.stack([result[i] for result in results]) for i in range(3))
    if values.ndim != 2 or values.shape[1] != data["true_Cy"].shape[0]:
        raise ValueError("Expected a time-by-neural-feature sequence or trial stack")
    state = np.zeros(int(data["nx"]))
    states = np.empty((len(values), state.size), dtype=np.float64)
    for index, observation in enumerate(values):
        states[index] = state
        state = data["true_A_KC"] @ state + data["true_K"] @ observation
    y = states @ data["true_Cy"].T
    z = data["true_Cz_linear"] * states[:, :1] + data[
        "true_Cz_sine_amplitude"
    ] * np.sin(data["true_Cz_sine_frequency"] * states[:, :1])
    return z, y, states


def prediction_metrics(true, predicted, *, burn_in=0):
    true, predicted = np.asarray(true, dtype=np.float64), np.asarray(
        predicted, dtype=np.float64
    )
    if true.shape != predicted.shape or true.ndim not in (2, 3):
        raise ValueError("Target and prediction shapes must match")
    if not np.isfinite(true).all() or not np.isfinite(predicted).all():
        raise ValueError("Cannot score non-finite targets or predictions")
    if int(burn_in) != burn_in or not 0 <= burn_in < true.shape[-2] - 1:
        raise ValueError("burn_in must leave at least two samples per sequence")
    burn_in = int(burn_in)
    if true.ndim == 3:
        true = true[:, burn_in:].reshape(-1, true.shape[-1])
        predicted = predicted[:, burn_in:].reshape(-1, predicted.shape[-1])
    else:
        true, predicted = true[burn_in:], predicted[burn_in:]
    centered_true = true - true.mean(axis=0)
    centered_pred = predicted - predicted.mean(axis=0)
    # Undefined correlations/constant-target R2 remain NaN, never silently zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        cc = np.sum(centered_true * centered_pred, axis=0) / np.sqrt(
            np.sum(centered_true**2, axis=0) * np.sum(centered_pred**2, axis=0)
        )
        r2 = 1 - np.sum((true - predicted) ** 2, axis=0) / np.sum(
            centered_true**2, axis=0
        )
    return {
        "CC": float(np.mean(cc)),
        "R2": float(np.mean(r2)),
        "CC_per_dim": cc.tolist(),
        "R2_per_dim": r2.tolist(),
    }
