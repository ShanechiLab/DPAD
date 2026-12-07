"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Load and score the original public DPAD simulation without TF dependencies.
"""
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


def generate_slow_forecast_sample(*, seed=42, samples=40000, train_ratio=0.6):
    """Generate a slower 4-state nonlinear-Cz system suitable for smoothing and multi-step forecasting.

    Uses the same 4-state + sinusoidal Cz structure as the main tutorial simulation,
    but with slower oscillatory eigenvalues (|lambda| = 0.95 for behavior-relevant states,
    0.92 for neural-only states) and 4D noisy neural observations so both bidirectional
    smoothing and 10-step autonomous forecasting have substantial, interpretable headroom.
    """
    rng = np.random.default_rng(seed)
    A = np.array(
        [
            [0.95, -0.12, 0.0, 0.0],
            [0.12, 0.95, 0.0, 0.0],
            [0.0, 0.0, 0.90, -0.20],
            [0.0, 0.0, 0.20, 0.90],
        ],
        dtype=np.float64,
    )
    Cy = rng.normal(0.0, 0.7, (4, 4))
    q_std, r_std, z_std = 0.12, 0.6, 0.15
    Q = (q_std**2) * np.eye(4)
    R = (r_std**2) * np.eye(4)
    lin, amp, freq = 0.6, 0.5, 0.7

    x = np.zeros((samples, 4), dtype=np.float64)
    for t in range(1, samples):
        x[t] = x[t - 1] @ A.T + rng.normal(0.0, q_std, 4)
    y = (x @ Cy.T + rng.normal(0.0, r_std, (samples, 4))).astype(np.float32)
    z = (
        lin * x[:, 0] + amp * np.sin(freq * x[:, 0]) + rng.normal(0.0, z_std, samples)
    )[:, None].astype(np.float32)

    n_train = int(train_ratio * samples)
    return {
        "y_train": y[:n_train],
        "z_train": z[:n_train],
        "y_test": y[n_train:],
        "z_test": z[n_train:],
        "nx": 4,
        "n1": 2,
        "A": A,
        "Cy": Cy,
        "Q": Q,
        "R": R,
        "cz_lin": lin,
        "cz_amp": amp,
        "cz_freq": freq,
    }


def ideal_slow_forecast_metrics(
    sample, *, context_length=128, horizons=range(1, 11), stride=32
):
    """Exact Bayes-optimal causal, RTS smoothing, and h-step forecast R2 for generate_slow_forecast_sample."""
    from . import forecast_windows

    A, Cy, Q, R = sample["A"], sample["Cy"], sample["Q"], sample["R"]
    lin, amp, freq = sample["cz_lin"], sample["cz_amp"], sample["cz_freq"]
    y_test, z_test = sample["y_test"], sample["z_test"]
    n_test = len(y_test)

    xp, Pp = np.zeros((n_test, 4)), np.zeros((n_test, 4, 4))
    xf, Pf = np.zeros((n_test, 4)), np.zeros((n_test, 4, 4))
    x_pr, P_pr = np.zeros(4), np.eye(4)
    for t in range(n_test):
        xp[t], Pp[t] = x_pr, P_pr
        S = Cy @ P_pr @ Cy.T + R
        K = P_pr @ Cy.T @ np.linalg.inv(S)
        xf[t] = x_pr + K @ (y_test[t] - Cy @ x_pr)
        Pf[t] = (np.eye(4) - K @ Cy) @ P_pr
        x_pr = A @ xf[t]
        P_pr = A @ Pf[t] @ A.T + Q

    xs, Ps = xf.copy(), Pf.copy()
    for t in range(n_test - 2, -1, -1):
        J = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T

    def _mmse_z(mu, var):
        return (
            lin * mu + amp * np.exp(-0.5 * (freq**2) * var) * np.sin(freq * mu)
        )[:, None]

    z_id_causal = _mmse_z(xp[:, 0], Pp[:, 0, 0])
    z_id_smooth = _mmse_z(xs[:, 0], Ps[:, 0, 0])

    horizons = list(horizons)
    test_win = forecast_windows(
        y_test, z_test, context_length=context_length, horizons=horizons, stride=stride
    )
    starts = context_length + np.arange(test_win[3].shape[0]) * stride

    A_pow = np.eye(4)
    P_h = Pp[-1].copy()
    ideal_forecast_r2 = []
    max_h = max(horizons)
    h_to_idx = {h: idx for idx, h in enumerate(horizons)}
    for h in range(1, max_h + 1):
        if h in h_to_idx:
            mu_h = (xp[starts] @ A_pow.T)[:, 0]
            z_h = _mmse_z(mu_h, float(P_h[0, 0]))
            ideal_forecast_r2.append(
                prediction_metrics(test_win[3][:, h_to_idx[h]], z_h)["R2"]
            )
        P_h = A @ P_h @ A.T + Q
        A_pow = A @ A_pow

    return {
        "causal_R2": prediction_metrics(z_test, z_id_causal)["R2"],
        "smoothing_R2": prediction_metrics(z_test, z_id_smooth)["R2"],
        "forecast_R2": ideal_forecast_r2,
        "z_ideal_causal": z_id_causal,
        "z_ideal_smooth": z_id_smooth,
    }


def make_demo_data(
    *,
    seed=1,
    observation="poisson",
    observed_bins=24,
    future_bins=10,
    n_train=24,
    n_val=8,
    n_test=8,
    signal_scale=0.5,
    rate_offset=-0.5,
    rotation=0.12,
    return_rates=False,
    return_params=False,
):
    """Generate trial-structured Gaussian or Poisson neural/secondary-signal demo data."""
    rng = np.random.default_rng(seed)
    weights_y = rng.normal(0, signal_scale, (2, 6))
    weights_z = rng.normal(0, signal_scale, (2, 3))
    decay = 0.96 if rotation == 0.12 else 0.94
    transition = np.array([[decay, -rotation], [rotation, decay]])
    result = {}
    if return_params:
        result["params"] = {
            "A": transition.T,
            "Cy": weights_y.T,
            "Cz": weights_z.T,
            "Q": (0.04**2) * np.eye(2),
            "R": (0.1**2) * np.eye(6),
            "P0": np.eye(2),
            "rate_offset": rate_offset,
        }
    for name, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        state = rng.normal(size=(count, 2))
        states = []
        for _ in range(observed_bins + future_bins):
            states.append(state.copy())
            state = state @ transition + rng.normal(0, 0.04, state.shape)
        states = np.stack(states, axis=1)
        y, z = states @ weights_y, states @ weights_z
        if observation == "poisson":
            y_rate = np.exp(np.clip(y + rate_offset, -4.0, 4.0))
            z_rate = np.exp(np.clip(z + rate_offset, -4.0, 4.0))
            y = rng.poisson(y_rate)
            z = rng.poisson(z_rate)
            if return_rates:
                result[f"{name}_y_rate"] = y_rate[:, :observed_bins].astype(np.float32)
                result[f"{name}_z_rate"] = z_rate[:, :observed_bins].astype(np.float32)
                result[f"{name}_y_forward_rate"] = y_rate[:, observed_bins:].astype(
                    np.float32
                )
                result[f"{name}_z_forward_rate"] = z_rate[:, observed_bins:].astype(
                    np.float32
                )
        elif observation == "gaussian":
            y = y + rng.normal(0, 0.1, y.shape)
            z = z + rng.normal(0, 0.1, z.shape)
        else:
            raise ValueError("observation must be gaussian or poisson")
        result[f"{name}_y"], result[f"{name}_z"] = y[:, :observed_bins].astype(
            np.float32
        ), z[:, :observed_bins].astype(np.float32)
        result[f"{name}_y_forward"], result[f"{name}_z_forward"] = y[
            :, observed_bins:
        ].astype(np.float32), z[:, observed_bins:].astype(np.float32)
    return result


def ideal_gaussian_inference(Y_trials, params):
    """Exact Bayes-optimal causal 1-step predictor and RTS smoother for Gaussian demo data."""
    A, Cy, Cz = params["A"], params["Cy"], params["Cz"]
    Q, R, P0 = params["Q"], params["R"], params["P0"]
    N, T, _ = Y_trials.shape
    nx = A.shape[0]
    z_pred = np.zeros((N, T, Cz.shape[0]), dtype=np.float32)
    z_smth = np.zeros((N, T, Cz.shape[0]), dtype=np.float32)
    for n in range(N):
        xp = np.zeros((T, nx))
        Pp = np.zeros((T, nx, nx))
        xf = np.zeros((T, nx))
        Pf = np.zeros((T, nx, nx))
        x_prior = np.zeros(nx)
        P_prior = P0.copy()
        for t in range(T):
            xp[t], Pp[t] = x_prior, P_prior
            S = Cy @ P_prior @ Cy.T + R
            K = P_prior @ Cy.T @ np.linalg.inv(S)
            xf[t] = x_prior + K @ (Y_trials[n, t] - Cy @ x_prior)
            Pf[t] = (np.eye(nx) - K @ Cy) @ P_prior
            x_prior = A @ xf[t]
            P_prior = A @ Pf[t] @ A.T + Q
        xs = xf.copy()
        for t in range(T - 2, -1, -1):
            J = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
            xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        z_pred[n] = xp @ Cz.T
        z_smth[n] = xs @ Cz.T
    return z_pred, z_smth


def ideal_poisson_forecast(
    Y_obs, params, *, future_bins=10, n_particles=2000, seed=0
):
    """Bayes-optimal autonomous Poisson forecast using the true generating parameters."""
    rng = np.random.default_rng(seed)
    A_T = params["A"].T
    Wy, Wz = params["Cy"].T, params["Cz"].T
    offset = params["rate_offset"]
    Q_std = float(np.sqrt(params["Q"][0, 0]))
    N, T, _ = Y_obs.shape
    pred_y = np.zeros((N, future_bins, Wy.shape[1]), dtype=np.float32)
    pred_z = np.zeros((N, future_bins, Wz.shape[1]), dtype=np.float32)
    for n in range(N):
        x = rng.normal(size=(n_particles, A_T.shape[0]))
        for t in range(T):
            rates = np.exp(np.clip(x @ Wy + offset, -4.0, 4.0))
            logw = (Y_obs[n, t] * np.log(rates) - rates).sum(axis=1)
            logw -= logw.max()
            w = np.exp(logw)
            w /= w.sum()
            cdf = np.cumsum(w)
            u = (rng.random() + np.arange(n_particles)) / n_particles
            x = x[np.clip(np.searchsorted(cdf, u), 0, n_particles - 1)]
            if t < T - 1:
                x = x @ A_T + rng.normal(0, Q_std, x.shape)
        for h in range(future_bins):
            x = x @ A_T + rng.normal(0, Q_std, x.shape)
            pred_y[n, h] = np.exp(np.clip(x @ Wy + offset, -4.0, 4.0)).mean(axis=0)
            pred_z[n, h] = np.exp(np.clip(x @ Wz + offset, -4.0, 4.0)).mean(axis=0)
    return pred_y, pred_z


def ideal_poisson_smoothing(Y_obs, params, *, grid_pts=41):
    """Bayes-optimal within-trial Poisson smoother (co-bps reference) using exact 2D grid inference."""
    A_T = params["A"].T
    Wy, Wz = params["Cy"].T, params["Cz"].T
    offset = params["rate_offset"]
    q_var = float(params["Q"][0, 0])
    g = np.linspace(-3.8, 3.8, grid_pts)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    log_p0 = -0.5 * np.sum(pts**2, axis=-1)
    p0 = np.exp(log_p0 - log_p0.max())
    p0 /= p0.sum()
    diff2 = np.sum(((pts @ A_T)[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    log_trans = -0.5 * diff2 / q_var
    trans = np.exp(log_trans - log_trans.max(axis=1, keepdims=True))
    trans /= trans.sum(axis=1, keepdims=True)
    rates_y = np.exp(np.clip(pts @ Wy + offset, -4.0, 4.0))
    rates_z = np.exp(np.clip(pts @ Wz + offset, -4.0, 4.0))
    log_rates_y = np.log(rates_y)
    sum_rates_y = rates_y.sum(axis=1)

    N, T, _ = Y_obs.shape
    alpha = np.zeros((T, N, len(pts)))
    for t in range(T):
        prior = p0[None, :] if t == 0 else alpha[t - 1] @ trans
        ll = Y_obs[:, t] @ log_rates_y.T - sum_rates_y[None, :]
        w = prior * np.exp(ll - ll.max(axis=1, keepdims=True))
        alpha[t] = w / w.sum(axis=1, keepdims=True)
    gamma = np.zeros_like(alpha)
    gamma[-1] = alpha[-1]
    for t in range(T - 2, -1, -1):
        pred_next = np.maximum(alpha[t] @ trans, 1e-30)
        gamma[t] = alpha[t] * ((gamma[t + 1] / pred_next) @ trans.T)
        gamma[t] /= gamma[t].sum(axis=1, keepdims=True)
    gamma_ntm = gamma.transpose(1, 0, 2)
    return (gamma_ntm @ rates_y).astype(np.float32), (gamma_ntm @ rates_z).astype(
        np.float32
    )
