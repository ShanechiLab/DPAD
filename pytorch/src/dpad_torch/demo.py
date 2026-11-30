"""Small synthetic neural/secondary-signal data for runnable examples."""

import numpy as np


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
