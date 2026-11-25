"""Small synthetic neural/secondary-signal data for runnable examples."""

import numpy as np


def make_demo_data(*, seed=1, observation="poisson", observed_bins=24, future_bins=10):
    rng = np.random.default_rng(seed)
    weights_y, weights_z = rng.normal(0, 0.5, (2, 6)), rng.normal(0, 0.5, (2, 3))
    transition = np.array([[0.96, -0.12], [0.12, 0.96]])
    result = {}
    for name, count in (("train", 24), ("val", 8), ("test", 8)):
        state = rng.normal(size=(count, 2))
        states = []
        for _ in range(observed_bins + future_bins):
            states.append(state.copy())
            state = state @ transition + rng.normal(0, 0.04, state.shape)
        states = np.stack(states, axis=1)
        y, z = states @ weights_y, states @ weights_z
        if observation == "poisson":
            y, z = rng.poisson(np.exp(y - 0.5)), rng.poisson(np.exp(z - 0.5))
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
