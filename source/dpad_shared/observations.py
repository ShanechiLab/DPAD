"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Shared observation-type alias normalization across DPAD backends.
"""

OBSERVATION_TYPE_ALIASES = {
    "cont": "gaussian",
    "continuous": "gaussian",
    "gaussian": "gaussian",
    "count_process": "poisson",
    "poisson": "poisson",
    "cat": "categorical",
    "categorical": "categorical",
}

_TF_SIGNAL_NAMES = {
    "gaussian": "cont",
    "poisson": "count_process",
    "categorical": "cat",
}


def canonical_observation_type(
    value, *, default="gaussian", allowed=("gaussian", "poisson")
):
    """Normalize an observation-type alias to its canonical distribution name."""
    if value is None:
        value = default
    resolved = OBSERVATION_TYPE_ALIASES.get(value, value)
    if resolved not in allowed:
        raise ValueError(
            "Observation type must be gaussian/cont or poisson/count_process"
        )
    return resolved


def canonical_tf_signal_type(value):
    """Normalize an observation-type alias to TensorFlow DPAD's internal signal name."""
    if value is None:
        return None
    resolved = OBSERVATION_TYPE_ALIASES.get(value)
    if resolved is None:
        raise ValueError(
            f"Unsupported observation/signal type {value!r}; expected one of {sorted(OBSERVATION_TYPE_ALIASES)}"
        )
    return _TF_SIGNAL_NAMES[resolved]
