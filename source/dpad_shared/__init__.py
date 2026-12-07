"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Framework-independent utilities for DPAD.
"""
from .forecast import forecast_windows, parse_downstream_method
from .ensemble import ForecastEnsemble, bits_per_spike
from .gaussian_smoother import GaussianSmoother
from .observations import (
    OBSERVATION_TYPE_ALIASES,
    canonical_observation_type,
    canonical_tf_signal_type,
)

__all__ = [
    "forecast_windows",
    "parse_downstream_method",
    "ForecastEnsemble",
    "bits_per_spike",
    "GaussianSmoother",
    "OBSERVATION_TYPE_ALIASES",
    "canonical_observation_type",
    "canonical_tf_signal_type",
]
