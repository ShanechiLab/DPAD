"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Small synthetic neural/secondary-signal data for runnable examples.
"""
from dpad_shared.tutorial_data import (
    ideal_gaussian_inference,
    ideal_poisson_forecast,
    ideal_poisson_smoothing,
    make_demo_data,
)

__all__ = [
    "make_demo_data",
    "ideal_gaussian_inference",
    "ideal_poisson_forecast",
    "ideal_poisson_smoothing",
]
