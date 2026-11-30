"""Small synthetic neural/secondary-signal data for runnable examples."""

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
