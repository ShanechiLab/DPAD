"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from dpad_torch.tutorial_data import (
    ideal_predictions,
    load_public_sample,
    original_sample_split,
    prediction_metrics,
    sequence_blocks,
)


@pytest.fixture(scope="module")
def sample():
    return load_public_sample(
        Path(__file__).resolve().parents[1] / "data/public_sample.npz"
    )


def test_original_public_arrays_unchanged(sample):
    assert sample["y"].shape == sample["z"].shape == (200000, 1)
    assert sample["x"].shape == (200000, 4)
    assert int(sample["n1"]) == 1
    assert (
        sample["provenance"]["source_sha256"]
        == "3b1c2448dad81988a7afbed47986889f218a5b482b92544e93ae8f27c66cc34e"
    )
    for key in ("x", "y", "z", "t"):
        assert sample[key].dtype == np.float64
        actual = hashlib.sha256(np.ascontiguousarray(sample[key]).tobytes()).hexdigest()
        assert actual == sample["provenance"]["array_sha256"][key]


def test_chronological_blocks_do_not_cross_partitions(sample):
    split = original_sample_split(sample)
    assert split["split_info"] == dict(
        samples=200000, train_end=180000, fit_end=144000, block_length=128
    )
    for key in ("y", "z", "x"):
        np.testing.assert_array_equal(
            split[f"train_{key}"].reshape(-1, sample[key].shape[1]),
            sample[key][:144000],
        )
        np.testing.assert_array_equal(
            split[f"val_{key}"].reshape(-1, sample[key].shape[1]),
            sample[key][144000:179968],
        )
        np.testing.assert_array_equal(
            split[f"test_{key}_continuous"], sample[key][180000:]
        )


def test_true_model_reproduces_original_tutorial_reference(sample):
    z, y, _ = ideal_predictions(sample["y"][180000:], sample)
    assert prediction_metrics(sample["z"][180000:], z)["CC"] == pytest.approx(
        0.5646288836802477, abs=1e-12
    )
    assert prediction_metrics(sample["y"][180000:], y)["CC"] == pytest.approx(
        0.1766355419898514, abs=1e-12
    )
    changed = sample["y"][180000:180100].copy()
    original = ideal_predictions(changed, sample)
    changed[50:] += 100
    modified = ideal_predictions(changed, sample)
    for a, b in zip(original, modified):
        # The original predictor is strictly past-only (current observation is
        # incorporated into the *next* state).
        np.testing.assert_array_equal(a[:51], b[:51])


def test_metrics_shapes_constants_and_nonfinite():
    values = np.arange(24, dtype=float).reshape(2, 6, 2)
    assert prediction_metrics(values, values, burn_in=1)["R2"] == 1
    assert prediction_metrics(values, values)["CC"] == pytest.approx(1)
    assert np.isnan(prediction_metrics(values, np.zeros_like(values))["CC"])
    with pytest.raises(ValueError, match="non-finite"):
        prediction_metrics(values, values * np.nan)
    with pytest.raises(ValueError):
        prediction_metrics(values, values, burn_in=5)
    with pytest.raises(ValueError):
        sequence_blocks(values)
    with pytest.raises(ValueError):
        sequence_blocks(np.ones((20, 1)), 0)


def test_tutorial_runner_smoke_and_exact_cache(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "example/scripts/public_tutorial.py"
    spec = importlib.util.spec_from_file_location("public_tutorial", script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    first = runner.run_case(epochs=1, samples=4000, output=tmp_path, threads=1)
    second = runner.run_case(epochs=1, samples=4000, output=tmp_path, threads=1)
    assert second == first
    assert first["config"]["split"]["fit_end"] == 2880
    assert np.isfinite(first["metrics"]["test"]["z"]["CC"])
    assert (tmp_path / "torch_nonlinear_cz.pt").exists()
    # A changed setup must refit rather than reuse stale metrics.
    changed = runner.run_case(
        epochs=1, samples=4000, output=tmp_path, threads=1, seed=7
    )
    assert changed["config"]["seed"] == 7
