"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import subprocess
import sys

import numpy as np
import pytest
import torch

from dpad_torch import DPADModel, DownstreamForecaster, ForecastEnsemble
from dpad_torch.demo import make_demo_data
from dpad_torch._core.forward_prediction import make_stage1_loss3_targets


@pytest.fixture
def data():
    values = make_demo_data(observed_bins=12, future_bins=3)
    return {key: value[:6] for key, value in values.items()}


def fit_model(
    data, *, bidirectional=True, n1=4, cell_type="lstm", observation="poisson"
):
    return DPADModel().fit(
        data["train_y"],
        data["train_z"],
        nx=4,
        n1=n1,
        epochs=2,
        batch_size=3,
        cell_type=cell_type,
        bidirectional=bidirectional,
        YType=observation,
        ZType=observation,
        time_first=True,
        Y_validation=data["val_y"],
        Z_validation=data["val_z"],
    )


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("n1", [0, 2, 4])
@pytest.mark.parametrize("cell_type", ["rnn", "lstm", "gru"])
def test_base_stages_and_shapes(data, bidirectional, n1, cell_type):
    model = fit_model(data, bidirectional=bidirectional, n1=n1, cell_type=cell_type)
    z, y, x = model.predict(data["test_y"])
    assert y.shape == data["test_y"].shape
    assert z.shape == data["test_z"].shape
    assert x.shape == (6, 12, 8 if bidirectional else 4)
    assert np.isfinite(y).all() and np.isfinite(z).all()
    assert np.all(y > 0) and np.all(z > 0)
    for history in model.history_.values():
        assert np.isfinite(history).all()


def test_causal_predictions_ignore_future_inputs(data):
    model = fit_model(data, bidirectional=False)
    original = data["test_y"][0].copy()
    changed = original.copy()
    changed[7:] += 100
    first, second = model.predict(original), model.predict(changed)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a[:7], b[:7])


def test_fit_orientation_aliases_and_checkpoint(data, tmp_path):
    model = DPADModel(seed=2).fit(
        [v.T for v in data["train_y"]],
        [v.T for v in data["train_z"]],
        nx=4,
        n1=4,
        LSTM_cell=True,
        bidirectional=True,
        epochs=2,
        YType="count_process",
        ZType="count_process",
    )
    path = model.saveToFile(tmp_path / "model.pt")
    restored = DPADModel.loadFromFile(path)
    for a, b in zip(model.predict(data["test_y"]), restored.predict(data["test_y"])):
        np.testing.assert_array_equal(a, b)


def test_unsupervised_and_variable_length_prediction(data):
    model = DPADModel().fit(
        data["train_y"],
        nx=4,
        n1=0,
        epochs=1,
        time_first=True,
        Y_validation=data["val_y"],
        YType="poisson",
    )
    z, y, x = model.predict([data["test_y"][0], data["test_y"][1, :7]])
    assert z is None and y[1].shape == (7, 6) and x[1].shape == (7, 4)


def test_downstream_freezes_base_and_roundtrips(data, tmp_path):
    model = fit_model(data)
    original = {k: v.clone() for k, v in model.core.state_dict().items()}
    predictions = model.predict(data["test_y"])
    forecast = DownstreamForecaster(
        model, horizons=(1, 2, 3), Cz_fw_args={"units": [8]}
    )
    before = forecast.base.core.stage_1.A_fw.A_fw.mlp[0].weight.detach().clone()
    forecast.fit(
        data["train_y"],
        data["train_z"],
        data["train_y_forward"],
        data["train_z_forward"],
        epochs=3,
        batch_size=3,
    )
    for key, value in original.items():
        torch.testing.assert_close(value, model.core.state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(
            value, forecast.base.core.state_dict()[key], rtol=0, atol=0
        )
    for a, b in zip(predictions, forecast.base.predict(data["test_y"])):
        np.testing.assert_array_equal(a, b)
    assert not torch.equal(before, forecast.base.core.stage_1.A_fw.A_fw.mlp[0].weight)
    stage = forecast.base.core.stage_1
    assert stage.C_fw is not stage.C and stage.decoder_fw is not stage.decoder
    assert stage.K_fw is None
    assert all(p.requires_grad for p in stage.A_fw.parameters())
    assert all(not p.requires_grad for p in stage.rnn_fwd.parameters())
    result = forecast.predict(data["test_y"])
    assert result["y"].shape == (6, 3, 6) and result["z"].shape == (6, 3, 3)
    forecast.save(tmp_path / "forecast.pt")
    restored = DownstreamForecaster.load(tmp_path / "forecast.pt")
    for key, value in result.items():
        np.testing.assert_array_equal(value, restored.predict(data["test_y"])[key])


def test_forecast_matches_native_final_state_rollout(data):
    model = fit_model(data)
    forecast = DownstreamForecaster(model, horizons=(1, 2, 3)).fit(
        data["train_y"],
        data["train_z"],
        data["train_y_forward"],
        data["train_z_forward"],
        epochs=1,
    )
    predicted = forecast.predict(data["test_y"])
    inputs = torch.as_tensor(
        np.stack(forecast.base._encode_inputs(list(data["test_y"])))
    )
    forecast.base.core.eval()
    with torch.no_grad():
        _, native_z, native_y, _ = forecast.base.core.stage_1.forward_aux(inputs, True)
    for h in (1, 2, 3):
        np.testing.assert_allclose(
            predicted["y"][:, h - 1], native_y[h][:, -1].numpy(), rtol=1e-6
        )
        np.testing.assert_allclose(
            predicted["z"][:, h - 1], native_z[h][:, -1].numpy(), rtol=1e-6
        )


def test_same_trial_horizon_alignment():
    observed = torch.tensor([[[1.0], [2.0]], [[11.0], [12.0]]])
    future = torch.tensor([[[3.0], [4.0]], [[13.0], [14.0]]])
    targets, masks = make_stage1_loss3_targets(observed, future, (1, 2))
    assert targets[1][:, -1, 0].tolist() == [3, 13]
    assert targets[2][:, -1, 0].tolist() == [4, 14]
    assert not masks[1][:, 0].any()


def test_continuous_normalization_and_gaussian_filter():
    data = make_demo_data(observation="gaussian", observed_bins=18, future_bins=3)
    model = fit_model(data, observation="gaussian")
    z, y, _ = model.predict(data["test_y"])
    assert np.isfinite(z).all() and np.isfinite(y).all()
    model = DPADModel().fit(
        data["train_y"],
        data["train_z"],
        nx=4,
        n1=4,
        epochs=1,
        time_first=True,
        bidirectional=True,
        smoothing_ms=30,
        bin_ms=20,
    )
    assert np.isfinite(model.predict(data["test_y"])[0]).all()


def test_ensemble_weights_and_checkpoint(tmp_path):
    target = {"y": np.full((4, 3, 2), 2.0), "z": np.full((4, 3, 1), 2.0)}
    candidates = [
        {key: np.ones_like(v) * value for key, v in target.items()}
        for value in (1.0, 2.0, 5.0)
    ]
    ensemble = ForecastEnsemble().fit(
        candidates, target, top_k=3, horizon_groups=[(1, 1), (2, 3)]
    )
    np.testing.assert_allclose(ensemble.weights_.sum(axis=1), 1)
    assert np.all(ensemble.weights_ >= 0)
    result = ensemble.predict(candidates)
    for value in result.values():
        assert np.all(value >= 1) and np.all(value <= 5)
        np.testing.assert_allclose(value, 2, atol=1e-3)
    path = ensemble.save(tmp_path / "weights.npz")
    restored = ForecastEnsemble.load(path)
    for key, value in result.items():
        np.testing.assert_array_equal(value, restored.predict(candidates)[key])
    with pytest.raises(ValueError, match="joint ranking"):
        ForecastEnsemble().fit(candidates, target, ranking="joint")
    with pytest.raises(ValueError, match="partition"):
        ForecastEnsemble().fit(candidates, target, horizon_groups=[(1, 2), (2, 3)])


def test_no_tensorflow_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import dpad_torch,sys; assert 'tensorflow' not in sys.modules; assert 'PSID' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_invalid_options_fail(data):
    with pytest.raises(ValueError, match="n1"):
        DPADModel().fit(data["train_y"], nx=2, n1=3, epochs=1)
    with pytest.raises(ValueError, match="n1"):
        DownstreamForecaster(fit_model(data, n1=0))
    with pytest.raises(TypeError):
        DownstreamForecaster(fit_model(data), separate_readouts=False)


def test_split_stage_without_secondary_stage2_decoder(data):
    model = DPADModel().fit(
        data["train_y"],
        data["train_z"],
        nx=4,
        n1=2,
        epochs=1,
        LSTM_cell=True,
        bidirectional=True,
        time_first=True,
        YType="poisson",
        ZType="poisson",
        allow_nonzero_Cz2=False,
    )
    assert model.core.stage_2.decoder is None
    assert np.isfinite(model.predict(data["test_y"])[0]).all()


def test_gaussian_downstream_within_trial():
    data = make_demo_data(observation="gaussian", observed_bins=12, future_bins=3)
    model = fit_model(data, observation="gaussian")
    forecast = DownstreamForecaster(model, horizons=(1, 2, 3)).fit(
        data["train_y"],
        data["train_z"],
        data["train_y_forward"],
        data["train_z_forward"],
        epochs=2,
        include_within_trial=True,
    )
    predicted = forecast.predict(data["test_y"])
    assert np.isfinite(predicted["z"]).all()
    assert predicted["z"].shape == data["test_z_forward"].shape


@pytest.mark.parametrize("observation", ["gaussian", "poisson"])
def test_pytorch_bidirectional_separate_readouts(observation, tmp_path):
    from dpad_torch._core.dpad import _BidirectionalReadout

    sample = make_demo_data(observation=observation, observed_bins=12, future_bins=2)
    sample = {k: v[:6] for k, v in sample.items()}
    args = DPADModel.prepare_args("DPAD_xSmth_xSmthSepC")
    assert args["bidirectional"] is True and args["bidir_joint_readout"] is False

    model = DPADModel(seed=5).fit(
        sample["train_y"],
        sample["train_z"],
        nx=4,
        n1=2,
        epochs=2,
        batch_size=3,
        time_first=True,
        YType=observation,
        ZType=observation,
        Y_validation=sample["val_y"],
        Z_validation=sample["val_z"],
        **args,
    )
    assert model.bidir_joint_readout is False
    assert isinstance(model.core.stage_1.C, _BidirectionalReadout)
    assert isinstance(model.core.stage_2.C, _BidirectionalReadout)
    assert model.core.stage_1.C.multiply is (observation == "poisson")

    preds = model.predict(sample["test_y"])
    assert all(np.isfinite(p).all() for p in preds)
    if observation == "poisson":
        assert np.all(preds[0] > 0) and np.all(preds[1] > 0)

    ckpt = model.save(tmp_path / f"sep_{observation}.pt")
    restored = DPADModel.load(ckpt)
    assert restored.bidir_joint_readout is False
    for a, b in zip(preds, restored.predict(sample["test_y"])):
        np.testing.assert_array_equal(a, b)

    forecast = DownstreamForecaster(model, horizons=(1, 2)).fit(
        sample["train_y"],
        sample["train_z"],
        sample["train_y_forward"],
        sample["train_z_forward"],
        epochs=1,
        batch_size=3,
    )
    fpred = forecast.predict(sample["test_y"])
    assert np.isfinite(fpred["y"]).all() and np.isfinite(fpred["z"]).all()


def test_pytorch_normalize_poisson_inputs_and_observation_aliases(data, tmp_path):
    model = DPADModel(seed=9).fit(
        data["train_y"],
        data["train_z"],
        nx=4,
        n1=2,
        epochs=2,
        batch_size=3,
        time_first=True,
        bidirectional=True,
        YType="count_process",
        ZType="poisson",
        zscore_inputs=True,
        zscore_per_dim=True,
        normalize_poisson_inputs=True,
        Y_validation=data["val_y"],
        Z_validation=data["val_z"],
    )
    assert model.config_["normalize_poisson_inputs"] is True
    assert model.config_["y_target_normalized"] is False
    assert not np.allclose(model.normalization_["y_mean"], 0.0)
    assert not np.allclose(model.normalization_["y_scale"], 1.0)
    z, y, _ = model.predict(data["test_y"])
    assert np.all(z > 0) and np.all(y > 0)

    restored = DPADModel.load(model.save(tmp_path / "norm_pois.pt"))
    for a, b in zip((z, y), restored.predict(data["test_y"])[:2]):
        np.testing.assert_array_equal(a, b)

    # Also accept None and 'continuous' / 'cont' aliases in PyTorch
    gauss = make_demo_data(observation="gaussian", observed_bins=10, future_bins=2)
    m_alias = DPADModel(seed=3).fit(
        gauss["train_y"][:4],
        gauss["train_z"][:4],
        nx=2,
        n1=1,
        epochs=1,
        time_first=True,
        YType=None,
        ZType="continuous",
    )
    assert m_alias.config_["YType"] == "gaussian"
    assert m_alias.config_["ZType"] == "gaussian"
