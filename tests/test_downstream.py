"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import importlib.util
import numpy as np
import pytest

from dpad_shared import forecast_windows, parse_downstream_method
from dpad_shared.forecast import base_method_code


def test_continuous_windows_keep_future_labels_separate():
    y = np.arange(40, dtype=np.float32)[:, None]
    z = 2 * y
    observed, behavior, future, future_behavior = forecast_windows(
        [y[:20], y[20:]], [z[:20], z[20:]], context_length=8, horizons=(1, 3)
    )
    np.testing.assert_array_equal(future[:, 0], observed[:, -1] + 1)
    np.testing.assert_array_equal(future_behavior, 2 * future)
    assert not np.any((observed[:, 0, 0] < 20) & (future[:, -1, 0] >= 20))


def test_downstream_code_does_not_change_encoder_options():
    code = "DPAD_Cz1HL64U_xSmth_stage1_loss3_sta1;1;10_fw_lstm_CzFw2HL32U_FwLR1m_FwWD100u_FwE7"
    settings = parse_downstream_method(code)["downstream_args"]
    assert settings["fit"]["learning_rate"] == 0.001
    assert settings["fit"]["weight_decay"] == pytest.approx(0.0001)
    assert settings["fit"]["epochs"] == 7
    assert settings["model"]["horizons"] == list(range(1, 11))
    assert base_method_code(code) == "DPAD_Cz1HL64U_xSmth"


def test_torch_base_initialization_rules():
    torch = pytest.importorskip("torch")
    from dpad_torch import DPADModel
    from dpad_torch._core.custom_cells import LSTMCell

    config = dict(
        nx=4,
        n1=2,
        ny=2,
        nz=1,
        cell_type="lstm",
        bidirectional=True,
        YType="gaussian",
        ZType="gaussian",
        A_args={},
        K_args={},
        Cy_args={},
        Cz_args={},
        allow_nonzero_Cz2=True,
        smoothing_ms=None,
        bin_ms=20,
        smoothing_causal=False,
        initialization="tensorflow",
    )
    model = DPADModel()
    model._build(config)
    for module in model.core.modules():
        if isinstance(module, LSTMCell):
            assert torch.count_nonzero(module.initial_hidden_state) == 0
            assert torch.count_nonzero(module.initial_cell_state) == 0
            gate = next(m for m in module.A.modules() if isinstance(m, torch.nn.Linear))
            h = module.state_size
            np.testing.assert_array_equal(gate.bias[h : 2 * h].detach(), np.ones(h))
            recurrent = gate.weight[:, :h].detach().numpy()
            np.testing.assert_allclose(recurrent.T @ recurrent, np.eye(h), atol=2e-6)
    for stage in (model.core.stage_1, model.core.stage_2):
        for layer in stage.K.modules():
            if isinstance(layer, torch.nn.Linear):
                assert layer.weight.abs().max() <= 0.05


def test_legacy_torch_checkpoint_retains_default_readout_bias():
    pytest.importorskip("torch")
    from dpad_torch import DPADModel

    rng = np.random.RandomState(7)
    y, z = rng.randn(6, 8, 2), rng.randn(6, 8, 1)
    model = DPADModel().fit(
        y,
        z,
        nx=2,
        n1=2,
        time_first=True,
        epochs=1,
        Cz_args={"bias": True},
        Y_validation=y,
        Z_validation=z,
    )
    model.config_.pop("y_target_normalized")
    payload = model._payload()
    payload["config"]["Cz_args"] = {}
    restored = DPADModel._from_payload(payload)
    for before, after in zip(model.predict(y), restored.predict(y)):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("backend", ["tensorflow", "pytorch"])
def test_method_code_runs_base_then_forecasting(backend):
    rng = np.random.RandomState(8)
    y = rng.randn(1024, 2).astype(np.float32)
    z = rng.randn(1024, 1).astype(np.float32)
    if backend == "tensorflow":
        pytest.importorskip("tensorflow")
        from DPAD import DPADModel

        model = DPADModel(block_samples=16, batch_size=4)
    else:
        pytest.importorskip("torch")
        from dpad_torch import DPADModel

        model = DPADModel()
    args = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth_stage1_loss3_sta1;1;3_FwE2_BtcS4")
    model.fit(y.T, z.T, nx=3, n1=1, epochs=1, **args)
    result = model.predict_forward(y[:128])
    assert result["z"].shape == (3, 1)
    assert np.isfinite(result["z"]).all()
    if backend == "tensorflow":
        assert model.model1.steps_ahead == [0]
        assert not model.model1.enable_forward_pred
    else:
        assert not model.core.forward_steps


@pytest.mark.parametrize("backend", ["tensorflow", "pytorch"])
@pytest.mark.parametrize("lstm", [False, True])
def test_frozen_partial_stage_forecast(backend, lstm, tmp_path):
    module = "tensorflow" if backend == "tensorflow" else "torch"
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    rng = np.random.RandomState(3)
    y = rng.randn(1024, 2).astype(np.float32)
    z = np.stack([y[:, 0], np.sin(y[:, 0])], -1)
    if backend == "tensorflow":
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
        from DPAD import DPADModel, DownstreamForecaster
        from DPAD.DownstreamForecaster import base_signature

        model = DPADModel(block_samples=16, batch_size=4)
        model.fit(
            y[:768].T,
            z[:768].T,
            nx=3,
            n1=1,
            epochs=2,
            LSTM_cell=lstm,
            bidirectional=True,
            enable_forward_pred=False,
            YType="cont",
            ZType="cont",
            verbose=False,
            Y_validation=y[768:].T,
            Z_validation=z[768:].T,
            honor_validation_data=True,
        )
        before = base_signature(model)
    else:
        import torch

        torch.set_num_threads(1)
        from dpad_torch import DPADModel, DownstreamForecaster

        model = DPADModel().fit(
            y[:768],
            z[:768],
            time_first=True,
            nx=3,
            n1=1,
            epochs=2,
            LSTM_cell=lstm,
            bidirectional=True,
            block_samples=16,
            Y_validation=y[768:],
            Z_validation=z[768:],
        )
        before = {k: v.clone() for k, v in model.core.state_dict().items()}
    original = model.predict(y[768:])[:2]
    if backend == "tensorflow":
        from unittest.mock import patch

        with patch.object(model.model2, "predict", wraps=model.model2.predict) as call:
            model.predict(y[768:])
        assert call.call_args.kwargs["prior_pred_shift_by_one"] is False
    forecast = model.fit_forward(
        y[:768],
        z[:768],
        context_length=16,
        model_args={"horizons": (1, 3)},
        epochs=3,
        batch_size=8,
        n_restarts=2,
        Y_validation=y[768:],
        Z_validation=z[768:],
    )
    result = forecast.predict(y[768:800][None])
    assert result["z"].shape == (1, 2, 2)
    assert all(np.isfinite(v).all() for v in result.values())
    assert np.isfinite(forecast.history_["val_loss"]).all()
    for a, b in zip(original, model.predict(y[768:])[:2]):
        np.testing.assert_array_equal(a, b)
    if backend == "tensorflow":
        assert before == base_signature(model)
    else:
        assert all(
            torch.equal(v, model.core.state_dict()[k]) for k, v in before.items()
        )
    path = tmp_path / ("forecast.npz" if backend == "tensorflow" else "forecast.pt")
    forecast.save(path)
    restored = (
        DownstreamForecaster.load(path, model)
        if backend == "tensorflow"
        else DownstreamForecaster.load(path)
    )
    for name, values in restored.predict(y[768:800][None]).items():
        np.testing.assert_array_equal(values, result[name])
    base_path = tmp_path / ("model.p" if backend == "tensorflow" else "model.pt")
    model.saveToFile(str(base_path))
    restored_base = DPADModel.loadFromFile(str(base_path))
    for name, values in restored_base.predict_forward(y[768:800][None]).items():
        np.testing.assert_array_equal(values, result[name])


@pytest.mark.parametrize("cell_type", ["mlp", "lstm"])
@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("within", [False, True])
def test_matching_forecast_outputs_loss_and_gradients(cell_type, kind, within):
    tf = pytest.importorskip("tensorflow")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from DPAD import DownstreamForecaster as TF
    from dpad_torch import DPADModel, DownstreamForecaster
    from dpad_torch._core.downstream import prepare_cached_targets, cached_forward_loss

    rng = np.random.RandomState(17)
    y = rng.poisson(2, size=(6, 8, 2)).astype(np.float32)
    z = rng.poisson(1, size=(6, 8, 1)).astype(np.float32)
    base = DPADModel().fit(
        y,
        z,
        nx=3,
        n1=3,
        epochs=1,
        time_first=True,
        YType=kind,
        ZType=kind,
        Y_validation=y,
        Z_validation=z,
    )
    pt = DownstreamForecaster(
        base,
        horizons=(1, 2, 3),
        cell_type=cell_type,
        horizon_weights=(0.5, 1.0, 0.0),
        Cz_fw_args={"units": [4]},
    )
    reference = TF(
        nx=3,
        ny=2,
        nz=1,
        cell_type=cell_type,
        YType=kind,
        ZType=kind,
        horizons=(1, 2, 3),
        horizon_weights=(0.5, 1.0, 0.0),
        Cz_fw_args={"units": [4]},
    )
    native = (
        pt.base.core.stage_1.A_fw,
        pt.base.core.stage_1.decoder_fw,
        pt.base.core.stage_1.C_fw,
    )
    reference_heads = (
        reference.network.A_fw,
        reference.network.Cy_fw,
        reference.network.Cz_fw,
    )
    pairs = []
    for dst, src in zip(native, reference_heads):
        layers = [v for v in dst.modules() if isinstance(v, torch.nn.Linear)]
        for a, b in zip(layers, src.linears):
            with torch.no_grad():
                a.weight.copy_(torch.from_numpy(b.kernel.numpy().T))
                if a.bias is not None:
                    a.bias.copy_(torch.from_numpy(b.bias.numpy()))
            pairs.append((a, b))
    states = {
        "h": rng.randn(6, 8, 3).astype(np.float32),
        "c": rng.randn(6, 8, 3).astype(np.float32),
    }
    yf, zf = y[:, :3], z[:, :3]
    arrays = reference._prepare(states, y, z, yf, zf, within)
    native_arrays = prepare_cached_targets(states, y, z, yf, zf, (1, 2, 3), within)
    for a, b in zip(arrays, native_arrays):
        np.testing.assert_array_equal(a, b.numpy())
    with tf.GradientTape() as tape:
        loss_tf = reference.loss(arrays)
    gradients = tape.gradient(loss_tf, reference.network.trainable_variables)
    for module in native:
        module.requires_grad_(True)
    loss_pt = cached_forward_loss(pt.base.core, native_arrays)
    loss_pt.backward()
    np.testing.assert_allclose(loss_pt.detach(), loss_tf.numpy(), rtol=2e-6, atol=2e-6)
    by_id = {
        id(v): g.numpy()
        for v, g in zip(reference.network.trainable_variables, gradients)
    }
    for a, b in pairs:
        np.testing.assert_allclose(
            a.weight.grad.numpy(), by_id[id(b.kernel)].T, atol=3e-6, rtol=3e-5
        )
        if a.bias is not None:
            np.testing.assert_allclose(
                a.bias.grad.numpy(), by_id[id(b.bias)], atol=3e-6, rtol=3e-5
            )
