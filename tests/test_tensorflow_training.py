"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from DPAD.tools.model_base_classes import EarlyStoppingWithMinEpochs


@pytest.mark.parametrize("lstm", [False, True])
def test_zero_horizon_smoothing_has_one_stage_input_slot(lstm):
    from DPAD import RNNModel

    model = RNNModel(
        nx=1, ny=2, ny_out=2, n1_in=4,
        block_samples=8, batch_size=3, stateful=False,
        bidirectional=True, LSTM_cell=lstm, enable_forward_pred=False,
    )
    assert model.steps_ahead == [0]
    assert model.model.inputs[1].shape[-1] == 1


@pytest.mark.parametrize("losses, expected", [([1.0], 1.0), ([1.0, 0.5, 2.0], 2.0)])
def test_best_weights_restored_at_epoch_cap(losses, expected):
    model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(1,))])
    callback = EarlyStoppingWithMinEpochs(
        monitor="val_loss", patience=20, restore_best_weights=True
    )
    callback.set_model(model)
    callback.on_train_begin()
    for epoch, value in enumerate(losses):
        model.layers[0].kernel.assign([[float(epoch + 1)]])
        callback.on_epoch_end(epoch, {"val_loss": value})
    callback.on_train_end()
    np.testing.assert_array_equal(model.layers[0].kernel.numpy(), [[expected]])


def test_nested_prediction_does_not_add_model_parameters():
    from DPAD import RegressionModel

    model = RegressionModel(n_in=1, n_out=1, units=[8], activation="relu")
    before = model.model.get_weights()
    if hasattr(model.model, "_predict_counter"):
        delattr(model.model, "_predict_counter")
    model.predict(np.ones((1, 8)))
    after = model.model.get_weights()
    assert len(before) == len(after)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
    saved = model.get_recreation_info()
    saved.weights.insert(-1, np.array(8.0))
    restored = model.reconstruct(saved)
    np.testing.assert_array_equal(
        model.predict(np.ones((1, 8))), restored.predict(np.ones((1, 8)))
    )


def test_bidirectional_bw_init_from_fw_and_legacy_mode(tmp_path):
    from DPAD import DPADModel

    rng = np.random.default_rng(7)
    y = rng.normal(size=(256, 3)).astype(np.float32)
    z = rng.normal(size=(256, 1)).astype(np.float32)
    y_test = rng.normal(size=(70, 3)).astype(np.float32)  # Not a multiple of block_samples=16

    # Default xSmth uses bw_init_from_fw=True on stateless blocks and supports arbitrary-length predict + save/load
    args_new = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth")
    assert args_new["bw_init_from_fw"] is True
    m_new = DPADModel(block_samples=16, batch_size=4)
    m_new.fit(y.T, z.T, nx=2, n1=1, epochs=1, verbose=False, enable_forward_pred=False, **args_new)
    assert m_new.model1.bw_init_from_fw is True
    assert m_new.model1.rnn.stateful is False
    zp, yp, xp = m_new.predict(y_test)
    assert zp.shape == (70, 1) and yp.shape == (70, 3) and xp.shape == (70, 4)

    ckpt = tmp_path / "bidir_new.p"
    m_new.saveToFile(str(ckpt))
    restored = DPADModel.loadFromFile(str(ckpt))
    zp2, yp2, xp2 = restored.predict(y_test)
    np.testing.assert_allclose(zp, zp2, atol=1e-6)
    np.testing.assert_allclose(yp, yp2, atol=1e-6)
    np.testing.assert_allclose(xp, xp2, atol=1e-6)

    # Legacy xSmthZeroBW preserves stateful zero-initialized backward pass
    args_leg = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth_xSmthZeroBW")
    assert args_leg["bw_init_from_fw"] is False
    m_leg = DPADModel(block_samples=16, batch_size=4)
    m_leg.fit(y.T, z.T, nx=2, n1=1, epochs=1, verbose=False, enable_forward_pred=False, **args_leg)
    assert m_leg.model1.bw_init_from_fw is False
    assert m_leg.model1.rnn.stateful is True


def test_count_process_model2_cz_full_predictions_positive():
    from DPAD import DPADModel

    rng = np.random.default_rng(11)
    y = [rng.poisson(2.0, size=(3, 12)).astype(np.float32) for _ in range(8)]
    z = [rng.poisson(1.5, size=(2, 12)).astype(np.float32) for _ in range(8)]
    model = DPADModel()
    model.fit(
        y, z, nx=2, n1=2, epochs=2, batch_size=4,
        YType="count_process", ZType="count_process",
        bidirectional=True, LSTM_cell=True,
        enable_forward_pred=False, verbose=False,
    )
    zp, yp, _ = model.predict(y[0].T)
    assert zp.shape == (12, 2) and yp.shape == (12, 3)
    assert np.all(zp > 0) and np.all(yp > 0)
