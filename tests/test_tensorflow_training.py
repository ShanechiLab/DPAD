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
