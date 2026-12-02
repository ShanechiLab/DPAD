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


@pytest.mark.parametrize("lstm", [False, True])
@pytest.mark.parametrize("n1", [0, 1, 2])
def test_bidirectional_joint_readout_shared_k_and_partitions(lstm, n1, tmp_path):
    from DPAD import DPADModel

    rng = np.random.default_rng(19 + n1 + int(lstm))
    y = rng.normal(size=(128, 3)).astype(np.float32)
    z = rng.normal(size=(128, 2)).astype(np.float32)
    y_test = rng.normal(size=(40, 3)).astype(np.float32)

    code = "DPAD_CzCy1HL8U_xSmth" + ("_LSTM" if lstm else "")
    args = DPADModel.prepare_args(code)
    assert args["bidir_joint_readout"] is True
    model = DPADModel(block_samples=16, batch_size=4)
    model.fit(y.T, z.T, nx=2, n1=n1, epochs=2, verbose=False, enable_forward_pred=False, **args)

    if n1 > 0:
        assert model.model1.bidir_joint_readout is True
        assert model.model1.C_bidir is not None
        assert model.model1.C_bidir.n_in == 2 * n1
        cells1 = model.model1.get_cells()
        assert cells1["fw"].C is None and cells1["bw"].C is None
        assert cells1["bw"].K is cells1["fw"].K
    if n1 == 2:
        # When n1 == nx, Stage 1's end-to-end joint C_bidir is preserved directly
        assert model.model2_Cz is None
    if 2 - n1 > 0:
        assert model.model2.bidir_joint_readout is True
        assert model.model2.C_bidir is not None
        assert model.model2.C_bidir.n_in == 2 * (2 - n1)
        cells2 = model.model2.get_cells()
        assert cells2["fw"].C is None and cells2["bw"].C is None
        assert cells2["bw"].K is cells2["fw"].K

    zp, yp, xp = model.predict(y_test)
    assert zp.shape == (40, 2) and yp.shape == (40, 3) and xp.shape == (40, 4)
    assert np.isfinite(zp).all() and np.isfinite(yp).all() and np.isfinite(xp).all()

    ckpt = tmp_path / f"joint_{lstm}_{n1}.p"
    model.saveToFile(str(ckpt))
    restored = DPADModel.loadFromFile(str(ckpt))
    zp2, yp2, xp2 = restored.predict(y_test)
    np.testing.assert_allclose(zp, zp2, atol=1e-6)
    np.testing.assert_allclose(yp, yp2, atol=1e-6)
    np.testing.assert_allclose(xp, xp2, atol=1e-6)


def test_bidirectional_joint_readout_modalities_causal_and_legacy_sepc():
    from DPAD import DPADModel

    rng = np.random.default_rng(23)
    y = rng.normal(size=(128, 3)).astype(np.float32)
    z_cat = rng.integers(0, 3, size=(128, 1))

    # Categorical ZType='cat' with joint bidirectional readout
    args_cat = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth")
    m_cat = DPADModel(block_samples=16, batch_size=4)
    m_cat.fit(
        y.T, z_cat.T, nx=2, n1=1, epochs=2, ZType="cat",
        verbose=False, enable_forward_pred=False, **args_cat,
    )
    zp_cat, yp_cat, _ = m_cat.predict(y[:35])
    assert zp_cat.shape == (35, 1, 3) and yp_cat.shape == (35, 3)
    np.testing.assert_allclose(zp_cat.sum(axis=-1), 1.0, atol=1e-5)

    # Legacy xSmthSepC restores per-direction C_fw / C_bw inside RNN cells
    args_sep = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth_xSmthSepC")
    assert args_sep["bidir_joint_readout"] is False
    m_sep = DPADModel(block_samples=16, batch_size=4)
    m_sep.fit(
        y.T, y[:, :1].T, nx=2, n1=1, epochs=1,
        verbose=False, enable_forward_pred=False, **args_sep,
    )
    assert m_sep.model1.bidir_joint_readout is False
    assert m_sep.model1.C_bidir is None
    assert m_sep.model1.get_cells()["fw"].C is not None
    assert m_sep.model1.get_cells()["bw"].C is not None

    # Causal model is completely unaffected (bidir_joint_readout=False, C_bidir=None)
    args_causal = DPADModel.prepare_args("DPAD_Cz1HL8U")
    m_causal = DPADModel(block_samples=16, batch_size=4)
    m_causal.fit(
        y.T, y[:, :1].T, nx=2, n1=1, epochs=1,
        verbose=False, enable_forward_pred=False, **args_causal,
    )
    assert m_causal.model1.bidirectional is False
    assert m_causal.model1.bidir_joint_readout is False
    assert m_causal.model1.C_bidir is None
    assert m_causal.model1.rnn.cell.C is not None

    # Feedthrough (has_Dyz=True, nft > 0) with joint bidirectional readout
    args_dyz = DPADModel.prepare_args("DPAD_Cz1HL8U_xSmth_Dyz")
    m_dyz = DPADModel(block_samples=16, batch_size=4)
    m_dyz.fit(
        y.T, y[:, :1].T, nx=2, n1=1, epochs=1,
        verbose=False, enable_forward_pred=False, **args_dyz,
    )
    assert m_dyz.model1.C_bidir.n_in == 2 * 1 + 3
    zp_dyz, _, _ = m_dyz.predict(y[:35])
    assert zp_dyz.shape == (35, 1) and np.isfinite(zp_dyz).all()


def test_tf_observation_aliases_symmetric_for_gaussian_and_poisson():
    from DPAD import DPADModel

    rng = np.random.default_rng(31)
    y_gauss = (5.0 + 3.0 * rng.normal(size=(3, 128))).astype(np.float32)
    z_gauss = (-2.0 + 4.0 * rng.normal(size=(2, 128))).astype(np.float32)

    m_gauss = DPADModel(block_samples=16, batch_size=4)
    m_gauss.fit(
        y_gauss, z_gauss, nx=2, n1=1, epochs=1,
        YType="gaussian", ZType="continuous",
        verbose=False, enable_forward_pred=False,
    )
    m_cont = DPADModel(block_samples=16, batch_size=4)
    m_cont.fit(
        y_gauss, z_gauss, nx=2, n1=1, epochs=1,
        YType="cont", ZType="cont",
        verbose=False, enable_forward_pred=False,
    )
    assert m_gauss.YType == "cont" and m_gauss.ZType == "cont"
    # Confirm z-scoring ran identically for 'gaussian' / 'continuous' and 'cont'
    y_mapped = m_gauss.YPrepMap.apply(y_gauss)
    np.testing.assert_allclose(y_mapped, m_cont.YPrepMap.apply(y_gauss))
    assert abs(float(y_mapped.mean())) < 0.2

    y_pois = rng.poisson(2.0, size=(3, 128)).astype(np.float32)
    z_pois = rng.poisson(1.5, size=(2, 128)).astype(np.float32)
    m_pois = DPADModel(block_samples=16, batch_size=4)
    m_pois.fit(
        y_pois, z_pois, nx=2, n1=1, epochs=1,
        YType="poisson", ZType="poisson",
        bidirectional=True, verbose=False, enable_forward_pred=False,
    )
    assert m_pois.YType == "count_process" and m_pois.ZType == "count_process"
    zp, yp, _ = m_pois.predict(y_pois[:, :20].T)
    assert np.all(zp > 0) and np.all(yp > 0)

    with pytest.raises(ValueError, match="Unsupported observation/signal type"):
        DPADModel().fit(y_gauss, z_gauss, nx=2, n1=1, epochs=1, YType="unknown_dist")


@pytest.mark.parametrize("lstm", [False, True])
@pytest.mark.parametrize("sep_c", [False, True])
def test_bidirectional_stateless_tail_mask_matches_exact_unpadded_block(
    lstm, sep_c, tmp_path
):
    from DPAD import DPADModel

    rng = np.random.default_rng(41 + 2 * int(lstm) + int(sep_c))
    y_tr = rng.normal(size=(4, 256)).astype(np.float32)
    z_tr = rng.normal(size=(2, 256)).astype(np.float32)
    y_te = rng.normal(size=(40, 4)).astype(np.float32)

    code = (
        f"DPAD_{'LSTM_' if lstm else ''}"
        f"{'xSmthSepC_' if sep_c else ''}xSmth_Btch4_uAK_Dyz"
    )
    args = DPADModel.prepare_args(code)
    model = DPADModel(block_samples=16)
    model.fit(y_tr, Z=z_tr, nx=3, n1=1, epochs=1, verbose=False, **args)

    ckpt = tmp_path / "masked_tail.p"
    model.saveToFile(str(ckpt))
    model = DPADModel.loadFromFile(str(ckpt))

    model_b4 = DPADModel.loadFromFile(str(ckpt))
    for rnn_part in (model_b4.model1, model_b4.model2):
        rnn_part.set_batch_size(4)

    for nd in (10, 22):
        z_pad, y_pad, x_pad = model.predict(y_te[:nd])
        x1_b4, y1_b4, _ = model_b4.model1.predict(
            y_te[:nd].T, FT_in=y_te[:nd].T, use_quick_method=True
        )
        x1_b1, y1_b1, _ = model.model1.predict(
            y_te[:nd].T, FT_in=y_te[:nd].T, use_quick_method=True
        )
        np.testing.assert_allclose(x1_b4, x1_b1, atol=1e-6)
        np.testing.assert_allclose(y1_b4, y1_b1, atol=1e-6)

        rem = nd % 16
        full_n = nd - rem
        exact = DPADModel.loadFromFile(str(ckpt))
        for rnn_part in (exact.model1, exact.model2):
            weights = rnn_part.get_cell_weights()
            rnn_part.block_samples = rem
            rnn_part.batch_size = 1
            rnn_part.build()
            rnn_part.set_cell_weights(weights)
        z_exact, y_exact, x_exact = exact.predict(y_te[full_n:nd])
        np.testing.assert_allclose(z_pad[full_n:nd], z_exact, atol=1e-6)
        np.testing.assert_allclose(y_pad[full_n:nd], y_exact, atol=1e-6)
        np.testing.assert_allclose(x_pad[full_n:nd], x_exact, atol=1e-6)
