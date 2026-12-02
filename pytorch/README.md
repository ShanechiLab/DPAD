# DPAD: PyTorch backend notes and CLI reference

See the [root README](../README.md) for DPAD overview, publications, installation, basic usage (`DPADModel`), [tutorial notebooks](example/DPAD_tutorial.ipynb), test commands, and [license](../LICENSE.md). This document covers only PyTorch-specific (`dpad_torch`) options, differences from the TensorFlow backend, and the command-line runners.

## PyTorch-specific `DPADModel` controls

- **Device & reproducibility:** Pass `device="cpu"` (default) or `device="cuda"` and `seed=...` when constructing `DPADModel(device="cpu", seed=42)`. TensorFlow and PSID are not required.
- **Input/output shapes:** As in TensorFlow, `fit` defaults to `(features, time)` per sequence/trial while `predict` accepts `(time, features)`. In PyTorch, you can also pass `time_first=True` to `fit` for `(time, features)` sequences, `(trials, time, features)` arrays, or lists of equal-length trials (`predict` also accepts unequal-length trial lists or 3D trial stacks directly).
- **Recurrent cell types:** Set `LSTM_cell=True` for LSTM, or choose `cell_type="rnn"`, `"lstm"`, or `"gru"`.
- **Observation models:** Supports `"gaussian"` (aliases `"cont"`, `"continuous"`) for continuous signals and `"poisson"` (alias `"count_process"`) for nonnegative spike counts (expected counts per bin). Continuous signals are standardized using training statistics (`zscore_inputs=True`, `zscore_per_dim=False` by default) and inverted back to original units on `predict`; Poisson counts are not standardized by default (see below). For categorical (`ZType="cat"`) or missing-marker observations, use the TensorFlow `DPADModel`.
- **Network configuration (`A_args`, `K_args`, `Cy_args`, `Cz_args`):** Dictionaries accept `units` (or `hidden_layers`), `activation` (`"relu"`, `"tanh"`, `"sigmoid"`, `"linear"`), `bias`, `dropout`, `norm`, `kernel_regularizer`, `input_dropout`, and `input_norm`.
- **Optional Gaussian input pre-smoothing:** Pass `smoothing_ms` and `bin_ms` to filter each observed trial separately (causal by default when `bidirectional=False`, acausal when `bidirectional=True`, or override with `smoothing_causal`).
- **Poisson encoder input normalization:** Set `normalize_poisson_inputs=True` with `zscore_inputs=True` to standardize encoder inputs using training statistics (`zscore_per_dim=True` for per-neuron scaling). Poisson loss targets remain raw counts. The default is `False`.
- **Checkpoints:** Save and reload fitted models with `model.save("outputs/model.pt")` and `DPADModel.load("outputs/model.pt", device="cpu")`. Checkpoints are not interchangeable between PyTorch (`.pt`) and TensorFlow (`.p`).

## Differences from the TensorFlow backend

- **Bidirectional readout coupling:** Both backends initialize the backward RNN from the final forward state and, by default, share a single input mapping $K(y_t)$ and train a joint readout $C([x_t^{\mathrm{fw}};\, x_t^{\mathrm{bw}}])$ end-to-end when `bidirectional=True` (`xSmth`). In PyTorch, set `bidir_joint_readout=False` in `model.fit(...)`, or add `xSmthSepC` to the method code, to use separate directional primary readouts: their outputs are added for Gaussian observations and multiplied for Poisson rates. PyTorch keeps $K$ shared in either mode; TensorFlow uses independent directional input mappings in separate-readout mode. Returned states remain concatenated, and secondary decoders and downstream forecasting readouts are unchanged. This option has no effect on causal models. TensorFlow additionally supports `xSmthZeroBW` for zero-initialized backward inference.
- **Block resets on continuous series:** On a single continuous training sequence, PyTorch segments training into contiguous `block_samples`-length blocks with state reset per block; TensorFlow supports stateful carry-over on causal continuous series (and uses stateless `bw_init_from_fw=True` blocks by default when `xSmth` is enabled). See [data/README.md](data/README.md) for public simulation provenance and split details.

## Downstream forecasting & validation-selected ensembles

See Use-case 7 and the final ensemble section of [`example/DPAD_tutorial.ipynb`](example/DPAD_tutorial.ipynb) for runnable examples.

- **`DownstreamForecaster` (or `model.fit_forward` / `model.predict_forward`):** Fits separate autonomous transition ($A_{\mathrm{fw}}$) and readout ($C_{y,\mathrm{fw}}, C_{z,\mathrm{fw}}$) parameters from the frozen terminal forward state (including LSTM cell state) over `horizons` (e.g., `range(1, 11)`), supporting `0 < n1 <= nx` without modifying base parameters. All `DownstreamForecaster` array inputs are time-first; `include_within_trial=True` adds valid source/target pairs from earlier bins within the same trial. Checkpoints save/load via `forecaster.save("forecast.pt")` and `DownstreamForecaster.load("forecast.pt")`.
- **`ForecastEnsemble`:** Fits nonnegative simplex weights in firing-rate space on validation Poisson NLL (with L-BFGS-B), ranking top-$k$ candidates by validation `fp_bps` or `joint` (`co-bps + fp-bps`) and sharing one weight vector per `horizon_groups` tuple across neurons and populations. Use `ensemble.predict(...)` for multi-step forecasts, `ensemble.combine_within_trial(...)` for within-trial co-smoothing rates, and `ensemble.save(...)` / `ForecastEnsemble.load(...)` for persistence.

## Command-line examples and NLB evaluation

Run commands from the repository root (see [configs/](configs/) for example JSON configurations):

```bash
# Synthetic demo or custom dataset.npz ({train,val,test}_{y,z}[_forward], trial x time x feature)
python pytorch/example/scripts/train_pytorch.py --demo --mode causal --epochs 3 --output outputs/causal.pt
python pytorch/example/scripts/train_pytorch.py --demo --mode smoothing --epochs 3 --output outputs/smoothing.pt
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --epochs 3 --output outputs/forecast.pt

# Multi-seed forecast ensemble fitting
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --seed 1 --epochs 3 --output outputs/forecast1.pt
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --seed 2 --epochs 3 --output outputs/forecast2.pt
python pytorch/example/scripts/fit_ensemble.py --demo \
  --predictions outputs/forecast1.predictions.npz outputs/forecast2.predictions.npz \
  --ranking fp_bps --top-k 2 --horizon-groups 1:4,5:7,8:10 \
  --output outputs/ensemble.npz

# Public simulation benchmark runner (--backend torch or tensorflow)
python pytorch/example/scripts/public_tutorial.py --backend torch --epochs 500
```

For optional Neural Latents Benchmark (NLB) HDF5 training and local evaluation (`pip install -e '.[pytorch,nlb]'`), see `python pytorch/example/scripts/train_nlb.py --help` and `python pytorch/example/scripts/evaluate_nlb.py --help`.
