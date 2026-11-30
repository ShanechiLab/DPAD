# DPAD: PyTorch implementation

This is the PyTorch implementation of DPAD (dissociative and prioritized
analysis of dynamics). DPAD learns neural dynamics while prioritizing a
secondary signal, such as behavior or a second neural population.

The package provides:

- Causal inference and bidirectional smoothing.
- RNN, LSTM and GRU cells, with configurable transition and readout networks.
- Gaussian observations for continuous signals and Poisson observations for spike counts.
- Downstream forecasting fitted on frozen model states using separate transition and readout parameters.
- Forecast ensembles with weights selected on validation data.

The Python API follows the `fit`/`predict` pattern. TensorFlow and PSID are
not required. Start with the [causal and smoothing notebook](example/01_causal_and_smoothing.ipynb)
or the [public simulation tutorial](example/DPAD_tutorial.ipynb).

## Installation

Python 3.11 is recommended. Run all shell commands in this guide from the
repository root:

```bash
python3.11 -m venv .venv-pytorch
source .venv-pytorch/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[pytorch,examples]'
```

The `examples` extra installs the plotting and notebook dependencies.
For optional NLB evaluation tools, install
`python -m pip install -e '.[pytorch,nlb]'`.

CPU is the default. For GPU use, install the appropriate PyTorch build for
your CUDA environment and select `device="cuda"` when creating the model.

## Quick start

This example generates continuous trial data, fits a model, predicts held-out
signals and saves a checkpoint:

```python
from dpad_torch import DPADModel
from dpad_torch.demo import make_demo_data

data = make_demo_data(observation="gaussian")
model = DPADModel(device="cpu", seed=42)
model.fit(
    data["train_y"], data["train_z"],
    nx=8, n1=4,
    time_first=True,
    LSTM_cell=True,
    bidirectional=False,  # use True for smoothing
    Cz_args={"units": [16], "activation": "relu"},
    Y_validation=data["val_y"],
    Z_validation=data["val_z"],
    epochs=5,
    batch_size=8,
    optimizer_name="AdamW",
    optimizer_args={"lr": 1e-3, "weight_decay": 1e-6},
)
z_pred, y_pred, states = model.predict(data["test_y"])

model.save("outputs/model.pt")
restored = DPADModel.load("outputs/model.pt", device="cpu")
```

The short training run illustrates the API, not converged prediction quality.
Replace the synthetic arrays with your own neural input `Y` and secondary
signal `Z` to fit your data.

## Causal inference and smoothing

Set `bidirectional=False` for causal inference or `bidirectional=True` for
smoothing. Causal predictions depend on past neural observations; smoothing
can also use the current and future observations within the observed sequence.
Smoothing is not autonomous forward prediction.

`nx` is the state dimension per direction. Of these, `n1` states are
prioritized for the secondary signal and `nx-n1` model the remaining neural
dynamics. A causal model returns `nx` state features; a smoothed model returns
`2*nx`. Supported partitions are `n1=0`, `0<n1<nx` and `n1=nx`.

### Input and output shapes

With `time_first=True`, each trial has shape `(time, features)`; a trial stack
has shape `(trials, time, features)`. Inputs may be a single sequence, a trial
stack, or a list of trials. Training requires equal-length trials, and state
is reset between trials. Prediction also accepts unequal-length trial lists.

Without `time_first=True`, fitting defaults to `(features, time)` per trial.
`predict` always accepts time-first sequences and returns:

```python
z_prediction, y_prediction, states = model.predict(Y_test)
```

### Observation models and network controls

Use `YType="gaussian"` and `ZType="gaussian"` for continuous signals.
Use `poisson` for spike counts. The aliases `cont` and `count_process`
are also accepted. Poisson predictions are expected counts per input bin,
not firing rates in Hz; convert to Hz only for display.

Continuous inputs and targets are standardized using training statistics.
Predictions are transformed back to their original units. Poisson inputs and
targets remain counts. Set `zscore_inputs=False` to disable standardization.

The `A_args`, `K_args`, `Cy_args` and `Cz_args` dictionaries configure the
transition, input and readout mappings. They accept `units` (or
`hidden_layers`), `activation`, `bias`, `dropout`, `norm`,
`kernel_regularizer`, `input_dropout` and `input_norm`. Supported activations
are `relu`, `tanh`, `sigmoid` and `linear`. No hidden units gives a linear
mapping before the observation-model output activation.

Use `LSTM_cell=True` for an LSTM, or select `cell_type="rnn"` or `"gru"`.
Additional fitting controls include `zscore_inputs`, `zscore_per_dim`,
`allow_nonzero_Cz2`, epochs, batch size, optimizer settings and
early-stopping patience.

### Validation and preprocessing

Supply `Y_validation` and `Z_validation`, or use the default 20% trial split.
Each fitting stage restores its best validation-loss checkpoint. Test data
is not used to select checkpoints.

Optional Gaussian input preprocessing uses `smoothing_ms` and `bin_ms`.
Filtering is applied separately within each observed trial. It defaults to
causal filtering for causal models and acausal filtering for bidirectional
models; `smoothing_causal` can override this choice. An acausal input filter
makes the overall pipeline noncausal even if the RNN is unidirectional.

## Downstream forecasting

`DownstreamForecaster` fits a separate forecaster after fitting the base
model. The supported state partition is `0<n1<=nx`; the base may be causal
or smoothed. All downstream transition and readout parameters are separate
from the base model.

This example forecasts two spike populations:

```python
from dpad_torch import DPADModel, DownstreamForecaster
from dpad_torch.demo import make_demo_data

data = make_demo_data(observation="poisson")
base = DPADModel(seed=42).fit(
    data["train_y"], data["train_z"],
    nx=8, n1=8, time_first=True,
    LSTM_cell=True, bidirectional=True,
    YType="poisson", ZType="poisson",
    Y_validation=data["val_y"], Z_validation=data["val_z"],
    epochs=5, batch_size=8,
)
forecaster = DownstreamForecaster(
    base,
    horizons=range(1, 11),
    Cy_fw_args={"units": []},
    Cz_fw_args={"units": [16]},
)
forecaster.fit(
    data["train_y"], data["train_z"],
    data["train_y_forward"], data["train_z_forward"],
    Y_validation=data["val_y"],
    Z_validation=data["val_z"],
    Y_forward_validation=data["val_y_forward"],
    Z_forward_validation=data["val_z_forward"],
    epochs=5,
    optimizer_args={"lr": 1e-3, "weight_decay": 1e-4},
)
future = forecaster.predict(data["test_y"])
forecaster.save("outputs/forecaster.pt")
```

For a trial stack, `future["y"]` and `future["z"]` have shape
`(trials, horizons, features)`. A single input sequence returns
`(horizons, features)`. All forecaster inputs are time first.

The forecaster copies and freezes the base model. Only `A_fw`, `Cy_fw`
and `Cz_fw` are optimized, so base predictions remain unchanged. Forecasting
starts from the terminal forward hidden state (and cell state for an LSTM),
then rolls out without further neural observations or a `K_fw` input.

Future arrays are loss targets only; they are never passed to the encoder.
Selected horizon losses are averaged equally. For two Poisson populations,
loss is weighted by population size so each neuron contributes equally.
Training uses AdamW, gradient-norm clipping at 1.0, and no weight decay on
biases. Training and validation curves are available in `history_`.

By default, training uses the terminal observed state. Set
`include_within_trial=True` to add earlier source/target pairs from within
each trial. Targets always belong to the same trial as their source state.

## Command-line examples

These commands use synthetic spike counts and require no data download:

```bash
python pytorch/example/scripts/train_pytorch.py --demo --mode causal --epochs 3 --output outputs/causal.pt
python pytorch/example/scripts/train_pytorch.py --demo --mode smoothing --epochs 3 --output outputs/smoothing.pt
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --epochs 3 --output outputs/forecast.pt
```

To use your own data, replace `--demo` with `--data dataset.npz`. Required keys
are `train_y`, `train_z`, `val_y`, `val_z`, `test_y` and `test_z`, each in
trial-by-time-by-feature order. Forecasting additionally needs
`{train,val,test}_{y,z}_forward` arrays from the corresponding trials.
Test future targets are used only for evaluation.

Example configurations are provided in [configs/](configs/):

```bash
python pytorch/example/scripts/train_pytorch.py --data dataset.npz --config pytorch/configs/smoothing.json --output outputs/model.pt
python pytorch/example/scripts/train_forecast.py --data dataset.npz --base-model outputs/model.pt --config pytorch/configs/downstream.json --output outputs/forecast.pt
```

## Forecast ensembles

Fit multiple base models and forecasters with different seeds or network
settings. Each forecasting run saves validation and test predictions in a
`.predictions.npz` file. For example, using the synthetic smoothing model above:

```bash
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --seed 1 --epochs 3 --output outputs/forecast1.pt
python pytorch/example/scripts/train_forecast.py --demo --base-model outputs/smoothing.pt --seed 2 --epochs 3 --output outputs/forecast2.pt
python pytorch/example/scripts/fit_ensemble.py --demo \
  --predictions outputs/forecast1.predictions.npz outputs/forecast2.predictions.npz \
  --ranking fp_bps --top-k 2 --horizon-groups 1:4,5:7,8:10 \
  --output outputs/ensemble.npz
```

Candidates are ranked by validation fp-bps; `--ranking joint` instead uses
validation co-bps + fp-bps. Selected predictions are combined in rate space
using nonnegative weights that sum to one. L-BFGS-B fits the weights on
validation Poisson NLL, with one weight vector per horizon group shared across
neurons and held-in/held-out populations.

Choose the candidate set, ensemble size and horizon groups on validation data,
then apply the fixed weights to test predictions. Base models are not retrained
during weight fitting. For a final train+val refit, retain the selected model
configurations and keep the candidate order consistent.

`ForecastEnsemble.combine_within_trial` uses the horizon-length-weighted mean
of group weights for co-smoothing rates. Ensemble fitting supports nonnegative
rate/count predictions, not Gaussian observations.

## Notebooks

- [Causal inference and smoothing](example/01_causal_and_smoothing.ipynb)
- [Downstream forecasting](example/02_downstream_forecasting.ipynb)
- [Validation-selected ensembles](example/03_validation_ensembles.ipynb)
- [Nonlinear and linear DPAD on the public simulation](example/DPAD_tutorial.ipynb)

The simulation dataset is bundled in a NumPy format that requires no
TensorFlow classes to load. See [data provenance](data/README.md) and
the simulation tutorial. Notebook outputs include
measured scores and figures.

The sample experiments can also be run from the command line:

```bash
python pytorch/example/scripts/public_tutorial.py --backend torch --epochs 500
```

This fits nonlinear, linear and smoothed models and scores the complete held-out
sequence. For a shorter execution check, use `--samples 4000 --epochs 1`.
Use `--refit` to ignore matching cached runs.

## TensorFlow compatibility

DPAD is also available with a TensorFlow backend. See the
[project README](../README.md) for installation and examples.
The implementations use matching initialization rules but independent random draws
and optimization trajectories; their trained weights and checkpoints are not interchangeable.

For the continuous simulation, PyTorch training resets state per block,
whereas TensorFlow uses continuous/stateful training. Both tutorials use the
same chronological split and score the same complete held-out sequence.
The tutorials distinguish neural reconstruction from forecasting.

## NLB evaluation

The optional NLB runner fits held-out neural prediction and downstream
forecasting from processed HDF5 tensors. Run
`python pytorch/example/scripts/train_nlb.py --help` and
`python pytorch/example/scripts/evaluate_nlb.py --help` from the repository root
for the available controls. The evaluator scores prediction files without
uploading data.

## Tests and package builds

For testing and package builds, install the development tools:

```bash
python -m pip install -e '.[pytorch,dev]'
python -m pytest -q pytorch/tests
python -m build
```

The tests cover supported cells and state partitions, causal dependence,
frozen-base preservation, same-trial forecast targets, gradients, checkpoint
reloads, ensemble aggregation and public-data integrity.

## Citation and license

See [NOTICE.md](NOTICE.md) for the DPAD paper and attribution, and
[LICENSE.md](LICENSE.md) for the research/noncommercial license.
