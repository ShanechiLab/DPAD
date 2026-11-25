# DPAD

DPAD (dissociative and prioritized analysis of dynamics) learns neural dynamics while prioritizing a secondary signal, such as behavior. This repository provides TensorFlow and PyTorch implementations, including causal inference, bidirectional smoothing, downstream forecasting, and validation-fitted forecasting ensembles.

## Installation

Use Python 3.11. From the repository root, install the backend you need:

```bash
python -m pip install -e '.[tensorflow,examples]'
# or
python -m pip install -e '.[pytorch,examples]'
# or both
python -m pip install -e '.[all,examples]'
```

The requirements files provide the same TensorFlow/PyTorch dependency baselines for separate environments. A PyTorch-only installation does not require TensorFlow or PSID. GPU installations require framework builds compatible with your CUDA environment.

## Tutorials

- [TensorFlow: DPAD simulation, smoothing, and forecasting](source/DPAD/example/DPAD_tutorial.ipynb)
- [PyTorch: the same simulation, smoothing, and forecasting](pytorch/example/DPAD_tutorial.ipynb)
- [TensorFlow: neural–behavioral data](source/DPAD/example/DPAD_tutorial2.ipynb)
- [PyTorch: causal and smoothed trial models](pytorch/notebooks/01_causal_and_smoothing.ipynb)
- [Downstream spike-count forecasting](pytorch/notebooks/02_downstream_forecasting.ipynb)
- [Validation-selected forecast ensembles](pytorch/notebooks/03_validation_ensembles.ipynb)

Both tutorials use the same bundled continuous neural and behavior signals. The causal examples use four states with one prioritized state; the additional smoothing/forecasting example prioritizes all four states. Outputs include decoding, neural prediction, and behavior forecasting. No data download is needed.

## Modeling data

Choose an import; the fit/predict conventions are the same:

```python
from DPAD import DPADModel             # TensorFlow
# from dpad_torch import DPADModel     # PyTorch

model = DPADModel()
args = DPADModel.prepare_args("DPAD_Cz1HL64U_xSmth_ErSV40")
model.fit(Y_train.T, Z_train.T, nx=4, n1=1, epochs=500, **args)
z_prediction, y_prediction, states = model.predict(Y_test)
```

Here signals are time-by-feature arrays before transposing for fitting. Remove `xSmth` for causal inference. The PyTorch API also accepts `time_first=True` during fitting. See the [PyTorch guide](pytorch/README.md) for supported controls.

## Downstream forecasting

After fitting the base model, fit autonomous dynamics and separate readouts on frozen forward states:

```python
forecaster = model.fit_forward(
    Y_fit, Z_fit, context_length=128,
    model_args={"horizons": range(1, 11), "seed": 42},
    Y_validation=Y_val, Z_validation=Z_val,
    epochs=350, learning_rate=1e-3, weight_decay=1e-4,
)
future = model.predict_forward(Y_observed)
```

All forecasting arrays are time first. For continuous data, windows are created independently within each partition. For trials, provide same-trial future labels as the third and fourth arguments. Future samples are targets only, never encoder inputs. The stage-1 state dimension must satisfy `0<n1<=nx`.

Only `A_fw`, `Cy_fw`, and `Cz_fw` are learned in this phase; the base model and its predictions remain fixed. Continuous targets use MSE in training-normalized units; count targets use Poisson negative log-likelihood. Horizons are averaged over both signals, weighted by their feature counts. Checkpoints and optional restarts are selected by validation loss.

The method-code interface can also run both steps:

```python
args = DPADModel.prepare_args(
    "DPAD_Cz1HL64U_xSmth_stage1_loss3_sta1;1;10_FwLR1m_FwWD100u_FwE350"
)
model.fit(Y_train.T, Z_train.T, nx=4, n1=1, epochs=500, **args)
```

The forecasting horizons do not modify the base model's smoothing or causal objective. Both backends use the same downstream parsing, loss definition, initialization rules, and validation selection; independent random draws and trained parameters are not identical.

`ForecastEnsemble`, available from either backend, is one shared implementation. It fits nonnegative, sum-to-one weights on validation firing-rate predictions and applies fixed weights to test predictions. See the ensemble notebook for a complete example.

## Command-line examples

```bash
python examples/run_public_sample.py --backend torch --epochs 500 --batch-size 32
python examples/run_public_sample.py --backend tensorflow --epochs 500
python examples/forecast_public_sample.py --backend torch \
  --base-model outputs/public_tutorial/torch_smoothing_cz.pt \
  --output outputs/forecast_torch
```

A quick execution check can use `--samples 4000 --epochs 1`; this is not a convergence test.

## Tests

```bash
python -m pip install -e '.[all,examples,dev]'
python -m pytest tests pytorch/tests
python -m build
```

The tests check frozen encoders, window boundaries, checkpoint reloads, initialization rules, and cross-backend forecasting losses and gradients. Backend-specific tests skip when that framework is not installed.

See the [PyTorch guide](pytorch/README.md) for backend-specific controls and NLB evaluation. TensorFlow model equations are described in [DPADModelDoc.md](source/DPAD/DPADModelDoc.md).

## Citation

Omid G. Sani, Bijan Pesaran, and Maryam M. Shanechi.
*Dissociative and prioritized modeling of behaviorally relevant neural dynamics using recurrent neural networks.* Nature Neuroscience (2024).
[Paper](https://doi.org/10.1038/s41593-024-01731-2).
[Preprint](https://doi.org/10.1101/2021.09.03.458628).

## License

Copyright © 2024 University of Southern California. Available for educational, research, and non-profit use under [LICENSE.md](LICENSE.md). See [PyTorch attribution](pytorch/NOTICE.md) for additional citation information.

