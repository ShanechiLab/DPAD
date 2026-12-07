# Changes 
Versioning follows [semver](https://semver.org/).

- v1.0.0:
  - Adds PyTorch backend (`dpad_torch`) alongside the TensorFlow backend (`DPAD`), sharing framework-independent method parsing, `ForecastEnsemble`, and `GaussianSmoother` via `dpad_shared`.
  - Adds bidirectional smoothing (`xSmth`), downstream autonomous forward forecasting (`fit_forward` / `predict_forward` on frozen base-model states), and validation-fitted forecasting ensembles (`ForecastEnsemble`).
  - Adds explicit validation partition support (`honor_validation_data=True`) in TensorFlow `DPADModel.fit`.
  - Fixes TensorFlow checkpoint restoration at the epoch limit, LSTM initial causal readout hidden state, smoothing stage prior alignment, zero-horizon smoothing parameters, Keras counter serialization, independent component architecture parsing, downstream LR/WD token parsing, and Matplotlib colormap compatibility.
  - Updates packaging (`pyproject.toml` optional extras for `[tensorflow]`, `[pytorch]`, `[all]`, `[examples]`, `[nlb]`, `[dev]`), tutorials/CLI examples for both backends, and cross-backend test suite. Requires Python >=3.11.

- v0.0.9:
  - Changes the default Early Stopping setting to be based on validation loss.
  - Makes the metric computation in inner cross validation immune to flat channels in the validation data (previously if a neuron was flat in validation data of one inner cross validation fold, the self-prediction for that fold would become NaN).
  - Adds Gaussian Smoother tool to use in notebooks. 

- v0.0.8:
  - Enables z-scoring of inputs to the model by default. Change `zscore_inputs` to `False` or add `nzs` to `methodCode` to disable.
