- [DPAD: Dissociative and prioritized analysis of dynamics](#dpad-dissociative-and-prioritized-analysis-of-dynamics)
- [Publications](#publications)
  - [DPAD](#dpad)
  - [DPAD with bidirectional smoothing and PyTorch implementation](#dpad-with-bidirectional-smoothing-and-pytorch-implementation)
  - [DPAD with external inputs (BRAID)](#dpad-with-external-inputs-braid)
- [Usage guide](#usage-guide)
  - [Installation](#installation)
  - [Initialization](#initialization)
  - [Learning a model](#learning-a-model)
  - [Extracting latent states using learned models](#extracting-latent-states-using-learned-models)
- [Usage examples](#usage-examples)
- [Tests](#tests)
- [Change Log](#change-log)
- [License](#license)

# DPAD: Dissociative and prioritized analysis of dynamics

DPAD (dissociative and prioritized analysis of dynamics) learns nonlinear neural dynamics while prioritizing a secondary signal, such as behavior. This repository provides TensorFlow and PyTorch implementations supporting both causal inference and bidirectional smoothing.

# Publications

## DPAD
The DPAD method, its derivation, and results in real neural data are described in:

Omid G. Sani, Bijan Pesaran, and Maryam M. Shanechi.
*Dissociative and prioritized modeling of behaviorally relevant neural dynamics using recurrent neural networks.* Nature Neuroscience (2024).
[Paper](https://doi.org/10.1038/s41593-024-01731-2).
[Preprint](https://doi.org/10.1101/2021.09.03.458628).

## DPAD with bidirectional smoothing and PyTorch implementation
Bidirectional smoothing (`xSmth`), the PyTorch implementation (`dpad_torch`), and optional downstream forecasting are introduced in:

Omid G. Sani\*, Mohammad Hosseini\*, Trisha Jha\*, and Maryam M. Shanechi.
*Preferential dynamic modeling with forward-backward smoothing.* NeurIPS (2026).
[Paper](https://openreview.net/pdf?id=vFZhylvjKq).

## DPAD with external inputs (BRAID)
For nonlinear neural-behavioral dynamical modeling with measured external inputs (such as sensory stimuli or stimulation), see the [BRAID repository](https://github.com/ShanechiLab/braid) and paper:

Parsa Vahidi\*, Omid G. Sani\*, and Maryam M. Shanechi.
*BRAID: Input-Driven Nonlinear Dynamical Modeling of Neural-Behavioral Data.* ICLR (2025).
[arXiv](https://arxiv.org/abs/2509.18627).

# Usage guide

## Installation

Requires Python 3.11+. Install DPAD from PyPI with the backend you need:

```bash
pip install "DPAD[pytorch]" --upgrade
# or TensorFlow
pip install "DPAD[tensorflow]" --upgrade
# or both
pip install "DPAD[all]" --upgrade
```

Alternatively, clone or download [the GitHub repository](https://github.com/ShanechiLab/DPAD) and install in editable mode from the repository root (optionally adding `examples` to run the tutorial notebooks):

```bash
python -m pip install -e '.[pytorch,examples]'
# or
python -m pip install -e '.[tensorflow,examples]'
# or both
python -m pip install -e '.[all,examples]'
```

The requirements files provide the same TensorFlow/PyTorch dependency baselines for separate environments. A PyTorch-only installation does not require TensorFlow or PSID. GPU installations require framework builds compatible with your CUDA environment.

## Initialization

Import `DPADModel` from either the PyTorch or TensorFlow backend (both share the same fit/predict interface):

```python
from dpad_torch import DPADModel  # PyTorch
# or
from DPAD import DPADModel        # TensorFlow
```

## Learning a model

Configure and fit a causal or bidirectional-smoothing DPAD model to neural (`Y`) and behavioral (`Z`) data:

```python
# Causal DPAD (default)
model = DPADModel()
args = DPADModel.prepare_args("DPAD_Cz1HL64U_ErSV40")
model.fit(Y_train.T, Z_train.T, nx=4, n1=1, epochs=500, **args)

# Bidirectional smoothing DPAD (add `xSmth`)
model_smth = DPADModel()
args_smth = DPADModel.prepare_args("DPAD_Cz1HL64U_xSmth_ErSV40")
model_smth.fit(Y_train.T, Z_train.T, nx=4, n1=1, epochs=500, **args_smth)
```

Inputs:
- `Y_train` and `Z_train` are `time x feature` arrays (transposed to `feature x time` for `fit`; the PyTorch API also accepts `time_first=True`). Trial-structured data can be passed as lists of arrays.
- `nx` is the total latent state dimension, and `n1` is the number of states prioritized for behaviorally relevant dynamics (`0 <= n1 <= nx`).
- `DPADModel.prepare_args(...)` parses method-code strings controlling architecture and training options (for example, `Cz1HL64U` for a 1-hidden-layer 64-unit behavior readout, `xSmth` for bidirectional smoothing, and `ErSV40` for early stopping).

See the [PyTorch guide](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/README.md) for backend-specific controls and [DPADModelDoc.md](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/DPADModelDoc.md) for model equations.

## Extracting latent states using learned models

Once a model is fitted, apply it to new neural data (`time x feature`):

```python
z_pred, y_pred, x_pred = model.predict(Y_test)
```

Outputs:
- `z_pred`: predicted (causal) or smoothed (bidirectional) behavioral signal.
- `y_pred`: predicted or smoothed neural activity.
- `x_pred`: extracted latent state trajectory (with the first `n1` dimensions prioritized for behavior).

> **Optional downstream forecasting (NLB evaluation):** For multi-step autonomous forecasting on frozen forward states, fitted models also provide `fit_forward` / `predict_forward` and `ForecastEnsemble`. See the [PyTorch guide](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/README.md) and the [downstream forecasting](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/02_downstream_forecasting.ipynb) and [validation ensembles](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/03_validation_ensembles.ipynb) notebooks.

# Usage examples

- [TensorFlow: DPAD simulation and smoothing](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/example/DPAD_tutorial.ipynb)
- [PyTorch: DPAD simulation and smoothing](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/DPAD_tutorial.ipynb)
- [TensorFlow: neural–behavioral data](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/example/DPAD_tutorial2.ipynb)
- [PyTorch: causal and smoothed trial models](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/01_causal_and_smoothing.ipynb)
- [PyTorch: downstream spike-count forecasting](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/02_downstream_forecasting.ipynb)
- [PyTorch: validation-selected forecast ensembles](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/notebooks/03_validation_ensembles.ipynb)

The first two tutorials use the same bundled continuous neural and behavior signals (no data download is needed) to demonstrate causal and bidirectional DPAD fitting, decoding, and neural prediction.

# Tests

```bash
python -m pip install -e '.[all,examples,dev]'
python -m pytest tests pytorch/tests
python -m build
```

Backend-specific tests skip automatically when that framework is not installed.

See the [PyTorch guide](https://github.com/ShanechiLab/DPAD/blob/main/pytorch/README.md) for backend-specific controls and NLB evaluation, and [DPADModelDoc.md](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/DPADModelDoc.md), [RNNModelDoc.md](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/RNNModelDoc.md), and [RegressionModelDoc.md](https://github.com/ShanechiLab/DPAD/blob/main/source/DPAD/RegressionModelDoc.md) for the mathematical formulation of the core classes.

# Change Log

You can see the change log in [ChangeLog.md](https://github.com/ShanechiLab/DPAD/blob/main/ChangeLog.md).

# License

Copyright (c) 2024 University of Southern California. 
See full notice in [LICENSE.md](https://github.com/ShanechiLab/DPAD/blob/main/LICENSE.md). 
Omid G. Sani and Maryam M. Shanechi  
Shanechi Lab, University of Southern California
