"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Forecast windows and method-code options shared by both backends.
"""
import re
import copy
import inspect
import numpy as np


def forecast_windows(Y, Z, *, context_length=64, horizons=range(1, 11), stride=None):
    """Split continuous sequences into observed windows and loss-only futures.

    Each input trial is processed independently. Split train, validation and
    test data before calling this function; windows never cross a boundary.
    Arrays are time first. Returns (Y, Z, Y_forward, Z_forward).
    """
    steps = tuple(horizons)
    if (
        not steps
        or any(int(h) != h or h < 1 for h in steps)
        or list(steps) != sorted(set(steps))
    ):
        raise ValueError("horizons must be increasing unique positive integers")
    stride = context_length if stride is None else stride
    if any(int(v) != v or v < 1 for v in (context_length, stride)):
        raise ValueError("context_length and stride must be positive integers")

    def trials(value):
        value = list(value) if isinstance(value, (list, tuple)) else np.asarray(value)
        return (
            [value]
            if isinstance(value, np.ndarray) and value.ndim == 2
            else list(value)
        )

    ys, zs = trials(Y), trials(Z)
    if len(ys) != len(zs):
        raise ValueError("Y and Z must have the same trial count")
    result = [[], [], [], []]
    for y, z in zip(ys, zs):
        y, z = np.asarray(y), np.asarray(z)
        if (
            y.ndim != 2
            or z.ndim != 2
            or len(y) != len(z)
            or not np.isfinite(y).all()
            or not np.isfinite(z).all()
        ):
            raise ValueError("Require aligned finite time-by-feature signals")
        for start in range(0, len(y) - context_length - max(steps) + 1, stride):
            end = start + context_length
            for out, value in zip(
                result,
                (
                    y[start:end],
                    z[start:end],
                    y[end : end + max(steps)],
                    z[end : end + max(steps)],
                ),
            ):
                out.append(value)
    if not result[0]:
        raise ValueError("No complete observed-plus-future window is available")
    return tuple(np.stack(value).astype(np.float32) for value in result)


def parse_downstream_method(method_code):
    """Read the native Torch loss3/readout tokens without changing base settings."""
    if "stage1_loss3" not in method_code and "stage1FwL3" not in method_code:
        return {}
    model, fit = {}, {}
    # Parse loss3's horizons independently of the legacy smoothing objective's
    # added zero-horizon row (also keeps causal fpSideW behavior consistent).
    steps = set()
    for match in re.finditer(r"(?:^|_)sta(\d+)(?:;(\d+);(\d+))?", method_code):
        start, stride, stop = match.groups()
        steps.update(
            [int(start)]
            if stride is None
            else range(int(start), int(stop) + 1, int(stride))
        )
    steps = sorted(h for h in steps if h > 0)
    if steps:
        match = re.search(r"fpSideW(\d+(?:p\d+)?)", method_code)
        multiplier = float(match.group(1).replace("p", ".")) if match else 1.0
        match = re.search(r"sta[^_]+W([\d.;p-]+)", method_code)
        weights = (
            [float(v.replace("p", ".")) for v in match.group(1).split(";") if v]
            if match
            else [1.0] * len(steps)
        )
        if len(weights) != len(steps):
            raise ValueError("Horizon and loss-weight counts must agree")
        model.update(horizons=steps, horizon_weights=[multiplier * w for w in weights])
    cell = re.search(r"(?:^|_)fw_(mlp|lstm|gru)(?:_|$)", method_code)
    if cell:
        model["cell_type"] = cell.group(1)
    for token, field in (("CyFw", "Cy_fw_args"), ("CzFw", "Cz_fw_args")):
        match = re.search(token + r"(\d+)HL(\d+)U", method_code)
        if match:
            model[field] = {
                "units": [int(match.group(2))] * int(match.group(1)),
                "use_bias": True,
                "activation": "relu",
            }
    seed = re.search(r"(?:^|_)seed(\d+)(?:_|$)", method_code)
    if seed:
        model["seed"] = int(seed.group(1))
    for token, field in (("FwLR", "learning_rate"), ("FwWD", "weight_decay")):
        match = re.search(
            token + r"(\d+(?:[p.]\d+)?(?:e[-+]?\d+)?)([mun]?)(?:_|$)", method_code
        )
        if match:
            fit[field] = (
                float(match.group(1).replace("p", "."))
                * {"": 1, "m": 1e-3, "u": 1e-6, "n": 1e-9}[match.group(2)]
            )
    epochs = re.search(r"FwE(\d+)", method_code)
    if epochs:
        fit["epochs"] = int(epochs.group(1))
    restarts = re.search(r"(?:^|_)FwNInit(\d+)(?:_|$)", method_code)
    if restarts:
        fit["n_restarts"] = int(restarts.group(1))
    fit["include_within_trial"] = (
        "fw_within" in method_code or "within_fw" in method_code
    )
    return {
        "stage1_loss3_forward": True,
        "downstream_args": {"model": model, "fit": fit},
    }


def base_method_code(method_code):
    """Remove downstream-only tokens before parsing encoder settings."""
    pattern = (
        r"^(?:stage1|loss3|stage1FwL3|sta\d[^_]*|fpSide[^_]*|"
        r"sep(?:Cy|Cz|K)Fw|(?:Cy|Cz)Fw\d+HL\d+U|fw|mlp|lstm|gru|"
        r"Fw(?:LR|WD|E|NInit)[^_]*|within)$"
    )
    return "_".join(
        token for token in method_code.split("_") if not re.match(pattern, token)
    )


def fit_base_and_forward(base, arguments):
    """Fit the base model, freeze it, then fit autonomous forecasting."""
    params = inspect.signature(base.fit).parameters
    args = {key: value for key, value in arguments.items() if key in params}
    setup = copy.deepcopy(args.pop("downstream_args") or {})
    args["stage1_loss3_forward"] = False
    future = {
        key: args.pop(key, None)
        for key in (
            "Y_forward",
            "Z_forward",
            "Y_forward_validation",
            "Z_forward_validation",
        )
    }
    y, z = args["Y"], args["Z"]
    if z is None:
        raise ValueError("Stage-1 forecasting requires a secondary signal Z")
    time_first = args.get("time_first", False)

    def to_time(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [np.asarray(v) if time_first else np.asarray(v).T for v in value]
        value = np.asarray(value)
        return value if time_first else value.swapaxes(-1, -2)

    # Reserve validation before either fitting step; never use test data here.
    if args.get("Y_validation") is None:
        continuous = isinstance(y, np.ndarray) and y.ndim == 2
        if continuous:
            if future["Y_forward"] is not None or future["Z_forward"] is not None:
                raise ValueError(
                    "Continuous future labels require an explicit validation partition"
                )
            axis = 0 if time_first else 1
            end = round(y.shape[axis] * (1 - args.get("validation_set_ratio", 0.2)))
            if end < 1 or end == y.shape[axis]:
                raise ValueError("Validation leaves an empty partition")
            for name in ("Y", "Z"):
                value = np.asarray(args[name])
                args[name], args[name + "_validation"] = np.split(
                    value, [end], axis=axis
                )
        else:
            order = np.random.RandomState(42).permutation(len(y))
            nval = int(np.ceil(len(order) * args.get("validation_set_ratio", 0.2)))
            if not 0 < nval < len(order):
                raise ValueError("Validation requires at least two trials")
            for name in ("Y", "Z"):
                value = args[name]
                args[name] = [value[i] for i in order[nval:]]
                args[name + "_validation"] = [value[i] for i in order[:nval]]
            for name in ("Y_forward", "Z_forward"):
                value = future[name]
                if value is not None:
                    future[name] = [value[i] for i in order[nval:]]
                    future[name + "_validation"] = [value[i] for i in order[:nval]]
    if "honor_validation_data" in params:
        args["honor_validation_data"] = True
    if "enable_forward_pred" in params:
        args["enable_forward_pred"] = False
    base.fit(**args)
    fit_args = setup.get("fit", {})
    fit_args.setdefault("batch_size", args.get("batch_size") or 64)
    fit_args.setdefault(
        "early_stopping_patience", args.get("early_stopping_patience", 128)
    )
    base.fit_forward(
        to_time(args["Y"]),
        to_time(args["Z"]),
        to_time(future["Y_forward"]),
        to_time(future["Z_forward"]),
        Y_validation=to_time(args["Y_validation"]),
        Z_validation=to_time(args["Z_validation"]),
        Y_forward_validation=to_time(future["Y_forward_validation"]),
        Z_forward_validation=to_time(future["Z_forward_validation"]),
        model_args=setup.get("model", {}),
        **fit_args,
    )
    return base
