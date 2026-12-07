"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Run the official TensorFlow DPAD API in its separately installed environment.
"""
from _common import load_data, parser, read_config
import os
import numpy as np


def main():
    p = parser(__doc__)
    p.add_argument("--mode", choices=("causal", "smoothing"))
    args = p.parse_args()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(args.threads))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", str(args.threads))
    from DPAD.DPADModel import DPADModel

    data = load_data(args.data, demo=args.demo, observation=args.observation)
    fit = dict(
        nx=8,
        n1=8,
        LSTM_cell=True,
        bidirectional=False,
        Cz_args={"units": [16]},
        epochs=20,
        batch_size=4,
    )
    fit.update(read_config(args.config))
    # Match the documented public network controls. Official TF defaults its
    # hidden activation to linear; specifying units alone is not nonlinear.
    for key in ("A_args", "K_args", "Cy_args", "Cz_args"):
        network = fit.setdefault(key, {})
        if "hidden_layers" in network:
            network["units"] = network.pop("hidden_layers")
        if "bias" in network:
            network["use_bias"] = network.pop("bias")
        if network.get("units"):
            network.setdefault("activation", "relu")
    for key in ("YType", "ZType"):
        fit[key] = {"gaussian": "cont", "poisson": "count_process"}.get(
            fit.get(key, args.observation), fit.get(key, args.observation)
        )
    if "optimizer_args" in fit and "lr" in fit["optimizer_args"]:
        fit["optimizer_args"]["learning_rate"] = fit["optimizer_args"].pop("lr")
    if args.mode is not None:
        fit["bidirectional"] = args.mode == "smoothing"
    if args.epochs is not None:
        fit["epochs"] = args.epochs
    # Raw time-first trial stacks are transposed for the official fit API.
    model = DPADModel()
    model.fit(
        [v.T for v in data["train_y"]],
        [v.T for v in data["train_z"]],
        early_stopping_patience=16,
        clear_graph=True,
        verbose=False,
        **fit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    test = [model.predict(v) for v in data["test_y"]]
    np.savez_compressed(
        args.output.with_suffix(".predictions.npz"),
        z=np.asarray([v[0] for v in test]),
        y=np.asarray([v[1] for v in test]),
    )
    # The official save method discards live TF modules; save after predicting.
    model.saveToFile(str(args.output))
    print(args.output)


if __name__ == "__main__":
    main()
