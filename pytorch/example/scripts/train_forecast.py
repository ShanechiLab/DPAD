"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Fit the separate downstream forecaster after loading a frozen DPAD model.
"""
from _common import load_data, parser, read_config, write_json
import numpy as np
import torch
from dpad_torch import DPADModel, DownstreamForecaster
from dpad_torch.ensemble import bits_per_spike


def main():
    p = parser(__doc__)
    p.add_argument("--base-model", required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    data = load_data(args.data, demo=args.demo, observation=args.observation)
    config = read_config(args.config)
    setup = config.get(
        "model",
        dict(
            horizons=list(range(1, 11)),
            Cy_fw_args={"units": []},
            Cz_fw_args={"units": [16]},
        ),
    )
    fit = dict(epochs=20, batch_size=8, **config.get("fit", {}))
    if args.epochs is not None:
        fit["epochs"] = args.epochs
    base = DPADModel.load(args.base_model, device=args.device)
    model = DownstreamForecaster(base, seed=args.seed, **setup).fit(
        data["train_y"],
        data["train_z"],
        data["train_y_forward"],
        data["train_z_forward"],
        Y_validation=data["val_y"],
        Z_validation=data["val_z"],
        Y_forward_validation=data["val_y_forward"],
        Z_forward_validation=data["val_z_forward"],
        **fit,
    )
    model.save(args.output)
    predictions, metrics = {}, {}
    for split, label in (("val", "validation"), ("test", "test")):
        forward = model.predict(data[split + "_y"])
        for signal in ("y", "z"):
            predictions[f"{label}_{signal}"] = forward[signal]
        if base.config_["YType"] == base.config_["ZType"] == "poisson":
            metrics[label + "_fp_bps"] = bits_per_spike(
                np.concatenate([forward["y"], forward["z"]], axis=-1),
                np.concatenate(
                    [data[split + "_y_forward"], data[split + "_z_forward"]], axis=-1
                ),
            )
            co = bits_per_spike(base.predict(data[split + "_y"])[0], data[split + "_z"])
            metrics[label + "_co_bps"] = co
            predictions[label + "_co_bps"] = np.array(co)
    np.savez_compressed(args.output.with_suffix(".predictions.npz"), **predictions)
    write_json(args.output.with_suffix(".metrics.json"), metrics)
    print(args.output)
    print(metrics)


if __name__ == "__main__":
    main()
