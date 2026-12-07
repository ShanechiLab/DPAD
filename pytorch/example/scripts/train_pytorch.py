"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Fit causal or smoothing DPAD from an NPZ file, or run a synthetic demo.
"""
from _common import load_data, parser, read_config, write_json
import torch
from dpad_torch import DPADModel
from dpad_torch.ensemble import bits_per_spike


def main():
    p = parser(__doc__)
    p.add_argument("--mode", choices=("causal", "smoothing"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    data = load_data(args.data, demo=args.demo, observation=args.observation)
    fit = dict(
        nx=8,
        n1=8,
        LSTM_cell=True,
        bidirectional=False,
        Cz_args={"units": [16]},
        epochs=20,
        batch_size=8,
        YType=args.observation,
        ZType=args.observation,
    )
    fit.update(read_config(args.config))
    if args.mode is not None:
        fit["bidirectional"] = args.mode == "smoothing"
    if args.epochs is not None:
        fit["epochs"] = args.epochs
    model = DPADModel(device=args.device, seed=args.seed).fit(
        data["train_y"],
        data["train_z"],
        time_first=True,
        Y_validation=data["val_y"],
        Z_validation=data["val_z"],
        **fit
    )
    model.save(args.output)
    metrics = {}
    if fit["ZType"] in ("poisson", "count_process"):
        metrics = {
            split
            + "_co_bps": bits_per_spike(
                model.predict(data[split + "_y"])[0], data[split + "_z"]
            )
            for split in ("val", "test")
        }
    write_json(args.output.with_suffix(".metrics.json"), metrics)
    print(args.output)
    print(metrics)


if __name__ == "__main__":
    main()
