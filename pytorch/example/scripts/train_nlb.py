"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Train and evaluate PyTorch DPAD using processed NLB trial tensors.
"""
from _common import parser, read_config, write_json
from pathlib import Path
import h5py
import numpy as np
import torch
from dpad_torch import DPADModel, DownstreamForecaster


def read_h5(path):
    with h5py.File(path, "r") as handle:
        return {key: handle[key][()] for key in handle.keys()}


def main():
    p = parser(__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument(
        "--dataset", choices=("mc_rtt", "mc_maze", "area2_bump"), required=True
    )
    p.add_argument("--phase", choices=("val", "test_val"), default="val")
    p.add_argument("--bin-ms", type=int, default=20)
    p.add_argument("--forecast-epochs", type=int, default=0)
    p.add_argument("--forecast-config", type=Path)
    p.add_argument("--targets", type=Path)
    p.add_argument(
        "--limit-training-trials",
        type=int,
        help="Optional small smoke test; predictions still cover all trials",
    )
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    processed = args.data_root / "processed"
    prefix = f"{args.dataset}_{args.bin_ms}ms"
    training_split = "train" if args.phase == "val" else "train_val"
    evaluation_split = "val" if args.phase == "val" else "test"
    train = read_h5(processed / f"{prefix}_{training_split}.h")
    public_input = read_h5(processed / f"{prefix}_{evaluation_split}.h")
    train_y, train_z = train["train_spikes_heldin"], train["train_spikes_heldout"]
    eval_y = public_input["eval_spikes_heldin"]
    limit = (
        slice(None)
        if args.limit_training_trials is None
        else slice(0, args.limit_training_trials)
    )
    fit = dict(
        nx=16,
        n1=16,
        LSTM_cell=True,
        bidirectional=True,
        Cz_args={"units": [64]},
        epochs=100,
        batch_size=64,
        YType="poisson",
        ZType="poisson",
        bin_ms=args.bin_ms,
    )
    fit.update(read_config(args.config))
    if args.epochs is not None:
        fit["epochs"] = args.epochs
    if fit["YType"] not in ("poisson", "count_process") or fit["ZType"] not in (
        "poisson",
        "count_process",
    ):
        raise ValueError("The NLB held-out-neuron runner requires Poisson observations")
    model = DPADModel(device=args.device, seed=args.seed).fit(
        train_y[limit], train_z[limit], time_first=True, **fit
    )
    model.save(args.output)
    train_z_hat, train_y_hat, _ = model.predict(train_y)
    eval_z_hat, eval_y_hat, _ = model.predict(eval_y)
    fields = dict(
        train_rates_heldin=train_y_hat,
        train_rates_heldout=train_z_hat,
        eval_rates_heldin=eval_y_hat,
        eval_rates_heldout=eval_z_hat,
    )
    if args.forecast_epochs:
        config = read_config(args.forecast_config)
        setup = config.get(
            "model", dict(horizons=list(range(1, 11)), Cz_fw_args={"units": [64]})
        )
        forecast_fit = {**config.get("fit", {}), "epochs": args.forecast_epochs}
        forecaster = DownstreamForecaster(model, seed=args.seed, **setup).fit(
            train_y[limit],
            train_z[limit],
            train["train_spikes_heldin_forward"][limit],
            train["train_spikes_heldout_forward"][limit],
            **forecast_fit,
        )
        forecaster.save(args.output.with_name(args.output.stem + ".forecast.pt"))
        future = forecaster.predict(eval_y)
        fields.update(
            eval_rates_heldin_forward=future["y"],
            eval_rates_heldout_forward=future["z"],
        )
    submission = args.output.with_suffix(".submission.h5")
    dataset_key = args.dataset if args.bin_ms == 5 else f"{args.dataset}_{args.bin_ms}"
    with h5py.File(submission, "w") as handle:
        group = handle.create_group(dataset_key)
        for key, values in fields.items():
            group.create_dataset(key, data=values)
    target = args.targets or processed / (
        f"{prefix}_target_val.h" if args.phase == "val" else "eval_data_test.h5"
    )
    if target.is_file():
        from nlb_tools.evaluation import evaluate

        # Evaluation-only target file is opened after fitting and prediction.
        metrics = evaluate(str(target), str(submission))
        write_json(args.output.with_suffix(".metrics.json"), metrics)
        print(metrics)
    print(submission)


if __name__ == "__main__":
    main()
