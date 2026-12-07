"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Fit a downstream forecaster to a saved public-simulation DPAD model.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from dpad_shared import forecast_windows
from dpad_shared.tutorial_data import (
    load_public_sample,
    original_sample_split,
    prediction_metrics,
)


def run_forecast(
    backend,
    base_model,
    output,
    *,
    epochs=350,
    seed=42,
    samples=200000,
    context_length=128,
    cell_type=None,
):
    root = Path(__file__).resolve().parents[3]
    split = original_sample_split(
        load_public_sample(root / "pytorch/data/public_sample.npz"), samples
    )
    if backend == "tensorflow":
        from DPAD import DPADModel

        model = DPADModel.loadFromFile(str(base_model))
    else:
        import torch

        torch.set_num_threads(2)
        from dpad_torch import DPADModel

        model = DPADModel.load(base_model)
    model_args = {"horizons": list(range(1, 11)), "seed": seed}
    if cell_type is not None:
        model_args["cell_type"] = cell_type
    train, validation, test = [
        forecast_windows(
            split[f"{part}_y_continuous"],
            split[f"{part}_z_continuous"],
            context_length=context_length,
        )
        for part in ("train", "val", "test")
    ]
    original = model.predict(split["test_y_continuous"])[:2]
    forecast = model.fit_forward(
        *train,
        model_args=model_args,
        epochs=epochs,
        batch_size=64,
        learning_rate=0.001,
        weight_decay=0.0001,
        early_stopping_patience=60,
        Y_validation=validation[0],
        Z_validation=validation[1],
        Y_forward_validation=validation[2],
        Z_forward_validation=validation[3],
    )
    for before, after in zip(original, model.predict(split["test_y_continuous"])[:2]):
        np.testing.assert_array_equal(before, after)
    metrics, predictions = {}, {}
    for name, values in (("val", validation), ("test", test)):
        pred = forecast.predict(values[0])
        predictions.update(
            {f"{name}_{signal}": value for signal, value in pred.items()}
        )
        metrics[name] = {
            signal: [
                prediction_metrics(target[:, h], pred[signal][:, h]) for h in range(10)
            ]
            for signal, target in zip(("y", "z"), values[2:])
        }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    forecast.save(output.with_suffix(".npz" if backend == "tensorflow" else ".pt"))
    np.savez_compressed(output.with_suffix(".predictions.npz"), **predictions)
    result = dict(
        backend=backend,
        metrics=metrics,
        history=forecast.history_,
        training=forecast.training_config_,
        seed=seed,
        context_length=context_length,
        samples=samples,
    )
    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "backend": backend,
                "test_behavior_R2": [round(v["R2"], 5) for v in metrics["test"]["z"]],
            }
        )
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("tensorflow", "torch"), required=True)
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=350)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=200000)
    p.add_argument("--context-length", type=int, default=128)
    p.add_argument("--cell-type", choices=("mlp", "lstm", "gru"))
    run_forecast(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
