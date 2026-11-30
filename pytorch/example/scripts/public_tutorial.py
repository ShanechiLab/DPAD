"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Reproduce the bundled public TF DPAD simulation with either backend.

The dataset and outer split match the original tutorial. PyTorch training uses
independent 128-sample blocks; official TensorFlow uses its continuous/stateful
training implementation. Test scoring uses the same complete held-out sequence.
"""
import argparse
from contextlib import redirect_stdout
import json
import logging
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "source")]
from dpad_shared import tutorial_data as sample


def reference_call(output, case, function, *args, **kwargs):
    """Keep official Keras progress bars out of saved notebook outputs."""
    with (output / f"tensorflow_{case}.console.log").open("a") as log:
        with redirect_stdout(log):
            return function(*args, **kwargs)


def run_case(
    case="nonlinear_cz",
    *,
    backend="torch",
    output="outputs/public_tutorial",
    epochs=500,
    samples=200000,
    batch_size=None,
    block_length=128,
    patience=40,
    seed=42,
    threads=2,
    reuse=True,
):
    """Fit, score and checkpoint one case; reuse only an identical saved setup.

    Checkpoint selection uses validation losses only. Neither a test metric nor
    the known generating parameters is used to fit or select a model.
    """
    if case not in ("linear", "nonlinear_cz", "smoothing_cz"):
        raise ValueError("Unknown tutorial case")
    if backend not in ("torch", "tensorflow"):
        raise ValueError("Unknown backend")
    if epochs < 1 or patience < 1 or threads < 1:
        raise ValueError("epochs, patience and threads must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = sample.load_public_sample(ROOT / "data/public_sample.npz")
    split = sample.original_sample_split(data, samples, block_length)
    batch_size = batch_size or (128 if backend == "torch" else 32)
    config = dict(
        protocol_version=5,
        backend=backend,
        case=case,
        epochs=int(epochs),
        batch_size=int(batch_size),
        block_length=block_length,
        patience=patience,
        seed=seed,
        threads=threads,
        split=split["split_info"],
        source_sha256=data["provenance"]["source_sha256"],
        nx=4,
        n1=1,
        cell_type="rnn",
        Cz_units=[] if case == "linear" else [64],
        optimizer="Adam",
        learning_rate=0.001,
        weight_decay=0.0,
        initialization="backend-native base; shared downstream initialization rules",
        bidirectional=case == "smoothing_cz",
        training_state=(
            "reset per block" if backend == "torch" else "continuous/stateful"
        ),
        test_scoring="complete held-out sequence; no burn-in exclusion",
    )
    stem = output / f"{backend}_{case}"
    manifest = stem.with_suffix(".json")
    checkpoint = stem.with_suffix(".pt" if backend == "torch" else ".p")
    predictions_path = stem.with_suffix(".predictions.npz")
    if (
        reuse
        and manifest.exists()
        and checkpoint.exists()
        and predictions_path.exists()
    ):
        cached = json.loads(manifest.read_text())
        if cached["config"] == config:
            print(
                f"Reusing completed {backend}/{case} (identical configuration)",
                flush=True,
            )
            return cached
    print(
        f"Fitting {backend}/{case}: {config['split']['samples']} samples, cap {epochs} epochs per stage",
        flush=True,
    )
    start = time.perf_counter()
    if backend == "torch":
        import torch
        from dpad_torch import DPADModel

        torch.set_num_threads(threads)
        model = DPADModel(seed=seed).fit(
            split["train_y"],
            split["train_z"],
            nx=4,
            n1=1,
            time_first=True,
            cell_type="rnn",
            Cz_args={"units": config["Cz_units"], "bias": case != "linear"},
            bidirectional=config["bidirectional"],
            epochs=epochs,
            batch_size=batch_size,
            optimizer_name="Adam",
            optimizer_args={"lr": 0.001, "weight_decay": 0.0},
            early_stopping_patience=patience,
            Y_validation=split["val_y"],
            Z_validation=split["val_z"],
        )
        history = model.history_
        versions = dict(torch=torch.__version__, numpy=np.__version__)
    else:
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(threads))
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", str(threads))
        import tensorflow as tf
        from DPAD.DPADModel import DPADModel

        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        model = DPADModel(block_samples=block_length, batch_size=batch_size)
        # The official API deliberately recreates validation from the final 20%
        # whenever early_stopping_measure contains 'val'. Pass the outer 90%
        # here, NOT the already-trimmed training subset, to keep the exact split.
        outer_end = split["split_info"]["train_end"]
        reference_call(
            output,
            case,
            model.fit,
            data["y"][:outer_end].T,
            data["z"][:outer_end].T,
            nx=4,
            n1=1,
            epochs=epochs,
            batch_size=batch_size,
            LSTM_cell=False,
            bidirectional=config["bidirectional"],
            enable_forward_pred=False,
            # RegressionModel defaults hidden activation to *linear*,
            # unlike the Torch public wrapper. Explicit ReLU is essential.
            Cz_args={
                "units": config["Cz_units"],
                "use_bias": case != "linear",
                "activation": "linear" if case == "linear" else "relu",
            },
            A_args={"use_bias": False},
            K_args={"use_bias": False},
            Cy_args={"use_bias": False},
            init_attempts=1,
            early_stopping_measure="val_loss",
            early_stopping_patience=patience,
            validation_set_ratio=0.2,
            optimizer_name="Adam",
            optimizer_args={"learning_rate": 0.001},
            YType="cont",
            ZType="cont",
            verbose=False,
        )
        history = {}
        for key, value in model.logs.items():
            if isinstance(value, dict) and "history" in value:
                history[key] = {
                    k: np.asarray(v).tolist() for k, v in value["history"].items()
                }
        versions = dict(tensorflow=tf.__version__, numpy=np.__version__)
    predictions, metrics = {}, {}
    for partition in ("val", "test"):
        inputs = split[f"{partition}_y_continuous"]
        z, y, states = (
            model.predict(inputs)
            if backend == "torch"
            else reference_call(output, case, model.predict, inputs)
        )
        for name, values in (("z", z), ("y", y), ("states", states)):
            if values is None or not np.isfinite(values).all():
                raise RuntimeError(f"Non-finite/missing {partition} {name} predictions")
            predictions[f"{partition}_{name}"] = values
        metrics[partition] = {
            name: sample.prediction_metrics(
                split[f"{partition}_{name}_continuous"],
                predictions[f"{partition}_{name}"],
            )
            for name in ("z", "y")
        }
    # The official TF serializer removes live models, so save after prediction.
    model.save(checkpoint) if backend == "torch" else model.saveToFile(str(checkpoint))
    np.savez_compressed(predictions_path, **predictions)
    result = dict(
        config=config,
        metrics=metrics,
        history=history,
        seconds=time.perf_counter() - start,
        versions=versions,
    )
    manifest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "backend": backend,
                "case": case,
                "test": metrics["test"],
                "seconds": result["seconds"],
            }
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "tensorflow"), default="torch")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("linear", "nonlinear_cz", "smoothing_cz"),
        default=["nonlinear_cz", "linear", "smoothing_cz"],
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/public_tutorial"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--samples", type=int, default=200000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--block-length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.output / f"{args.backend}_training.log", level=logging.INFO
    )
    for case in args.cases:
        run_case(
            case,
            backend=args.backend,
            output=args.output,
            epochs=args.epochs,
            samples=args.samples,
            batch_size=args.batch_size,
            block_length=args.block_length,
            patience=args.patience,
            threads=args.threads,
            seed=args.seed,
            reuse=not args.refit,
        )


if __name__ == "__main__":
    main()
