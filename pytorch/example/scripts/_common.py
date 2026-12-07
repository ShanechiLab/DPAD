"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Utilities shared by the command-line examples.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# Make the repository's TensorFlow backend available to the examples.
sys.path.insert(0, str(ROOT.parent / "source"))

import numpy as np


def load_data(path, *, demo=False, observation="poisson"):
    if demo:
        # Loading the data generator directly also permits a TF-only environment.
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "demo_data", ROOT / "src/dpad_torch/demo.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.make_demo_data(observation=observation)
    if path is None:
        raise ValueError("Provide --data or --demo")
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def read_config(path):
    return {} if path is None else json.loads(Path(path).read_text())


def write_json(path, values):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--config", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--observation", choices=("gaussian", "poisson"), default="poisson")
    p.add_argument("--output", type=Path, required=True)
    return p
