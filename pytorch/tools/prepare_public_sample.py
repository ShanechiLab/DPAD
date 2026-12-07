"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Convert the original DPAD public simulation into a portable numeric NPZ.

This one-time conversion uses the original TF/PSID classes to load the trusted
public pickle. Loading the resulting dataset requires only NumPy.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np

SOURCE_SHA256 = "3b1c2448dad81988a7afbed47986889f218a5b482b92544e93ae8f27c66cc34e"
PUBLIC_REVISION = "41f108bc90252ced19fe3c8eda7eaff2e87c57b3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actual = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError("Source differs from the pinned public sample_data.p")
    from DPAD.tools import SSM
    import PSID.LSSM
    from sympy import sin

    sys.modules["DPAD.SSM"] = SSM
    sys.modules["DPAD.LSSM"] = sys.modules["PSID.LSSM"]
    with args.source.open("rb") as file:
        source = pickle.load(file)
    model = source["csys"]
    expression = model.Cz[0].as_expr()
    variable = next(iter(expression.free_symbols))
    sine = next(iter(expression.atoms(sin)))
    values = {name: source[name] for name in ("x", "y", "z", "t")}
    values.update(
        nx=np.array(model.state_dim),
        n1=np.array(len(model.zDims)),
        Fs=np.array(source["Fs"]),
        true_A=model.A,
        true_A_KC=model.A_KC,
        true_K=model.K,
        true_Kf=model.Kf,
        true_Cy=model.C,
        true_Pp=model.Pp,
        true_Cz_linear=np.array(float(expression.coeff(variable))),
        true_Cz_sine_amplitude=np.array(float(expression.coeff(sine))),
        true_Cz_sine_frequency=np.array(float(sine.args[0].coeff(variable))),
        true_Cz_expression=np.array(str(expression)),
    )
    metadata = dict(
        source_url=f"https://raw.githubusercontent.com/ShanechiLab/DPAD/{PUBLIC_REVISION}/data/sample_data.p",
        source_sha256=actual,
        public_revision=PUBLIC_REVISION,
        description="Exact original numeric arrays; no resampling, truncation, or float32 conversion",
        array_sha256={
            name: hashlib.sha256(
                np.ascontiguousarray(values[name]).tobytes()
            ).hexdigest()
            for name in ("x", "y", "z", "t")
        },
    )
    values["provenance"] = np.array(json.dumps(metadata, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **values)
    with np.load(args.output, allow_pickle=False) as archive:
        for name in ("x", "y", "z", "t"):
            np.testing.assert_array_equal(archive[name], source[name])
    print(
        f"Saved {args.output}: all four sample arrays are bitwise identical to the public dataset"
    )


if __name__ == "__main__":
    main()
