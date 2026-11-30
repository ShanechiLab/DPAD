"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Select and fit an ensemble on validation, then evaluate frozen weights.
"""
from _common import ROOT, load_data, write_json
import argparse
from pathlib import Path
import numpy as np
from dpad_torch import ForecastEnsemble
from dpad_torch.ensemble import bits_per_spike


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", nargs="+", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--ranking", choices=("fp_bps", "joint"), default="fp_bps")
    p.add_argument("--horizon-groups", default="1:4,5:7,8:10")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = load_data(args.data, demo=args.demo)
    val = []
    co = []
    # Only validation fields are read before weights have been fixed.
    for path in args.predictions:
        with np.load(path, allow_pickle=False) as archive:
            val.append({k: archive["validation_" + k] for k in ("y", "z")})
            if args.ranking == "joint":
                co.append(float(archive["validation_co_bps"]))
    ensemble = ForecastEnsemble().fit(
        val,
        {k: data["val_" + k + "_forward"] for k in ("y", "z")},
        model_names=[str(p) for p in args.predictions],
        top_k=args.top_k,
        ranking=args.ranking,
        validation_co_bps=co if co else None,
        horizon_groups=[
            tuple(map(int, part.split(":"))) for part in args.horizon_groups.split(",")
        ],
    )
    ensemble.save(args.output)
    test = []
    for path in args.predictions:
        with np.load(path, allow_pickle=False) as archive:
            test.append({k: archive["test_" + k] for k in ("y", "z")})
    combined = ensemble.predict(test)
    score = bits_per_spike(
        np.concatenate([combined[k] for k in ("y", "z")], axis=-1),
        np.concatenate([data["test_" + k + "_forward"] for k in ("y", "z")], axis=-1),
    )
    np.savez_compressed(
        args.output.with_name(args.output.stem + ".predictions.npz"), **combined
    )
    write_json(args.output.with_suffix(".metrics.json"), {"test_fp_bps": score})
    print({"test_fp_bps": score, "selected_models": len(ensemble.indices_)})


if __name__ == "__main__":
    main()
