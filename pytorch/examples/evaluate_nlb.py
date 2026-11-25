"""Evaluate a prepared NLB HDF5 prediction file with the official evaluator."""

import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--targets", required=True)
    args = p.parse_args()
    from nlb_tools.evaluation import evaluate

    print(json.dumps(evaluate(args.targets, args.predictions), indent=2))


if __name__ == "__main__":
    main()
