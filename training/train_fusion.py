"""Fit positive candidate fusion weights on validation reference quality."""
import argparse
import json
from pathlib import Path

from fusion.weight_optimizer import load_samples, optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--grid", type=float, nargs="+", default=[.5, 1, 2])
    args = parser.parse_args()
    result = optimize(load_samples(args.validation), tuple(args.grid))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
