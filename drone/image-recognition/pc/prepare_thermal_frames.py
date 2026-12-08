"""Convert trusted original MLX90640 joblib files to local runtime CSV frames."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="Original scenario .joblib files")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "thermal" / "frames.csv")
    parser.add_argument("--per-scene", type=int, default=32, help="Evenly sampled frames per input file")
    args = parser.parse_args()
    if args.per_scene < 1:
        parser.error("--per-scene must be positive")

    frames = []
    for path in args.sources:
        records = joblib.load(path)
        if not records:
            parser.error(f"No frames in {path}")
        indices = np.linspace(0, len(records) - 1, min(args.per_scene, len(records)), dtype=int)
        for index in indices:
            temperatures = np.asarray(records[index]["pixels"], dtype=np.float32).reshape(768)
            # The upstream dataset documents impossible spikes outside this range.
            # Mask them here, before any hotter synthetic anomalies are added.
            temperatures[(temperatures < 20) | (temperatures > 50)] = np.nan
            frames.append(temperatures.tolist())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(frames)
    print(f"Wrote {len(frames)} thermal frames to {args.output}")


if __name__ == "__main__":
    main()
