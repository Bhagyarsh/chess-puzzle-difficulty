"""Weighted average of the saved predictions: the best combination.

Needs results/preds from nn_variants.py and board_more.py, and results/model_big.txt
from improve.py. Weights are chosen on validation (reliable puzzles of bucket 7).
Test is bucket 8. Bucket 9 is never read.
Run:  .venv/bin/python -I src/ensemble.py
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache202"
PREDS = ROOT / "results" / "preds"
NAMES = ["board_more", "board", "seeds", "trees_big"]
STEPS = 20  # weights move in steps of 1/STEPS


def main():
    y = np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    valid, test = (bucket == 7) & good, bucket == 8
    y_valid, y_test, test_good = y[valid], y[test], good[test]

    if not (PREDS / "trees_big_test.npy").exists():
        x = np.load(CACHE / "x.npy", mmap_mode="r")
        model = lgb.Booster(model_file=str(ROOT / "results" / "model_big.txt"))
        np.save(PREDS / "trees_big_valid.npy", model.predict(x[valid]))
        np.save(PREDS / "trees_big_test.npy", model.predict(x[test]))
    pred_valid = np.stack([np.load(PREDS / f"{n}_valid.npy") for n in NAMES])
    pred_test = np.stack([np.load(PREDS / f"{n}_test.npy") for n in NAMES])

    grid = [(a, b, c, STEPS - a - b - c) for a in range(STEPS + 1)
            for b in range(STEPS + 1 - a) for c in range(STEPS + 1 - a - b)]

    def best(options):
        def error(w):
            return np.abs(y_valid - np.array(w, np.float32) / STEPS @ pred_valid).mean()
        return np.array(min(options, key=error), np.float32) / STEPS

    rows = []
    for label, options in (("without trees", [w for w in grid if w[3] == 0]),
                           ("with 255-leaf trees", grid)):
        weights = best(options)
        out_valid, out_test = weights @ pred_valid, weights @ pred_test
        error = np.abs(y_test - out_test)
        rows.append({"model": label,
                     "weights": " ".join(f"{n}={w:.2f}" for n, w in zip(NAMES, weights.tolist())),
                     "valid_filtered": np.abs(y_valid - out_valid).mean(),
                     "test_all": error.mean(), "test_filtered": error[test_good].mean()})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "combined.csv", index=False)


if __name__ == "__main__":
    main()
