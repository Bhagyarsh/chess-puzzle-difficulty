"""The best combination: the earlier average plus the two graph networks.

Needs results/preds from nn_variants.py, board_more.py, improve.py (through
ensemble.py) and both runs of gnn.py. The three shares are chosen on validation
(reliable puzzles of bucket 7) in steps of 0.05. Test is bucket 8. Bucket 9 is
never read.  Run:  .venv/bin/python -I src/final_ensemble.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache202"
EARLIER = {"board_more": 0.40, "board": 0.25, "seeds": 0.20, "trees_big": 0.15}
STEPS = 20


def load(name, split):
    return np.load(ROOT / "results" / "preds" / f"{name}_{split}.npy")


def main():
    y, bucket = np.load(CACHE / "y.npy"), np.load(CACHE / "bucket.npy")
    good = np.load(CACHE / "good.npy")
    valid, test = y[bucket == 7], y[bucket == 8]
    kept = good[bucket == 8]
    parts = {s: (sum(w * load(n, s) for n, w in EARLIER.items()), load("gnn", s),
                 load("gnn_all_p40_drop0.1", s)) for s in ("valid", "test")}

    def mix(shares, split):
        return sum(s * p for s, p in zip(shares, parts[split]))

    choices = [((STEPS - i - j) / STEPS, i / STEPS, j / STEPS)
               for i in range(STEPS + 1) for j in range(STEPS + 1 - i)]
    shares = min(choices, key=lambda s: np.abs(valid - mix(s, "valid")).mean())
    error = test - mix(shares, "test")
    row = {"model": "final combination", "share_earlier": shares[0], "share_graph": shares[1],
           "share_graph_all": shares[2],
           "valid_filtered": np.abs(valid - mix(shares, "valid")).mean(),
           "test_all": np.abs(error).mean(), "test_filtered": np.abs(error[kept]).mean(),
           "mse_all": (error ** 2).mean(), "mse_filtered": (error[kept] ** 2).mean()}
    pd.DataFrame([row]).to_csv(ROOT / "results" / "final.csv", index=False)
    print(row, flush=True)


if __name__ == "__main__":
    main()
