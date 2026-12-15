"""Remove one group of features at a time and see how much the error rises.

Uses the features cached by full202.py. Same training rows for every model, so
only the inputs differ.   Run:  .venv/bin/python -I src/ablation.py
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache202"
SEED = 42
TRAIN = 400_000

# Features that describe attractive moves which are not the answer.
TEMPTING = {"other_good_captures", "best_other_capture", "better_capture_than_key",
            "other_safe_checks", "swap_best_other", "swap_better_than_key",
            "swap_winning_captures", "swap_losing_captures", "swap_even_captures",
            "swap_safe_checks", "swap_losing_checks"}
# Whole-solution summaries that also carry information about later moves.
LINE = {"line_checks", "line_captures", "line_quiet", "mean_replies", "material_gain",
        "material_low", "ends_in_mate"}


def is_later(name):
    return name.startswith("later_")


GROUPS = {
    "nothing removed": lambda n: False,
    "without later-move features": is_later,
    "without anything after move 1": lambda n: is_later(n) or n in LINE or n == "solver_moves",
    "without tempting-move features": lambda n: n in TEMPTING,
    "without later and tempting": lambda n: is_later(n) or n in TEMPTING,
    "without look-ahead": lambda n: n.startswith("search_"),
}


def main():
    x = np.load(CACHE / "x.npy")
    y = np.load(CACHE / "y.npy")
    bucket = np.load(CACHE / "bucket.npy")
    good = np.load(CACHE / "good.npy")
    names = (CACHE / "names.txt").read_text().split("\n")
    missing = (TEMPTING | LINE) - set(names)
    assert not missing, missing

    rng = np.random.default_rng(SEED)
    train = np.sort(rng.choice(np.flatnonzero(bucket < 7), TRAIN, replace=False))
    valid, test = np.flatnonzero(bucket == 7), np.flatnonzero(bucket == 8)
    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}

    rows = []
    for label, drop in GROUPS.items():
        cols = [i for i, n in enumerate(names) if not drop(n)]
        data = lgb.Dataset(x[np.ix_(train, cols)], y[train])
        model = lgb.train(params, data, num_boost_round=10_000,
                          valid_sets=[lgb.Dataset(x[np.ix_(valid, cols)], y[valid], reference=data)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        error = np.abs(y[test] - model.predict(x[np.ix_(test, cols)]))
        rows.append({"model": label, "features": len(cols), "test_all": error.mean(),
                     "test_filtered": error[good[test]].mean()})
        rows[-1]["rise_filtered"] = rows[-1]["test_filtered"] - rows[0]["test_filtered"]
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
