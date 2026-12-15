"""Removal test on the full data with XGBoost, broken down by solution length and rating.

The all-features model is the one from xgb_full.py. Each variant drops one group of
features. Errors are on the reliable puzzles of bucket 8. Bucket 9 is never read.
Finished variants are kept in results/preds, so a rerun continues where it stopped.
Run:  .venv/bin/python -I src/slices.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ablation import GROUPS, LINE, is_later  # noqa: E402

CACHE = ROOT / "data" / "cache202"
PREDS = ROOT / "results" / "preds"
PARAMS = {"objective": "reg:absoluteerror", "eval_metric": "mae", "device": "cuda",
          "tree_method": "hist", "grow_policy": "lossguide", "max_leaves": 63,
          "max_depth": 0, "learning_rate": 0.05, "min_child_weight": 50,
          "colsample_bynode": 0.8, "max_bin": 255, "seed": 42}


def variants():
    out = {label: drop for label, drop in GROUPS.items() if label != "nothing removed"}
    out["after move 1 hidden, length kept"] = lambda n: is_later(n) or n in LINE
    return out


def main():
    x = np.load(CACHE / "x.npy")
    y = np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    names = (CACHE / "names.txt").read_text().split("\n")
    train, valid, test = bucket < 7, bucket == 7, bucket == 8

    keep = good[test]
    truth = y[test][keep]
    length = x[test, names.index("solver_moves")][keep]
    slices = [("all", "all", np.ones(len(truth), bool))]
    for label, mask in (("1", length == 1), ("2", length == 2), ("3", length == 3),
                        ("4 or more", length >= 4)):
        slices.append(("solver moves", label, mask))
    for label, low, high in (("under 1200", 0, 1200), ("1200 to 1599", 1200, 1600),
                             ("1600 to 1999", 1600, 2000), ("2000 and up", 2000, 9999)):
        slices.append(("rating", label, (truth >= low) & (truth < high)))

    rows = []

    def add(name, pred):
        error = np.abs(truth - pred[keep])
        for kind, label, mask in slices:
            rows.append({"model": name, "slice": kind, "value": label, "n": int(mask.sum()),
                         "mae": error[mask].mean()})
        table = pd.DataFrame(rows)
        base = table[table.model == "nothing removed"].set_index(["slice", "value"]).mae
        table["rise"] = table.mae - base.loc[list(zip(table["slice"], table.value))].to_numpy()
        table.to_csv(ROOT / "results" / "slices.csv", index=False)
        print(table[table.model == name].to_string(index=False), flush=True)

    add("nothing removed", np.load(PREDS / "xgb_test.npy"))
    for number, (name, drop) in enumerate(variants().items()):
        saved = PREDS / f"slice{number}_test.npy"
        if not saved.exists():
            cols = [i for i, n in enumerate(names) if not drop(n)]
            print(f"training: {name} ({len(cols)} features)", flush=True)
            data = xgb.QuantileDMatrix(x[np.ix_(train, cols)], y[train], max_bin=255)
            check = xgb.QuantileDMatrix(x[np.ix_(valid, cols)], y[valid], ref=data, max_bin=255)
            model = xgb.train(PARAMS, data, num_boost_round=15_000, evals=[(check, "valid")],
                              early_stopping_rounds=100, verbose_eval=1000)
            pred = model.inplace_predict(x[np.ix_(test, cols)],
                                         iteration_range=(0, model.best_iteration + 1))
            del data, check, model
            np.save(saved, pred)
            os.sync()
        add(name, np.load(saved))


if __name__ == "__main__":
    main()
