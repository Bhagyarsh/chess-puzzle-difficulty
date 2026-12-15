"""Other random seeds for the tree models (same settings as full202.py and xgb_full.py).

Train: reliable puzzles of buckets 0-6. Early stopping: reliable puzzles of bucket 7.
Test: every puzzle of bucket 8. Bucket 9 is never read.
Run:  .venv/bin/python -I src/seeds.py lgbm 43 44      (or xgb; add "smoke" for a quick test)
"""

import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache202"
OUT = ROOT / "results" / "seeds"


def main():
    kind, smoke = sys.argv[1], "smoke" in sys.argv[1:]
    seeds = [int(a) for a in sys.argv[2:] if a.isdigit()]
    OUT.mkdir(exist_ok=True)
    x = np.load(CACHE / "x.npy", mmap_mode="r")
    y = np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    train, valid, test = bucket < 7, bucket == 7, bucket == 8
    if smoke:
        train = train & (np.cumsum(train) < 50_000)
    trees = 50 if smoke else 15_000
    x_train, x_valid, x_test = x[train], x[valid], x[test]
    for seed in seeds:
        name = f"{kind}_seed{seed}"
        if kind == "lgbm":
            params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
                      "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
                      "seed": seed, "verbosity": -1, "num_threads": 12}
            data = lgb.Dataset(x_train, y[train])
            model = lgb.train(params, data, num_boost_round=trees,
                              valid_sets=[lgb.Dataset(x_valid, y[valid], reference=data)],
                              callbacks=[lgb.early_stopping(100, verbose=False),
                                         lgb.log_evaluation(500)])
            used, pred_valid, pred_test = model.best_iteration, model.predict(x_valid), model.predict(x_test)
        else:
            data = xgb.QuantileDMatrix(x_train, y[train], max_bin=255)
            check = xgb.QuantileDMatrix(x_valid, y[valid], ref=data, max_bin=255)
            params = {"objective": "reg:absoluteerror", "eval_metric": "mae", "device": "cuda",
                      "tree_method": "hist", "grow_policy": "lossguide", "max_leaves": 63,
                      "max_depth": 0, "learning_rate": 0.05, "min_child_weight": 50,
                      "colsample_bynode": 0.8, "max_bin": 255, "seed": seed}
            model = xgb.train(params, data, num_boost_round=trees, evals=[(check, "valid")],
                              early_stopping_rounds=100, verbose_eval=500)
            used = model.best_iteration + 1
            span = (0, used)
            pred_valid = model.inplace_predict(np.asarray(x_valid), iteration_range=span)
            pred_test = model.inplace_predict(np.asarray(x_test), iteration_range=span)
        np.save(OUT / f"{name}_valid.npy", pred_valid)
        np.save(OUT / f"{name}_test.npy", pred_test)
        error = np.abs(y[test] - pred_test)
        row = {"model": name, "trees": used, "valid_filtered": np.abs(y[valid] - pred_valid).mean(),
               "test_all": error.mean(), "test_filtered": error[good[test]].mean()}
        print(row, flush=True)
        if not smoke:
            pd.DataFrame([row]).to_csv(OUT / f"{name}.csv", index=False)
            os.sync()


if __name__ == "__main__":
    main()
