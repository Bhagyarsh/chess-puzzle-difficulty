"""XGBoost on the cached 202 features, set up to match the 63-leaf LightGBM of full202.py.

Train: reliable puzzles of buckets 0-6. Early stopping: reliable puzzles of bucket 7.
Test: every puzzle of bucket 8. Bucket 9 is never read.
Run:  .venv/bin/python -I src/xgb_full.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache202"


def main():
    x = np.load(CACHE / "x.npy", mmap_mode="r")
    y = np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    train, valid, test = bucket < 7, bucket == 7, bucket == 8

    data = xgb.QuantileDMatrix(x[train], y[train], max_bin=255)
    check = xgb.QuantileDMatrix(x[valid], y[valid], ref=data, max_bin=255)
    params = {"objective": "reg:absoluteerror", "eval_metric": "mae", "device": "cuda",
              "tree_method": "hist", "grow_policy": "lossguide", "max_leaves": 63,
              "max_depth": 0, "learning_rate": 0.05, "min_child_weight": 50,
              "colsample_bynode": 0.8, "max_bin": 255, "seed": 42}
    model = xgb.train(params, data, num_boost_round=15_000, evals=[(check, "valid")],
                      early_stopping_rounds=100, verbose_eval=500)
    model.save_model(ROOT / "results" / "model_xgb.ubj")

    trees = (0, model.best_iteration + 1)
    pred_valid = model.inplace_predict(np.asarray(x[valid]), iteration_range=trees)
    pred_test = model.inplace_predict(np.asarray(x[test]), iteration_range=trees)
    (ROOT / "results" / "preds").mkdir(exist_ok=True)
    np.save(ROOT / "results" / "preds" / "xgb_valid.npy", pred_valid)
    np.save(ROOT / "results" / "preds" / "xgb_test.npy", pred_test)

    error = np.abs(y[test] - pred_test)
    row = {"model": "xgboost", "trees": trees[1],
           "valid_filtered": np.abs(y[valid] - pred_valid).mean(),
           "test_all": error.mean(), "test_filtered": error[good[test]].mean(),
           "rmse_all": np.sqrt((error ** 2).mean())}
    pd.DataFrame([row]).to_csv(ROOT / "results" / "xgb.csv", index=False)
    os.sync()
    print(row, flush=True)


if __name__ == "__main__":
    main()
