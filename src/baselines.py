"""Simple baselines on the 202 features: ridge regression, random forest and CatBoost.

Train: reliable puzzles of buckets 0-6 (the random forest uses a sample of 400,000 of
them). Validation: reliable puzzles of bucket 7, used for the ridge strength and for
CatBoost's early stopping. Test: every puzzle of bucket 8. Bucket 9 is never read.
Runs on the processor, so it can run beside a network on the graphics card.

Run:  .venv/bin/python -I src/baselines.py        (add "smoke" for a quick check,
      or "catboost" to run only CatBoost and keep the other saved rows)
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improve import CACHE, CATEGORIES, encode  # noqa: E402

THREADS = 12
rows = []


def main():
    smoke = "smoke" in sys.argv[1:]
    x = np.load(CACHE / "x.npy")
    y = np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    names = (CACHE / "names.txt").read_text().split("\n")
    train, valid = np.flatnonzero(bucket < 7), np.flatnonzero(bucket == 7)
    test = np.flatnonzero(bucket == 8)
    if smoke:
        train, valid, test = train[:20_000], valid[:5_000], test[:5_000]
    kept = good[test]

    def report(name, training, pred_valid, pred_test):
        error = np.abs(y[test] - pred_test)
        rows.append({"model": name, "training_puzzles": training,
                     "valid_filtered": np.abs(y[valid] - pred_valid).mean(),
                     "test_all": error.mean(), "test_filtered": error[kept].mean()})
        print(rows[-1], flush=True)
        if not smoke:
            pd.DataFrame(rows).to_csv(ROOT / "results" / "baselines.csv", index=False)
            np.save(ROOT / "results" / "preds" / f"{name}_valid.npy", pred_valid)
            np.save(ROOT / "results" / "preds" / f"{name}_test.npy", pred_test)
            os.sync()

    def catboost():
        # The snapshot lets a stopped run carry on instead of starting again.
        boost = CatBoostRegressor(iterations=50 if smoke else 15_000, learning_rate=0.05,
                                  depth=6, loss_function="MAE", eval_metric="MAE",
                                  thread_count=THREADS, random_seed=42,
                                  allow_writing_files=not smoke,
                                  train_dir=str(ROOT / "results" / "catboost_info"))
        snapshot = {} if smoke else {"save_snapshot": True, "snapshot_interval": 300,
                                     "snapshot_file": "snapshot"}
        boost.fit(Pool(x[train], y[train]), eval_set=Pool(x[valid], y[valid]),
                  early_stopping_rounds=100, verbose=500, **snapshot)
        print(f"catboost trees used: {boost.tree_count_}", flush=True)
        report("catboost", len(train), boost.predict(x[valid]), boost.predict(x[test]))

    if "catboost" in sys.argv[1:]:
        old = pd.read_csv(ROOT / "results" / "baselines.csv")
        rows.extend(old[old.model != "catboost"].to_dict("records"))
        catboost()
        return

    report("mean_only", len(train), np.full(len(valid), y[train].mean()),
           np.full(len(test), y[train].mean()))

    # Ridge regression on the same scaled, one-hot inputs that the networks use.
    cats = [names.index(c) for c in CATEGORIES]
    plain = [i for i in range(len(names)) if i not in cats]
    part = x[train]
    std = part[:, plain].std(0)
    std[std == 0] = 1
    code = {"cats": cats, "plain": plain, "mean": part[:, plain].mean(0), "std": std,
            "values": [np.unique(part[:, c]) for c in cats]}
    del part

    def chunks(index):
        for i in range(0, len(index), 200_000):
            rows_ = index[i:i + 200_000]
            yield rows_, encode(x[rows_], code).numpy().astype(np.float64)

    centre = y[train].mean()
    gram, moment = 0, 0
    for index, block in chunks(train):
        gram = gram + block.T @ block
        moment = moment + block.T @ (y[index] - centre)
    best = None
    for strength in (1, 10, 100, 1000, 10_000):
        weights = np.linalg.solve(gram + strength * np.eye(len(gram)), moment)
        pred = np.concatenate([b @ weights + centre for _, b in chunks(valid)])
        score = np.abs(y[valid] - pred).mean()
        if best is None or score < best[0]:
            best = score, weights, pred
    report("ridge", len(train), best[2],
           np.concatenate([b @ best[1] + centre for _, b in chunks(test)]))

    sample = np.random.default_rng(42).permutation(train)[:400_000]
    forest = RandomForestRegressor(n_estimators=10 if smoke else 100, min_samples_leaf=5,
                                   max_features=0.33, n_jobs=THREADS, random_state=42)
    forest.fit(x[sample], y[sample])
    report("random_forest", len(sample), forest.predict(x[valid]), forest.predict(x[test]))
    del forest

    catboost()


if __name__ == "__main__":
    main()
