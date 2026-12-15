"""Train on every quality-filtered puzzle with 202 features; test on all puzzles.

Train: buckets 0-6 (filtered). Validation: bucket 7 (filtered).
Test: every puzzle in bucket 8, with no quality filter. Bucket 9 is never read.
Features are cached in data/cache202 so later runs can skip computing them.
Run:  .venv/bin/python -I src/full202.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features4 import all_features  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, SEED  # noqa: E402

CACHE = ROOT / "data" / "cache202"
MAX_TREES = 15_000


def build():
    reader = pd.read_csv(DATA, chunksize=250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "GameUrl"])
    xs, ys, buckets, goods, names = [], [], [], [], None
    with ProcessPoolExecutor(max_workers=14) as pool:
        for df in reader:
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            good = ((df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)).to_numpy()
            keep = ((bucket < 8) & good) | (bucket == 8)
            df = df[keep].reset_index(drop=True)

            pairs = list(pool.map(all_features, zip(df.FEN, df.Moves), chunksize=500))
            old = pd.DataFrame([a for a, _ in pairs])
            old["solver_moves"] = df.Moves.str.split().str.len() // 2
            table = pd.concat([old, pd.DataFrame([b for _, b in pairs])], axis=1)
            assert names is None or names == list(table.columns)
            names = list(table.columns)
            xs.append(table.to_numpy(np.float32))
            ys.append(df.Rating.to_numpy(np.float32))
            buckets.append(bucket[keep].astype(np.int8))
            goods.append(good[keep])
            print(f"prepared {sum(map(len, ys)):,}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    arrays = dict(x=np.concatenate(xs), y=np.concatenate(ys),
                  bucket=np.concatenate(buckets), good=np.concatenate(goods))
    for key, value in arrays.items():
        np.save(CACHE / f"{key}.npy", value)
    (CACHE / "names.txt").write_text("\n".join(names))
    return arrays["x"], arrays["y"], arrays["bucket"], arrays["good"], names


def main():
    x, y, bucket, good, names = build()
    assert len(names) == 202
    train, valid = bucket < 7, bucket == 7
    test_x, test_y, passes = x[bucket == 8], y[bucket == 8], good[bucket == 8]
    print(f"train {train.sum():,}  valid {valid.sum():,}  test (unfiltered) {len(test_y):,}, "
          f"{passes.mean():.0%} pass the filter", flush=True)

    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}
    sets = {"all_202": list(range(len(names)))}
    train_y, valid_y = y[train], y[valid]
    rows = []
    for label, cols in sets.items():
        data = lgb.Dataset(x[np.ix_(train, cols)], train_y, feature_name=[names[i] for i in cols])
        check = lgb.Dataset(x[np.ix_(valid, cols)], valid_y, reference=data)
        model = lgb.train(params, data, num_boost_round=MAX_TREES, valid_sets=[check],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(500)])
        model.save_model(ROOT / "results" / f"model_{label}.txt")
        error = test_y - model.predict(test_x[:, cols])
        for group, keep in (("all puzzles", np.ones(len(error), bool)),
                            ("passes filter", passes), ("fails filter", ~passes)):
            e = error[keep]
            rows.append({"model": label, "features": len(cols), "trees": model.best_iteration,
                         "puzzles": group, "n": len(e), "MAE": np.abs(e).mean(),
                         "RMSE": np.sqrt((e ** 2).mean())})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "full202.csv", index=False)


if __name__ == "__main__":
    main()
