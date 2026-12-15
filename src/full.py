"""Train the pilot model on every quality-filtered puzzle.

Split by source game into ten buckets: 0-6 train, 7 validation, 8 test.
Bucket 9 is never read here; it is kept for a final, one-time evaluation.
The same settings are used on a small and on the full training set, so the
difference comes from data alone.   Run:  .venv/bin/python -I src/full.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, SEED, features  # noqa: E402

CHUNK = 250_000
SMALL = 70_000  # training size of the pilot
MAX_TREES = 10_000


def row(args):
    return features(*args)


def build():
    """Feature matrix, ratings and split bucket, computed chunk by chunk."""
    tag_names = pd.read_csv(ROOT / "results" / "theme_counts.csv").theme.tolist()
    xs, ys, buckets, names = [], [], [], None
    reader = pd.read_csv(DATA, chunksize=CHUNK,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "Themes", "GameUrl"])
    with ProcessPoolExecutor(max_workers=6) as pool:
        for df in reader:
            df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
            df = df.reset_index(drop=True)
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            keep = bucket != 9
            df, bucket = df[keep].reset_index(drop=True), bucket[keep]

            board = pd.DataFrame(pool.map(row, zip(df.FEN, df.Moves), chunksize=2000))
            board.insert(0, "solver_moves", df.Moves.str.split().str.len() // 2)
            padded = " " + df.Themes + " "
            tags = pd.DataFrame({f"theme_{t}": padded.str.contains(f" {t} ", regex=False)
                                 for t in tag_names})
            table = pd.concat([board, tags], axis=1)
            names = list(table.columns)
            xs.append(table.to_numpy(np.float32))
            ys.append(df.Rating.to_numpy(np.float32))
            buckets.append(bucket.astype(np.int8))
            print(f"prepared {sum(map(len, ys)):,}", flush=True)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(buckets), names


def main():
    x, y, bucket, names = build()
    train = np.flatnonzero(bucket < 7)
    valid, test = bucket == 7, bucket == 8
    print(f"train {len(train):,}  valid {valid.sum():,}  test {test.sum():,}", flush=True)

    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}
    rng = np.random.default_rng(SEED)
    results = []
    board_only = [i for i, n in enumerate(names) if not n.startswith("theme_")]
    everything = list(range(len(names)))
    small = rng.choice(train, SMALL, replace=False)
    for label, rows, cols in (("small", small, everything), ("full", train, everything),
                              ("full_no_themes", train, board_only)):
        rows = np.sort(rows)
        data = lgb.Dataset(x[np.ix_(rows, cols)], y[rows], feature_name=[names[i] for i in cols])
        model = lgb.train(params, data, num_boost_round=MAX_TREES,
                          valid_sets=[lgb.Dataset(x[valid][:, cols], y[valid], reference=data)],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(500)])
        error = y[test] - model.predict(x[test][:, cols])
        res = {"training": label, "puzzles": len(rows), "trees": model.best_iteration,
               "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
               "R2": 1 - (error ** 2).mean() / y[test].var()}
        print(res, flush=True)
        results.append(res)
        model.save_model(ROOT / "results" / f"model_{label}.txt")
        pd.DataFrame(results).to_csv(ROOT / "results" / "full_data.csv", index=False)


if __name__ == "__main__":
    main()
