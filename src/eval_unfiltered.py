"""Score the saved full-data models on test-bucket puzzles with no quality filter.

Bucket 8 is split by source game, so none of these games were used in training.
Bucket 9 stays untouched.   Run:  .venv/bin/python -I src/eval_unfiltered.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, features  # noqa: E402

SAMPLE = 100_000


def row(args):
    return features(*args)


def main():
    parts = []
    reader = pd.read_csv(DATA, chunksize=250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "Themes", "GameUrl"])
    for df in reader:
        game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
        parts.append(df[(pd.util.hash_pandas_object(game, index=False) % 10 == 8).to_numpy()])
    df = pd.concat(parts).sample(SAMPLE, random_state=42).reset_index(drop=True)

    with ProcessPoolExecutor(max_workers=4) as pool:
        table = pd.DataFrame(pool.map(row, zip(df.FEN, df.Moves), chunksize=1000))
    table["solver_moves"] = df.Moves.str.split().str.len() // 2
    padded = " " + df.Themes.fillna("") + " "

    y = df.Rating.to_numpy(float)
    good = ((df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)).to_numpy()
    print(f"{len(df):,} unfiltered test puzzles, {good.mean():.0%} of them pass the old filter")

    rows = []
    for name in ("full", "full_no_themes"):
        model = lgb.Booster(model_file=str(ROOT / "results" / f"model_{name}.txt"))
        for col in model.feature_name():
            if col.startswith("theme_"):
                table[col] = padded.str.contains(f" {col[6:]} ", regex=False)
        error = y - model.predict(table[model.feature_name()].to_numpy(np.float32))
        for label, keep in (("all puzzles", np.ones(len(y), bool)), ("passes filter", good),
                            ("fails filter", ~good)):
            e = error[keep]
            rows.append({"model": name, "puzzles": label, "n": len(e), "MAE": np.abs(e).mean(),
                         "MSE": (e ** 2).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "unfiltered.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
