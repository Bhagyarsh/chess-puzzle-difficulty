"""Do the tactic-pair gaps survive once board features are known?

Two LightGBM models get identical columns. "blocked" may combine a tactic tag with
board features but never with another tactic tag; "free" has no restriction.
Predictions are out-of-fold. Run:  .venv/bin/python -I src/combos_board.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from combos import CONTROLS, TACTICS  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, SEED, features  # noqa: E402

SAMPLE = 500_000
FOLDS = 5
MIN_PAIR = 200


def row(args):
    return features(*args)


def main():
    df = pd.read_csv(DATA, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                    "NbPlays", "Themes", "GameUrl"])
    df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
    df = df.sample(SAMPLE, random_state=SEED).reset_index(drop=True)

    with ProcessPoolExecutor(max_workers=4) as pool:
        board = pd.DataFrame(pool.map(row, zip(df.FEN, df.Moves), chunksize=2000))
    board["solver_moves"] = df.Moves.str.split().str.len() // 2

    padded = " " + df.Themes + " "
    tags = pd.DataFrame({t: padded.str.contains(f" {t} ", regex=False).astype(int)
                         for t in CONTROLS + TACTICS})
    x = pd.concat([board, tags], axis=1)
    y = df.Rating.to_numpy(float)

    base = [x.columns.get_loc(c) for c in list(board.columns) + CONTROLS]
    blocked = [base + [x.columns.get_loc(t)] for t in TACTICS]

    game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
    fold = (pd.util.hash_pandas_object(game, index=False) % FOLDS).to_numpy()

    pred = {}
    for name, constraints in (("blocked", blocked), ("free", None)):
        params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
                  "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
                  "seed": SEED, "verbosity": -1}
        if constraints:
            params["interaction_constraints"] = constraints
        out = np.zeros(len(df))
        for k in range(FOLDS):
            test, valid = fold == k, fold == (k + 1) % FOLDS
            train = ~(test | valid)
            model = lgb.train(params, lgb.Dataset(x[train], y[train]), num_boost_round=5000,
                              valid_sets=[lgb.Dataset(x[valid], y[valid])],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
            out[test] = model.predict(x[test])
            print(f"{name} fold {k + 1}/{FOLDS}: {model.best_iteration} trees", flush=True)
        pred[name] = out
        print(f"{name} MAE {np.abs(y - out).mean():.2f}", flush=True)

    rng = np.random.default_rng(SEED)
    diff = np.abs(y - pred["blocked"]) - np.abs(y - pred["free"])
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(500)]
    print("combining tags lowers MAE by %.2f (95%% CI %.2f to %.2f)"
          % (diff.mean(), *np.percentile(boot, [2.5, 97.5])))

    before = pd.read_csv(ROOT / "results" / "combinations.csv").set_index("pair").extra
    rows = []
    for pair, gap in before.items():
        a, b = pair.split(" + ")
        both = (tags[a] & tags[b]).to_numpy(bool)
        n = both.sum()
        if n >= MIN_PAIR:
            r = y[both] - pred["blocked"][both]
            rows.append({"pair": pair, "puzzles": n, "gap_tags_only": gap,
                         "gap_with_board": r.mean(), "ci95": 1.96 * r.std() / np.sqrt(n),
                         "gap_free_model": (y[both] - pred["free"][both]).mean()})
    table = pd.DataFrame(rows).sort_values("gap_tags_only", ascending=False)
    table.to_csv(ROOT / "results" / "combinations_board.csv", index=False)

    big = table.gap_tags_only.abs() >= 100
    print(f"\n{len(table)} pairs; median |gap|: {table.gap_tags_only.abs().median():.0f} tags only, "
          f"{table.gap_with_board.abs().median():.0f} with board features")
    print(f"pairs with |gap| >= 100: {big.sum()} tags only, "
          f"{(table.gap_with_board.abs() >= 100).sum()} with board features")
    print("\n", table[big].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
