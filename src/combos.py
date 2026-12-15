"""Which tactic pairs are harder or easier than their two tactics added together?

Run from the project root:  .venv/bin/python -I src/combos.py
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_PAIR = 2000

TACTICS = ["fork", "pin", "skewer", "discoveredAttack", "discoveredCheck", "doubleCheck",
           "xRayAttack", "hangingPiece", "trappedPiece", "capturingDefender", "attraction",
           "deflection", "interference", "clearance", "quietMove", "intermezzo",
           "defensiveMove", "sacrifice", "zugzwang", "exposedKing", "advancedPawn",
           "promotion", "backRankMate"]
CONTROLS = ["mate", "opening", "middlegame", "endgame"]

def main():
    df = pd.read_csv(ROOT / "data" / "lichess_db_puzzle.csv.zst",
                     usecols=["Moves", "Rating", "RatingDeviation", "NbPlays", "Themes"])
    df = df[(df.RatingDeviation <= 90) & (df.NbPlays >= 100)].reset_index(drop=True)

    padded = " " + df.Themes + " "
    has = {t: padded.str.contains(f" {t} ", regex=False).to_numpy() for t in TACTICS + CONTROLS}
    moves = np.minimum((df.Moves.str.count(" ") + 1) // 2, 7).to_numpy()

    # Additive model: one effect per solution length, plus one per theme. No pair terms.
    x = np.column_stack([moves == n for n in range(1, 8)] + [has[t] for t in has]).astype(np.float32)
    y = df.Rating.to_numpy(np.float64)
    beta = np.linalg.lstsq((x.T @ x).astype(np.float64), (x.T @ y.astype(np.float32)).astype(np.float64),
                           rcond=None)[0]
    residual = y - x @ beta

    rows = []
    for a, b in combinations(TACTICS, 2):
        both = has[a] & has[b]
        n = both.sum()
        if n >= MIN_PAIR:
            r = residual[both]
            rows.append({"pair": f"{a} + {b}", "puzzles": n, "mean_rating": y[both].mean(),
                         "extra": r.mean(), "ci95": 1.96 * r.std() / np.sqrt(n)})

    table = pd.DataFrame(rows).sort_values("extra", ascending=False)
    table.to_csv(ROOT / "results" / "combinations.csv", index=False)
    print(f"{len(df):,} puzzles, {len(table)} pairs with at least {MIN_PAIR:,}")
    print("\nHarder than the two parts suggest:\n", table.head(8).round(0).to_string(index=False))
    print("\nEasier than the two parts suggest:\n", table.tail(8).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
