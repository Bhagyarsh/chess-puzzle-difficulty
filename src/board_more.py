"""The board network of nn_variants.py, also trained on unreliable-rating puzzles.

Those puzzles get a lower weight (as in improve.py). Everything else matches the
first board run, so the two can be compared. Validation is still the filtered
puzzles of bucket 7; test is every puzzle of bucket 8. Bucket 9 is never read.
Run:  .venv/bin/python -I src/board_more.py        (add "smoke" for a quick check)
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features4 import all_features  # noqa: E402
from improve import CACHE, encode  # noqa: E402
from nn_variants import PREDS, BoardNet, Data, board_row, fit  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS  # noqa: E402

EXTRA = ROOT / "data" / "cache202_extra"
FILES = ["x", "y", "weight", "boards", "moves"]


def prepare(names, smoke):
    """Features and boards for the training puzzles the quality filter removed."""
    if not smoke and (EXTRA / "done").exists():
        return {f: np.load(EXTRA / f"{f}.npy") for f in FILES}
    reader = pd.read_csv(DATA, chunksize=5_000 if smoke else 250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "GameUrl"])
    parts = {f: [] for f in FILES}
    done = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for df in reader:
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            good = ((df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)).to_numpy()
            df = df[(bucket < 7) & ~good].reset_index(drop=True)
            pairs = list(pool.map(all_features, zip(df.FEN, df.Moves), chunksize=500))
            old = pd.DataFrame([a for a, _ in pairs])
            old["solver_moves"] = df.Moves.str.split().str.len() // 2
            table = pd.concat([old, pd.DataFrame([b for _, b in pairs])], axis=1)
            planes = list(pool.map(board_row, zip(df.FEN, df.Moves), chunksize=1000))
            certain = np.minimum(1, (MAX_DEVIATION / df.RatingDeviation.to_numpy()) ** 2)
            played = np.minimum(1, df.NbPlays.to_numpy() / MIN_PLAYS)
            parts["x"].append(table[names].to_numpy(np.float32))
            parts["y"].append(df.Rating.to_numpy(np.float32))
            parts["weight"].append(np.clip(certain * played, 0.05, 1).astype(np.float32))
            parts["boards"].append(np.stack([c for c, _ in planes]))
            parts["moves"].append(np.stack([m for _, m in planes]))
            done += len(df)
            print(f"extra puzzles prepared: {done:,}", flush=True)
            if smoke:
                break
    out = {f: np.concatenate(v) for f, v in parts.items()}
    if not smoke:
        EXTRA.mkdir(parents=True, exist_ok=True)
        for f, values in out.items():
            np.save(EXTRA / f"{f}.npy", values)
        os.sync()
        (EXTRA / "done").write_text(f"{done}\n")  # written last, so a cut-off save is redone
    return out


def main():
    smoke = "smoke" in sys.argv[1:]
    torch.set_num_threads(3)
    names = (CACHE / "names.txt").read_text().split("\n")
    extra = prepare(names, smoke)  # before the GPU is touched, so workers fork cleanly
    assert torch.cuda.is_available()
    codes, moves = np.load(CACHE / "boards.npy"), np.load(CACHE / "moves.npy")

    data = Data()
    start, more = len(data.y), len(extra["y"])
    data.x = torch.cat([data.x] + [encode(extra["x"][i:i + 200_000], data.code)
                                   for i in range(0, more, 200_000)])
    data.y = np.concatenate([data.y, extra["y"]])
    data.weight = torch.from_numpy(
        np.concatenate([np.ones(start, np.float32), extra["weight"]]))
    data.train = np.concatenate([data.train, np.arange(start, start + more)])
    arrays = (torch.from_numpy(np.concatenate([codes, extra["boards"]])),
              torch.from_numpy(np.concatenate([moves, extra["moves"]])))
    del extra, codes, moves
    if smoke:
        data.train = data.train[-20_000:]
    print(f"training puzzles: {len(data.train):,}", flush=True)

    valid, test = fit(data, BoardNet(data.x.shape[1]), 1 if smoke else 24, 1, batch=1024,
                      board_arrays=arrays, label="board_more")

    y_valid, y_test = data.y[data.valid], data.y[data.test]

    def row(name, pred_valid, pred_test):
        error = np.abs(y_test - pred_test)
        return {"model": name, "valid_filtered": np.abs(y_valid - pred_valid).mean(),
                "test_all": error.mean(), "test_filtered": error[data.good].mean()}

    rows = [row("board + unreliable puzzles", valid, test)]
    if not smoke:
        np.save(PREDS / "board_more_valid.npy", valid)
        np.save(PREDS / "board_more_test.npy", test)
        seeds_valid = np.load(PREDS / "seeds_valid.npy")
        seeds_test = np.load(PREDS / "seeds_test.npy")
        w = min(np.linspace(0, 1, 21),
                key=lambda w: np.abs(y_valid - (w * valid + (1 - w) * seeds_valid)).mean())
        rows.append(row(f"with five-network average ({w:.0%} board)",
                        w * valid + (1 - w) * seeds_valid, w * test + (1 - w) * seeds_test))
        pd.DataFrame(rows).to_csv(ROOT / "results" / "board_more.csv", index=False)
        os.sync()
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()
