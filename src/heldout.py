"""One-time evaluation of the final combination on the held-out puzzles (bucket 9).

The board networks and the five plain networks were not saved by their first runs,
so they are trained again here with the same settings and saved. The combination
shares are fixed to the values chosen earlier on validation; nothing is tuned here.

  check    features and saved models must reproduce earlier results on bucket 8
  train    retrain and save the missing networks (buckets 0-7 only)
  score    prepare bucket 9, predict, report. Refuses to run a second time.
  graphs   the same for the two saved graph networks only

Run:  .venv/bin/python -I src/heldout.py check|train|score     (add "smoke" to try
      train and score quickly, on bucket 8 rows, writing under HELDOUT_TRIAL)
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from board_more import prepare as prepare_extra  # noqa: E402
from features4 import all_features  # noqa: E402
from final_ensemble import EARLIER  # noqa: E402
from gnn import GraphNet  # noqa: E402
from improve import CACHE, encode, make_network  # noqa: E402
from nn_variants import DEVICE, BoardNet, Data, board_row, fit  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS  # noqa: E402

SMOKE = "smoke" in sys.argv[1:]
OUT = Path(os.environ["HELDOUT_TRIAL"]) if SMOKE else ROOT / "results" / "heldout"
RESULT = OUT / "heldout.csv"
SEEDS = range(2, 7)
SHARES = {"earlier": 0.40, "gnn": 0.25, "gnn_all": 0.35}  # results/final.csv
GRAPHS = {"gnn": "gnn.pt", "gnn_all": "gnn_all_p40_drop0.1.pt"}
SAVED = {"gnn": "gnn", "gnn_all": "gnn_all_p40_drop0.1"}  # names in results/preds


def rows_of(wanted, chunks=None):
    """Features, ratings, filter flag and boards of every puzzle in one bucket."""
    names = (CACHE / "names.txt").read_text().split("\n")
    reader = pd.read_csv(DATA, chunksize=250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "GameUrl"])
    parts = {f: [] for f in ("x", "y", "good", "boards", "moves")}
    with ProcessPoolExecutor(max_workers=14) as pool:
        for number, df in enumerate(reader):
            if number == chunks:
                break
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            df = df[bucket == wanted].reset_index(drop=True)
            pairs = list(pool.map(all_features, zip(df.FEN, df.Moves), chunksize=500))
            old = pd.DataFrame([a for a, _ in pairs])
            old["solver_moves"] = df.Moves.str.split().str.len() // 2
            table = pd.concat([old, pd.DataFrame([b for _, b in pairs])], axis=1)
            planes = list(pool.map(board_row, zip(df.FEN, df.Moves), chunksize=1000))
            parts["x"].append(table[names].to_numpy(np.float32))
            parts["y"].append(df.Rating.to_numpy(np.float32))
            parts["good"].append(((df.RatingDeviation <= MAX_DEVIATION)
                                  & (df.NbPlays >= MIN_PLAYS)).to_numpy())
            parts["boards"].append(np.stack([c for c, _ in planes]))
            parts["moves"].append(np.stack([m for _, m in planes]))
            print(f"bucket {wanted} prepared: {sum(map(len, parts['y'])):,}", flush=True)
    return {f: np.concatenate(v) for f, v in parts.items()}


def predict(model, data, x, boards=None, moves=None):
    """The same prediction step as inside fit()."""
    model.to(DEVICE).eval()
    out = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for i in range(0, len(x), 4096):
            batch = [x[i:i + 4096]]
            if boards is not None:
                batch += [torch.from_numpy(boards[i:i + 4096]), torch.from_numpy(moves[i:i + 4096])]
            out.append(model(*[p.to(DEVICE) for p in batch]).squeeze(1).float().cpu())
    return torch.cat(out).numpy() * data.scale + data.centre


def load(model, path):
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))  # our own files
    return model


def tree_predict(x):
    return lgb.Booster(model_file=str(ROOT / "results" / "model_big.txt")).predict(x)


def check():
    part = rows_of(8, chunks=1)
    n = len(part["y"])
    test = np.load(CACHE / "bucket.npy") == 8
    for key in ("x", "y", "good", "boards", "moves"):
        cached = np.load(CACHE / f"{key}.npy", mmap_mode="r")[test][:n]
        assert np.array_equal(part[key], cached, equal_nan=key == "x"), f"{key} differs"
    print(f"prepared features and boards equal the cache for {n:,} puzzles")
    data = Data()
    x = encode(part["x"], data.code)
    found = {"trees_big": tree_predict(part["x"])}
    for name, file in GRAPHS.items():
        model = load(GraphNet(x.shape[1]), ROOT / "results" / file)
        found[name] = predict(model, data, x, part["boards"], part["moves"])
    for name, pred in found.items():
        old = np.load(ROOT / "results" / "preds" / f"{SAVED.get(name, name)}_test.npy")[:n]
        gap = np.abs(pred - old)
        print(f"{name}: mean gap to saved predictions {gap.mean():.3f}, largest {gap.max():.2f}")
        assert gap.mean() < 0.5, f"{name} does not reproduce"


def train():
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    names = (CACHE / "names.txt").read_text().split("\n")
    extra = prepare_extra(names, False)
    codes, moves = np.load(CACHE / "boards.npy"), np.load(CACHE / "moves.npy")
    data = Data()
    width = data.x.shape[1]
    if SMOKE:
        data.train = data.train[-20_000:]

    def run(name, model, epochs, seed, batch, arrays=None):
        if (OUT / "preds" / f"{name}_test.npy").exists():
            return
        valid, test = fit(data, model, 1 if SMOKE else epochs, seed, batch=batch,
                          board_arrays=arrays, label=name, save=OUT / f"{name}.pt",
                          checkpoint=OUT / f"{name}.ckpt")
        np.save(OUT / "preds" / f"{name}_valid.npy", valid)
        np.save(OUT / "preds" / f"{name}_test.npy", test)
        error = np.abs(data.y[data.test] - test)
        print(f"{name} done: test all {error.mean():.2f}, filtered {error[data.good].mean():.2f}",
              flush=True)

    for s in SEEDS:
        run(f"seed{s}", make_network(width), 30, s, 2048)
    arrays = torch.from_numpy(codes), torch.from_numpy(moves)
    run("board", BoardNet(width), 24, 1, 1024, arrays)

    start, more = len(data.y), len(extra["y"])  # as in board_more.py
    data.x = torch.cat([data.x] + [encode(extra["x"][i:i + 200_000], data.code)
                                   for i in range(0, more, 200_000)])
    data.y = np.concatenate([data.y, extra["y"]])
    data.weight = torch.from_numpy(np.concatenate([np.ones(start, np.float32), extra["weight"]]))
    added = np.arange(start, start + more)
    data.train = np.concatenate([data.train, added[-2_000:] if SMOKE else added])
    arrays = (torch.from_numpy(np.concatenate([codes, extra["boards"]])),
              torch.from_numpy(np.concatenate([moves, extra["moves"]])))
    del extra, codes, moves
    run("board_more", BoardNet(width), 24, 1, 1024, arrays)


def combine(parts):
    """The fixed two-level weighted average."""
    part = {"board_more": parts["board_more"], "board": parts["board"],
            "seeds": np.mean([parts[f"seed{s}"] for s in SEEDS], axis=0),
            "trees_big": parts["trees_big"]}
    earlier = sum(w * part[n] for n, w in EARLIER.items())
    return (SHARES["earlier"] * earlier + SHARES["gnn"] * parts["gnn"]
            + SHARES["gnn_all"] * parts["gnn_all"])


def score():
    assert not RESULT.exists(), f"{RESULT} exists: the held-out puzzles were already used"
    held = rows_of(8, chunks=1) if SMOKE else rows_of(9)  # before the GPU is touched
    data = Data()
    x = encode(held["x"], data.code)
    y_test = data.y[data.test]
    networks = {f"seed{s}": (make_network(x.shape[1]), OUT / f"seed{s}.pt", False) for s in SEEDS}
    networks |= {n: (BoardNet(x.shape[1]), OUT / f"{n}.pt", True) for n in ("board", "board_more")}
    networks |= {n: (GraphNet(x.shape[1]), ROOT / "results" / f, True) for n, f in GRAPHS.items()}
    new = {"trees_big": tree_predict(held["x"])}
    old = {"trees_big": np.load(ROOT / "results" / "preds" / "trees_big_test.npy")}
    for name, (model, path, sees_board) in networks.items():
        arrays = (held["boards"], held["moves"]) if sees_board else ()
        new[name] = predict(load(model, path), data, x, *arrays)
        source = (ROOT / "results" / "preds" / f"{SAVED[name]}_test.npy" if name in GRAPHS
                  else OUT / "preds" / f"{name}_test.npy")
        old[name] = np.load(source)
        print(f"predicted with {name}", flush=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    for name, pred in new.items():
        np.save(OUT / "preds" / f"{name}_held.npy", pred)

    rows = []
    for label, pick in (("final combination", combine),
                        ("graph network, more puzzles", lambda p: p["gnn_all"]),
                        ("graph network", lambda p: p["gnn"]),
                        ("board network", lambda p: p["board"]),
                        ("LightGBM 255 leaves", lambda p: p["trees_big"])):
        row = {"model": label}
        for split, pred, y, good in (("bucket8", pick(old), y_test, data.good),
                                     ("heldout", pick(new), held["y"], held["good"])):
            error = y - pred
            row |= {f"{split}_n": len(y), f"{split}_all": np.abs(error).mean(),
                    f"{split}_filtered": np.abs(error[good]).mean(),
                    f"{split}_mse_all": (error ** 2).mean(),
                    f"{split}_mse_filtered": (error[good] ** 2).mean()}
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(RESULT, index=False)
    os.sync()




def score_graphs():
    """Held-out result of the two saved graph networks alone."""
    result = OUT / "heldout_graphs.csv"
    assert not result.exists(), f"{result} exists: already evaluated"
    held = rows_of(8, chunks=1) if SMOKE else rows_of(9)  # before the GPU is touched
    data = Data()
    x = encode(held["x"], data.code)
    y_test = data.y[data.test]
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, file in GRAPHS.items():
        model = load(GraphNet(x.shape[1]), ROOT / "results" / file)
        pred = predict(model, data, x, held["boards"], held["moves"])
        np.save(OUT / "preds" / f"{name}_held.npy", pred)
        old = np.load(ROOT / "results" / "preds" / f"{SAVED[name]}_test.npy")
        row = {"model": SAVED[name]}
        for split, p, y, good in (("bucket8", old, y_test, data.good),
                                  ("heldout", pred, held["y"], held["good"])):
            error = y - p
            row |= {f"{split}_n": len(y), f"{split}_n_filtered": int(good.sum()),
                    f"{split}_all": np.abs(error).mean(),
                    f"{split}_filtered": np.abs(error[good]).mean(),
                    f"{split}_mse_all": (error ** 2).mean(),
                    f"{split}_mse_filtered": (error[good] ** 2).mean()}
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(result, index=False)
    os.sync()


if __name__ == "__main__":
    {"check": check, "train": train, "score": score, "graphs": score_graphs}[sys.argv[1]]()
