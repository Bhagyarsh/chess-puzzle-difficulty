"""Try several neural networks on the cached puzzles of full202.py.

  long      the same plain network, trained for longer
  residual  deeper network with shortcut connections
  seeds     five plain networks averaged
  board     reads the position and solution moves as planes, plus the 202 features

Compare them on validation (filtered, bucket 7). Test is every puzzle of bucket 8.
Predictions are saved in results/preds for later averaging.
Run:  .venv/bin/python -I src/nn_variants.py
"""

import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improve import CACHE, CATEGORIES, encode, make_network  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, mirror_move  # noqa: E402

PREDS = ROOT / "results" / "preds"
PLIES = 8  # solution moves shown to the board network
DEVICE = "cuda"
rows = []


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.BatchNorm1d(width), nn.GELU(), nn.Linear(width, width),
                                  nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(width, width))

    def forward(self, x):
        return x + self.body(x)


def residual(inputs, width=384, blocks=5):
    return nn.Sequential(nn.Linear(inputs, width), *[Block(width) for _ in range(blocks)],
                         nn.BatchNorm1d(width), nn.GELU(), nn.Linear(width, 1))


class Conv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
            nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels))

    def forward(self, x):
        return nn.functional.gelu(x + self.body(x))


class BoardNet(nn.Module):
    def __init__(self, features, channels=96, blocks=8):
        super().__init__()
        planes = 12 * 2 + 2 * PLIES
        self.tower = nn.Sequential(
            nn.Conv2d(planes, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
            nn.GELU(), *[Conv(channels) for _ in range(blocks)],
            nn.Conv2d(channels, 32, 1), nn.GELU(), nn.Flatten())
        self.side = nn.Sequential(nn.Linear(features, 256), nn.BatchNorm1d(256), nn.GELU())
        self.head = nn.Sequential(nn.Linear(32 * 64 + 256, 512), nn.BatchNorm1d(512), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(512, 1))

    def forward(self, features, boards, moves):
        n = len(boards)
        # boards: (n, 2, 64) piece codes, 0 = empty. moves: (n, 2*PLIES) squares, 64 = none.
        pieces = nn.functional.one_hot(boards.long(), 13)[..., 1:].permute(0, 1, 3, 2)
        marks = nn.functional.one_hot(moves.long(), 65)[..., :64]
        planes = torch.cat([pieces.reshape(n, 24, 64), marks], dim=1).float().reshape(n, -1, 8, 8)
        return self.head(torch.cat([self.tower(planes), self.side(features)], dim=1))


def board_row(args):
    """Start and end position plus the solution squares, seen from the solver's side."""
    fen, moves = args
    board = chess.Board(fen)
    line = [chess.Move.from_uci(u) for u in moves.split()]
    if board.turn == chess.WHITE:
        board = board.mirror()
        line = [mirror_move(m) for m in line]
    board.push(line[0])
    codes = np.zeros((2, 64), np.uint8)
    for half in range(2):
        for square, piece in board.piece_map().items():
            codes[half, square] = piece.piece_type + (0 if piece.color else 6)
        if half == 0:
            for move in line[1:]:
                board.push(move)
    squares = np.full(2 * PLIES, 64, np.uint8)
    for i, move in enumerate(line[1:PLIES + 1]):
        squares[2 * i], squares[2 * i + 1] = move.from_square, move.to_square
    return codes, squares


def boards(expected_y):
    """Board arrays in the same row order as the cached features."""
    if (CACHE / "moves.npy").exists():
        return np.load(CACHE / "boards.npy"), np.load(CACHE / "moves.npy")
    reader = pd.read_csv(DATA, chunksize=250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "GameUrl"])
    all_codes, all_moves, ys = [], [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for df in reader:
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            good = ((df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)).to_numpy()
            df = df[((bucket < 8) & good) | (bucket == 8)]
            pairs = list(pool.map(board_row, zip(df.FEN, df.Moves), chunksize=1000))
            all_codes.append(np.stack([c for c, _ in pairs]))
            all_moves.append(np.stack([m for _, m in pairs]))
            ys.append(df.Rating.to_numpy(np.float32))
            print(f"boards prepared: {sum(map(len, ys)):,}", flush=True)
    assert np.array_equal(np.concatenate(ys), expected_y), "row order differs from the cache"
    codes, moves = np.concatenate(all_codes), np.concatenate(all_moves)
    np.save(CACHE / "boards.npy", codes)
    np.save(CACHE / "moves.npy", moves)
    return codes, moves


class Data:
    def __init__(self):
        x = np.load(CACHE / "x.npy")
        self.y = np.load(CACHE / "y.npy")
        bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
        names = (CACHE / "names.txt").read_text().split("\n")
        self.train = np.flatnonzero(bucket < 7)
        self.valid = np.flatnonzero(bucket == 7)
        self.test = np.flatnonzero(bucket == 8)
        self.good = good[self.test]
        cats = [names.index(c) for c in CATEGORIES]
        plain = [i for i in range(len(names)) if i not in cats]
        part = x[self.train]
        std = part[:, plain].std(0)
        std[std == 0] = 1
        code = {"cats": cats, "plain": plain, "mean": part[:, plain].mean(0), "std": std,
                "values": [np.unique(part[:, c]) for c in cats]}
        del part
        self.code = code
        self.weight = None
        self.x = torch.cat([encode(x[i:i + 200_000], code) for i in range(0, len(x), 200_000)])
        self.centre = float(self.y[self.train].mean())
        self.scale = float(self.y[self.train].std())


def fit(data, model, epochs, seed, batch=2048, board_arrays=None, label="", save=None,
        checkpoint=None):
    """Train, keep the epoch with the best validation error, return (valid, test) predictions."""
    torch.manual_seed(seed)
    model.to(DEVICE)
    target = torch.from_numpy((data.y - data.centre) / data.scale)

    def inputs(index):
        parts = [data.x[index]]
        if board_arrays is not None:
            parts += [board_arrays[0][index], board_arrays[1][index]]
        return [p.to(DEVICE, non_blocking=True) for p in parts]

    def predict(index):
        model.eval()
        index = torch.from_numpy(index)
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
            out = [model(*inputs(part)).squeeze(1).float().cpu() for part in index.split(4096)]
        return torch.cat(out).numpy() * data.scale + data.centre

    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    train = torch.from_numpy(data.train)
    steps = len(train) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3,
                                                   total_steps=epochs * steps)
    best, kept, first = np.inf, None, 0
    if checkpoint is not None and checkpoint.exists():  # carry on where a stopped run was
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        best, kept, first = state["best"], state["kept"], state["done"]
        print(f"{label} resuming after pass {first}", flush=True)
    for epoch in range(first, epochs):
        model.train()
        start = time.time()
        order = train[torch.randperm(len(train))]
        for i in range(steps):
            index = order[i * batch:(i + 1) * batch]
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                out = model(*inputs(index)).squeeze(1)
                if data.weight is None:
                    loss = nn.functional.l1_loss(out, target[index].to(DEVICE))
                else:
                    weight = data.weight[index].to(DEVICE)
                    error_ = (out - target[index].to(DEVICE)).abs()
                    loss = (error_ * weight).sum() / weight.sum()
            loss.backward()
            optimiser.step()
            schedule.step()
        valid = predict(data.valid)
        error = np.abs(valid - data.y[data.valid]).mean()
        print(f"{label} epoch {epoch + 1}/{epochs}: validation MAE {error:.2f} "
              f"({time.time() - start:.0f}s)", flush=True)
        if error < best:
            best = error
            kept = valid, predict(data.test)
            if save is not None:
                torch.save(model.state_dict(), save)
        if checkpoint is not None:  # written beside, then renamed, so it is never half a file
            part = checkpoint.with_suffix(".part")
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                        "schedule": schedule.state_dict(), "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if DEVICE == "cuda" else None,
                        "best": best, "kept": kept, "done": epoch + 1}, part)
            os.replace(part, checkpoint)
    return kept


def report(data, name, valid, test):
    PREDS.mkdir(parents=True, exist_ok=True)
    np.save(PREDS / f"{name}_valid.npy", valid)
    np.save(PREDS / f"{name}_test.npy", test)
    error = np.abs(data.y[data.test] - test)
    rows.append({"model": name, "valid_filtered": np.abs(data.y[data.valid] - valid).mean(),
                 "test_all": error.mean(), "test_filtered": error[data.good].mean()})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "nn_variants.csv", index=False)
    print(rows[-1], flush=True)


def main():
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    data = Data()
    width = data.x.shape[1]

    report(data, "long", *fit(data, make_network(width), 90, 1, label="long"))
    report(data, "residual", *fit(data, residual(width), 60, 1, label="residual"))

    seeds = [fit(data, make_network(width), 30, s, label=f"seed{s}") for s in range(2, 7)]
    report(data, "seeds", *[np.mean([s[i] for s in seeds], axis=0) for i in (0, 1)])

    codes, moves = boards(data.y)
    arrays = torch.from_numpy(codes), torch.from_numpy(moves)
    report(data, "board", *fit(data, BoardNet(width), 24, 1, batch=1024,
                               board_arrays=arrays, label="board"))


if __name__ == "__main__":
    main()
