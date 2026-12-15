"""Graph neural network on the chess position.

Nodes are the 64 squares. Links are: which piece attacks or defends which square (in
the start and end position) and which squares the solution moves join. The network
also receives the 202 features, like the board network of nn_variants.py, and trains
on the same 2.9 million reliable puzzles for the same 24 passes, so the two compare.
Validation: reliable puzzles of bucket 7. Test: all of bucket 8. Bucket 9 is never read.

Run:  .venv/bin/python -I src/gnn.py check   (links against python-chess)
      .venv/bin/python -I src/gnn.py smoke   (quick training test)
      .venv/bin/python -I src/gnn.py             (add dropout=0.1 to use dropout,
      passes=40 to train longer, all to add the unreliable-rating puzzles,
      seed=2 for another random start; the default is 1)
"""

import os
import sys
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from board_more import prepare  # noqa: E402
from improve import CACHE, encode  # noqa: E402
from nn_variants import PREDS, Data, fit  # noqa: E402

RELATIONS = 12


def tables():
    """attack[code, from, to] on an empty board, and the squares between two squares."""
    attack = torch.zeros(13, 64, 64, dtype=torch.bool)
    between = torch.zeros(64, 64, 64)
    for square in range(64):
        for code in range(1, 13):  # 1-6 the solver (White), 7-12 the opponent
            board = chess.Board(None)
            board.set_piece_at(square, chess.Piece((code - 1) % 6 + 1, code <= 6))
            attack[code, square, list(board.attacks(square))] = True
        for other in range(64):
            between[square, other, list(chess.SquareSet(chess.between(square, other)))] = 1
    return attack, between.reshape(4096, 64)


class Links(nn.Module):
    def __init__(self):
        super().__init__()
        attack, between = tables()
        self.register_buffer("attack", attack, persistent=False)
        self.register_buffer("between", between, persistent=False)

    def position(self, codes):
        """(attacks, defends) as batch x from x to."""
        codes = codes.long()
        occupied = (codes > 0).float()
        blocked = (occupied @ self.between.T).reshape(-1, 64, 64) > 0
        reach = self.attack[codes, torch.arange(64, device=codes.device)] & ~blocked
        colour = torch.where(codes == 0, 0, torch.where(codes <= 6, 1, -1))
        own = (colour[:, :, None] * colour[:, None, :]) == 1
        return reach & ~own, reach & own

    def forward(self, boards, moves):
        relations = []
        for half in (0, 1):
            for graph in self.position(boards[:, half]):
                relations += [graph, graph.transpose(1, 2)]
        n = len(moves)
        row = torch.arange(n, device=moves.device)[:, None]
        for first in (0, 2):  # solver moves, then the opponent's replies
            plies = [2 * p for p in range(first // 2, 8, 2)]
            graph = torch.zeros(n, 65, 65, device=moves.device, dtype=torch.bool)
            graph[row, moves[:, plies].long(), moves[:, [p + 1 for p in plies]].long()] = True
            graph = graph[:, :64, :64]
            relations += [graph, graph.transpose(1, 2)]
        stack = torch.stack(relations, dim=1).float()
        return stack / stack.sum(-1, keepdim=True).clamp(min=1)


class Layer(nn.Module):
    def __init__(self, width, part, dropout):
        super().__init__()
        self.send = nn.Linear(width, RELATIONS * part, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * width + RELATIONS * part, 2 * width),
                                    nn.GELU(), nn.Linear(2 * width, width),
                                    nn.Dropout(dropout))  # last, so saved weights still load
        self.norm = nn.LayerNorm(width)
        self.part = part

    def forward(self, h, links):
        n = len(h)
        sent = self.send(h).reshape(n, 64, RELATIONS, self.part).transpose(1, 2)
        got = (links.to(sent.dtype) @ sent).transpose(1, 2).reshape(n, 64, -1)
        board = h.mean(1, keepdim=True).expand(-1, 64, -1)
        return self.norm(h + self.update(torch.cat([h, got, board], dim=-1)))


class GraphNet(nn.Module):
    def __init__(self, features, width=96, layers=6, part=16, dropout=0.0):
        super().__init__()
        self.links = Links()
        self.enter = nn.Linear(12 + 12 + 16 + 16, width)
        self.layers = nn.ModuleList([Layer(width, part, dropout) for _ in range(layers)])
        self.small = nn.Linear(width, 24)
        self.side = nn.Sequential(nn.Linear(features, 256), nn.BatchNorm1d(256), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * width + 16 * 24 + 256, 512), nn.BatchNorm1d(512),
                                  nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 1))
        square = torch.arange(64)
        place = torch.cat([nn.functional.one_hot(square % 8, 8),
                           nn.functional.one_hot(square // 8, 8)], dim=1).float()
        self.register_buffer("place", place, persistent=False)

    def forward(self, features, boards, moves):
        n = len(boards)
        pieces = nn.functional.one_hot(boards.long(), 13)[..., 1:].float()
        marks = nn.functional.one_hot(moves.long(), 65)[..., :64].float()
        nodes = torch.cat([pieces[:, 0], pieces[:, 1], marks.transpose(1, 2),
                           self.place.expand(n, -1, -1)], dim=-1)
        h = self.enter(nodes)
        links = self.links(boards, moves)
        for layer in self.layers:
            h = layer(h, links)
        # The squares of each solution move, in order (zeros where there is no move).
        at_moves = marks @ self.small(h).to(marks.dtype)
        read = [h.mean(1), h.amax(1), at_moves.flatten(1), self.side(features)]
        return self.head(torch.cat(read, dim=1))


def check():
    """The links computed on the fly must match what python-chess says."""
    links = Links()
    boards = np.load(CACHE / "boards.npy", mmap_mode="r")
    rows = np.random.default_rng(0).choice(len(boards), 500, replace=False)
    wrong = 0
    for half in (0, 1):
        codes = np.array(boards[rows, half])
        attacks, defends = links.position(torch.from_numpy(codes))
        for i, row in enumerate(codes):
            board = chess.Board(None)
            for square, code in enumerate(row):
                if code:
                    board.set_piece_at(square, chess.Piece((int(code) - 1) % 6 + 1, int(code) <= 6))
            truth = np.zeros((2, 64, 64), bool)
            for square, piece in board.piece_map().items():
                for target in board.attacks(square):
                    other = board.piece_at(target)
                    truth[int(bool(other) and other.color == piece.color), square, target] = True
            wrong += int((attacks[i].numpy() != truth[0]).any())
            wrong += int((defends[i].numpy() != truth[1]).any())
    print(f"checked 1,000 positions, mismatches: {wrong}")
    assert wrong == 0


def main():
    smoke = "smoke" in sys.argv[1:]
    dropout = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("dropout=")), 0.0)
    passes = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("passes=")), 24)
    seed = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("seed=")), 1)
    everything = "all" in sys.argv[1:]
    name = ("gnn" + ("_all" if everything else "") + (f"_p{passes}" if passes != 24 else "")
            + (f"_drop{dropout}" if dropout else "")
            + (f"_seed{seed}" if seed != 1 else ""))  # keeps runs apart
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    codes, moves = np.load(CACHE / "boards.npy"), np.load(CACHE / "moves.npy")
    data = Data()
    if everything:  # as in board_more.py: lower weight for unreliable ratings
        extra = prepare((CACHE / "names.txt").read_text().split("\n"), False)
        start, more = len(data.y), len(extra["y"])
        data.x = torch.cat([data.x] + [encode(extra["x"][i:i + 200_000], data.code)
                                       for i in range(0, more, 200_000)])
        data.y = np.concatenate([data.y, extra["y"]])
        data.weight = torch.from_numpy(
            np.concatenate([np.ones(start, np.float32), extra["weight"]]))
        data.train = np.concatenate([data.train, np.arange(start, start + more)])
        codes = np.concatenate([codes, extra["boards"]])
        moves = np.concatenate([moves, extra["moves"]])
        del extra
    if smoke:
        data.train = data.train[-40_000:]
    print(f"training puzzles: {len(data.train):,}", flush=True)
    arrays = torch.from_numpy(codes), torch.from_numpy(moves)
    torch.manual_seed(seed)  # before the network exists, so the start weights change too
    model = GraphNet(data.x.shape[1], dropout=dropout)
    print(f"weights: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    valid, test = fit(data, model, 1 if smoke else passes, seed, batch=1024, board_arrays=arrays,
                      label=name, save=None if smoke else ROOT / "results" / f"{name}.pt",
                      checkpoint=None if smoke else ROOT / "results" / f"{name}.ckpt")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    if smoke:
        return
    np.save(PREDS / f"{name}_valid.npy", valid)
    np.save(PREDS / f"{name}_test.npy", test)
    y_valid, y_test = data.y[data.valid], data.y[data.test]

    def row(name, pred_valid, pred_test):
        error = np.abs(y_test - pred_test)
        return {"model": name, "valid_filtered": np.abs(y_valid - pred_valid).mean(),
                "test_all": error.mean(), "test_filtered": error[data.good].mean()}

    rows = [row("graph network", valid, test)]
    # Does it add anything to the previous best combination?
    old = {"board_more": 0.40, "board": 0.25, "seeds": 0.20, "trees_big": 0.15}
    best_valid = sum(w * np.load(PREDS / f"{n}_valid.npy") for n, w in old.items())
    best_test = sum(w * np.load(PREDS / f"{n}_test.npy") for n, w in old.items())
    share = min(np.linspace(0, 1, 21),
                key=lambda s: np.abs(y_valid - ((1 - s) * best_valid + s * valid)).mean())
    rows.append(row(f"previous best + graph network ({share:.0%} graph)",
                    (1 - share) * best_valid + share * valid,
                    (1 - share) * best_test + share * test))
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"{name}.csv", index=False)
    os.sync()
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    check() if "check" in sys.argv[1:] else main()
