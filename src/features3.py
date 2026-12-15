"""Our own tactic detectors, computed from the position and solution. No Lichess tags.

Compares 36 base features against base + detectors on the same split.
Run:  .venv/bin/python -I src/features3.py          (experiment)
      .venv/bin/python -I src/features3.py check    (hand-made test positions)
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features2 import TEST, TRAIN, VALID  # noqa: E402
from pilot import (DATA, MAX_DEVIATION, MIN_PLAYS, SEED, VALUE,  # noqa: E402
                   features, mirror_move)

US, THEM = chess.WHITE, chess.BLACK
NAMES = ["fork", "pin", "skewer", "discovered_attack", "discovered_check", "double_check",
         "remove_defender", "deflection", "back_rank_mate", "smothered_mate"]
ROOK_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
BISHOP_DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
DIRS = {chess.ROOK: ROOK_DIRS, chess.BISHOP: BISHOP_DIRS, chess.QUEEN: ROOK_DIRS + BISHOP_DIRS}


def worth(piece):
    return 100 if piece.piece_type == chess.KING else VALUE[piece.piece_type]


def is_target(board, square, attacker_value):
    """An enemy piece worth attacking: the king, a bigger piece, or an undefended one."""
    piece = board.piece_at(square)
    return (piece is not None and piece.color == THEM and piece.piece_type != chess.PAWN
            and (worth(piece) > attacker_value or not board.is_attacked_by(THEM, square)))


def line_pieces(board, square, direction):
    """The first two pieces met when looking from `square` in one direction."""
    f, r = chess.square_file(square), chess.square_rank(square)
    found = []
    while len(found) < 2:
        f, r = f + direction[0], r + direction[1]
        if not (0 <= f < 8 and 0 <= r < 8):
            break
        piece = board.piece_at(chess.square(f, r))
        if piece:
            found.append(piece)
    return found


def pin_and_skewer(board, square):
    pin = skewer = False
    for direction in DIRS.get(board.piece_type_at(square), []):
        hit = line_pieces(board, square, direction)
        if len(hit) == 2 and all(p.color == THEM for p in hit):
            front, back = hit
            pin |= worth(back) > worth(front)
            skewer |= worth(front) > worth(back) and worth(back) >= 3
    return pin, skewer


def discovered(before, after, move):
    """A solver piece that did not move now attacks a new target through the vacated square."""
    for square, piece in after.piece_map().items():
        if piece.color != US or square == move.to_square or piece.piece_type not in DIRS:
            continue
        new = after.attacks(square) - before.attacks(square)
        if any(is_target(after, s, worth(piece))
               and move.from_square in chess.SquareSet(chess.between(square, s)) for s in new):
            return True
    return False


def motifs(fen, moves):
    board = chess.Board(fen)
    line = [chess.Move.from_uci(u) for u in moves.split()]
    if board.turn == chess.WHITE:  # mirror so the solver is always White
        board = board.mirror()
        line = [mirror_move(m) for m in line]
    board.push(line[0])

    count = dict.fromkeys(NAMES, 0)
    first = dict.fromkeys(NAMES, 0)  # present on the very first solver move
    captured_guards = set()  # squares that a captured enemy piece was defending
    lured = set()  # squares an enemy piece stopped defending by moving away

    def found(name, i):
        count[name] += 1
        if i == 1:
            first[name] = 1

    for i in range(1, len(line)):
        move, before = line[i], board.copy(stack=False)
        if i % 2 == 0:  # opponent's reply
            guarded = before.attacks(move.from_square)
            board.push(move)
            lured = set(guarded - board.attacks(move.to_square))
            continue

        if board.is_capture(move):
            if move.to_square in captured_guards:
                found("remove_defender", i)
            if move.to_square in lured:
                found("deflection", i)
            if board.color_at(move.to_square) == THEM:
                captured_guards |= {s for s in board.attacks(move.to_square)
                                    if board.color_at(s) == THEM}
        board.push(move)

        mover = board.piece_at(move.to_square)
        targets = sum(is_target(board, s, worth(mover)) for s in board.attacks(move.to_square))
        if targets >= 2:
            found("fork", i)
        pin, skewer = pin_and_skewer(board, move.to_square)
        if pin:
            found("pin", i)
        if skewer:
            found("skewer", i)
        if discovered(before, board, move):
            found("discovered_attack", i)
        checkers = board.checkers()
        if checkers and move.to_square not in checkers:
            found("discovered_check", i)
        if len(checkers) >= 2:
            found("double_check", i)

    if board.is_checkmate() and board.turn == THEM:
        king = board.king(THEM)
        around = chess.SquareSet(chess.BB_KING_ATTACKS[king])
        checker = [board.piece_at(s) for s in board.checkers()]
        ahead = [s for s in around if chess.square_rank(s) == 6]
        if (chess.square_rank(king) == 7
                and any(p.piece_type in (chess.ROOK, chess.QUEEN) for p in checker)
                and any(chess.square_rank(s) == 7 for s in board.checkers())
                and all(board.color_at(s) == THEM for s in ahead)):
            count["back_rank_mate"] = 1
        if (len(checker) == 1 and checker[0].piece_type == chess.KNIGHT
                and all(board.color_at(s) == THEM for s in around)):
            count["smothered_mate"] = 1

    return {**{f"n_{k}": v for k, v in count.items()}, **{f"first_{k}": v for k, v in first.items()}}


def check():
    """Each position: opponent (Black) to move first, then White's solution."""
    cases = {
        "fork": ("r3k3/7p/8/3N4/8/8/8/4K3 b - - 0 1", "h7h6 d5c7"),
        "pin": ("4k3/7p/2n5/8/8/8/8/4KB2 b - - 0 1", "h7h6 f1b5"),
        "skewer": ("7r/7p/4k3/8/8/8/8/R3K3 b - - 0 1", "e6e8 a1a8"),
        "discovered_check": ("4k3/7p/8/8/8/8/4B3/4RK2 b - - 0 1", "h7h6 e2a6"),
        "back_rank_mate": ("6k1/5ppp/8/8/8/p7/8/3RK3 b - - 0 1", "a3a2 d1d8"),
        "smothered_mate": ("6rk/6pp/8/6N1/8/8/p7/6K1 b - - 0 1", "a2a1q g5f7"),
    }
    failed = 0
    for name, (fen, moves) in cases.items():
        got = [k[2:] for k, v in motifs(fen, moves).items() if k.startswith("n_") and v]
        ok = name in got
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:17s} detected: {got}")
    sys.exit(1 if failed else 0)


def both(args):
    return features(*args), motifs(*args)


def main():
    df = pd.read_csv(DATA, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                    "NbPlays", "GameUrl"])
    df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
    game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
    bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
    df = pd.concat([df[bucket < 7].sample(TRAIN, random_state=SEED),
                    df[bucket == 7].sample(VALID, random_state=SEED),
                    df[bucket == 8].sample(TEST, random_state=SEED)]).reset_index(drop=True)
    train, valid = np.arange(TRAIN), np.arange(TRAIN, TRAIN + VALID)
    test = np.arange(TRAIN + VALID, len(df))

    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(both, zip(df.FEN, df.Moves), chunksize=1000))
    base = pd.DataFrame([a for a, _ in pairs])
    base["solver_moves"] = df.Moves.str.split().str.len() // 2
    ours = pd.DataFrame([b for _, b in pairs])
    y = df.Rating.to_numpy(float)

    share = (ours[[f"n_{n}" for n in NAMES]] > 0).mean()
    print("share of puzzles where each tactic was detected:\n", share.round(3).to_string(), flush=True)

    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}
    rows = []
    for name, x in (("base", base), ("base + our tactics", pd.concat([base, ours], axis=1))):
        data = lgb.Dataset(x.iloc[train], y[train])
        model = lgb.train(params, data, num_boost_round=10_000,
                          valid_sets=[lgb.Dataset(x.iloc[valid], y[valid], reference=data)],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(1000)])
        error = y[test] - model.predict(x.iloc[test])
        rows.append({"model": name, "features": x.shape[1], "MAE": np.abs(error).mean(),
                     "RMSE": np.sqrt((error ** 2).mean())})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "features3.csv", index=False)


if __name__ == "__main__":
    check() if "check" in sys.argv[1:] else main()
