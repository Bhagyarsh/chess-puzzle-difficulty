"""Extra features: available captures, loose pieces, tempting alternatives, king safety.

Trains with and without them on the same puzzles and split (no theme tags).
Run:  .venv/bin/python -I src/features2.py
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
from pilot import (DATA, MAX_DEVIATION, MIN_PLAYS, SEED, VALUE,  # noqa: E402
                   features, mirror_move)

TRAIN, VALID, TEST = 400_000, 50_000, 100_000
KINDS = {"pawn": (chess.PAWN,), "minor": (chess.KNIGHT, chess.BISHOP),
         "rook": (chess.ROOK,), "queen": (chess.QUEEN,)}


def loose(board, color):
    """Pieces of `color` that are attacked by the other side and not defended."""
    return [p for sq, p in board.piece_map().items()
            if p.color == color and p.piece_type != chess.KING
            and board.is_attacked_by(not color, sq) and not board.is_attacked_by(color, sq)]


def extra(fen, moves):
    board = chess.Board(fen)
    line = [chess.Move.from_uci(u) for u in moves.split()]
    if board.turn == chess.WHITE:  # mirror so the solver is always White
        board = board.mirror()
        line = [mirror_move(m) for m in line]
    board.push(line[0])
    key = line[1]
    us, them = chess.WHITE, chess.BLACK
    f = {}

    captures = [(m, chess.PAWN if board.is_en_passant(m) else board.piece_type_at(m.to_square))
                for m in board.legal_moves if board.is_capture(m)]
    for name, types in KINDS.items():
        f[f"can_capture_{name}"] = sum(v in types for _, v in captures)
        for color, side in ((us, "own"), (them, "enemy")):
            f[f"{side}_{name}s"] = sum(len(board.pieces(t, color)) for t in types)

    for color, side in ((us, "own"), (them, "enemy")):
        pieces = loose(board, color)
        f[f"{side}_loose"] = len(pieces)
        f[f"{side}_loose_minor"] = sum(p.piece_type in KINDS["minor"] for p in pieces)
        f[f"{side}_loose_value"] = sum(VALUE[p.piece_type] for p in pieces)
        king = board.king(color)
        zone = chess.SquareSet(chess.BB_KING_ATTACKS[king])
        f[f"{side}_king_zone_attacked"] = sum(board.is_attacked_by(not color, s) for s in zone)
        f[f"{side}_king_escapes"] = sum(
            board.color_at(s) != color and not board.is_attacked_by(not color, s) for s in zone)

    # Moves that look attractive but are not the answer.
    def gain(m, victim):
        risk = VALUE[board.piece_type_at(m.from_square)] if board.is_attacked_by(them, m.to_square) else 0
        return VALUE[victim] - risk

    key_victim = board.piece_type_at(key.to_square)
    key_gain = gain(key, key_victim) if key_victim else 0
    others = [gain(m, v) for m, v in captures if m != key]
    f["other_good_captures"] = sum(g > 0 for g in others)
    f["best_other_capture"] = max(others, default=-10)
    f["better_capture_than_key"] = sum(g > key_gain for g in others)
    f["other_safe_checks"] = sum(
        m != key and board.gives_check(m) and not board.is_attacked_by(them, m.to_square)
        for m in board.legal_moves)

    # What the correct move does.
    mover = VALUE[board.piece_type_at(key.from_square)]
    f["key_trade"] = (VALUE[key_victim] if key_victim else 0) - mover
    board.push(key)
    hit = [board.piece_at(s) for s in board.attacks(key.to_square) if board.color_at(s) == them]
    f["key_attacks"] = len(hit)
    f["key_attacks_bigger"] = sum(
        p.piece_type == chess.KING or VALUE[p.piece_type] > mover for p in hit)
    f["key_leaves_loose"] = len(loose(board, us))
    return f


def both(args):
    return features(*args), extra(*args)


def main():
    df = pd.read_csv(DATA, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                    "NbPlays", "GameUrl"])
    df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
    game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
    bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
    parts = [df[bucket < 7].sample(TRAIN, random_state=SEED),
             df[bucket == 7].sample(VALID, random_state=SEED),
             df[bucket == 8].sample(TEST, random_state=SEED)]
    df = pd.concat(parts).reset_index(drop=True)
    train = np.arange(TRAIN)
    valid = np.arange(TRAIN, TRAIN + VALID)
    test = np.arange(TRAIN + VALID, len(df))

    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(both, zip(df.FEN, df.Moves), chunksize=1000))
    old = pd.DataFrame([a for a, _ in pairs])
    old["solver_moves"] = df.Moves.str.split().str.len() // 2
    new = pd.DataFrame([b for _, b in pairs])
    y = df.Rating.to_numpy(float)
    print(f"features: {old.shape[1]} old + {new.shape[1]} new", flush=True)

    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}
    rows = []
    for name, x in (("old features", old), ("old + new features", pd.concat([old, new], axis=1))):
        data = lgb.Dataset(x.iloc[train], y[train])
        model = lgb.train(params, data, num_boost_round=10_000,
                          valid_sets=[lgb.Dataset(x.iloc[valid], y[valid], reference=data)],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(1000)])
        error = y[test] - model.predict(x.iloc[test])
        rows.append({"model": name, "inputs": x.shape[1], "trees": model.best_iteration,
                     "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean())})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "features2.csv", index=False)
    gain = pd.Series(model.feature_importance("gain"), index=x.columns).sort_values(ascending=False)
    print("\nmost useful new features (rank among all inputs):")
    for name in [n for n in gain.index if n in new.columns][:10]:
        print(f"  {name}: {gain.index.get_loc(name) + 1}")


if __name__ == "__main__":
    main()
