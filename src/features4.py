"""A large feature set: the earlier groups plus many new ones.

Groups (column prefix):
  later_   the 2nd, 3rd and last solver moves, and totals over the line
  swap_    captures judged by playing out the exchange on that square
  pos_     material, mobility, pawns, king shelter, piece placement
  search_  very small look-ahead (mate threats). Close to engine work, so it is
           kept separate and can be dropped for a "no search" claim.

Run:  .venv/bin/python -I src/features4.py sample   (quick test, 2,000 puzzles)
      .venv/bin/python -I src/features4.py          (full experiment)
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features2 import TEST, TRAIN, VALID, extra, loose  # noqa: E402
from features3 import motifs  # noqa: E402
from pilot import (DATA, MAX_DEVIATION, MIN_PLAYS, SEED, VALUE,  # noqa: E402
                   features, material, mirror_move)

US, THEM = chess.WHITE, chess.BLACK
TYPES = {"pawn": chess.PAWN, "knight": chess.KNIGHT, "bishop": chess.BISHOP,
         "rook": chess.ROOK, "queen": chess.QUEEN, "king": chess.KING}
CENTRE = chess.SquareSet(chess.BB_CENTER)


def captured_value(board, move):
    if board.is_en_passant(move):
        return 1
    victim = board.piece_type_at(move.to_square)
    return VALUE[victim] if victim else 0


def best_reply_on(board, square):
    """What the side to move can win by continuing the exchange on `square`."""
    captures = [m for m in board.legal_moves if m.to_square == square]
    if not captures:
        return 0
    move = min(captures, key=lambda m: VALUE[board.piece_type_at(m.from_square)] or 100)
    return max(0, swap(board, move))


def swap(board, move):
    """Material won by `move` once all recaptures on its square are played out."""
    gain = captured_value(board, move)
    if move.promotion:
        gain += VALUE[move.promotion] - 1
    board.push(move)
    gain -= best_reply_on(board, move.to_square)
    board.pop()
    return gain


def mates_in_one(board):
    """Number of moves that give immediate mate."""
    total = 0
    for move in board.legal_moves:
        if board.gives_check(move):
            board.push(move)
            total += board.is_checkmate()
            board.pop()
    return total


def move_facts(board, move):
    """Description of one solver move, from the position before it."""
    piece = board.piece_type_at(move.from_square)
    check, capture = board.gives_check(move), board.is_capture(move)
    moves = list(board.legal_moves)
    return {
        "piece": piece,
        "check": int(check),
        "capture": int(capture),
        "quiet": int(not (check or capture or move.promotion)),
        "swap": swap(board, move),
        "attacked": int(board.is_attacked_by(THEM, move.to_square)),
        "dx": abs(chess.square_file(move.to_square) - chess.square_file(move.from_square)),
        "dy": chess.square_rank(move.to_square) - chess.square_rank(move.from_square),
        "distance": chess.square_distance(move.from_square, move.to_square),
        "legal": len(moves),
        "other_checks": sum(m != move and board.gives_check(m) for m in moves),
        "other_captures": sum(m != move and board.is_capture(m) for m in moves),
    }


def later(board, line):
    """board: position before the first solver move; line: solver move, reply, ..."""
    board = board.copy(stack=False)
    mine, replies, legal_after = [], [], []
    for i, move in enumerate(line):
        if i % 2 == 0:
            mine.append(move_facts(board, move))
        else:
            replies.append({"capture": board.is_capture(move), "check": board.gives_check(move),
                            "king": board.piece_type_at(move.from_square) == chess.KING})
            legal_after.append(board.legal_moves.count())
        board.push(move)

    f = {}
    empty = dict.fromkeys(mine[0], -10)
    for name, facts in (("m2", mine[1] if len(mine) > 1 else empty),
                        ("m3", mine[2] if len(mine) > 2 else empty),
                        ("last", mine[-1])):
        f.update({f"later_{name}_{k}": v for k, v in facts.items()})
    f.update({
        "later_backward_moves": sum(m["dy"] < 0 for m in mine),
        "later_sacrifices": sum(m["swap"] < 0 for m in mine),
        "later_pieces_used": len({m["piece"] for m in mine}),
        "later_total_distance": sum(m["distance"] for m in mine),
        "later_min_swap": min(m["swap"] for m in mine),
        "later_max_legal": max(m["legal"] for m in mine),
        "later_forced_replies": sum(n == 1 for n in legal_after),
        "later_min_replies": min(legal_after, default=-1),
        "later_max_replies": max(legal_after, default=-1),
        "later_reply_captures": sum(r["capture"] for r in replies),
        "later_reply_checks": sum(r["check"] for r in replies),
        "later_reply_king_moves": sum(r["king"] for r in replies),
    })
    return f


def exchanges(board, key):
    captures = {m: swap(board, m) for m in board.legal_moves if board.is_capture(m)}
    checks = {m: swap(board, m) for m in board.legal_moves if board.gives_check(m)}
    mine = swap(board, key)
    others = [v for m, v in captures.items() if m != key]
    return {
        "swap_key": mine,
        "swap_winning_captures": sum(v > 0 for v in captures.values()),
        "swap_losing_captures": sum(v < 0 for v in captures.values()),
        "swap_even_captures": sum(v == 0 for v in captures.values()),
        "swap_best_other": max(others, default=-10),
        "swap_better_than_key": sum(v > mine for v in others),
        "swap_safe_checks": sum(v >= 0 for v in checks.values()),
        "swap_losing_checks": sum(v < 0 for v in checks.values()),
    }


def position(board, prev_from, prev_to):
    f = {}
    for color, side in ((US, "own"), (THEM, "enemy")):
        squares = {name: board.pieces(t, color) for name, t in TYPES.items()}
        king = board.king(color)
        pawns = squares["pawn"]
        files = [chess.square_file(s) for s in pawns]
        enemy_pawns = board.pieces(chess.PAWN, not color)
        step = 1 if color == US else -1
        passed = advanced = 0
        for s in pawns:
            file, rank = chess.square_file(s), chess.square_rank(s)
            ahead = any(abs(chess.square_file(e) - file) <= 1
                        and (chess.square_rank(e) - rank) * step > 0 for e in enemy_pawns)
            passed += not ahead
            advanced = max(advanced, rank if color == US else 7 - rank)
        pieces = [s for name, group in squares.items() if name not in ("pawn", "king") for s in group]
        f.update({
            f"pos_{side}_material": material(board, color),
            f"pos_{side}_pieces": len(pieces),
            f"pos_{side}_bishop_pair": int(len(squares["bishop"]) >= 2),
            f"pos_{side}_passed": passed,
            f"pos_{side}_doubled": len(files) - len(set(files)),
            f"pos_{side}_isolated": sum(x - 1 not in files and x + 1 not in files for x in files),
            f"pos_{side}_advanced_pawn": advanced,
            f"pos_{side}_king_file": chess.square_file(king),
            f"pos_{side}_king_rank": chess.square_rank(king) if color == US else 7 - chess.square_rank(king),
            f"pos_{side}_king_shield": sum(chess.square_distance(king, s) == 1 for s in pawns),
            f"pos_{side}_king_attackers": len(board.attackers(not color, king)),
            f"pos_{side}_castle": int(board.has_castling_rights(color)),
            f"pos_{side}_near_enemy_king": sum(
                chess.square_distance(s, board.king(not color)) <= 2 for s in pieces),
            f"pos_{side}_centre": sum(board.is_attacked_by(color, s) for s in CENTRE),
            f"pos_{side}_attacked_pieces": sum(board.is_attacked_by(not color, s) for s in pieces),
        })
        for name, group in squares.items():
            f[f"pos_{side}_{name}_mobility"] = sum(len(board.attacks(s)) for s in group)
        hanging = loose(board, color)
        for name in ("pawn", "knight", "bishop", "rook", "queen"):
            f[f"pos_{side}_loose_{name}"] = sum(p.piece_type == TYPES[name] for p in hanging)
    f.update({
        "pos_move_number": board.fullmove_number,
        "pos_prev_piece": board.piece_type_at(prev_to),
        "pos_prev_distance": chess.square_distance(prev_from, prev_to),
    })
    return f


def search(board, key):
    f = {"search_mates_now": mates_in_one(board)}
    # What would the opponent do if the solver simply passed?
    if board.is_check():
        f["search_enemy_mate_threat"] = f["search_enemy_best_capture"] = -1
    else:
        board.push(chess.Move.null())
        f["search_enemy_mate_threat"] = mates_in_one(board)
        f["search_enemy_best_capture"] = max(
            (swap(board, m) for m in board.legal_moves if board.is_capture(m)), default=0)
        board.pop()
    board.push(key)
    if board.is_check() or board.is_game_over():
        f["search_key_mate_threat"] = f["search_key_threat_value"] = -1
    else:
        board.push(chess.Move.null())
        f["search_key_mate_threat"] = mates_in_one(board)
        f["search_key_threat_value"] = max(
            (swap(board, m) for m in board.legal_moves if board.is_capture(m)), default=0)
        board.pop()
    board.pop()
    return f


def new_features(fen, moves):
    board = chess.Board(fen)
    line = [chess.Move.from_uci(u) for u in moves.split()]
    if board.turn == chess.WHITE:  # mirror so the solver is always White
        board = board.mirror()
        line = [mirror_move(m) for m in line]
    board.push(line[0])
    return {**later(board, line[1:]), **exchanges(board, line[1]),
            **position(board, line[0].from_square, line[0].to_square), **search(board, line[1])}


def all_features(args):
    old = {**features(*args), **extra(*args)}
    return old, {**motifs(*args), **new_features(*args)}


def main(sample):
    df = pd.read_csv(DATA, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                    "NbPlays", "GameUrl"])
    df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
    game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
    bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
    if sample:
        df = df[bucket < 7].sample(2000, random_state=SEED)
    else:
        df = pd.concat([df[bucket < 7].sample(TRAIN, random_state=SEED),
                        df[bucket == 7].sample(VALID, random_state=SEED),
                        df[bucket == 8].sample(TEST, random_state=SEED)])
    df = df.reset_index(drop=True)

    start = time.time()
    with ProcessPoolExecutor(max_workers=12) as pool:
        pairs = list(pool.map(all_features, zip(df.FEN, df.Moves), chunksize=500))
    old = pd.DataFrame([a for a, _ in pairs])
    old["solver_moves"] = df.Moves.str.split().str.len() // 2
    new = pd.DataFrame([b for _, b in pairs])
    x_all = pd.concat([old, new], axis=1).astype(np.float32)
    print(f"{old.shape[1]} old + {new.shape[1]} new = {x_all.shape[1]} features; "
          f"{len(df):,} puzzles in {time.time() - start:.0f}s", flush=True)
    if sample:
        constant = [c for c in x_all if x_all[c].nunique() == 1]
        print("columns with one value in this sample:", constant)
        print("missing values:", int(x_all.isna().sum().sum()))
        return

    y = df.Rating.to_numpy(float)
    train, valid = np.arange(TRAIN), np.arange(TRAIN, TRAIN + VALID)
    test = np.arange(TRAIN + VALID, len(df))
    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "verbosity": -1}
    sets = {"all": x_all}  # the 66-feature result is already in features2.csv
    rows = []
    for name, x in sets.items():
        data = lgb.Dataset(x.iloc[train], y[train])
        model = lgb.train(params, data, num_boost_round=10_000,
                          valid_sets=[lgb.Dataset(x.iloc[valid], y[valid], reference=data)],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(1000)])
        row = {"model": name, "features": x.shape[1]}
        for split, idx in (("valid", valid), ("test", test)):
            row[f"{split}_MAE"] = np.abs(y[idx] - model.predict(x.iloc[idx])).mean()
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "features4.csv", index=False)
    gain = pd.Series(model.feature_importance("gain"), index=x.columns).sort_values(ascending=False)
    gain.to_csv(ROOT / "results" / "features4_importance.csv", header=["gain"])
    print("\ntop 20 features:\n", gain.head(20).round(0).to_string())


if __name__ == "__main__":
    main("sample" in sys.argv[1:])
