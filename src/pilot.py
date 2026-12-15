"""Pilot: predict Lichess puzzle rating from length, themes and board/move features.

Run from the project root:  .venv/bin/python -I src/pilot.py
"""

from pathlib import Path

import chess
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "lichess_db_puzzle.csv.zst"
OUT = ROOT / "results"

SEED = 42
SAMPLE = 100_000
MAX_DEVIATION = 90  # keep only puzzles whose rating has settled
MIN_PLAYS = 100
FOCUS = ["fork", "pin", "skewer", "discoveredAttack", "deflection", "sacrifice",
         "quietMove", "hangingPiece", "backRankMate", "zugzwang"]
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 0}


def material(board, color):
    return sum(VALUE[p.piece_type] for p in board.piece_map().values() if p.color == color)


def mirror_move(m):
    return chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square),
                      m.promotion)


def features(fen, moves):
    """Features of one puzzle. The first listed move is the opponent's."""
    board = chess.Board(fen)
    line = [chess.Move.from_uci(u) for u in moves.split()]
    black = board.turn == chess.WHITE  # solver is the other colour
    if black:  # mirror so the solver is always White; files are unchanged
        board = board.mirror()
        line = [mirror_move(m) for m in line]

    prev = line[0]
    prev_capture = board.is_capture(prev)
    board.push(prev)

    key = line[1]
    piece = board.piece_type_at(key.from_square)
    victim = board.piece_type_at(key.to_square)
    ff, fr = chess.square_file(key.from_square), chess.square_rank(key.from_square)
    tf, tr = chess.square_file(key.to_square), chess.square_rank(key.to_square)
    king = board.king(chess.BLACK)
    screen = -1 if black else 1  # Black sees the board rotated 180 degrees
    start_balance = material(board, chess.WHITE) - material(board, chess.BLACK)

    f = {
        "solver_black": int(black),
        "piece": piece,
        "victim": victim or 0,
        "from_file": ff, "from_rank": fr, "to_file": tf, "to_rank": tr,
        "dx_kingside": tf - ff,            # positive: towards the h-file
        "dx_screen": (tf - ff) * screen,   # positive: to the solver's right
        "dy_forward": tr - fr,
        "distance": chess.square_distance(key.from_square, key.to_square),
        "dist_to_king_before": chess.square_distance(key.from_square, king),
        "dist_to_king_after": chess.square_distance(key.to_square, king),
        "enemy_king_file": chess.square_file(king),
        "key_check": int(board.gives_check(key)),
        "key_capture": int(board.is_capture(key)),
        "key_promotion": key.promotion or 0,
        "key_recapture": int(prev_capture and key.to_square == prev.to_square),
        "key_to_attacked": int(board.is_attacked_by(chess.BLACK, key.to_square)),
        "key_to_defenders": len(board.attackers(chess.WHITE, key.to_square)),
        "key_piece_was_attacked": int(board.is_attacked_by(chess.BLACK, key.from_square)),
        "prev_capture": int(prev_capture),
        "prev_check": int(board.is_check()),
        "legal_moves": board.legal_moves.count(),
        "legal_checks": sum(board.gives_check(m) for m in board.legal_moves),
        "legal_captures": sum(board.is_capture(m) for m in board.legal_moves),
        "pieces": len(board.piece_map()),
        "balance": start_balance,
    }

    checks = captures = quiet = 0
    replies = []
    low = 0
    for i, move in enumerate(line[1:]):
        if i % 2 == 0:  # solver's move
            check, capture = board.gives_check(move), board.is_capture(move)
            checks += check
            captures += capture
            quiet += not (check or capture or move.promotion)
        else:
            replies.append(board.legal_moves.count())
        board.push(move)
        low = min(low, material(board, chess.WHITE) - material(board, chess.BLACK) - start_balance)

    f.update({
        "line_checks": checks, "line_captures": captures, "line_quiet": quiet,
        "mean_replies": float(np.mean(replies)) if replies else -1.0,
        "material_gain": material(board, chess.WHITE) - material(board, chess.BLACK) - start_balance,
        "material_low": low,
        "ends_in_mate": int(board.is_checkmate()),
    })
    return f


def load():
    df = pd.read_csv(DATA, usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                    "NbPlays", "Themes", "GameUrl"])
    total = len(df)
    df = df[(df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)]
    print(f"puzzles: {total:,} total, {len(df):,} after quality filter")
    counts = df.Themes.str.split().explode().value_counts()
    counts.rename_axis("theme").rename("puzzles").to_csv(OUT / "theme_counts.csv")
    return df.sample(min(SAMPLE, len(df)), random_state=SEED).reset_index(drop=True)


def fit(x, y, train, valid):
    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "seed": SEED, "deterministic": True, "verbosity": -1}
    return lgb.train(params, lgb.Dataset(x[train], y[train]), num_boost_round=5000,
                     valid_sets=[lgb.Dataset(x[valid], y[valid])],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def main():
    OUT.mkdir(exist_ok=True)
    df = load()

    board = pd.DataFrame([features(f, m) for f, m in zip(df.FEN, df.Moves)])
    length = pd.DataFrame({"solver_moves": df.Moves.str.split().str.len() // 2})
    tags = df.Themes.str.get_dummies(sep=" ").add_prefix("theme_")
    y = df.Rating.to_numpy(float)

    # Split by source game so that one game never appears on both sides.
    game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
    bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
    train, valid, test = bucket < 7, bucket == 7, bucket >= 8
    print(f"train {train.sum():,}  valid {valid.sum():,}  test {test.sum():,}")

    sets = {
        "length": length,
        "length+themes": pd.concat([length, tags], axis=1),
        "length+board": pd.concat([length, board], axis=1),
        "length+themes+board": pd.concat([length, tags, board], axis=1),
    }
    errors = {"mean rating": np.abs(y[test] - y[train].mean())}
    squared = {"mean rating": (y[test] - y[train].mean()) ** 2}
    models = {}
    for name, x in sets.items():
        models[name] = fit(x, y, train, valid)
        pred = models[name].predict(x[test])
        errors[name] = np.abs(y[test] - pred)
        squared[name] = (y[test] - pred) ** 2

    table = pd.DataFrame({"MAE": {k: v.mean() for k, v in errors.items()},
                          "RMSE": {k: np.sqrt(v.mean()) for k, v in squared.items()}})
    table.to_csv(OUT / "models.csv", index_label="model")
    print("\n", table.round(1).to_string())

    rng = np.random.default_rng(SEED)
    diff = errors["length+themes"] - errors["length+themes+board"]
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nboard features lower MAE by {diff.mean():.1f} points (95% CI {lo:.1f} to {hi:.1f})")

    # Per theme: one general model against a model trained only on that theme.
    x = sets["length+themes+board"]
    general = models["length+themes+board"]
    rows, importance = [], {}
    for theme in FOCUS:
        has = tags.get(f"theme_{theme}", pd.Series(0, index=df.index)).to_numpy(bool)
        tr, va, te = train & has, valid & has, test & has
        if tr.sum() < 500 or va.sum() < 50 or te.sum() < 100:
            print(f"skipping {theme}: too few puzzles")
            continue
        own = fit(x, y, tr, va)
        rows.append({"theme": theme, "train": tr.sum(), "test": te.sum(),
                     "general_MAE": np.abs(y[te] - general.predict(x[te])).mean(),
                     "separate_MAE": np.abs(y[te] - own.predict(x[te])).mean()})
        shap = np.abs(general.predict(x[te], pred_contrib=True)[:, :-1]).mean(axis=0)
        importance[theme] = pd.Series(shap, index=x.columns)

    per_theme = pd.DataFrame(rows)
    per_theme.to_csv(OUT / "per_theme.csv", index=False)
    print("\n", per_theme.round(1).to_string(index=False))

    imp = pd.DataFrame(importance)
    imp.to_csv(OUT / "importance_by_theme.csv", index_label="feature")
    print("\nTop board/length features per theme (mean rating points moved):")
    for theme in imp:
        top = imp[theme][~imp.index.str.startswith("theme_")].nlargest(6)
        print(f"  {theme:17s}", ", ".join(f"{k} {v:.0f}" for k, v in top.items()))


if __name__ == "__main__":
    main()
