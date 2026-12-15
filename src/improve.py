"""Steps to lower the error, starting from the cached 202 features of full202.py.

  1. neural network on the same data, averaged with LightGBM
  2. LightGBM that also trains on unreliable-rating puzzles, with lower weight
  3. the better LightGBM data set again, with bigger trees

Choices are made on validation puzzles (bucket 7). Test is every puzzle in bucket 8.
Bucket 9 is never read.   Run:  .venv/bin/python -I src/improve.py
Train only the network (saved for the later steps):  ... src/improve.py network
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features4 import all_features  # noqa: E402
from pilot import DATA, MAX_DEVIATION, MIN_PLAYS, SEED  # noqa: E402

CACHE = ROOT / "data" / "cache202"
NETWORK = ROOT / "results" / "network.pt"
BATCH = 2048
CATEGORIES = ["piece", "victim", "key_promotion", "later_m2_piece", "later_m3_piece",
              "later_last_piece", "pos_prev_piece"]
rows = []


def report(name, pred_valid, pred_test, y_valid, y_test, good_valid, good_test):
    row = {"model": name}
    for split, pred, y, good in (("valid", pred_valid, y_valid, good_valid),
                                 ("test", pred_test, y_test, good_test)):
        error = np.abs(y - pred)
        row[f"{split}_all"] = error.mean()
        row[f"{split}_filtered"] = error[good].mean()
    rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "improve.csv", index=False)
    print(row, flush=True)


def extras(names):
    """Features for the train/validation puzzles the quality filter removed."""
    reader = pd.read_csv(DATA, chunksize=250_000,
                         usecols=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                  "NbPlays", "GameUrl"])
    xs, ys, buckets, weights = [], [], [], []
    with ProcessPoolExecutor(max_workers=14) as pool:
        for df in reader:
            game = df.GameUrl.str.extract(r"lichess\.org/(\w{8})")[0].fillna(df.PuzzleId)
            bucket = (pd.util.hash_pandas_object(game, index=False) % 10).to_numpy()
            good = ((df.RatingDeviation <= MAX_DEVIATION) & (df.NbPlays >= MIN_PLAYS)).to_numpy()
            keep = (bucket < 8) & ~good
            df = df[keep].reset_index(drop=True)
            pairs = list(pool.map(all_features, zip(df.FEN, df.Moves), chunksize=500))
            old = pd.DataFrame([a for a, _ in pairs])
            old["solver_moves"] = df.Moves.str.split().str.len() // 2
            table = pd.concat([old, pd.DataFrame([b for _, b in pairs])], axis=1)
            xs.append(table[names].to_numpy(np.float32))
            ys.append(df.Rating.to_numpy(np.float32))
            buckets.append(bucket[keep].astype(np.int8))
            # Less certain ratings count for less.
            certain = np.minimum(1, (MAX_DEVIATION / df.RatingDeviation.to_numpy()) ** 2)
            played = np.minimum(1, df.NbPlays.to_numpy() / MIN_PLAYS)
            weights.append(np.clip(certain * played, 0.05, 1).astype(np.float32))
            print(f"extra puzzles prepared: {sum(map(len, ys)):,}", flush=True)
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(buckets),
            np.concatenate(weights))


def make_network(width):
    layers = []
    for _ in range(4):
        layers += [nn.Linear(width, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.1)]
        width = 512
    return nn.Sequential(*layers, nn.Linear(width, 1))


def encode(part, code):
    """Scale the quantities and one-hot the categories."""
    scaled = np.clip((part[:, code["plain"]] - code["mean"]) / code["std"], -10, 10)
    onehot = [(part[:, c, None] == v[None, :]) for c, v in zip(code["cats"], code["values"])]
    return torch.from_numpy(np.concatenate([scaled, *onehot], axis=1).astype(np.float32))


def predictor(model, code):
    """A function giving predictions for any rows of the feature table."""
    device = next(model.parameters()).device
    model.eval()

    def predict(part):
        out = []
        with torch.no_grad():
            for i in range(0, len(part), 50_000):
                batch = encode(part[i:i + 50_000], code).to(device)
                out.append(model(batch).squeeze(1).cpu().numpy())
        return np.concatenate(out) * code["scale"] + code["centre"]

    return predict


def network(x, names, y, train, seed):
    """Train the network, save it, and return its prediction function."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("network device:", device, flush=True)
    cats = [names.index(c) for c in CATEGORIES]
    plain = [i for i in range(len(names)) if i not in cats]
    part = x[train]
    std = part[:, plain].std(0)
    std[std == 0] = 1
    code = {"cats": cats, "plain": plain, "mean": part[:, plain].mean(0), "std": std,
            "values": [np.unique(part[:, c]) for c in cats],
            "centre": float(y[train].mean()), "scale": float(y[train].std())}

    inputs = encode(part, code).to(device)
    del part
    target = torch.from_numpy((y[train] - code["centre"]) / code["scale"]).to(device)
    model = make_network(inputs.shape[1]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    epochs = 30
    steps = epochs * (len(inputs) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(inputs), device=device)
        for i in range(len(inputs) // BATCH):
            batch = order[i * BATCH:(i + 1) * BATCH]
            optimiser.zero_grad()
            loss = nn.functional.l1_loss(model(inputs[batch]).squeeze(1), target[batch])
            loss.backward()
            optimiser.step()
            schedule.step()
        print(f"network epoch {epoch + 1}/{epochs}: train MAE {loss.item() * code['scale']:.1f}",
              flush=True)
    torch.save({"weights": model.state_dict(), "width": inputs.shape[1], "code": code}, NETWORK)
    del inputs, target
    return predictor(model, code)


def load_network():
    saved = torch.load(NETWORK, weights_only=False)  # our own file
    model = make_network(saved["width"])
    model.load_state_dict(saved["weights"])
    return predictor(model.to("cuda" if torch.cuda.is_available() else "cpu"), saved["code"])


def network_only():
    torch.set_num_threads(2)
    x, y = np.load(CACHE / "x.npy"), np.load(CACHE / "y.npy")
    bucket, good = np.load(CACHE / "bucket.npy"), np.load(CACHE / "good.npy")
    names = (CACHE / "names.txt").read_text().split("\n")
    predict = network(x, names, y, bucket < 7, 1)
    for split, rows_ in (("validation, filtered", bucket == 7), ("test, all puzzles", bucket == 8),
                         ("test, filtered", (bucket == 8) & good)):
        print(f"network {split}: MAE {np.abs(y[rows_] - predict(x[rows_])).mean():.2f}", flush=True)


def boost(x, y, weight, valid_x, valid_y, names, leaves, name):
    params = {"objective": "regression", "metric": "l1", "learning_rate": 0.05,
              "num_leaves": leaves, "min_data_in_leaf": 50 if leaves <= 63 else 200,
              "feature_fraction": 0.8, "seed": SEED, "verbosity": -1}
    data = lgb.Dataset(x, y, weight=weight, feature_name=names)
    model = lgb.train(params, data, num_boost_round=15_000,
                      valid_sets=[lgb.Dataset(valid_x, valid_y, reference=data)],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
    model.save_model(ROOT / "results" / f"model_{name}.txt")
    return model


def main():
    x = np.load(CACHE / "x.npy")
    y = np.load(CACHE / "y.npy")
    bucket = np.load(CACHE / "bucket.npy")
    good = np.load(CACHE / "good.npy")
    names = (CACHE / "names.txt").read_text().split("\n")

    train = bucket < 7
    valid_x, valid_y = x[bucket == 7], y[bucket == 7]
    test_x, test_y, test_good = x[bucket == 8], y[bucket == 8], good[bucket == 8]
    extra_x, extra_y, extra_bucket, extra_w = extras(names)
    # Validation now covers all puzzles of bucket 7, like the test.
    all_valid_x = np.concatenate([valid_x, extra_x[extra_bucket == 7]])
    all_valid_y = np.concatenate([valid_y, extra_y[extra_bucket == 7]])
    valid_good = np.arange(len(all_valid_y)) < len(valid_y)

    def score(name, predict):
        report(name, predict(all_valid_x), predict(test_x), all_valid_y, test_y,
               valid_good, test_good)

    base = lgb.Booster(model_file=str(ROOT / "results" / "model_all_202.txt"))
    base_valid, base_test = base.predict(all_valid_x), base.predict(test_x)
    report("lightgbm (baseline)", base_valid, base_test, all_valid_y, test_y, valid_good, test_good)

    predict = load_network() if NETWORK.exists() else network(x, names, y, train, 1)
    net_valid, net_test = predict(all_valid_x), predict(test_x)
    report("neural network", net_valid, net_test, all_valid_y, test_y, valid_good, test_good)
    share = min(np.linspace(0, 1, 21),
                key=lambda s: np.abs(all_valid_y - (s * net_valid + (1 - s) * base_valid)).mean())
    report(f"average ({share:.0%} network)", share * net_valid + (1 - share) * base_valid,
           share * net_test + (1 - share) * base_test, all_valid_y, test_y, valid_good, test_good)

    keep = extra_bucket < 7
    more_x = np.concatenate([x[train], extra_x[keep]])
    more_y = np.concatenate([y[train], extra_y[keep]])
    more_w = np.concatenate([np.ones(train.sum(), np.float32), extra_w[keep]])
    weighted = boost(more_x, more_y, more_w, all_valid_x, all_valid_y, names, 63, "weighted")
    score("lightgbm + unreliable puzzles", weighted.predict)

    use_more = rows[-1]["valid_all"] < rows[0]["valid_all"]
    big = boost(more_x if use_more else x[train], more_y if use_more else y[train],
                more_w if use_more else None, all_valid_x, all_valid_y, names, 255, "big")
    score("lightgbm, bigger trees", big.predict)

    big_valid, big_test = big.predict(all_valid_x), big.predict(test_x)
    share = min(np.linspace(0, 1, 21),
                key=lambda s: np.abs(all_valid_y - (s * net_valid + (1 - s) * big_valid)).mean())
    report(f"bigger trees + network ({share:.0%} network)",
           share * net_valid + (1 - share) * big_valid,
           share * net_test + (1 - share) * big_test, all_valid_y, test_y, valid_good, test_good)


if __name__ == "__main__":
    network_only() if "network" in sys.argv[1:] else main()
