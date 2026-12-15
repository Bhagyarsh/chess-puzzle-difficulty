# Predicting chess puzzle difficulty

Predicts the rating of a Lichess puzzle from its position and solution moves.
202 features are computed with our own code; Lichess theme tags are not used in
the main models.

## Results

Mean absolute error (MAE) in rating points, lower is better. Test puzzles are a
tenth of the database, split by source game. "Reliable" means rating deviation
at most 90 and at least 100 plays.

| Model | All test puzzles | Reliable only |
| --- | --- | --- |
| LightGBM, 63 leaves | 188.2 | 179.2 |
| XGBoost, 63 leaves | 189.0 | 179.5 |
| LightGBM, 255 leaves (also trained on unreliable puzzles) | 179.2 | 173.9 |
| Board network (also trained on unreliable puzzles) | 172.8 | 167.3 |
| Graph network over attacks, defences and solution moves | 169.0 | 159.4 |
| Weighted average without the graph network | 165.6 | 157.8 |
| Weighted average with the graph network | 161.4 | 152.3 |
| Graph network trained on all training puzzles, 40 passes, dropout | 164.9 | 157.6 |
| Weighted average with both graph networks | 158.2 | 149.6 |

## What makes a puzzle hard

Features removed from XGBoost trained on 2.9 million puzzles; rise in MAE on
reliable test puzzles.

| Removed | Rise |
| --- | --- |
| Look-ahead | 1.0 |
| Tempting wrong moves | 8.5 |
| Later moves | 12.9 |
| Later and tempting moves | 21.8 |
| Everything after move 1 | 43.7 |
| Everything after move 1, solution length kept | 27.1 |

`results/slices.csv` breaks these down by solution length and rating.
`results/ablation.csv` is an earlier run with LightGBM on 400,000 puzzles.

## Running it

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put the data file in `data/` (see `data/README.md`), then run from this folder,
in this order:

| Step | Command (`.venv/bin/python -I src/...`) | What it does |
| --- | --- | --- |
| 1 | `full202.py` | features for the main puzzle set; 63-leaf LightGBM |
| 2 | `improve.py` | plain network, weighted and 255-leaf trees |
| 3 | `nn_variants.py` | longer, residual, five-seed and board networks (GPU) |
| 4 | `board_more.py` | board network with unreliable puzzles (GPU) |
| 5 | `ensemble.py` | best combination |
| 6 | `gnn.py` | graph network and the final average (GPU); `check` tests the links |
| 7 | `xgb_full.py` | XGBoost comparison (GPU) |
| 8 | `ablation.py`, `slices.py` | removal tests |
| 9 | `baselines.py` | ridge, random forest and CatBoost |
| 10 | `gnn.py all passes=40 dropout=0.1`, then `final_ensemble.py` | longer graph network and the best combination |
| 11 | `heldout.py graphs`, or `heldout.py train` then `score` | one-time check on the held-out puzzles (group 9); `score` refuses a second run |
| 12 | `gnn.py seed=2`, `gnn.py seed=3`, `seeds.py lgbm 43 44`, `seeds.py xgb 43 44` | repeat runs with other random seeds (results/seeds, gnn_seed2.csv, gnn_seed3.csv) |

We used 62 GB of RAM, 20 CPU threads and an 8 GB RTX 4060. The full run takes
many hours.

Earlier experiments: `pilot.py`, `features2.py`, `features3.py` (tactic
detectors; `check` runs hand-made positions), `features4.py`, `full.py`,
`eval_unfiltered.py`, `combos.py`, `combos_board.py`.

## Limits

- Solution moves are given to the model, and Lichess found them with an engine.
- Tactic detectors are simple rules; only some were checked by hand.
- Each model was run with one seed, except the five-network average.
- The test set was used to report many models. A tenth of the data (bucket 9)
  has not been used and is kept for a final check.
- Comparisons with published results use different test puzzles.
- GPU training is not exactly repeatable.

## Data and licence

Puzzle data: [Lichess open database](https://database.lichess.org/) (CC0).
Code: MIT, see `LICENSE`.
