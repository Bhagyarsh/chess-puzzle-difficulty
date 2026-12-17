# Predicting chess puzzle difficulty

Predicts the Glicko-2 rating [8] of a Lichess puzzle [16] from its position and
solution moves. 202 features are computed with our own code using python-chess
[15]; Lichess theme tags are not used in the main models. The models are
boosted trees (LightGBM [11], XGBoost [12]), neural networks, and a graph
network over the 64 squares in the style of relational graph networks [14].
Numbers in square brackets refer to the [references](#references) below.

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

After all choices were made, the final combination was scored once on a second
tenth of the data (group 9) that no model had seen: 158.2 on all puzzles and
149.7 on reliable ones (`results/heldout.csv`).

Three models were repeated with three random seeds (mean ± standard deviation):
graph network 169.03 ± 0.10 / 159.45 ± 0.04, LightGBM 188.27 ± 0.03 /
179.27 ± 0.03, XGBoost 189.01 ± 0.03 / 179.51 ± 0.03.

Baselines (`results/baselines.csv`): CatBoost [13] 196.5 / 187.1, random forest
(400,000 training puzzles) 225.0 / 211.5, ridge regression 258.7 / 244.8.

Published results use other test puzzles, so they cannot be compared directly.
GlickFormer [6] reports an MAE of 217.7 on its own test set. The FedCSIS 2025
winner [7] reports a mean squared error of 35,400 on its own 50,000 test
puzzles; our final combination has 46,594 on ours, so that entry is probably
considerably stronger.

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
- The longer graph network, the board networks and each removal test were run
  once. The first graph network, LightGBM and XGBoost were repeated with three
  seeds.
- The test set was used to report many models. The held-out tenth (group 9)
  was used once, for the final models only, and is now spent. The board and
  plain networks scored there were trained a second time.
- Comparisons with published results use different test puzzles.
- GPU training is not exactly repeatable.

## Paper

`paper/main.tex` is the paper draft (IEEE conference format) and
`paper/make_figures.py` draws its figures into `paper/figures/`.

## References

These are the papers the paper cites, with links where we found one.

### Chess puzzle and problem difficulty

1. D. Hristova, M. Guid and I. Bratko, "Assessing the difficulty of chess
   tactical problems," *Int. J. Advances in Intelligent Systems*, vol. 7, no. 3,
   pp. 728–738, 2014. [Semantic Scholar](https://api.semanticscholar.org/CorpusID:7529649)
2. S. Stoiljkovikj, I. Bratko and M. Guid, "A computational model for
   estimating the difficulty of chess problems," in *Proc. 3rd Annu. Conf.
   Advances in Cognitive Systems*, 2015. [Semantic Scholar](https://api.semanticscholar.org/CorpusID:204857616)
3. J. Zyśko, M. Świechowski, S. Stawicki, K. Jagieła, A. Janusz and
   D. Ślęzak, "IEEE Big Data Cup 2024 report: Predicting chess puzzle
   difficulty at knowledgepit.ai," in *Proc. IEEE Int. Conf. Big Data*, 2024.
4. T. Woodruff, O. Filatov and M. Cognetta, "The bread emoji team's submission
   to the IEEE BigData 2024 Cup: Predicting chess puzzle difficulty challenge,"
   in *Proc. IEEE Int. Conf. Big Data*, 2024, pp. 8415–8422. (First place.)
5. A. Schütt, T. Huber and E. André, "Estimating chess puzzle difficulty
   without past game records using a human problem-solving inspired neural
   network architecture," in *Proc. IEEE Int. Conf. Big Data*, 2024,
   pp. 8396–8402. [doi:10.1109/BigData62323.2024.10826087](https://doi.org/10.1109/BigData62323.2024.10826087)
   (Second place.)
6. S. Miłosz and P. Kapusta, "Predicting chess puzzle difficulty with
   transformers" (GlickFormer), in *Proc. IEEE Int. Conf. Big Data*, 2024,
   pp. 8377–8384. [arXiv:2410.11078](https://arxiv.org/abs/2410.11078)
7. S. Björkqvist, "Estimating the difficulty of chess puzzles by combining
   fine-tuned Maia-2 with hand-crafted and engine features," in *Proc. 20th
   Conf. Computer Science and Intelligence Systems (FedCSIS)*, 2025,
   pp. 801–806. [doi:10.15439/2025F6497](https://doi.org/10.15439/2025F6497)
   (FedCSIS 2025 winner.)

### Ratings and human-like chess models

8. M. E. Glickman, "Example of the Glicko-2 system," 2022.
   [glicko.net](http://www.glicko.net/glicko/glicko2.pdf)
9. M. Omori and P. Tadepalli, "Chess rating estimation from moves and clock
   times using a CNN-LSTM," in *Proc. Int. Conf. Computers and Games*,
   Springer, 2024, pp. 3–13. [arXiv:2409.11506](https://arxiv.org/abs/2409.11506)
10. Z. Tang, D. Jiao, R. McIlroy-Young, J. Kleinberg, S. Sen and A. Anderson,
    "Maia-2: A unified model for human-AI alignment in chess," in *Advances in
    Neural Information Processing Systems*, vol. 37, 2024.
    [arXiv:2409.20553](https://arxiv.org/abs/2409.20553)

### Methods, tools and data

11. G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye and T.-Y. Liu,
    "LightGBM: A highly efficient gradient boosting decision tree," in
    *Advances in Neural Information Processing Systems*, vol. 30, 2017,
    pp. 3146–3154. [Paper](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
12. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in
    *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*,
    2016, pp. 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
13. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush and A. Gulin,
    "CatBoost: Unbiased boosting with categorical features," in *Advances in
    Neural Information Processing Systems*, vol. 31, 2018.
    [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)
14. M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov and
    M. Welling, "Modeling relational data with graph convolutional networks,"
    in *Proc. European Semantic Web Conf.*, 2018, pp. 593–607.
    [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
15. N. Fiekas, "python-chess: A chess library for Python."
    [GitHub](https://github.com/niklasf/python-chess)
16. Lichess, "Lichess open database: Puzzles."
    [database.lichess.org](https://database.lichess.org/#puzzles)

### Background reading

Read while preparing the paper but not cited in it.

17. X. Feng, V. Veeriah, M. Chiam, M. Dennis, R. Pachauri, T. Tumiel,
    F. Barbero, J. Obando-Ceron, J. Shi, S. Singh, S. Hou, N. Tomašev and
    T. Zahavy, "Generating creative chess puzzles," 2025.
    [arXiv:2510.23881](https://arxiv.org/abs/2510.23881)
18. K. W. Regan and G. M. Haworth, "Intrinsic chess rating," in *Proc. 25th
    AAAI Conf. Artificial Intelligence*, 2011, pp. 834–839.
    [CentAUR](https://centaur.reading.ac.uk/19778/)
19. Y. Sismanis, "How I won the 'Chess Ratings — Elo vs the Rest of the World'
    competition," 2010. [arXiv:1012.4571](https://arxiv.org/abs/1012.4571)
20. R. Sanjaya, J. Wang and Y. Yang, "Measuring the non-transitivity in chess,"
    2021. [arXiv:2110.11737](https://arxiv.org/abs/2110.11737)
21. O. Milvang, "Statistical model for chess tournament simulations," 2024.
22. S. Tang, Y. Wang and C. Jin, "Is Elo rating reliable? A study under model
    misspecification," 2025. [arXiv:2502.10985](https://arxiv.org/abs/2502.10985)
23. M. E. Glickman, "Paired comparison models with strength-dependent ties and
    order effects," 2025. [arXiv:2505.24783](https://arxiv.org/abs/2505.24783)
24. M. E. Glickman, "Rating competitors in games with strength-dependent tie
    probabilities," 2025. [arXiv:2506.11354](https://arxiv.org/abs/2506.11354)
25. A. H. Hamilton, A. Kalenkova and M. Roughan, "The impact of intransitivity
    on the Elo rating system," *PLoS One*, vol. 20, no. 12, e0338261, 2025.
    [doi:10.1371/journal.pone.0338261](https://doi.org/10.1371/journal.pone.0338261)
26. T. Zhou, Z. Fu and T. Yang, "Accelerating skill assessment in chess: A
    drift-diffusion-enhanced Elo rating system," 2026.
    [arXiv:2606.26267](https://arxiv.org/abs/2606.26267)

## Data and licence

Puzzle data: [Lichess open database](https://database.lichess.org/) [16] (CC0).
Code: MIT, see `LICENSE`.
