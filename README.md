# fin-lewm-harness

A leak-free backtest harness for a JEPA-style market world model (LeWM), compared with a Kalman local-level filter and a two-state Gaussian HMM on the same causal contract. Identity, Kalman, HMM, and LeWM all see one bar at a time. The next return is scored after the decision.

## Findings

These are the results currently written up in this repository. None of them is a claim of trading alpha.

- BTCUSDT 1-hour walk-forward, 2022-07 through 2024-12, 4 bp: every strategy × filter mean Sharpe is negative. The best LeWM cell is momentum at −0.88.
- Gate 1 on BTC 5-minute bars for 2024, held-out test tail of one training run: LeWM next-window vol R² 0.447 versus 0.368 for the raw-feature probe, and regime AUC 0.859 versus 0.835. That is a representation check, not a trading result.
- BTC/ETH 1-hour pairs: the local overlay ablation found no gross edge on this sample. The large Sharpe gap versus the raw book at 4 bp was mostly fee drag from per-bar resizing. LeWM Kaggle numbers for that book are not in this file.
- Joint versus frozen encoder, BTCUSDT 5-minute bars, 2024, five seeds: **not consistent** with [arXiv 2612.41421](https://arxiv.org/abs/2612.41421) at this scale. Details are in the last section. Code for that test is not on `main`.
- Phase 5 QQQ holdout is preregistered in [`prereg/phase5_qqq.md`](prereg/phase5_qqq.md) and has **not yet been run**.

## Install and tests

Python 3.11 or newer.

```bash
python3 -m pip install -e ".[ml,dev]"
python3 -m pytest -v
python3 scripts/run_benchmark.py
```

`pyarrow` and `requests` are core dependencies, so parquet loads and Binance/Alpaca downloads work after a plain `pip install -e .`. The `[ml]` extra adds PyTorch. The `[dev]` extra adds pytest. Plotting needs `[plot]` (`matplotlib`). Train-spread ADF needs `[stats]` (`statsmodels`); without it the statistic is NaN.

## Where results live

- Synthetic Monte Carlo / walk-forward table: [Benchmark](#benchmark)
- BTCUSDT real-data walk-forward: [Results: Real-data walk-forward](#results-real-data-walk-forward-btcusdt-binance-usd-m)
- BTC/ETH pairs overlay notes: [Phase 4b](#phase-4b-overlay-ablation-across-filters) and [Phase 4c](#phase-4c-overlay-sizing)
- Joint vs frozen encoder tables and CSVs: [Joint vs frozen encoder](#joint-vs-frozen-encoder-arxiv-261241421) and `docs/results_joint_vs_frozen/`
- Phase 5: preregistered, not yet run. See [Phase 5](#phase-5-qqq-pre-registered-holdout)

## Contents

- [Findings](#findings)
- [Install and tests](#install-and-tests)
- [Where results live](#where-results-live)
- [Causal contract](#causal-contract)
- [Overlay](#overlay)
- [Metrics](#metrics)
- [Run](#run)
- [Benchmark](#benchmark)
- [Phase 3: Real-data walk-forward](#phase-3-real-data-walk-forward)
- [Results: Real-data walk-forward (BTCUSDT, Binance USDⓈ-M)](#results-real-data-walk-forward-btcusdt-binance-usd-m)
- [Phase 4: BTC/ETH pairs stat-arb](#phase-4-btcheth-pairs-stat-arb)
- [Phase 4b: overlay ablation across filters](#phase-4b-overlay-ablation-across-filters)
- [Phase 4c: overlay sizing](#phase-4c-overlay-sizing)
- [Phase 5: QQQ pre-registered holdout](#phase-5-qqq-pre-registered-holdout)
- [Joint vs frozen encoder (arXiv 2612.41421)](#joint-vs-frozen-encoder-arxiv-261241421)

A leak-free backtest that benchmarks a JEPA-style market world model (LeWM) against a Kalman local-level filter and a two-state Gaussian HMM. Identity, Kalman, HMM, and LeWM all run on the same causal contract.

## Causal contract

At decision time `t` the engine builds one `Bar` from row `t` and passes it to `filter.update` and `strategy.step`. The position earns `ret_{t+1}` and pays `fee_bps * 1e-4 * |pos_t - pos_{t-1}|`. That next return is an outcome. It is not on the bar.

`fit` sees only the training slice. Walk-forward and Monte Carlo both split that way. `reset` clears online state (Kalman mean, HMM forward message, trailing windows) and keeps fitted parameters, including the surprise moments below. The simulator column `true_regime` is dropped before a bar is built.

The HMM reports `P(high-vol | observations through t)` from the forward algorithm. There is no backward pass and no Viterbi decode. `stds_[0]` is the low-vol emission and `stds_[1]` is the high-vol emission.

`LeWMFilter` loads a PyTorch checkpoint (`pip install -e ".[ml]"`). `fit` does not train the network. It replays the training slice and calls `calibrate_surprise`, so latent prediction error uses the same z-score as Kalman and HMM. `pred_vol` and `regime_prob` come from the frozen Gate 1 linear heads. The rolling window in `update` contains only bars up to the current one.

## Overlay

Each filter keeps its own raw surprise, then `fit` replays the training frame and freezes the mean and standard deviation of that score:

| Filter | Raw surprise | `pred_vol` |
| --- | --- | --- |
| Identity | absolute return divided by trailing return std | trailing return std |
| Kalman | absolute innovation of the log-price local level | innovation std `sqrt(S_t)` |
| HMM | negative log likelihood of the current return | filtered mixture std |
| LeWM | one-step latent prediction error | Gate 1 vol head |

`FilterState.surprise` is the z-score of that raw score. A value of `1` means one training standard deviation above the training mean, for every filter. The replay that estimates those moments uses only `train_df`, then `reset` starts the test from a flat online state.

`apply_overlay` then does three things, in order:

1. If `regime_cutoff` is set and `regime_prob` exceeds it, the position is `0`. Mean reversion, `spread_reversion`, and `pairs_stat_arb` default to `0.85`, because a high-vol trend is where those books get run over. Momentum defaults to no cutoff, because that is when it is supposed to stay on.
2. Otherwise the raw signal is multiplied by `1 / (1 + surprise_scale * max(0, surprise - threshold))`.
3. If a volatility target is active, the result is multiplied by `min(1, target_vol / max(pred_vol, eps))`. Set `target_vol` on the strategy to force one number. Leave it unset and the backtester uses that filter's median training `pred_vol`, so Identity, Kalman, HMM, and LeWM share the sizing rule without sharing units.

The backtester clips the published position to `[-1, 1]`.

## Metrics

`compute_metrics(..., periods_per_year=252.0)` returns:

- `total_return`: sum of step PnL (additive, not compounded).
- `sharpe`: mean step PnL over its sample standard deviation, times `sqrt(periods_per_year)`.
- `max_drawdown`: largest peak-to-trough loss of the equity curve `1 + cumsum(pnl)`, as a positive fraction of the peak. A long losing path can print a drawdown above 1.
- `turnover`: mean absolute position change, including the move off a flat start.
- `win_rate`: fraction of non-zero PnL steps that are positive.

`periods_per_year` is plumbed through `run_monte_carlo` and `run_walk_forward`. Daily bars use `252`. A 1-minute equity session can pass `252 * 390`. The synthetic benchmark below uses `252` only as a common scale. These steps are not calendar days.

## Run

From the repository root. The benchmark script puts `src` on `sys.path`; pytest does the same via `pyproject.toml`. Install first with `python3 -m pip install -e ".[ml,dev]"` (Python >= 3.11).

```bash
python3 -m pytest -v
python3 scripts/run_benchmark.py
```

The world model is an optional extra. It trains on CPU without a GPU:

```bash
python3 -m pip install -e ".[ml]"
python3 scripts/train_lewm.py --synthetic-smoke --device cpu --epochs 2 --pred-hop 1 --out checkpoint.pt
python3 scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 5m --start 2022-01 --end 2024-12 --out data/binance
```

`load_ohlcv_parquet` sets `frame.attrs["periods_per_year"]` (`365 * 24 * 12` for 5-minute bars). Pass that into `run_walk_forward` and `compute_metrics`.

`--pred-hop` (default 1) is the bar shift from a context window to the JEPA target window. Gate 1 does not use that hop. It scores the next full window: the `seq_len` bars that start when the context window ends. Those two horizons are different on purpose. Training writes `best.pt` from validation vol R² (tie-break: validation loss) and `last.pt` from the final epoch. A history CSV records `epoch, train_loss, val_loss, val_vol_r2, val_regime_auc`. The test tail is not used to pick the epoch. `--patience` (default 5) stops after that many epochs without a better validation score.

Optional benchmark flags: `--paths`, `--steps`, `--seed`, `--fee-bps`, `--wf-steps`, `--wf-train`, `--wf-test`, `--periods-per-year`.

## Benchmark

`python3 scripts/run_benchmark.py` with the defaults: 50 Monte Carlo paths of 2,000 steps (fit on the first half, score the rest), walk-forward of 4,000 steps with train 1,000 / test 500, and a 1 bp fee. Mean reversion and momentum use single-asset regime paths. `spread_reversion` fades the simulator's log spread as one scalar position. On that path `ret` is already `0.5 * (ret_a - ret_b)`, so the fee is charged once. It is not the two-leg BTC/ETH book in Phase 4.

```
      strategy    filter  mc_sharpe  mc_sharpe_std  mc_sharpe_p5  mc_worst_dd  wf_sharpe  wf_return  wf_max_dd
--------------  --------  ---------  -------------  ------------  -----------  ---------  ---------  ---------
mean_reversion  identity    -0.4735         0.5939       -1.3548       0.7134    -0.4935    -0.2969     0.3455
mean_reversion    kalman    -0.6042         0.5945       -1.5050       1.2252    -0.5371    -0.5891     0.6397
mean_reversion       hmm    -0.0920         0.6951       -1.3560       0.7209    -0.1114    -0.0908     0.2157
      momentum  identity     0.2275         0.5948       -0.8145       0.3773     0.1513     0.0929     0.1456
      momentum    kalman     0.2296         0.5742       -0.7560       0.5482     0.1172     0.1574     0.2710
      momentum       hmm     0.1846         0.5651       -0.6947       0.5169    -0.0457    -0.0454     0.4189
spread_reversion  identity     1.9254         0.4904        1.0783       0.1351     2.1743     1.4951     0.0444
spread_reversion    kalman     1.7884         0.4036        1.1548       0.1978     1.9403     2.8965     0.0583
spread_reversion       hmm     1.7824         0.5328        1.1239       0.1758     1.8588     1.5400     0.0866
```

## Phase 3: Real-data walk-forward

Each window trains only on its past months. A validation tail (`val_frac` 0.1 by default) is carved from the end of that train block, with an embargo of `2 * seq_len` bars so train labels and JEPA targets do not touch validation. The test months are held out of the scaler, the optimizer, the probe fit, and the epoch choice. LeWM surprise z-scores and `reference_vol_` are fit on that validation tail, not on the bars the encoder trained on. If the file has no `spread` column, the runner adds a trailing close deviation and scores `spread_reversion` on that single series. That book is not a two-leg pair. `--data` must not contain more than one symbol folder unless `--pair` is set.

On a Kaggle T4, write outputs under `/kaggle/working` and turn on mixed precision (`--amp` uses fp16 on a T4 and bf16 on Ampere or newer):

```bash
python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 5m --start 2022-01 --end 2024-12 --out /kaggle/working/data
python scripts/train_lewm.py --data /kaggle/working/data/BTCUSDT/5m --device cuda --amp --epochs 20 --pred-hop 1 --patience 5 --out /kaggle/working/lewm
python scripts/run_walk_forward.py --data /kaggle/working/data/BTCUSDT/5m --device cuda --amp --epochs 20 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --pred-hop 1 --out /kaggle/working/walk_forward
```

`--reuse-checkpoints` skips a finished `(window, seed)` only when `config.json` hashes to the same `TrainConfig`, window start/end timestamps, train-data fingerprint, and seed. Checkpoints and CSV files are replaced atomically. The summary is mean and std Sharpe across windows and seeds, the 5th percentile Sharpe, the worst max drawdown, and mean turnover. It prints LeWM minus each baseline, with N, the per-window deltas, and a sign count. A bootstrap 95% interval is included only when N is at least 8. `summary.txt` also records `periods_per_year` and the median bar spacing. `--interval` must agree with that spacing within 1%.

## Results: Real-data walk-forward (BTCUSDT, Binance USDⓈ-M)

One symbol, one seed. The tables are Kaggle runs of `scripts/run_walk_forward.py` on BTCUSDT USDⓈ-M klines. The synthetic benchmark above is a different process and is not a preview of these numbers. A 5-minute Sharpe and a 1-hour Sharpe use different `periods_per_year` values, so the two blocks are not on the same scale. Compare filters inside one block.

`spread_reversion` in these tables was logged as `stat_arb`. It fades a trailing deviation of the single BTC close. It is not a BTC/ETH residual, it does not trade a second leg, and the fee is charged on that one position. On this sample it moved with mean reversion because both are single-asset fades. The two-leg book is Phase 4 and has no results here.

### Setup

Monthly walk-forward, 6-month train / 1-month test / 1-month step. LeWM is retrained on each window from past months only. The saved epoch is the one with the best validation vol R² (tie-break: lower validation loss). The validation tail is the last 10% of that train block, and an embargo of `2 * seq_len` bars sits between the encoder-training rows and that tail. Kalman and the two-state HMM are fit on the train months only. Surprise z-scores and `reference_vol_` are calibrated on the validation tail, not on the encoder-training bars. The test month is a causal backtest: `pos_t * ret_{t+1}` minus `fee_bps * 1e-4 * |pos_t - pos_{t-1}|`. The runs below use one seed.

Gate 1 on BTC 5-minute bars for 2024, scored on the held-out test tail of that single training run: LeWM next-window vol R² 0.447 versus 0.368 for the raw-feature probe, and regime AUC 0.859 versus 0.835. The raw-feature probe is the Gate 1 baseline fit on the last raw row of the context window. This check is not the score of each walk-forward window.

### Fees dominate at 5 minutes

2024, six windows, same 6/1/1 schedule. At 4 bp every strategy × filter Sharpe is about -14 to -47. At 0 bp every strategy × filter is about 0 (absolute mean below 0.6, standard deviation across windows about 3-4). At 4 bp the ranking across filters mostly followed turnover. On this sample the strategies have no gross edge at 5 minutes: zero fees are a flat book, and 4 bp is that flat book after costs.

### One-hour bars, 2022-01 through 2024-12

Thirty windows, 4 bp. A complete month grid from 2022-01 through 2024-12 with this schedule has test months 2022-07 through 2024-12. `sharpe_mean` and `sharpe_std` are the mean and sample standard deviation of the 30 window Sharpes. `max_drawdown` is the worst window. `turnover` is the mean across windows. Those are the columns `summary.csv` writes.

LeWM minus each baseline. Inside a window, seeds are averaged first; this run has one seed, so the window delta is that seed's Sharpe gap. "Ahead" counts windows where the gap is positive. The interval is the harness 95% bootstrap CI of the mean gap, resampling windows. It is shown because N is 30.

| strategy | baseline | mean Sharpe diff | ahead | 95% CI |
| --- | --- | --- | --- | --- |
| mean_reversion | identity | +0.41 | 15/30 | [-0.21, 1.05] |
| mean_reversion | kalman | +0.36 | 16/30 | [-0.32, 1.03] |
| mean_reversion | hmm | +1.36 | 22/30 | [0.69, 2.11] |
| momentum | identity | +0.39 | 18/30 | [-0.18, 0.94] |
| momentum | kalman | +0.02 | 18/30 | [-0.61, 0.61] |
| momentum | hmm | +0.52 | 21/30 | [-0.09, 1.08] |
| spread_reversion | identity | +0.73 | 21/30 | [0.09, 1.35] |
| spread_reversion | kalman | +0.58 | 21/30 | [-0.04, 1.21] |
| spread_reversion | hmm | +1.63 | 24/30 | [1.00, 2.32] |

Absolute level, same 30 windows:

| strategy | filter | sharpe_mean | sharpe_std | max_drawdown | turnover |
| --- | --- | --- | --- | --- | --- |
| mean_reversion | identity | -4.20 | 2.53 | 0.143 | 0.186 |
| mean_reversion | kalman | -4.15 | 2.13 | 0.213 | 0.219 |
| mean_reversion | hmm | -5.16 | 2.15 | 0.196 | 0.231 |
| mean_reversion | lewm | -3.79 | 2.68 | 0.185 | 0.197 |
| momentum | identity | -1.27 | 2.82 | 0.115 | 0.079 |
| momentum | kalman | -0.90 | 2.88 | 0.161 | 0.097 |
| momentum | hmm | -1.41 | 2.81 | 0.130 | 0.119 |
| momentum | lewm | -0.88 | 3.12 | 0.104 | 0.075 |
| spread_reversion | identity | -4.41 | 2.76 | 0.142 | 0.156 |
| spread_reversion | kalman | -4.26 | 2.38 | 0.165 | 0.183 |
| spread_reversion | hmm | -5.31 | 2.46 | 0.176 | 0.196 |
| spread_reversion | lewm | -3.68 | 2.78 | 0.182 | 0.165 |

### Interpretation

LeWM's mean monthly Sharpe is higher than the two-state HMM's on mean reversion and spread reversion (CIs above zero). The HMM is the weakest filter in every strategy and has the highest turnover, so part of this gap is HMM's overlay costing fees, not LeWM adding signal. Against identity (no model), only spread reversion's CI excludes zero, barely ([0.09, 1.35]), and it would not survive a Bonferroni correction over nine comparisons. Against Kalman, and on momentum against every baseline, the intervals include zero. Mean reversion versus identity also includes zero (+0.41, 15/30, [-0.21, 1.05]). Spread reversion here is the single-asset fade, not a pairs trade.

No strategy is profitable after the 4 bp fee. Every absolute mean Sharpe is negative, including LeWM's best cell (momentum, -0.88). The filter changes average monthly Sharpe. It does not supply a positive edge. Read it as LeWM losing less to a strategy that has no gross edge, not as risk control: LeWM's worst-window drawdown is higher than identity's on two of three books.

The difference that does show up is in that average monthly Sharpe, not in max drawdown. LeWM's worst-window drawdown is higher than identity for mean reversion (0.185 vs 0.143) and for spread reversion (0.182 vs 0.142). On momentum it is slightly lower (0.104 vs 0.115).

Caveats. One seed and one symbol. Nine comparisons (3 strategies × 3 baselines) with no multiple-testing correction, so a single interval above zero is not a family-wise result. Train windows overlap by five months, and the window deltas are serially correlated. The bootstrap resamples them as if they were independent, so the intervals are somewhat optimistic. The strategies are the three simple books in this harness. The cost model is the proportional fee only: no slippage and no funding.

### Plots

`scripts/plot_walk_forward.py` reads a `windows.csv` from this harness and writes two figures per strategy: a grouped bar chart of the per-window LeWM-minus-baseline Sharpe, and the cumulative sum of those deltas. Generate them from the real CSV. The images are not in the repo. Install the plot extra first: `python3 -m pip install -e ".[plot]"`.

```bash
python scripts/plot_walk_forward.py --windows /path/to/windows.csv --out docs/figures
```

### Next steps

- More than one seed.
- ETHUSDT, still one symbol per run.
- A block bootstrap, and a multiple-testing correction for the nine comparisons.
- Slippage and funding on top of the proportional fee.
- Stronger strategies than the three books in this harness.
- GPU-vectorized scoring of the causal replay.

## Phase 4: BTC/ETH pairs stat-arb

`PairsStatArbStrategy` is the two-leg book. `SpreadReversionStrategy` is not. The single-asset class fades `extras["spread"]` on one series: a precomputed spread column, or the trailing close deviation the single-name runner fills in. `StatArbStrategy` is a deprecated alias of that class. It warns and does not trade two legs.

`--data` with more than one symbol folder still raises, unless `--pair SYMBOL_A SYMBOL_B` is set. `--pair` reads `data_root/SYMBOL/INTERVAL/*.parquet` for both names, inner-joins on `ts`, and drops any bar that one leg is missing. It does not forward-fill. Each leg's `ret` is recomputed from that leg's close after the join. The two median spacings must agree, and `--interval` must agree with them within 1%.

The hedge is `log(close_a) ~ alpha + beta * log(close_b)`.

- `train_ols` (the default) estimates alpha and beta on the train months only and freezes them. Test prices do not move the hedge.
- `expanding_ols` re-estimates at time t on every bar at or before t, including the train sample.
- `rolling_ols` uses the last 30 days of bars ending at t. Bars after t are not in the window.

The spread is `log(close_a) - beta_t * log(close_b) - alpha_t`. The signal is a trailing z-score (window 30) with hysteresis: enter when `|z| >= z_enter` (default 2), exit when `|z| <= z_exit` (default 0.5), hold in between, and fade the spread. In the monthly walk-forward, `reset()` warm-starts that z-window with the last `window` train spreads (causal, because the train months precede the test month), so the book can trade on the first test bar. A cold start with a short history still stays flat until the window is full. `apply_overlay` scales this book position (regime pause, surprise shrink, inverse-vol cap). The legs are then `pos_a = book` and `pos_b = -beta * book`. Gross exposure is therefore `1 + |beta|` per unit book: the legs are not renormalized to unit notional. Drawdown and turnover are not on the same scale as the single-asset books. Sharpe is scale-free. Mean reversion and this book still default `regime_cutoff` to 0.85. Momentum still leaves it unset. Identity and Kalman still report `regime_prob = 0`, so the pause fires only for HMM and LeWM.

PnL is `pos_a_t * ret_a_{t+1} + pos_b_t * ret_b_{t+1} - fee_bps * 1e-4 * (|d pos_a| + |d pos_b|)`, with both legs starting at 0. Turnover is the mean of `|d pos_a| + |d pos_b|`. A scalar book is unchanged: one position, one return, one fee.

`--filter-on spread` (the default) trains Identity, Kalman, HMM, and LeWM on a synthetic series whose return is the spread change and whose close compounds those changes. That frame has no OHLCV, so LeWM's high-low-range and log-volume channels are 0 and the model sees fewer inputs than in the Phase 3 BTC run. `--filter-on a` keeps leg-A OHLCV and uses that state to overlay the pair. Either way, fit and LeWM training see the train months only. The test months of both legs stay out of the scaler, the optimizer, the probe fit, the epoch choice, and the train-only hedge. `--reuse-checkpoints` hashes the pair symbols, the hedge mode, the filter-on mode, and a fingerprint of each leg's train rows.

`--seeds` stays a list. Use more than one seed on a real run. The summary still prints LeWM minus each baseline, with N, the sign count (ties within `1e-9` counted as zero), the per-window Sharpe deltas, the mean total-return delta, and a bootstrap CI only when N is at least 8. `windows.csv` also records `n_trades` (bars where size changed, including rebalances), `n_entries` (flat-to-invested transitions; a direct sign flip with no flat bar is not an entry), `rebalance_fraction` (fraction of bars with a non-zero size change), `invested_fraction` (`1 - flat_fraction`), and a deprecated `active_fraction` alias of `rebalance_fraction` for one release. `active_fraction` is **not** time in market. For the pairs book the file also stores the start-of-test hedge, optional end-of-test beta, train-spread persistence, mean gross exposure, plus `fee_bps` and `overlay_sizing` so separate runs can be concatenated. Train-spread ADF needs statsmodels (`pip install -e ".[stats]"`); without it the statistic is NaN and the AR(1) half-life is still reported. An ADF on an OLS residual should be read against Engle-Granger critical values (about -3.34 at 5% for two series with a constant), not the ordinary -2.86 unit-root cutoff. That cutoff fits `train_ols` (one residual). For `expanding_ols` / `rolling_ols` the train spread is not a single OLS residual, so the cutoff is only approximate there.

No BTC/ETH numbers are in this file yet. A Kaggle notebook cell for the 1-hour run:

```text
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e ".[ml]"
!python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 1h --start 2022-01 --end 2024-12 --out data/binance
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --fee-bps 4 --out /kaggle/working/wf_btc_eth_1h_pairs
```

## Phase 4b: overlay ablation across filters

`--overlay-ablation` scores every filter (identity, Kalman, HMM, LeWM) under five overlays:

- `full`: regime pause + surprise shrink + inverse-vol (the default)
- `regime`: pause only. Momentum has no cutoff, so its row is labeled `regime(none)`. Identity and Kalman always report `regime_prob=0`, so their pause never fires and the row is labeled `regime(no-op)`
- `surprise`: surprise shrink only
- `vol`: inverse-vol only
- `none`: raw strategy position, no overlay (identical across filters; scored once per window and reused)

Ablation rows are not mixed into `lewm_minus_baseline`. The full-overlay rows stay bit-identical to a run without `--overlay-ablation`. The summary adds `overlay_ablation_paired`: for each strategy and each variant `v`, LeWM_v minus each baseline_v at the same overlay; for each filter `f` and partial variant `v`, f_v minus f_full and f_v minus none; and for the whole overlay, `f_full - f_none` (positive mean means the full overlay beat the raw book). CSV `comparison` strings are always `left - right`. Signs use the same `1e-9` tie rule; the bootstrap CI appears only when N is at least 8. `overlay_activity` lists mean turnover, invested fraction, rebalance fraction, total return, gross exposure, n_trades, and n_entries per strategy × filter × overlay. Those tables are also written as `overlay_ablation_paired.csv` and `overlay_activity.csv`.

### What the Phase 4b Kaggle ablation actually showed

A local replay of identity / Kalman / HMM on the same 1h BTC/ETH `train_ols` / `filter-on spread` / 4 bp sample reproduces the Kaggle `overlay_activity` numbers and clears up the reading:

1. The overlay never opens a position. `apply_overlay` multiplies the raw book by surprise and vol multipliers that are both `<= 1`, then clips. If raw is 0, the output is 0. Bars with raw == 0 and full != 0: zero. Invested fraction is the same for `none` and for every identity/kalman surprise/vol/full variant.
2. `active_fraction` / `rebalance_fraction` is a rebalance rate, not time invested. The raw ±1 book changes only at entries and exits. The every-bar overlay recomputes surprise and vol on every invested bar, so it resizes constantly while invested. `n_entries` stays the same because the overlay does not create entries.
3. The full overlay's roughly −2.7 to −4.2 Sharpe gap vs `none` at 4 bp is the fee on that per-bar resizing (identity full − none ≈ −4.10 with a tight CI at 4 bp; the same gap is about −0.15 and covers zero at 0 bp). Turnover roughly doubles.
4. At 0 bp every `every_bar` variant is still negative on 2022-07..2024-12. (`at_entry` identity full and surprise are slightly positive at 0 bp in the local seed-0 check.) The BTC/ETH 1h book has no gross edge on this sample, so fees are not the only problem.
5. Kalman's vol channel is a no-op by construction: `pred_vol` comes from the Riccati recursion and converges to a constant, so `min(1, target/pred_vol) = 1` on almost every bar. That makes kalman vol ≈ none and kalman surprise == kalman full.

`--fee-bps 0` zeroes every cost term in the backtester (including beta-drift rebalancing). There is no slippage or funding model. A zero-cost run means no commission, no spread, no slippage, and no funding — use it to measure gross signal, not achievable P&L.

Checkpoints live under `<out>/checkpoints`, so a new `--out` has nothing to reuse until you copy them. Reuse a finished Phase 4 run:

```text
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e ".[ml]"
!test -d data/binance/BTCUSDT/1h && test -d data/binance/ETHUSDT/1h || python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 1h --start 2022-01 --end 2024-12 --out data/binance
!mkdir -p /kaggle/working/wf_btc_eth_1h_pairs_ablation && cp -rn /kaggle/working/wf_btc_eth_1h_pairs/checkpoints /kaggle/working/wf_btc_eth_1h_pairs_ablation/
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --fee-bps 4 --overlay-ablation --reuse-checkpoints --out /kaggle/working/wf_btc_eth_1h_pairs_ablation
```

If the Phase 4 output only exists in a saved notebook version, attach it as input and copy from `/kaggle/input/<slug>/wf_btc_eth_1h_pairs/checkpoints` instead. The flags must match the Phase 4 run exactly (epochs, patience, seeds, months, hedge, filter-on, amp) or the hash will not match and it will retrain. `fee-bps` and `--overlay-sizing` do not affect the hash. Rerunning into the same `--out` with a different fee or sizing rescores every window but reuses checkpoints.

## Phase 4c: overlay sizing

`--overlay-sizing {every_bar,at_entry}` (default `every_bar`) controls when the surprise × vol multiplier is refreshed. Default runs keep the previous `every_bar` numbers and add columns `rebalance_fraction`, `invested_fraction`, `fee_bps`, and `overlay_sizing`.

- `every_bar`: recompute the multipliers on every bar (Phase 4b behavior). Resizes the book while invested and pays fees on that churn.
- `at_entry`: freeze the multiplier when the book leaves flat (or flips sign, or returns from a regime pause). For the pairs ±1 book this freezes size between entry and exit. For continuous books it freezes the multiplier, not the raw signal. The overlay still never opens a flat book.

Local prototype (identity / Kalman / HMM, seed 0, no LeWM, exploratory; LeWM pending the Kaggle rerun): `at_entry` removes the churn penalty — held − every_bar is about +4.51 / +2.88 / +2.76 for identity / Kalman / HMM at 4 bp, with CIs well above zero. Against the raw book, `at_entry` is roughly neutral to slightly positive for identity and Kalman, with CIs mostly covering zero (identity `full_held − none` about +0.40 [−0.18, 0.99] at 4 bp and +0.50 [−0.19, 1.19] at 0 bp). Identity `surprise_held − none` about +0.52 [0.06, 0.98] at 4 bp is the only paired contrast that clears zero, and only barely. HMM `full_held − none` is about −1.47 [−2.07, −0.89] at 4 bp because the regime pause still churns.

### Conclusion (one sample, one pair)

"The overlay hurts" is true at 4 bp mainly because of rebalancing costs. At 0 bp the overlay is roughly neutral. The book itself has no gross edge on this sample, so no filter result here is evidence of alpha. One pair, one window scheme, many comparisons: treat the numbers as diagnostic, not a claim.

### Kaggle fee × sizing runs (not run)

| run | fee_bps | overlay_sizing | notes |
| --- | ---: | --- | --- |
| `wf_btc_eth_1h_pairs_ablation` | 4 | every_bar | already finished; do not rerun |
| `wf_pairs_4c_fee0_everybar` | 0 | every_bar | not run |
| `wf_pairs_4c_fee0_atentry` | 0 | at_entry | not run |
| `wf_pairs_4c_fee4_atentry` | 4 | at_entry | not run |

Scoring-only cells. `--overlay-sizing` is on `main`. Copy checkpoints from the Phase 4b ablation out dir. Every flag except `--fee-bps` and `--overlay-sizing` must match the Phase 4 run, or the hash will not match and it will retrain (hours instead of minutes).

```text
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e ".[ml]"
!test -d data/binance/BTCUSDT/1h && test -d data/binance/ETHUSDT/1h || python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 1h --start 2022-01 --end 2024-12 --out data/binance
!test -d /kaggle/working/wf_btc_eth_1h_pairs_ablation/checkpoints || echo "MISSING Phase 4b checkpoints: attach the saved version as input and copy from /kaggle/input/<slug>/wf_btc_eth_1h_pairs_ablation/checkpoints instead"
!for d in fee0_everybar fee0_atentry fee4_atentry; do mkdir -p /kaggle/working/wf_pairs_4c_$d && cp -rn /kaggle/working/wf_btc_eth_1h_pairs_ablation/checkpoints /kaggle/working/wf_pairs_4c_$d/; done
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --overlay-ablation --reuse-checkpoints --fee-bps 0 --overlay-sizing every_bar --out /kaggle/working/wf_pairs_4c_fee0_everybar
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --overlay-ablation --reuse-checkpoints --fee-bps 0 --overlay-sizing at_entry --out /kaggle/working/wf_pairs_4c_fee0_atentry
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --overlay-ablation --reuse-checkpoints --fee-bps 4 --overlay-sizing at_entry --out /kaggle/working/wf_pairs_4c_fee4_atentry
!ls -la --time-style=full-iso /kaggle/working/wf_pairs_4c_fee0_atentry/checkpoints/w0_s0/
!for d in fee0_everybar fee0_atentry fee4_atentry; do echo "== $d"; cat /kaggle/working/wf_pairs_4c_$d/summary.txt; done
```

When the runs finish, click Save Version (Quick Save keeps `/kaggle/working` outputs) so the four output directories survive the session. Then download `summary.txt` and `windows.csv` from each.

## Phase 5: QQQ pre-registered holdout

Preregistered QQQ holdout, not yet run. No pairs. One claim on a new asset with a pre-registered 2025 holdout: on QQQ, the LeWM surprise-only overlay with `--overlay-sizing at_entry` improves a simple single-asset strategy versus (a) the same overlay driven by Identity and (b) the raw strategy. A later joint-versus-frozen encoder check is written up below; its code stays off `main` until this holdout runs.

Full text, selection rule, pass bar, and prediction answers: [`prereg/phase5_qqq.md`](prereg/phase5_qqq.md).

### Clock and cost

- Alpaca SIP 30-minute RTH bars (`session=us_equity_rth`), `periods_per_year=3276` (`252 × 13`). Do not annualize with a 24/7 crypto clock.
- Overnight/weekend gaps sit in the first bar of each day. That is intentional.
- Primary cost is **1 bp** per unit `|Δposition|`. **0 bp** is a gross diagnostic only (no commission, spread, slippage, or funding in the model) and is never used for selection.

### Guard scope

The holdout guard stops accidental peeks (2025 bars in a dev run) and mismatched reruns (hand-edited selection, wrong flags, dirty tree, second start into a new `--out`). It does **not** stop deliberate tampering. Confirmed bypasses that leave a fingerprint elsewhere include: deleting `SOURCE.json` then scoring 2025 under the default session; editing `overlay_ablation_paired.csv` and re-running `phase5_select.py` (or rewriting the sha in the selection file); editing `run_args.json` git fields; deleting `HOLDOUT_STARTED.json` or copying the whole `dev_out` and selecting again; forging `SOURCE.json` on another symbol. The integrity record is the git history, `holdout_manifest.json`, the ledger, and the README pre-registration hash. Report any of those actions as a deviation.

If cell 4 is interrupted mid-run, resume the **same** `--out` with `--holdout-resume` (and the same selection). That appends `resumed_at_utc` to the ledger and manifest and continues with `--reuse-checkpoints`. Resuming a different out dir or an edited selection is refused.

### Results (not yet run)

| stage | strategy | comparison | N | mean ΔSharpe | 95% CI | signs | decision |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| dev | not yet run | lewm_surprise − identity_surprise | 30 | not yet run | not yet run | not yet run | not yet run |
| dev | not yet run | lewm_surprise − lewm_none | 30 | not yet run | not yet run | not yet run | not yet run |
| holdout | not yet run | not yet run | 12 | not yet run | not yet run | not yet run | not yet run |

### Kaggle cells

GPU T4, Internet on, Alpaca secrets `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`. Do not download or score 2025 until cell 3 prints `PROCEED`.

**Cell 1 — install and download 2022–2024 only**

```text
%cd /kaggle/working
!test -d fin-lewm-harness || git clone https://github.com/Zachary-Szabo/fin-lewm-harness.git
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e ".[ml]"
import os
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ["ALPACA_API_KEY_ID"] = s.get_secret("ALPACA_API_KEY_ID")
os.environ["ALPACA_API_SECRET_KEY"] = s.get_secret("ALPACA_API_SECRET_KEY")
!python scripts/download_alpaca.py --symbol QQQ --timeframe 30Min --start 2022-01 --end 2024-12 --out data/alpaca
!git log -1 --format='prereg commit: %H %cd' -- prereg/phase5_qqq.md
```

**Cell 2 — dev walk-forward (trains LeWM; hours)**

```text
!python scripts/run_walk_forward.py --data data/alpaca/QQQ/30m --interval 30m --session us_equity_rth --strategies mean_reversion momentum --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --seq-len 16 --fee-bps 1 --overlay-ablation --overlay-sizing at_entry --out /kaggle/working/wf_qqq_30m_dev
!mkdir -p /kaggle/working/wf_qqq_30m_dev_fee0 && cp -rn /kaggle/working/wf_qqq_30m_dev/checkpoints /kaggle/working/wf_qqq_30m_dev_fee0/
!python scripts/run_walk_forward.py --data data/alpaca/QQQ/30m --interval 30m --session us_equity_rth --strategies mean_reversion momentum --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --seq-len 16 --fee-bps 0 --overlay-ablation --overlay-sizing at_entry --reuse-checkpoints --out /kaggle/working/wf_qqq_30m_dev_fee0
!cat /kaggle/working/wf_qqq_30m_dev/summary.txt
```

Save Version after this cell. The fee-0 run is diagnostic only.

**Cell 3 — selection (decides whether cell 4 runs)**

```text
!python scripts/phase5_select.py --dev-out /kaggle/working/wf_qqq_30m_dev --out /kaggle/working/phase5_selection.json
!cat /kaggle/working/phase5_selection.json
```

If it prints `STOP`, do not run cell 4. Save Version after this cell so `phase5_selection.json` survives.

**Cell 4 — 2025 holdout (once, only on PROCEED)**

If the Kaggle session was restarted, `/kaggle/working/wf_qqq_30m_dev` (from the saved version) and `data/alpaca/QQQ/30m` (re-run cell 1) must both exist before cell 4. The holdout reads `dev_out` and the dev `SOURCE.json`.

Re-download 2024-07..2025-12 in one call (`adjustment=all` as-of) into a separate holdout cache so training and test months share one dividend adjustment date.

```text
!python scripts/download_alpaca.py --symbol QQQ --timeframe 30Min --start 2024-07 --end 2025-12 --out data/alpaca_holdout --holdout
!python scripts/run_walk_forward.py --data data/alpaca_holdout/QQQ/30m --interval 30m --session us_equity_rth --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --seq-len 16 --fee-bps 1 --overlay-ablation --overlay-sizing at_entry --holdout --selection /kaggle/working/phase5_selection.json --out /kaggle/working/wf_qqq_30m_holdout
!cat /kaggle/working/wf_qqq_30m_holdout/summary.txt /kaggle/working/wf_qqq_30m_holdout/holdout_manifest.json
```

Save Version immediately. Download `summary.txt`, `overlay_ablation_paired.csv`, `windows.csv`, `holdout_manifest.json`, and `phase5_selection.json`. A second holdout into a **new** `--out` is refused by `HOLDOUT_STARTED.json`. If cell 4 dies mid-run, resume with the same flags plus `--holdout-resume` (same `--out` and selection); that appends `resumed_at_utc` and continues. Deleting the ledger by hand to start over is a visible deviation.

## Joint vs frozen encoder (arXiv 2612.41421)

The code, preregistration, and Kaggle notebook for this check live on branch [`cursor/lewm-joint-vs-frozen-9972`](https://github.com/Zachary-Szabo/fin-lewm-harness/tree/cursor/lewm-joint-vs-frozen-9972) and are kept off `main` until the Phase 5 holdout runs. Links: [preregistration](https://github.com/Zachary-Szabo/fin-lewm-harness/blob/cursor/lewm-joint-vs-frozen-9972/prereg/joint_vs_frozen.md), [Kaggle notebook](https://github.com/Zachary-Szabo/fin-lewm-harness/blob/cursor/lewm-joint-vs-frozen-9972/notebooks/kaggle_joint_vs_frozen.md), [runner](https://github.com/Zachary-Szabo/fin-lewm-harness/blob/cursor/lewm-joint-vs-frozen-9972/scripts/run_joint_vs_frozen.py), [tests](https://github.com/Zachary-Szabo/fin-lewm-harness/blob/cursor/lewm-joint-vs-frozen-9972/tests/test_joint_vs_frozen.py). Results copied onto `main` are in [`docs/results_joint_vs_frozen/`](docs/results_joint_vs_frozen/) and the running log is [`docs/joint_vs_frozen_log.md`](docs/joint_vs_frozen_log.md).

This check asks whether jointly training the small PatchTST encoder with the JEPA prediction objective suppresses linearly readable next-window direction information, while favoring persistent features such as volatility, relative to a two-stage encoder that is pretrained with time-warp view invariance and then frozen. The paper reports that joint optimization "suppresses information about price changes in favor of more persistent features, such as spread and volatility" (Sections 4 and 6). Gate 1 had only measured volatility and a volatility regime, so this experiment added direction AUC and next-window return R².

Zach's preregistered predictions were that frozen (B) would be slightly better on direction AUC and return R², and that joint (A) would stay ahead on vol R² and regime AUC. The Kaggle run used BTCUSDT 5m for 2024, seeds 0–4, `--epochs 20 --patience 5 --pred-hop 1`, GPU and `--amp`. Console output is in `docs/results_joint_vs_frozen/summary_kaggle_2026-12-30.txt`.

Primary contrasts, averaged over the five seeds. Positive direction or return contrasts would mean frozen is better; positive vol or regime contrasts mean joint is better. The 95% intervals are the preregistered paired moving-block bootstrap over test windows (block length 32, 2,000 draws, seed 12345).

| contrast | mean | 95% CI | sign agreement |
| --- | --- | --- | --- |
| direction AUC, B − A | -0.0196 | [-0.0311, -0.0074] | 0/5 |
| return R², B − A | -0.0043 | [-0.0124, 0.0012] | 2/5 |
| vol R², A − B | 0.0849 | [0.0420, 0.1590] | 4/5 |
| regime AUC, A − B | 0.0139 | [0.0098, 0.0179] | 5/5 |

A-last diagnostic: the same conclusion, so A's vol-based epoch selection does not drive the result.

Decision: **not consistent with the paper at this scale**. The direction contrast goes the other way, and its 95% CI excludes 0. Joint A stayed ahead on regime AUC in every seed, and ahead on vol R² in four of five seeds. That is a result on this asset, year, model, and probe setup. It does not show that the paper is wrong, and it does not prove that joint training causes a loss of directional information.

Prediction scorecard:
- Prediction 1 was wrong: B's direction AUC was lower than A's, not higher.
- Prediction 2 had the wrong direction, but the return-R² CI includes 0, so the run does not show a difference.
- Prediction 3 was right: A stayed ahead on vol R² and regime AUC.
- Prediction 4 was right on the Gate 1 scores (vol R² 0.4432 vs about 0.447, regime AUC 0.8601 vs about 0.859) except `best_epoch` was 2 rather than 1.

Limitations:
- The CI covers test-window sampling for these trained models. It does not cover training-seed variation, and five seeds is a small sample.
- One asset and one year of 5-minute OHLCV, versus the paper's 1 Hz quotes and trades on about 3,000 US stocks.
- A small 1-layer PatchTST, and an EMA target encoder in the joint model.
- Linear probes, not a trading policy.
- Time-warp invariance in stage 1 may remove timing information that carries direction. That is a hypothesis and was not tested.
- B seed 4 had an unstable stage-1 vol R² of 0.130, which inflates the vol contrast. As a descriptive note only, A − B vol R² excluding seed 4 is roughly +0.03.
- A seed 0 `best_epoch` was 2 versus the README's 1, likely GPU/AMP nondeterminism; the Gate 1 vol R² and regime AUC still reproduced closely.
