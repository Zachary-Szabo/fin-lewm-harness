# fin-lewm-harness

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

From the repository root. The benchmark script puts `src` on `sys.path`; pytest does the same via `pyproject.toml`.

```bash
python3 -m pytest -v
python3 scripts/run_benchmark.py
```

The world model is an optional extra. It trains on CPU without a GPU:

```bash
python3 -m pip install -e ".[ml]"
python3 scripts/train_lewm.py --synthetic-smoke --device cpu --epochs 2 --pred-hop 1 --out checkpoint.pt
python3 scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 5m --start 2023-01 --end 2025-12 --out data/binance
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
python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 5m --start 2023-01 --end 2025-12 --out /kaggle/working/data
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

`scripts/plot_walk_forward.py` reads a `windows.csv` from this harness and writes two figures per strategy: a grouped bar chart of the per-window LeWM-minus-baseline Sharpe, and the cumulative sum of those deltas. Generate them from the real CSV. The images are not in the repo.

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

`--seeds` stays a list. Use more than one seed on a real run. The summary still prints LeWM minus each baseline, with N, the sign count (ties within `1e-9` counted as zero), the per-window Sharpe deltas, the mean total-return delta, and a bootstrap CI only when N is at least 8. `windows.csv` also records `n_trades` (bars where size changed, including rebalances), `n_entries` (flat-to-invested transitions; a direct sign flip with no flat bar is not an entry), `active_fraction`, and for the pairs book the start-of-test hedge, optional end-of-test beta, train-spread persistence, and mean gross exposure. Train-spread ADF needs statsmodels; without it the statistic is NaN and the AR(1) half-life is still reported. An ADF on an OLS residual should be read against Engle-Granger critical values (about -3.34 at 5% for two series with a constant), not the ordinary -2.86 unit-root cutoff. That cutoff fits `train_ols` (one residual). For `expanding_ols` / `rolling_ols` the train spread is not a single OLS residual, so the cutoff is only approximate there.

No BTC/ETH numbers are in this file yet. A Kaggle notebook cell for the 1-hour run:

```text
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e .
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

Ablation rows are not mixed into `lewm_minus_baseline`. The full-overlay rows stay bit-identical to a run without `--overlay-ablation`. The summary adds `overlay_ablation_paired`: for each strategy and each variant `v`, LeWM_v minus each baseline_v at the same overlay; for each filter `f` and partial variant `v`, f_v minus f_full and f_v minus none; and for the whole overlay, `f_full - f_none` (positive mean means the full overlay beat the raw book). CSV `comparison` strings are always `left - right`. Signs use the same `1e-9` tie rule; the bootstrap CI appears only when N is at least 8. `overlay_activity` lists mean turnover, active fraction, total return, gross exposure, n_trades, and n_entries per strategy × filter × overlay. Those tables are also written as `overlay_ablation_paired.csv` and `overlay_activity.csv`.

Checkpoints live under `<out>/checkpoints`, so a new `--out` has nothing to reuse until you copy them. Reuse a finished Phase 4 run:

```text
%cd /kaggle/working/fin-lewm-harness
!git fetch origin && git checkout main && git pull && pip install -q -e .
!test -d data/binance/BTCUSDT/1h && test -d data/binance/ETHUSDT/1h || python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 1h --start 2022-01 --end 2024-12 --out data/binance
!mkdir -p /kaggle/working/wf_btc_eth_1h_pairs_ablation && cp -rn /kaggle/working/wf_btc_eth_1h_pairs/checkpoints /kaggle/working/wf_btc_eth_1h_pairs_ablation/
!python scripts/run_walk_forward.py --data data/binance --pair BTCUSDT ETHUSDT --interval 1h --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --hedge-mode train_ols --filter-on spread --fee-bps 4 --overlay-ablation --reuse-checkpoints --out /kaggle/working/wf_btc_eth_1h_pairs_ablation
```

If the Phase 4 output only exists in a saved notebook version, attach it as input and copy from `/kaggle/input/<slug>/wf_btc_eth_1h_pairs/checkpoints` instead. The flags must match the Phase 4 run exactly (epochs, patience, seeds, months, hedge, filter-on, amp) or the hash will not match and it will retrain. `fee-bps` does not affect the hash.
