# Phase 5 pre-registration: QQQ LeWM surprise-only at-entry

Committed before any 2025 holdout data is used. The holdout cell must see this
file's commit as `prereg_commit` and refuse any change under `src/`, `scripts/`,
or `prereg/` since that commit.

## Asset and data

- QQQ, Alpaca SIP, `adjustment=all`, 30-minute regular-session bars (13 per day),
  America/New_York calendar.
- Overnight and weekend gaps are included in the first bar's return.
- `session=us_equity_rth`, `periods_per_year=3276`.

## Strategies

- `mean_reversion` (window 20, z_scale 2) and `momentum` (fast 8, slow 24,
  signal_scale 0.01) at their code defaults. No parameter search.

## Overlay

- Surprise variant (`surprise_scale` 1, threshold 0, no regime pause, no vol
  leg), with `--overlay-sizing at_entry`.

## Filters

- Identity, Kalman and HMM (reported, not primary), and LeWM.
- LeWM: epochs 10, patience 3, seq_len 16, pred_hop 1, seeds 0 1 2, AMP on a
  Kaggle T4.

## Cost

- 1 bp per unit `|Δposition|` is primary.
- 0 bp is a diagnostic only. It is never used for selection or for pass/fail.

## Dev period

- Data 2022-01..2024-12; train 6 / test 1 / step 1 months; test months
  2022-07..2024-12, N = 30 windows.
- Seed-averaged Sharpe per window; paired bootstrap CI (2,000 draws, as in the
  code).

## Candidates

`{mean_reversion, momentum} × {lewm_surprise - identity_surprise, lewm_surprise - lewm_none}`.

## Selection rule

- The candidate with the highest mean paired Sharpe delta at 1 bp.
- Proceed to the holdout only if that candidate's 95% CI lower bound > 0.
  Otherwise the project stops at dev and the result is reported as negative.
- No runner-up, no re-runs, no parameter changes.

## Holdout

- Same code (no change to `src/`, `scripts/` or `prereg/` since the
  pre-registration commit) and same flags, with only the selected strategy.
- Walk-forward through 2025: data 2024-07..2025-12, train on the trailing 6
  months, test each month 2025-01..2025-12, so N = 12. LeWM is retrained each
  window by the same procedure; that is the method, not retuning.
- Run once.

## Pass bar

- The selected comparison's mean paired delta > 0 and its 95% CI excludes 0
  (N = 12) → "supported on holdout".
- Mean > 0 but the CI covers 0 → "directionally consistent, not significant
  (N = 12)".
- Mean ≤ 0 → "not supported".
- Always report N, the sign count, the per-window deltas, the 1 bp and 0 bp
  Sharpes of both arms, and the raw none Sharpe.

## Outcome

Whatever happens, the LeWM project ends here and the next project is the Kalshi
perps Strategy Factory.

## Prediction answers (before any run)

1. **Higher raw (`none`) Sharpe on QQQ 2022–24:** momentum. The 2023–24 bull
   dominates the sample for a trend book; mean reversion is likely weaker
   through the sustained uptrend even if it helps in 2022.
2. **`lewm_surprise - identity_surprise` on dev:** a small positive for mean
   reversion is plausible (~0.1–0.4 Sharpe) if LeWM's surprise is more
   informative than Identity's `|ret|/pred_vol`; near zero or mixed for
   momentum. Uncertainty is high.
3. **Any of the four candidates with `ci_low > 0`?** Possibly not. With
   selection over four noisy estimates and per-window SD ~1–1.5, clearing zero
   is a high bar. Stopping at dev is an acceptable, honest outcome.
4. **Gut for a "real" holdout delta:** mean paired delta around +0.3 or larger
   with a CI that excludes zero at N = 12. The pre-registered pass bar above
   still governs; this is only a gut check.
5. **Why 30-minute bars matter more for LeWM than Identity:** LeWM trains on
   sequences; more bars per train window improve fit and shrink the cold-start
   fraction of each test month. Identity is an online per-bar filter that does
   not need long sequences, so the same clock mainly changes annualization and
   overnight-gap density for it.
