# Phase 5 pre-registration: QQQ LeWM surprise-only at-entry

Committed before any 2025 holdout data is used. The holdout cell must see this
file's commit as `prereg_commit` and refuse any change under `src/`, `scripts/`,
or `prereg/` since that commit.

## Asset and data

- QQQ, Alpaca SIP, `adjustment=all`, 30-minute regular-session bars (13 per day),
  America/New_York calendar.
- Overnight and weekend gaps are included in the first bar's return.
- The last kept RTH bar starts at 15:30 ET; the 16:00:00 closing-auction print
  falls in the next bar and is excluded.
- `adjustment=all` back-adjusts with dividends known at download time. The
  holdout cell re-downloads 2024-07..2025-12 in one call into
  `data/alpaca_holdout` so training and test months share one as-of date.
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

## Guard scope

The holdout guard stops accidental peeks and mismatched reruns. It does not
stop deliberate tampering (for example deleting `SOURCE.json`, rewriting the
paired CSV and re-selecting, editing `run_args.json` git fields, deleting or
copying the ledger / `dev_out`, or forging `SOURCE.json`). The integrity
record is the git history, `holdout_manifest.json`, `HOLDOUT_STARTED.json`,
and the README pre-registration hash. Report any of those actions as a
deviation. An interrupted holdout may resume the same `--out` with
`--holdout-resume`; starting fresh after deleting the ledger is a deviation.

## Outcome

Whatever happens, the LeWM project ends here and the next project is the Kalshi
perps Strategy Factory.

## Prediction answers (before any run)

Written by Zach, 2026-12-04, before any Phase 5 dev or holdout run.

1. Mean reversion will have the higher raw (`none`) Sharpe on QQQ 2022–24,
   but I expect both strategies to lose money at 1 bp (raw Sharpe < 0).
2. Yes, I expect `lewm_surprise - identity_surprise` to be slightly positive,
   roughly +0.1 to +0.3 Sharpe, mostly for mean reversion. I think most of the
   gain comes from trading less (smaller position changes, so lower fees),
   not from LeWM predicting returns better.
3. Probably not. I expect the CIs to cover 0 for all 4 candidates, so the
   project likely ends at dev. I'm OK with that outcome; a clean,
   pre-registered negative result is still a valid result.
4. A holdout mean delta of at least +0.3 Sharpe with the 95% CI excluding 0
   (N = 12). A positive mean with a CI that covers 0 is not "real".
5. LeWM is a learned model, so it needs many training samples. 30-minute bars
   give ~13x more samples per 6-month window than daily bars (~1,600 vs ~125).
   Identity has no parameters to fit, so bar count doesn't change how well it
   works, only how many trades it makes.
