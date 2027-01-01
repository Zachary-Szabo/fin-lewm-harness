# AGENTS.md — fin-lewm-harness

Draft for review. Not committed. Facts below were checked against `main` at `83fa5ac` (2026-12-31) through the GitHub API.

## Purpose and thesis

A leak-free backtest harness that benchmarks a JEPA-style market world model (LeWM, LeJEPA-style with SIGReg) against an identity baseline, a Kalman local-level filter, and a two-state Gaussian HMM, all on the same causal contract. The question is whether LeWM's latent surprise, predicted volatility, and regime probability make a better risk overlay for simple strategies than classical filters. So far the latents carry volatility and regime information (Gate 1), but no strategy is profitable after fees, and the pairs "edge" turned out to be fee drag. A later check of arXiv 2612.41421 (joint vs frozen encoder) was **not consistent** with the paper at this scale. Phase 5 is a preregistered out-of-sample test on QQQ 2025 that has **not yet been run**. None of the results is a claim of trading alpha.

## HARD RULES for agents

1. **Phase 5 holdout lock.** The QQQ 2025 holdout is preregistered in `prereg/phase5_qqq.md`, last committed at `9d7299d`. The holdout guard diffs `src/`, `scripts/`, and `prereg/` between the preregistration commit and HEAD and refuses to run if anything changed. It also requires a clean `git status`. **Do not change anything under `src/`, `scripts/`, or `prereg/` on `main` until the holdout has run** (or Zach decides not to run it). Root files, `docs/`, `tests/`, `README.md`, `LICENSE`, `.gitignore`, and `pyproject.toml` are outside the guarded paths. Verified: `main` differs from `9d7299d` only in those unguarded paths.
   - Detail: the guard resolves the preregistration commit as the latest commit touching `prereg/phase5_qqq.md` (`resolve_prereg_commit`). Editing that file would move the pin, so treat `prereg/` as frozen, not just as "diffed".
2. **Run the holdout once.** Never start a second holdout. Never resume it, and never use `--holdout-resume` or `--reuse-checkpoints` in holdout mode. Never delete `HOLDOUT_STARTED.json` or edit the ledger, manifest, selection file, or `run_args.json`. Any of those is a deviation to report. (See "Rule conflict" below: the README and prereg text still describe `--holdout-resume`.)
3. **Never read 2025 data outside the holdout procedure.** Dev downloads stop at 2024-12. Do not download or score 2025 until the selection step prints `PROCEED`.
4. **Selection decides.** Run the holdout only if `scripts/phase5_select.py` prints `PROCEED` (chosen candidate has N = 30 and `ci_low > 0`). On `STOP`, stop and report. No runner-up, no re-runs, no parameter changes.
5. **Joint-vs-frozen branch stays unmerged.** `cursor/lewm-joint-vs-frozen-9972` (tip `08eb7f8`) holds that experiment's code, preregistration, and notebook. It stays unmerged until after Phase 5, because merging it would change `src/`, `scripts/`, and `prereg/`. Its write-up and results are already copied to `main` under `docs/`.
6. **Preregister before any run.** Write predictions down, and commit them, before computing results. Zach writes his predictions in his own words.
7. **Keys.** Alpaca keys (`ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`) live only in Kaggle secrets or environment variables, never in code, files, or chat.
8. **Review.** Zach reviews before anything merges. Work on a branch and open a PR; do not merge.
9. **Log long work.** Keep a running log (for example `docs/<topic>_log.md`) with what was done, commands, test counts, commits, and deviations, so the work can resume if it stops.
10. **Report honestly.** Report negative results as negative. Do not relax a rule after seeing results.

## Repo map

- `src/lewm_harness/engine/`: `backtester.py`, `bars.py`, `metrics.py`, `monte_carlo.py`, `walk_forward.py`, `monthly_walk.py` (monthly walk-forward, pairs, overlay ablation), `phase5.py` (selection, prereg checks), `holdout.py` (Phase 5 guards).
- `src/lewm_harness/filters/`: `identity.py`, `kalman.py`, `hmm.py`, `lewm.py`, `base.py` (`apply_overlay`), `lewm_stub.py`.
- `src/lewm_harness/strategies/`: `mean_reversion.py`, `momentum.py`, `stat_arb.py` (single-asset spread fade; `StatArbStrategy` is a deprecated alias), `pairs.py` (two-leg BTC/ETH book).
- `src/lewm_harness/world_model/`: `encoder.py` (PatchTST), `model.py`, `sigreg.py`, `train.py`, `features.py`, `probes.py` (Gate 1).
- `src/lewm_harness/data/`: `binance.py`, `alpaca.py`, `markov.py` (synthetic regimes).
- `scripts/`: `run_benchmark.py`, `train_lewm.py`, `run_walk_forward.py`, `plot_walk_forward.py`, `download_binance.py`, `download_alpaca.py`, `phase5_select.py`.
- `tests/`: `test_no_lookahead.py`, `test_engine.py`, `test_world_model.py`, `test_binance.py`, `test_markov.py`, `test_phase3.py`, `test_phase4.py`, `test_phase4b.py`, `test_phase4c.py`, `test_phase5.py`.
- `prereg/phase5_qqq.md`: Phase 5 preregistration and Zach's prediction answers (2026-12-04).
- Results live in `README.md` (tables per phase) and `docs/results_joint_vs_frozen/` (Kaggle CSVs, histories, `summary_kaggle_2026-12-30.txt`). Running log: `docs/joint_vs_frozen_log.md`. Run outputs (`data/`, checkpoints, `*.pt`, `*.npz`) are gitignored.
- Branches: `main` `83fa5ac`; `cursor/lewm-joint-vs-frozen-9972` `08eb7f8` (unmerged experiment code); `cursor/repo-cleanup-docs-9972` `4f48034` (cleanup branch, merged via PR #9).

## Setup, test, run

Python 3.11 or newer.

```bash
python3 -m pip install -e ".[ml,dev]"
python3 -m pytest -v
python3 scripts/run_benchmark.py
```

Extras: `[ml]` PyTorch, `[dev]` pytest, `[plot]` matplotlib, `[stats]` statsmodels. Last recorded suite on `main`: 109 passed (joint-vs-frozen branch: 134 passed).

World-model smoke and downloads (from the README):

```bash
python3 scripts/train_lewm.py --synthetic-smoke --device cpu --epochs 2 --pred-hop 1 --out checkpoint.pt
python3 scripts/download_binance.py --symbols BTCUSDT ETHUSDT --interval 5m --start 2022-01 --end 2024-12 --out data/binance
```

Phase 5 on Kaggle (T4 GPU, Internet on, Alpaca secrets attached). Summary of the README cells; follow the README text exactly:

1. Clone, check out `main`, `pip install -q -e ".[ml]"`, load the Alpaca secrets into env vars, then
   `python scripts/download_alpaca.py --symbol QQQ --timeframe 30Min --start 2022-01 --end 2024-12 --out data/alpaca`
2. Dev walk-forward:
   `python scripts/run_walk_forward.py --data data/alpaca/QQQ/30m --interval 30m --session us_equity_rth --strategies mean_reversion momentum --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --seq-len 16 --fee-bps 1 --overlay-ablation --overlay-sizing at_entry --out /kaggle/working/wf_qqq_30m_dev`
   plus the same with `--fee-bps 0 --reuse-checkpoints` into `wf_qqq_30m_dev_fee0` (diagnostic only). Save Version.
3. `python scripts/phase5_select.py --dev-out /kaggle/working/wf_qqq_30m_dev --out /kaggle/working/phase5_selection.json`. Save Version. On `STOP`, stop.
4. Only on `PROCEED`:
   `python scripts/download_alpaca.py --symbol QQQ --timeframe 30Min --start 2024-07 --end 2025-12 --out data/alpaca_holdout --holdout`
   `python scripts/run_walk_forward.py --data data/alpaca_holdout/QQQ/30m --interval 30m --session us_equity_rth --device cuda --amp --epochs 10 --patience 3 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --seq-len 16 --fee-bps 1 --overlay-ablation --overlay-sizing at_entry --holdout --selection /kaggle/working/phase5_selection.json --out /kaggle/working/wf_qqq_30m_holdout`
   Save Version immediately.

## Results so far

- **Synthetic benchmark** (defaults, 1 bp): spread_reversion walk-forward Sharpe about 1.86–2.17; momentum about −0.05 to 0.15; mean reversion negative. Synthetic only, not a preview of real data.
- **Gate 1**, BTC 5-minute 2024, held-out tail of one training run: next-window vol R² **0.447** vs **0.368** for the raw-feature probe; regime AUC **0.859** vs **0.835**. A representation check, not a trading result.
- **BTC 5-minute 2024, 4 bp:** every strategy × filter Sharpe about −14 to −47; at 0 bp about 0. No gross edge.
- **BTCUSDT 1-hour, test months 2022-07..2024-12, 30 windows, 4 bp, one seed:** every strategy × filter mean Sharpe is negative. Best LeWM cell: momentum **−0.88**. LeWM beat HMM on mean reversion and spread reversion (CIs above 0), but HMM is the weakest filter and pays more fees. Against identity, only spread reversion's CI excludes 0 ([0.09, 1.35]), and it would not survive a Bonferroni correction over nine comparisons. LeWM's worst-window drawdown is higher than identity's on two of three books.
- **BTC/ETH 1-hour pairs (Phase 4b/4c):** no gross edge. The full overlay's roughly −2.7 to −4.2 Sharpe gap vs the raw book at 4 bp is mostly fees from per-bar resizing. `at_entry` removes that churn penalty (local prototype, no LeWM). The Phase 4c Kaggle fee × sizing runs are marked "not run" in the README, and the README says LeWM Kaggle numbers for the pairs book are not in the file.
- **Joint vs frozen encoder** (BTCUSDT 5m, 2024, seeds 0–4):

  | contrast | mean | 95% CI | sign agreement |
  | --- | ---: | --- | --- |
  | direction AUC, B − A | −0.0196 | [−0.0311, −0.0074] | 0/5 |
  | return R², B − A | −0.0043 | [−0.0124, 0.0012] | 2/5 |
  | vol R², A − B | 0.0849 | [0.0420, 0.1590] | 4/5 |
  | regime AUC, A − B | 0.0139 | [0.0098, 0.0179] | 5/5 |

  Decision: **not consistent** with arXiv 2612.41421 at this scale. Predictions 1 and 2 were wrong; 3 was right; 4 reproduced Gate 1 (vol R² 0.4432, regime AUC 0.8601) except `best_epoch` 2 vs 1. Limitations include five seeds, one asset and year, a small model, and linear probes. B seed 4's stage-1 vol R² was unstable (0.130).
- **Phase 5:** not yet run. The README results table says "not yet run".

The headline numbers in the brief match the repo.

## Open questions and next steps

- Run Phase 5 dev, read the selection with Zach, and run the holdout only on `PROCEED`.
- The preregistration says: "Whatever happens, the LeWM project ends here and the next project is the Kalshi perps Strategy Factory."
- After Phase 5, the joint-vs-frozen code can be merged to `main` (stated in the README: kept off `main` until the holdout runs).
- README "Next steps" from Phase 3: more seeds, ETHUSDT, block bootstrap and multiple-testing correction, slippage and funding, stronger strategies, GPU-vectorized scoring.
- The Phase 4c Kaggle fee × sizing runs are listed as not run. Whether they still matter is Zach's call (inferred).

## Rule conflict

- The README (Phase 5 cells) and `prereg/phase5_qqq.md` say an interrupted holdout "may resume the same `--out` with `--holdout-resume`". A later instruction relayed to Zach (updated Kaggle cells, around 2026-12-31) says never resume, and notes the README still mentions resuming. This file follows the stricter rule: never resume. Zach should decide whether to edit the README wording, which is allowed because `README.md` is not guarded.

## Working style

Zach wants coding to be a learning experience: explain the concept, then ask him to predict the outcome before a run. He prefers detailed step-by-step prompts (for example cells to paste into Kaggle or Cursor) over code dropped into chat. He records his own predictions in his own words; polish wording only, never change the meaning.
