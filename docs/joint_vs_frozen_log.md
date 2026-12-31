# Joint vs frozen encoder — running log

- Date: 2026-12-29
- Base commit: `9d7299dde880be26e808839df9b154d3d6801221` (`main`)
- Branch: `cursor/lewm-joint-vs-frozen-9972`
- Scope: Steps 0–8. The real-data Kaggle run is recorded in Step 8. No 2025 data, no QQQ/Alpaca/Phase 5 holdout.

## Checklist

- [x] Step 0: branch and log
- [x] Step 1: preregistration addendum
- [x] Step 2: data guard
- [x] Step 3: augmentations
- [x] Step 4: two-stage frozen training
- [x] Step 5: direction probes and variant A wrapper
- [x] Step 6: comparison runner, bootstrap, CLI, Kaggle entry
- [x] Step 7: synthetic smoke and readiness check
- [x] Step 8: after Zach's Kaggle run

## Step 0: branch and log

What was done:
- Fetched and confirmed `main` at `9d7299d` (`prereg/phase5_qqq.md` present).
- Created branch `cursor/lewm-joint-vs-frozen-9972` from `main`.
- Created this log.
- Installed `pip install -e ".[ml]"` because the VM had no project dependencies (deviation: environment setup, not a code change).
- Ran the full pytest suite as the baseline. No training or probing on real data.

Commands:
```
git checkout main && git pull origin main && git checkout -b cursor/lewm-joint-vs-frozen-9972
python3 -m pip install -e ".[ml]"
python3 -m pytest -q
```

Pytest: `109 passed in 39.26s`

Commit: `fde5479c51700ced35f3f059c979ec7276642f96`

## Step 1: preregistration addendum

What was done:
- Created `prereg/joint_vs_frozen.md` with the question, paper claims, variants A and B, augmentations, checkpoint rules, probes, data and split, seeds, budget, statistics, decision rules, known mismatches, epoch-selection caveat, data limits, and an empty deviations section.
- Left Zach's five prediction lines as the blank template. They were not filled in.
- No training or probing was run.

Commands:
```
python3 -m pytest -q
```

Pytest: `109 passed in 38.34s`

Commit: `75d52e5b80b156f47afc6dcd5207c50364863e24`

## Step 2: data guard

What was done:
- Added `src/lewm_harness/world_model/jvf_guard.py` with `check_month_files`, `load_months`, and `assert_allowed_frame`.
- Added guard tests in `tests/test_joint_vs_frozen.py`. Tests use synthetic monthly parquet only. A dummy file named `BTCUSDT-5m-2025-01.parquet` is listed by name and never opened.
- Did not call `load_ohlcv_parquet` on a directory from the guard. Did not edit `binance.py`. Did not download or load real BTC data, so cached monthly column names were not observed on disk. `load_months` prints those names when a real run happens.
- Deviation: if the given directory has no `*.parquet` files of its own, the guard lists nested `*.parquet` files by name so `--data` can be the download root (`.../BTCUSDT/5m` still works). Files outside `[start, end]` are still never opened.

Commands:
```
python3 -m pytest -q tests/test_joint_vs_frozen.py
python3 -m pytest -q
```

Pytest: `118 passed in 39.76s`

Commit: `60a04f1007196a79e69b6595d7e3b5550825d768`

## Step 3: monotone time-warp augmentation

What was done:
- Added `src/lewm_harness/world_model/augment.py` with `time_warp` and `warp_source_positions`.
- Knots for `seq_len=16` are `0, 4, 8, 12, 15`. Interior offsets are uniform in `[-2, 2]`. Ends are pinned. Output is linear interpolation per channel.
- Added warp tests: shape, pinned ends, strictly increasing map, no dependence on data outside the window, seed repeatability, values inside per-channel min/max.
- Deviation: the prompt says knots 3–4 bars apart with offsets in `[-2, 2]` make `w` strictly increasing. Adjacent offsets of `+2` and `-2` can make the slope zero on a 4-bar gap, and the last gap is 3 bars, so a draw can fail the strict-increase check. Invalid draws are discarded and redrawn (up to 64 times) so the asserted map stays strictly increasing.

Commands:
```
python3 -m pytest -q tests/test_joint_vs_frozen.py
python3 -m pytest -q
```

Pytest: `123 passed in 38.74s`

Commit: `f8f605e52bf9c6da59f24086eb502805a822dca9`

## Step 4: two-stage frozen encoder training

What was done:
- Added `src/lewm_harness/world_model/frozen_train.py` with `stage1_loss`, `train_stage1`, `train_stage2`, and `run_frozen_training`.
- Stage 1 uses the same encoder architecture, windows, batch size, lr, AdamW, max epochs, and patience as joint training. Checkpoint choice is lowest validation stage-1 loss (tie: earlier epoch). Validation vol R² is a diagnostic only. Validation warps are fixed from the run seed.
- Stage 2 copies the chosen encoder into `encoder` and `target_encoder`, freezes both, keeps them in `eval()`, trains only the predictor, and does not call `update_target()`.
- `run_frozen_training` uses the same split and features as `run_training`, fits Gate 1 heads with `evaluate_gate1`, and saves a version-2 checkpoint.
- Tests cover frozen weights, `requires_grad` / `.grad`, predictor-only updates, split isolation, test-tail independence, and `load_checkpoint` / `LeWMFilter`.
- Training in tests used synthetic Markov frames only.

Commands:
```
python3 -m pytest -q tests/test_joint_vs_frozen.py
python3 -m pytest -q
```

Pytest: `127 passed in 39.14s`

Commit: `5171eafcf5c509e77df2ff99fe8b10158e9393af`

## Step 5: direction and return probes

What was done:
- Added `src/lewm_harness/world_model/direction_probes.py` with `probe_windows`, `next_window_return`, and `evaluate_probes`.
- Reimplemented Gate 1 windowing and pipelines in the new file. Did not import private helpers from `probes.py` in library code.
- `evaluate_probes` calls `evaluate_gate1` and requires vol R² and regime AUC to match within 1e-9.
- Exact-zero next-window returns are dropped from the direction probe only.
- Tests cover label alignment, rows after the label window, train-only fit, Gate 1 match, and zero-return drops. All training used synthetic frames.

Commands:
```
python3 -m pytest -q tests/test_joint_vs_frozen.py
python3 -m pytest -q
```

Pytest: `131 passed in 39.61s`

Commit: `56c5e36a25cf998c6b764d88a5bbbfb0de41c356`

## Step 6: comparison runner, bootstrap, CLI, Kaggle entry

What was done:
- Added `src/lewm_harness/world_model/jvf_compare.py` with the paired moving-block bootstrap (block length 32, 2,000 draws, seed 12345), seed averaging, and the preregistered decision rule.
- Added `scripts/run_joint_vs_frozen.py`. Real-data runs refuse blank predictions or an uncommitted prereg file. Synthetic smoke is allowed without predictions. Each seed writes A, B, and A-last probes, then `per_seed.csv`. `--resume` skips finished seeds.
- Added `notebooks/kaggle_joint_vs_frozen.md` with copy-paste Kaggle cells. Download is pinned to BTCUSDT 5m, 2024-01..2024-12.
- Tests: synthetic CPU smoke writes all files; identical bootstrap inputs give a zero-width CI at 0; blank predictions block a real-data run; resume skips a finished seed.
- No real BTC data was loaded. The smoke run appended a results block to this log; the test restored the log afterward so this step's commit stays clean.

Commands:
```
python3 -m pytest -q tests/test_joint_vs_frozen.py
python3 -m pytest -q
```

Pytest: `134 passed in 51.18s`

Commit: `b17e9428c3215764fd1aa00dde1639bd789ca35f`

## Step 7: synthetic smoke and readiness check

What was done:
- Ran the synthetic CPU smoke command below. `--n-steps 600` was long enough for the split and for a block length of 32 (149 test windows).
- Confirmed outputs: `per_seed.csv`, `summary.csv`, `contrasts.csv`, `summary.txt`, `run_args.json`, per-window prediction files, and `A_seed*` / `B_seed*` directories.
- `git diff main --stat` shows only new files. `prereg/phase5_qqq.md` is untouched. No existing source, test, prereg, or results file was modified.
- Zach's prediction lines in `prereg/joint_vs_frozen.md` are still blank.
- Stopped here. No real BTC data was loaded. Step 8 was not started.

Commands:
```
python3 scripts/run_joint_vs_frozen.py --synthetic-smoke --device cpu --epochs 2 --n-steps 600 --seeds 0 1 --out /tmp/jvf_smoke
git diff main --stat
python3 -m pytest -q
```

Smoke timing: `elapsed_sec=52.30`

Smoke output (synthetic plumbing only; not a test of the paper's claim):
```
seed 0 Gate 1 sanity: A vol_r2=-0.2221 (README 0.447) regime_auc=0.4276 (README 0.859) best_epoch=1 (README 1)
seed=0 A vol_r2=-0.2221 dir_auc=0.4946 B vol_r2=-0.2432 dir_auc=0.5049
seed=1 A vol_r2=-0.2359 dir_auc=0.5049 B vol_r2=-0.2689 dir_auc=0.5218
decision=partly consistent
```

The README Gate 1 numbers are from real BTCUSDT 5m 2024. The synthetic mismatch is expected.

Pytest: `134 passed in 51.90s`

Commit: recorded after this step's commit in the agent report.

## Run results

out=/tmp/jvf_smoke
synthetic_smoke=True
seed 0 Gate 1 sanity: A vol_r2=-0.2221 (README 0.447) regime_auc=0.4276 (README 0.859) best_epoch=1 (README 1)
decision=partly consistent
reason=exactly one of (a) or (b) holds

Next action is Zach's: fill in the five prediction lines in `prereg/joint_vs_frozen.md`, commit that change, then run on Kaggle with the cells in `notebooks/kaggle_joint_vs_frozen.md`. Do not start Step 8 until those Kaggle outputs exist.

## Deviations

- Environment: installed `pip install -e ".[ml]"` because the VM had no project dependencies.
- Guard: if the given directory has no `*.parquet` files of its own, nested monthly files are listed by name so `--data` can be the download root. Files outside `[start, end]` are still never opened.
- Time warp: a `[-2, 2]` offset draw can fail the strict-increase check, so invalid draws are redrawn.
- Cached monthly parquet column names were not observed, because no real Binance files were downloaded or loaded.

Zach's predictions were committed in `9d3e320fbfab5f53df13aa03e4405360bfeeb198`.

## Step 8: Kaggle results

What was done:
- Zach ran the real-data comparison on Kaggle: BTCUSDT 5m 2024, seeds 0–4, epochs 20, patience 5, pred-hop 1, GPU with `--amp`.
- Saved the console output verbatim as `docs/results_joint_vs_frozen/summary_kaggle_2026-12-30.txt`.
- Did not re-run training or any real-data job. Did not change settings. Did not edit `prereg/joint_vs_frozen.md`.
- Copied `per_seed.csv`, `contrasts.csv`, `summary.csv`, `summary.txt`, `run_args.json`, and the per-seed history files into `docs/results_joint_vs_frozen/kaggle_2026-12-30/`. Per-window `.npz` files stay in Zach's Kaggle saved version.

Decision: **not consistent**. Reason from the runner: the direction contrast goes the other way with its CI excluding 0.

Primary contrasts (A best checkpoint), seed-averaged:

| contrast | mean | 95% CI | sign agreement |
| --- | --- | --- | --- |
| direction AUC, B − A | -0.019646 | [-0.031123, -0.007434] | 0/5 |
| return R², B − A | -0.004325 | [-0.012450, 0.001246] | 2/5 |
| vol R², A − B | 0.084906 | [0.042038, 0.159040] | 4/5 |
| regime AUC, A − B | 0.013900 | [0.009802, 0.017925] | 5/5 |

A-last diagnostic: same conclusion (direction B − A mean -0.018112, CI [-0.030007, -0.005604]). A's vol-based epoch selection does not drive the result.

Logged notes and deviations:
- A seed 0 `best_epoch` was 2 vs README 1. Vol R² 0.4432 vs 0.447 and regime AUC 0.8601 vs 0.859 reproduced closely. The epoch mismatch is likely GPU/AMP nondeterminism.
- Parquet columns observed: `['ts', 'open', 'high', 'low', 'close', 'volume', 'ret']`.
- B seed 4 had an unstable stage-1 result (vol R² 0.130), which inflates the vol contrast. Descriptive note only, not a re-analysis: A − B vol R² excluding seed 4 is roughly +0.03.
- `B_seed4/stage1_history.csv` shows stage 1 ran all 20 epochs with no early stop and no loss spike; it selected epoch 19 by lowest validation stage-1 loss, while diagnostic val vol R² drifted from about 0.197 at epoch 1 to about 0.106 at epoch 20.
- The CI covers test-window sampling, not training-seed variation. Five seeds is a small sample.

These results can be described as not consistent with the paper at this scale. They do not show that the paper is wrong, and they do not prove a causal claim about joint training.

Commands:
```
python3 -m pytest -q
```

Pytest: `134 passed in 53.65s`

The README section was added after this log. No further training.
