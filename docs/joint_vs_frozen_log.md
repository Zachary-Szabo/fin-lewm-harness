# Joint vs frozen encoder — running log

- Date: 2026-12-29
- Base commit: `9d7299dde880be26e808839df9b154d3d6801221` (`main`)
- Branch: `cursor/lewm-joint-vs-frozen-9972`
- Scope: Steps 0–7 only. No real BTC data, no 2025 data, no QQQ/Alpaca/Phase 5 holdout. Zach fills in predictions and runs on Kaggle.

## Checklist

- [x] Step 0: branch and log
- [x] Step 1: preregistration addendum
- [ ] Step 2: data guard
- [ ] Step 3: augmentations
- [ ] Step 4: two-stage frozen training
- [ ] Step 5: direction probes and variant A wrapper
- [ ] Step 6: comparison runner, bootstrap, CLI, Kaggle entry
- [ ] Step 7: synthetic smoke and readiness check
- [ ] Step 8: after Zach's Kaggle run (not in this task)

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

Commit: recorded after this step's commit (see Step 2 entry).

Next: Step 2 — data guard. Code steps 2–6 may continue on synthetic data only. Real BTC runs wait until Zach fills in and commits his predictions.
