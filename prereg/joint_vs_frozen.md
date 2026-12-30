# Preregistration: joint vs frozen encoder

This addendum is committed **before** any training or probing on real BTC data. Zach's prediction lines at the end stay blank until he fills them in and commits that change himself.

## Question

Does jointly training a small PatchTST encoder with a JEPA prediction objective suppress linearly readable next-window **price-change / direction** information, while favoring persistent features such as **volatility**, relative to a two-stage encoder that is pretrained with a LeJEPA-style view-invariance loss and then frozen?

The existing Gate 1 check only measured next-window volatility and a high-vol regime. Those probes cannot test the directional half of the paper's claim. This experiment adds direction and return probes.

## Paper claims (Merchant, Levy, Balestriero, arXiv 2612.41421)

Quoted from the paper, with section numbers:

- **Section 4, "Representation learning":** a LeJEPA encoder is pretrained on 15-minute views of each stock, "using time warping as the only augmentation". "Each view is normalized independently." "We subsequently freeze the encoder because we observe that jointly optimizing it under the prediction objective suppresses information about price changes in favor of more persistent features, such as spread and volatility." Figure 1 writes the stage-1 loss as `‖za − zb‖² + λ SIGReg(z)`.
- **Section 4, "Predictive world modeling":** with the encoder frozen, a causal transformer predicts the next window's embedding with MSE, on the 64 leading whitened principal components.
- **Section 6, "End-to-end world model training":** "because the encoder also defines the prediction target, it can reduce the prediction loss by discarding information that is difficult to predict but potentially useful for trading. In our experiments, joint training favors persistent features, such as spread and volatility, at the expense of information about price changes."
- **Section 5.1, "Is the dynamics model needed?":** a policy head on the frozen encoder's latest embedding alone "earns almost nothing after costs".

The paper's claim is about directional / price-change information being lost under joint training, while persistent features such as volatility are favored.

## Variants

### Variant A — joint (existing)

`run_training` exactly as it is on `main`. Encoder and predictor are trained together with the EMA target encoder. Best epoch is chosen by validation vol R² (tie-break: lower validation loss). Early stopping uses `patience`. No existing training, probe, model, encoder, feature, SIGReg, filter, or engine source is edited. Variant A imports and calls the current functions.

### Variant B — two-stage frozen

**Stage 1 (LeJEPA-style encoder pretraining).** The same `PatchTSTEncoder` architecture and `d_model=32`, trained alone on pairs of augmented views of the **same** window:

```
loss = MSE(z_view1, z_view2) + lambda_reg * 0.5 * (sigreg(z_view1) + sigreg(z_view2))
```

with the existing `lambda_reg=0.1` and the existing `sigreg`. No predictor, no EMA target, no stop-gradient (both views get gradients, as in LeJEPA). Same windows as joint training: `jepa_starts(0, split.train_limit, seq_len, pred_hop)` for training and `jepa_starts(split.val_start, split.test_start, ...)` for validation. Same `batch_size=64`, `lr=1e-3`, AdamW, same max `epochs` and `patience`.

**Stage 1 checkpoint choice.** Lowest **validation stage-1 loss** (tie: earlier epoch). Stage 1 is **not** chosen by validation vol R²: that would select the frozen encoder for volatility and bias the comparison against the paper's hypothesis. Validation vol R² is recorded each epoch as a diagnostic only.

**Freeze.** After stage 1, copy the chosen encoder weights into `FinancialLeWM.encoder` and `FinancialLeWM.target_encoder`, set `requires_grad_(False)` on both, and keep both in `eval()` mode for all of stage 2.

**Stage 2 (predictor on frozen embeddings).** Train only `predictor` with the existing `forward_loss` (its target is the frozen target encoder, which now equals the frozen encoder). Same windows, batch size, lr, max epochs, patience. Best epoch by lowest validation JEPA prediction loss. Stage 2 does not change the encoder, so it does not change any probe. It exists so that variant B has a working surprise signal for the optional overlay, and so the checkpoint is a complete `FinancialLeWM`. Stage 2 does **not** call `update_target()`.

## Augmentations (stage 1)

Applied to the scaled feature windows. **Monotone time warping only**, matching the paper's "time warping as the only augmentation".

- Grid: positions `u = 0, 1, ..., seq_len-1`. Knots at `u = 0, 4, 8, 12, 15` (3 interior knots) when `seq_len=16`. Each interior knot gets an offset drawn uniformly from `[-2, 2]` bars; the end knots have offset 0. The warped source position is `w(u) = u + offset_interp(u)`, where offsets are linearly interpolated between knots. Because knots are 3–4 bars apart and offsets are within ±2, `w` is strictly increasing; this is asserted.
- Output convention: `out[u] = interp(window, w(u))`, linear interpolation per channel. Pinning the ends means `out[0] = window[0]` and `out[seq_len-1] = window[seq_len-1]`.
- The two views are warped independently, and every view is warped (no identity views).
- Why this is allowed: the warp only reads bars inside the window `[s, s+seq_len)`, and that window ends at or before the decision time of the probe that uses it. Pinning the end keeps the last bar, which is the most recent information, in place.
- Why not other augmentations: cropping can drop the end of the window; jitter adds noise that a small encoder may learn to ignore but changes the feature scale; per-view normalization (which the paper uses) would rescale the volatility channels within each view and could remove exactly the volatility information Gate 1 measures. Our channels are already train-scaled returns and ranges, not price levels, so the paper's reason for per-view normalization (absolute price levels) does not apply.
- Randomness: augmentation seeds are derived from `(seed, epoch, batch index)` so runs are reproducible. For the **validation** stage-1 loss, one fixed set of warps (seeded from the run seed only) is used for every epoch, so epoch comparison is not driven by different random warps.

## Probes

Identical for A and B, on the online encoder latent `model.encode`:

1. Next-window vol R² (existing Gate 1). Label = std of raw log returns over `[s+seq_len, s+2*seq_len)`, ddof 0.
2. Next-window high-vol regime AUC (existing Gate 1). Label = next-window vol above the training median.
3. **New:** next-window return direction AUC. Label = 1 if the sum of raw log returns over `[s+seq_len, s+2*seq_len)` is > 0, else 0. Windows whose next-window summed log return is exactly 0 are dropped from the direction probe only (the count is reported).
4. **New:** next-window return R². Target = the sum of raw log returns over the same next window.

Same window starts, same train/validation/test split, same pipelines (`StandardScaler` + `RidgeCV` with alphas 0.1, 1, 10, 100, or `LogisticRegression(max_iter=400)`), and the same raw-feature baseline row `raw[s+seq_len-1]` as Gate 1. The raw-feature baseline is reported for all four probes. Probe heads are fit on windows whose context **and** label window lie in `[0, train_limit)` and scored on the test tail `[test_start, n_rows)`, exactly as Gate 1 does. Validation is used only for checkpoint choice.

A window starting at `s` uses rows `[s, s+seq_len)` as context. Labels use only the next window.

## Data and split

- Only Binance USDⓈ-M crypto data from 2022-01 through 2024-12.
- Gate 1 comparison: **BTCUSDT 5m, 2024-01-01 through 2024-12-31 UTC**.
- Optional stretch (not started in this task): BTCUSDT 1h, 2022-01 through 2024-12.
- Nothing from 2025 or later, for any symbol. Never QQQ, Alpaca, or Phase 5 holdout data.
- Split: `make_time_split(n_rows, 16, 1, train_frac=0.7, val_frac=0.1)`, exactly as `run_training` does.
- A new data guard lists monthly parquet files by name, opens only months inside `[start, end]`, refuses ranges outside 2022-01..2024-12, refuses QQQ/Alpaca/holdout paths, and refuses frames with timestamps outside the requested window or at/after 2025-01-01 UTC. `load_ohlcv_parquet` is not used on a directory, because it reads every parquet under it.

## Seeds

0, 1, 2, 3, 4 (five). Each seed trains A and B.

## Training budget

`--epochs 20 --patience 5 --pred-hop 1`, matching the README's Gate 1 command (`scripts/train_lewm.py --data ... --epochs 20 --pred-hop 1 --patience 5`). Each stage of B gets the same max epochs and patience as A. B therefore gets up to twice A's epochs in total, and each stage-1 step encodes two views, so B is not compute-starved relative to A. Early stopping means the variants may run different numbers of epochs. Report epochs run, optimizer steps, and wall-clock time for A, B stage 1, and B stage 2, for each seed. Do not tune any hyperparameter (warp strength, lambda, lr) on test results; the values above are fixed here.

## Epoch-selection caveat (report, do not "fix")

Variant A picks its epoch by validation vol R², which favors volatility. That is part of the existing joint pipeline, so it is kept. A's `last.pt` is also saved and probed on the test tail as a **diagnostic** ("A-last"), so we can see whether A's vol-based selection drives any difference.

## Statistics

- Per seed and variant: the four probe scores, plus the raw baseline.
- Primary contrasts, averaged over seeds: `B − A` for direction AUC and for return R²; `A − B` for vol R² and regime AUC (positive means joint is better on volatility, frozen better on direction, as the paper's claim predicts).
- 95% CIs: **paired moving-block bootstrap over test windows**, block length `2 * seq_len = 32` windows (consecutive windows overlap heavily), 2,000 draws, seed 12345. In each draw, resample the same blocks of test windows for every variant and seed, refit nothing (use the already fitted heads' predictions on the resampled windows), recompute each metric, average the contrast over seeds. Report percentile CIs.
- Also report the per-seed contrasts and how many seeds agree in sign.
- The CI covers test-window sampling variation for these trained models. It does **not** cover training-seed variation beyond the five seeds, and five seeds is a small sample.
- Also report, as a diagnostic, the same contrasts with A's `last.pt` ("A-last") in place of A's best checkpoint.

## Decision rules

- "Consistent with the paper" requires **both**: (a) `B − A` on direction AUC or return R² is positive with a 95% CI above 0, **and** (b) `A − B` on vol R² or regime AUC is ≥ 0 (joint not worse on volatility).
- "Partly consistent": exactly one of (a) or (b) holds.
- "Not consistent": neither holds, or the direction contrast goes the other way with its CI excluding 0.
- If all direction AUCs are within about 0.02 of 0.5, say the direction probes found no usable directional information in either encoder, and the test is uninformative about the paper's claim.
- No re-runs with changed settings after seeing test results. Any change after that is a deviation and must be logged as one.
- Results can be "consistent with" or "not consistent with" the paper. They cannot prove the paper's causal claim.

## Known mismatches with the paper

- One crypto perpetual instead of ~3,000 US stocks.
- 5-minute OHLCV bars instead of 1 Hz quotes and trades.
- A small 1-layer PatchTST instead of a ViT-style encoder.
- An EMA target encoder in the joint model.
- A 2-layer MLP predictor instead of a causal transformer over many windows.
- Linear probes instead of a trading policy.
- Stage-1 SIGReg is averaged over the two views; the paper's figure writes `SIGReg(z)` without saying whether it is per view or pooled.
- No per-view normalization (see augmentations).
- The README does not say which seed produced Gate 1 vol R² 0.447 / regime AUC 0.859. This experiment treats seed 0 of variant A as the reproduction check and records a mismatch without failing the run.

## Data limits

- 2022–2024 Binance USDⓈ-M crypto only.
- Never QQQ, never Alpaca, never Phase 5 holdout, never 2025 or later.
- Existing files in `prereg/` other than this addendum, and existing results files, are not modified.

## Deviations

(none yet)

## Zach's predictions (fill in and commit BEFORE any run)

1. Direction AUC, frozen (B) minus joint (A): I expect B to be slightly higher. Joint training lets the encoder discard hard-to-predict price-change information in favor of persistent features like volatility. On 5-minute BTC both AUCs should stay close to 0.5, so I expect only a small gap.
2. Next-window return R², frozen (B) minus joint (A): I expect B to be slightly higher, for the same reason, with both values near zero.
3. Vol R² and regime AUC, joint (A) minus frozen (B): I expect A to stay ahead on both. Joint training pushes the encoder toward persistent features such as volatility and regime, which are easy to predict one step ahead.
4. Will variant A reproduce Gate 1 (vol R² about 0.447, regime AUC about 0.859, best_epoch 1) for seed 0? Yes. Same data, code and seed, so I expect vol R² near 0.447, regime AUC near 0.859, and best epoch 1.
5. What result would change my mind about the story? If B's direction AUC is not above A's (the CI includes or falls below zero) while A still leads on volatility, joint training isn't costing directional information on this data, and the paper's mechanism doesn't show up at my scale.
