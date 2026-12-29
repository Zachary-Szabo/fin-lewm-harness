"""Direction and return probes on the same windows and split as Gate 1.

Vol R² and regime AUC are recomputed here and checked against
``evaluate_gate1`` so this file cannot silently drift from Gate 1.
Private helpers from ``probes.py`` are not imported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lewm_harness.world_model.model import FinancialLeWM
from lewm_harness.world_model.probes import evaluate_gate1

_RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
_GATE1_ATOL = 1e-9


@dataclass(frozen=True)
class ProbeReport:
    vol_r2: float
    baseline_vol_r2: float
    regime_auc: float
    baseline_regime_auc: float
    direction_auc: float
    baseline_direction_auc: float
    return_r2: float
    baseline_return_r2: float
    n_train: int
    n_test: int
    n_direction_train: int
    n_direction_test: int
    n_direction_dropped_train: int
    n_direction_dropped_test: int
    test_starts: np.ndarray
    vol_true: np.ndarray
    vol_pred: np.ndarray
    vol_base_pred: np.ndarray
    regime_true: np.ndarray
    regime_score: np.ndarray
    regime_base_score: np.ndarray
    return_true: np.ndarray
    return_pred: np.ndarray
    return_base_pred: np.ndarray
    direction_true: np.ndarray
    direction_score: np.ndarray
    direction_base_score: np.ndarray
    direction_keep: np.ndarray


def probe_windows(train_limit: int, score_start: int, score_end: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Train windows inside ``[0, train_limit)`` and score windows inside the eval region.

    Same rule as Gate 1: context plus the next full label window must sit
    inside the region.
    """

    return _label_starts(0, train_limit, seq_len), _label_starts(score_start, score_end, seq_len)


def next_window_return(raw: np.ndarray, starts: np.ndarray, seq_len: int) -> np.ndarray:
    """Sum of raw log returns over ``[s+seq_len, s+2*seq_len)``."""

    log_returns = np.asarray(raw[:, 0], dtype=np.float64)
    out = np.empty(len(starts), dtype=np.float64)
    for index, start in enumerate(starts):
        window = log_returns[int(start) + seq_len : int(start) + 2 * seq_len]
        out[index] = float(window.sum()) if window.size else 0.0
    return out


def evaluate_probes(
    model: FinancialLeWM,
    scaled: np.ndarray,
    raw: np.ndarray,
    train_limit: int,
    seq_len: int,
    device: torch.device,
    eval_start: int,
    eval_end: int,
) -> ProbeReport:
    """Fit the four probes on the train region and score the eval region."""

    model.eval()
    train_starts, test_starts = probe_windows(train_limit, eval_start, eval_end, seq_len)
    if train_starts.size < 4 or test_starts.size < 2:
        raise ValueError("not enough rows for a train and test probe split")
    z_train, vol_train, base_train = _design(model, scaled, raw, train_starts, seq_len, device)
    z_test, vol_test, base_test = _design(model, scaled, raw, test_starts, seq_len, device)
    ret_train = next_window_return(raw, train_starts, seq_len)
    ret_test = next_window_return(raw, test_starts, seq_len)

    threshold = float(np.median(vol_train))
    regime_train = (vol_train > threshold).astype(np.int64)
    regime_test = (vol_test > threshold).astype(np.int64)

    vol_model = _ridge_pipeline()
    vol_model.fit(z_train, vol_train)
    baseline_vol = _ridge_pipeline()
    baseline_vol.fit(base_train, vol_train)
    vol_pred = vol_model.predict(z_test)
    vol_base_pred = baseline_vol.predict(base_test)
    vol_r2 = _r2(vol_test, vol_pred)
    baseline_vol_r2 = _r2(vol_test, vol_base_pred)

    regime_auc, regime_score = _fit_auc_scores(z_train, regime_train, z_test, regime_test)
    baseline_regime_auc, regime_base_score = _fit_auc_scores(
        base_train, regime_train, base_test, regime_test
    )

    return_model = _ridge_pipeline()
    return_model.fit(z_train, ret_train)
    baseline_return = _ridge_pipeline()
    baseline_return.fit(base_train, ret_train)
    return_pred = return_model.predict(z_test)
    return_base_pred = baseline_return.predict(base_test)
    return_r2 = _r2(ret_test, return_pred)
    baseline_return_r2 = _r2(ret_test, return_base_pred)

    direction_keep_train = ret_train != 0.0
    direction_keep_test = ret_test != 0.0
    direction_train = (ret_train > 0.0).astype(np.int64)
    direction_test = (ret_test > 0.0).astype(np.int64)
    direction_auc, direction_score_kept = _fit_auc_scores(
        z_train[direction_keep_train],
        direction_train[direction_keep_train],
        z_test[direction_keep_test],
        direction_test[direction_keep_test],
    )
    baseline_direction_auc, direction_base_kept = _fit_auc_scores(
        base_train[direction_keep_train],
        direction_train[direction_keep_train],
        base_test[direction_keep_test],
        direction_test[direction_keep_test],
    )
    direction_score = np.full(test_starts.shape[0], np.nan, dtype=np.float64)
    direction_base_score = np.full(test_starts.shape[0], np.nan, dtype=np.float64)
    direction_score[direction_keep_test] = direction_score_kept
    direction_base_score[direction_keep_test] = direction_base_kept

    gate1 = evaluate_gate1(
        model,
        scaled,
        raw,
        train_limit,
        seq_len,
        device,
        eval_start=eval_start,
        eval_end=eval_end,
    )
    if not _close(vol_r2, gate1.vol_r2) or not _close(regime_auc, gate1.regime_auc):
        raise RuntimeError(
            "direction probes drifted from Gate 1: "
            f"vol_r2 {vol_r2} vs {gate1.vol_r2}, regime_auc {regime_auc} vs {gate1.regime_auc}"
        )
    if not _close(baseline_vol_r2, gate1.baseline_vol_r2) or not _close(
        baseline_regime_auc, gate1.baseline_regime_auc
    ):
        raise RuntimeError("raw-feature Gate 1 baselines drifted from evaluate_gate1")

    return ProbeReport(
        vol_r2=vol_r2,
        baseline_vol_r2=baseline_vol_r2,
        regime_auc=regime_auc,
        baseline_regime_auc=baseline_regime_auc,
        direction_auc=direction_auc,
        baseline_direction_auc=baseline_direction_auc,
        return_r2=return_r2,
        baseline_return_r2=baseline_return_r2,
        n_train=int(train_starts.size),
        n_test=int(test_starts.size),
        n_direction_train=int(direction_keep_train.sum()),
        n_direction_test=int(direction_keep_test.sum()),
        n_direction_dropped_train=int((~direction_keep_train).sum()),
        n_direction_dropped_test=int((~direction_keep_test).sum()),
        test_starts=test_starts,
        vol_true=vol_test,
        vol_pred=np.asarray(vol_pred, dtype=np.float64),
        vol_base_pred=np.asarray(vol_base_pred, dtype=np.float64),
        regime_true=regime_test,
        regime_score=regime_score,
        regime_base_score=regime_base_score,
        return_true=ret_test,
        return_pred=np.asarray(return_pred, dtype=np.float64),
        return_base_pred=np.asarray(return_base_pred, dtype=np.float64),
        direction_true=direction_test,
        direction_score=direction_score,
        direction_base_score=direction_base_score,
        direction_keep=direction_keep_test,
    )


def _close(left: float, right: float) -> bool:
    if np.isnan(left) and np.isnan(right):
        return True
    return bool(np.isfinite(left) and np.isfinite(right) and abs(left - right) <= _GATE1_ATOL)


def _label_starts(region_start: int, region_end: int, seq_len: int) -> np.ndarray:
    last = region_end - 2 * seq_len
    if last < region_start:
        return np.array([], dtype=np.int64)
    return np.arange(region_start, last + 1, dtype=np.int64)


def _design(
    model: FinancialLeWM,
    scaled: np.ndarray,
    raw: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    latents: list[np.ndarray] = []
    targets: list[float] = []
    baseline: list[np.ndarray] = []
    batch = 256
    log_returns = raw[:, 0]
    with torch.no_grad():
        for offset in range(0, len(starts), batch):
            chunk = starts[offset : offset + batch]
            windows = np.stack([scaled[int(s) : int(s) + seq_len] for s in chunk]).astype(np.float32)
            z = model.encode(torch.as_tensor(windows, device=device)).detach().cpu().numpy()
            latents.append(z)
    for start in starts:
        nxt = log_returns[int(start) + seq_len : int(start) + 2 * seq_len]
        targets.append(float(np.std(nxt, ddof=0)) if nxt.size >= 2 else 0.0)
        baseline.append(raw[int(start) + seq_len - 1])
    return np.concatenate(latents, axis=0), np.asarray(targets, dtype=np.float64), np.stack(baseline)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if float(np.var(y_true)) == 0.0:
        return 0.0
    return float(r2_score(y_true, y_pred))


def _ridge_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", RidgeCV(alphas=list(_RIDGE_ALPHAS))),
        ]
    )


def _logistic_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=400)),
        ]
    )


def _fit_auc_scores(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[float, np.ndarray]:
    width = x_train.shape[1] if x_train.ndim == 2 else 1
    if x_train.shape[0] == 0 or len(np.unique(y_train)) < 2:
        return float("nan"), np.full(x_test.shape[0], np.nan, dtype=np.float64)
    pipeline = _logistic_pipeline()
    pipeline.fit(x_train, y_train)
    scores = pipeline.predict_proba(x_test)[:, 1]
    if x_test.shape[0] == 0 or len(np.unique(y_test)) < 2:
        return float("nan"), np.asarray(scores, dtype=np.float64)
    del width
    return float(roc_auc_score(y_test, scores)), np.asarray(scores, dtype=np.float64)
