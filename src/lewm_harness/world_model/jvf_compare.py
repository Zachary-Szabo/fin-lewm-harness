"""Paired moving-block bootstrap and decision rules for joint vs frozen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

BOOTSTRAP_SEED = 12345
DEFAULT_DRAWS = 2000
DEFAULT_BLOCK_LEN = 32


@dataclass(frozen=True)
class WindowPredictions:
    vol_true: np.ndarray
    vol_pred: np.ndarray
    regime_true: np.ndarray
    regime_score: np.ndarray
    return_true: np.ndarray
    return_pred: np.ndarray
    direction_true: np.ndarray
    direction_score: np.ndarray
    direction_keep: np.ndarray


@dataclass(frozen=True)
class ContrastResult:
    name: str
    mean: float
    ci_low: float
    ci_high: float
    per_seed: tuple[float, ...]
    n_agree_positive: int
    n_seeds: int


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0 or float(np.var(y_true)) == 0.0:
        return 0.0
    return float(r2_score(y_true, y_pred))


def auc_safe(y_true: np.ndarray, scores: np.ndarray) -> float:
    if y_true.size == 0 or scores.size == 0:
        return float("nan")
    if len(np.unique(y_true)) < 2:
        return float("nan")
    finite = np.isfinite(scores)
    if finite.sum() < 2 or len(np.unique(y_true[finite])) < 2:
        return float("nan")
    return float(roc_auc_score(y_true[finite], scores[finite]))


def metric_bundle(pred: WindowPredictions, index: np.ndarray | None = None) -> dict[str, float]:
    if index is None:
        index = np.arange(pred.vol_true.shape[0])
    keep = pred.direction_keep[index]
    direction_true = pred.direction_true[index][keep]
    direction_score = pred.direction_score[index][keep]
    return {
        "vol_r2": r2_score_safe(pred.vol_true[index], pred.vol_pred[index]),
        "regime_auc": auc_safe(pred.regime_true[index], pred.regime_score[index]),
        "direction_auc": auc_safe(direction_true, direction_score),
        "return_r2": r2_score_safe(pred.return_true[index], pred.return_pred[index]),
    }


def moving_block_indices(n_windows: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    if n_windows < 1:
        raise ValueError("need at least one test window")
    if block_len < 1:
        raise ValueError("block_len must be positive")
    if n_windows < block_len:
        raise ValueError(
            f"need at least {block_len} test windows for a block bootstrap, got {n_windows}"
        )
    n_blocks = int(np.ceil(n_windows / block_len))
    max_start = n_windows - block_len
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    pieces = [np.arange(int(start), int(start) + block_len) for start in starts]
    return np.concatenate(pieces)[:n_windows]


def seed_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(finite.mean())


def paired_block_bootstrap(
    variant_a: list[WindowPredictions],
    variant_b: list[WindowPredictions],
    draws: int = DEFAULT_DRAWS,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, ContrastResult]:
    """Paired moving-block bootstrap of seed-averaged contrasts.

    Each draw resamples the same blocks of test windows for every variant
    and seed. Heads are not refit.
    """

    if len(variant_a) != len(variant_b) or not variant_a:
        raise ValueError("variant A and B must have the same non-zero number of seeds")
    n_windows = variant_a[0].vol_true.shape[0]
    for pred in [*variant_a, *variant_b]:
        if pred.vol_true.shape[0] != n_windows:
            raise ValueError("all seeds and variants must share the same test windows")
    rng = np.random.default_rng(seed)
    samples = {
        "direction_auc_B_minus_A": [],
        "return_r2_B_minus_A": [],
        "vol_r2_A_minus_B": [],
        "regime_auc_A_minus_B": [],
    }
    observed = _contrasts_for_index(variant_a, variant_b, None)
    for _ in range(draws):
        index = moving_block_indices(n_windows, block_len, rng)
        drawn = _contrasts_for_index(variant_a, variant_b, index)
        for key in samples:
            samples[key].append(drawn[key])
    per_seed = _per_seed_contrasts(variant_a, variant_b)
    results: dict[str, ContrastResult] = {}
    for key, observed_value in observed.items():
        dist = np.asarray(samples[key], dtype=np.float64)
        finite = dist[np.isfinite(dist)]
        if finite.size == 0:
            low = high = float("nan")
        else:
            low = float(np.percentile(finite, 2.5))
            high = float(np.percentile(finite, 97.5))
        seed_values = per_seed[key]
        results[key] = ContrastResult(
            name=key,
            mean=observed_value,
            ci_low=low,
            ci_high=high,
            per_seed=tuple(seed_values),
            n_agree_positive=int(sum(1 for value in seed_values if np.isfinite(value) and value > 0.0)),
            n_seeds=len(seed_values),
        )
    return results


def _contrasts_for_index(
    variant_a: list[WindowPredictions],
    variant_b: list[WindowPredictions],
    index: np.ndarray | None,
) -> dict[str, float]:
    direction = []
    returns = []
    vol = []
    regime = []
    for pred_a, pred_b in zip(variant_a, variant_b):
        metrics_a = metric_bundle(pred_a, index)
        metrics_b = metric_bundle(pred_b, index)
        direction.append(metrics_b["direction_auc"] - metrics_a["direction_auc"])
        returns.append(metrics_b["return_r2"] - metrics_a["return_r2"])
        vol.append(metrics_a["vol_r2"] - metrics_b["vol_r2"])
        regime.append(metrics_a["regime_auc"] - metrics_b["regime_auc"])
    return {
        "direction_auc_B_minus_A": seed_mean(direction),
        "return_r2_B_minus_A": seed_mean(returns),
        "vol_r2_A_minus_B": seed_mean(vol),
        "regime_auc_A_minus_B": seed_mean(regime),
    }


def _per_seed_contrasts(
    variant_a: list[WindowPredictions],
    variant_b: list[WindowPredictions],
) -> dict[str, list[float]]:
    out = {
        "direction_auc_B_minus_A": [],
        "return_r2_B_minus_A": [],
        "vol_r2_A_minus_B": [],
        "regime_auc_A_minus_B": [],
    }
    for pred_a, pred_b in zip(variant_a, variant_b):
        metrics_a = metric_bundle(pred_a)
        metrics_b = metric_bundle(pred_b)
        out["direction_auc_B_minus_A"].append(metrics_b["direction_auc"] - metrics_a["direction_auc"])
        out["return_r2_B_minus_A"].append(metrics_b["return_r2"] - metrics_a["return_r2"])
        out["vol_r2_A_minus_B"].append(metrics_a["vol_r2"] - metrics_b["vol_r2"])
        out["regime_auc_A_minus_B"].append(metrics_a["regime_auc"] - metrics_b["regime_auc"])
    return out


def _ci_above_zero(result: ContrastResult) -> bool:
    return bool(np.isfinite(result.mean) and result.mean > 0.0 and np.isfinite(result.ci_low) and result.ci_low > 0.0)


def _ci_below_zero(result: ContrastResult) -> bool:
    return bool(np.isfinite(result.mean) and result.mean < 0.0 and np.isfinite(result.ci_high) and result.ci_high < 0.0)


def evaluate_decision_rule(
    contrasts: dict[str, ContrastResult],
    direction_aucs: list[float],
) -> dict[str, str | bool]:
    """Apply the preregistered decision rule. Does not prove a causal claim."""

    finite_aucs = [value for value in direction_aucs if np.isfinite(value)]
    uninformative = bool(finite_aucs) and all(abs(value - 0.5) <= 0.02 for value in finite_aucs)
    direction = contrasts["direction_auc_B_minus_A"]
    returns = contrasts["return_r2_B_minus_A"]
    vol = contrasts["vol_r2_A_minus_B"]
    regime = contrasts["regime_auc_A_minus_B"]
    rule_a = _ci_above_zero(direction) or _ci_above_zero(returns)
    rule_b = (np.isfinite(vol.mean) and vol.mean >= 0.0) or (
        np.isfinite(regime.mean) and regime.mean >= 0.0
    )
    direction_reversed = _ci_below_zero(direction) or _ci_below_zero(returns)
    if uninformative:
        outcome = "uninformative"
        reason = (
            "direction probes found no usable directional information in either encoder "
            "(all direction AUCs within about 0.02 of 0.5)"
        )
    elif direction_reversed:
        outcome = "not consistent"
        reason = "the direction contrast goes the other way with its CI excluding 0"
    elif rule_a and rule_b:
        outcome = "consistent with the paper"
        reason = "both (a) a positive direction/return contrast with CI above 0 and (b) joint not worse on volatility"
    elif rule_a or rule_b:
        outcome = "partly consistent"
        reason = "exactly one of (a) or (b) holds"
    else:
        outcome = "not consistent"
        reason = "neither (a) nor (b) holds"
    return {
        "outcome": outcome,
        "reason": reason,
        "rule_a": rule_a,
        "rule_b": rule_b,
        "uninformative": uninformative,
        "direction_reversed": direction_reversed,
    }
