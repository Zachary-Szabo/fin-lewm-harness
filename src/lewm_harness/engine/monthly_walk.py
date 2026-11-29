"""Month-by-month walk-forward on a real (or synthetic) OHLCV frame.

Each window trains on its own past months. The test months are not passed to
``fit``, to the feature scaler, or to LeWM checkpoint selection. Surprise
z-scores and ``reference_vol_`` are estimated on that window's validation
tail, not on the bars the encoder trained on.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lewm_harness.data.binance import (
    equity_rth_periods_per_year,
    interval_milliseconds,
    periods_per_year,
)
from lewm_harness.engine.backtester import run_backtest
from lewm_harness.engine.metrics import (
    compute_metrics,
    count_entries,
    count_trades,
    gross_exposure_mean,
    invested_fraction,
    position_flat_fraction,
    rebalance_fraction,
)
from lewm_harness.filters.hmm import HMMFilter
from lewm_harness.filters.identity import IdentityFilter
from lewm_harness.filters.kalman import KalmanFilter
from lewm_harness.filters.lewm import LeWMFilter
from lewm_harness.strategies.mean_reversion import MeanReversionStrategy
from lewm_harness.strategies.momentum import MomentumStrategy
from lewm_harness.strategies.pairs import (
    PairsStatArbStrategy,
    build_pair_filter_frames,
    rolling_bars_for,
    train_spread_persistence,
)
from lewm_harness.strategies.stat_arb import SpreadReversionStrategy
from lewm_harness.world_model.train import TrainConfig, run_training

_STRATEGIES = {
    "mean_reversion": MeanReversionStrategy,
    "momentum": MomentumStrategy,
    "spread_reversion": SpreadReversionStrategy,
}
_FILTERS = ("identity", "kalman", "hmm", "lewm")
_BASELINES = ("identity", "kalman", "hmm")
_TIE_TOL = 1e-9
_WINDOW_COLUMNS = [
    "window",
    "seed",
    "strategy",
    "filter",
    "sharpe",
    "total_return",
    "max_drawdown",
    "turnover",
    "win_rate",
    "flat_fraction",
    "n_trades",
    "n_entries",
    "active_fraction",
    "rebalance_fraction",
    "invested_fraction",
    "periods_per_year",
    "overlay",
    "hedge_alpha",
    "hedge_beta",
    "beta_end",
    "train_spread_adf",
    "train_spread_half_life",
    "gross_exposure_mean",
    "fee_bps",
    "overlay_sizing",
]
_ABLATION_OVERLAYS = ("full", "regime", "surprise", "vol", "none")


@dataclass(frozen=True)
class PairSpec:
    """Two-leg walk-forward settings. Absent on a single-name run."""

    symbol_a: str
    symbol_b: str
    hedge_mode: str = "train_ols"
    filter_on: str = "spread"
    z_enter: float = 2.0
    z_exit: float = 0.5
    z_window: int = 30
    rolling_days: int = 30


@dataclass(frozen=True)
class WalkForwardOutputs:
    windows_path: Path
    summary_path: Path
    summary_text: str


def ensure_spread(frame: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Add a causal trailing close deviation when the frame has no spread column.

    This is the single-asset input to ``spread_reversion``. It is not a
    hedge residual and it is not a second leg.
    """

    if "spread" in frame.columns:
        return frame
    close = frame["close"].to_numpy(dtype=np.float64)
    spread = np.zeros(len(frame), dtype=np.float64)
    for index in range(len(frame)):
        start = max(0, index - window + 1)
        spread[index] = close[index] - float(close[start : index + 1].mean())
    out = frame.copy()
    out["spread"] = spread
    return out


def month_labels(frame: pd.DataFrame) -> pd.Series:
    """Calendar month of each bar. ``ts`` is Unix time in milliseconds."""

    stamps = pd.to_datetime(frame["ts"].to_numpy(dtype=np.int64), unit="ms", utc=True)
    return pd.Series(stamps.tz_convert("UTC").tz_localize(None).to_period("M"), index=frame.index)


def resolve_bar_clock(
    frame: pd.DataFrame,
    interval: str | None,
    session: str = "crypto_24x7",
) -> tuple[float, float]:
    """Return ``(periods_per_year, bar_spacing_ms)`` from the median timestamp gap.

    When ``interval`` is set, its nominal length must agree with that gap
    within 1% (intraday). Daily equity bars allow a one-day median gap.
    ``session="us_equity_rth"`` annualizes with ``252 * 390 / interval_minutes``.
    """

    if session not in ("crypto_24x7", "us_equity_rth"):
        raise ValueError("session must be 'crypto_24x7' or 'us_equity_rth'")
    if len(frame) < 3:
        raise ValueError("need at least 3 bars to measure spacing")
    spacing_ms = float(np.median(np.diff(frame["ts"].to_numpy(dtype=np.int64))))
    if spacing_ms <= 0.0:
        raise ValueError("bar timestamps are not increasing")
    chosen = interval
    if chosen is None and isinstance(frame.attrs.get("interval"), str):
        chosen = str(frame.attrs["interval"])
    if chosen:
        expected = interval_milliseconds(chosen)
        if chosen == "1d" and session == "us_equity_rth":
            day_ms = 86_400_000.0
            if abs(spacing_ms - day_ms) / day_ms > 0.5:
                raise ValueError(
                    f"--interval 1d expects ~1 day median spacing but found {spacing_ms:.3f} ms"
                )
        elif abs(spacing_ms - expected) / expected > 0.01:
            raise ValueError(
                f"--interval {chosen} is {expected:.0f} ms but median bar spacing is {spacing_ms:.3f} ms"
            )
        if session == "us_equity_rth":
            return equity_rth_periods_per_year(chosen), spacing_ms
        return periods_per_year(chosen), spacing_ms
    minutes = spacing_ms / 60_000.0
    if session == "us_equity_rth":
        return 252.0 * 390.0 / minutes, spacing_ms
    return 365.0 * 24.0 * 60.0 / minutes, spacing_ms


def run_monthly_walk_forward(
    frame: pd.DataFrame,
    out_dir: str | Path,
    config: TrainConfig,
    seeds: list[int],
    train_months: int,
    test_months: int,
    step_months: int,
    device,
    use_amp: bool,
    fee_bps: float = 1.0,
    interval: str | None = None,
    reuse_checkpoints: bool = False,
    pair: PairSpec | None = None,
    overlay_ablation: bool = False,
    overlay_sizing: str = "every_bar",
    session: str = "crypto_24x7",
    strategies: list[str] | None = None,
) -> WalkForwardOutputs:
    """Train and score every rolling month window. Test months stay out of fit."""

    if train_months < 1 or test_months < 1 or step_months < 1:
        raise ValueError("month counts must be positive")
    if overlay_sizing not in ("every_bar", "at_entry"):
        raise ValueError("overlay_sizing must be 'every_bar' or 'at_entry'")
    if session not in ("crypto_24x7", "us_equity_rth"):
        raise ValueError("session must be 'crypto_24x7' or 'us_equity_rth'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if pair is None:
        working = ensure_spread(frame)
        strategy_map = _single_factories(overlay_sizing)
        if strategies is not None:
            unknown = [name for name in strategies if name not in strategy_map]
            if unknown:
                raise ValueError(f"unknown strategies: {unknown}")
            strategy_map = {name: strategy_map[name] for name in strategies}
        strategies_run = strategy_map
        rolling_bars = None
    else:
        if strategies is not None:
            raise ValueError("--strategies is not supported with --pair")
        missing = {"ts", "close_a", "close_b", "ret_a", "ret_b"} - set(frame.columns)
        if missing:
            raise ValueError(f"pair frame is missing columns: {sorted(missing)}")
        working = frame
        rolling_bars = rolling_bars_for(working["ts"].to_numpy(), pair.rolling_days)
        strategies_run = {"pairs_stat_arb": _pairs_factory(pair, rolling_bars, overlay_sizing)}
    labels = month_labels(working)
    months = list(dict.fromkeys(labels.tolist()))
    if len(months) < train_months + test_months:
        raise ValueError(
            f"need at least {train_months + test_months} months, found {len(months)}"
        )
    bar_year, spacing_ms = resolve_bar_clock(working, interval, session=session)
    windows_path = out / "windows.csv"
    if not reuse_checkpoints and windows_path.exists():
        windows_path.unlink()
    expected_rows = _expected_rows(len(strategies_run), overlay_ablation)
    allowed = set(strategies_run)
    done = (
        _completed_pairs(windows_path, expected_rows, fee_bps, overlay_sizing, allowed)
        if reuse_checkpoints
        else set()
    )
    start = 0
    window_id = 0
    while start + train_months + test_months <= len(months):
        train_keys = set(months[start : start + train_months])
        test_keys = set(months[start + train_months : start + train_months + test_months])
        train_raw = working.loc[labels.isin(train_keys)].reset_index(drop=True)
        test_raw = working.loc[labels.isin(test_keys)].reset_index(drop=True)
        if pair is None:
            train_fit, test_score = train_raw, test_raw
            pair_meta = _single_meta()
        else:
            train_fit, test_score = build_pair_filter_frames(
                train_raw,
                test_raw,
                hedge_mode=pair.hedge_mode,
                filter_on=pair.filter_on,
                rolling_bars=rolling_bars,
            )
            pair_meta = _pair_meta(pair, train_raw, rolling_bars)
        for seed in seeds:
            directory = out / "checkpoints" / f"w{window_id}_s{seed}"
            payload = _reuse_payload(config, train_raw, test_raw, seed, use_amp, pair_meta)
            matches = _config_matches(directory, payload)
            if reuse_checkpoints and (window_id, seed) in done and matches:
                continue
            _drop_pair(windows_path, window_id, seed)
            checkpoint = _train_window(
                train_fit,
                directory,
                config,
                seed,
                device,
                use_amp,
                reuse_checkpoints and matches,
                payload,
            )
            rows = _score_window(
                window_id,
                seed,
                train_fit,
                test_score,
                checkpoint,
                bar_year,
                fee_bps,
                device,
                strategies_run,
                overlay_ablation,
                overlay_sizing,
            )
            _append_windows(windows_path, rows)
        window_id += 1
        start += step_months
    windows = pd.read_csv(windows_path) if windows_path.exists() else pd.DataFrame(columns=_WINDOW_COLUMNS)
    primary = _full_overlay(windows)
    summary = _summarize(primary)
    summary_path = out / "summary.csv"
    _atomic_csv(summary, summary_path)
    text = _format_summary(
        summary, _baseline_deltas(primary), bar_year, spacing_ms, pair, session=session
    )
    if overlay_ablation:
        paired = _paired_ablation_deltas(windows)
        activity = _overlay_activity(windows)
        _atomic_csv(paired, out / "overlay_ablation_paired.csv")
        _atomic_csv(activity, out / "overlay_activity.csv")
        paired_text = _format_paired_ablation(paired)
        activity_text = _format_overlay_activity(activity)
        if paired_text:
            text += "\n" + paired_text
        if activity_text:
            text += "\n" + activity_text
    _atomic_text(out / "summary.txt", text)
    return WalkForwardOutputs(windows_path, summary_path, text)


def _train_window(
    train_df: pd.DataFrame,
    directory: Path,
    config: TrainConfig,
    seed: int,
    device,
    use_amp: bool,
    reuse: bool,
    payload: dict,
) -> Path:
    best = directory / "best.pt"
    if reuse and best.is_file():
        return best
    window_config = TrainConfig(
        seq_len=config.seq_len,
        patch_len=config.patch_len,
        stride=config.stride,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        pred_hidden_dim=config.pred_hidden_dim,
        vol_window=config.vol_window,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        lambda_reg=config.lambda_reg,
        ema_decay=config.ema_decay,
        train_frac=1.0,
        val_frac=config.val_frac,
        seed=seed,
        pred_hop=config.pred_hop,
        patience=config.patience,
        amp=use_amp,
    )
    result = run_training(window_config, train_df, directory, device, use_amp)
    _atomic_json(directory / "config.json", payload)
    return result.checkpoint_path


def _score_window(
    window_id: int,
    seed: int,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    checkpoint: Path,
    periods: float,
    fee_bps: float,
    device,
    strategies: dict,
    overlay_ablation: bool,
    overlay_sizing: str,
) -> list[dict[str, object]]:
    filters = {
        "identity": IdentityFilter(),
        "kalman": KalmanFilter(),
        "hmm": HMMFilter(random_state=seed),
        "lewm": LeWMFilter(checkpoint, device=device),
    }
    for filt in filters.values():
        filt.fit(train_df)
    rows: list[dict[str, object]] = []
    overlays = _ABLATION_OVERLAYS if overlay_ablation else ("full",)
    for strategy_name, factory in strategies.items():
        for overlay in overlays:
            if overlay == "none":
                # Raw book: filter state does not move the position. Score once.
                strategy = factory("none")
                strategy.fit(train_df)
                start_alpha, start_beta, persistence = _pair_start_state(strategy)
                filters["identity"].reset()
                result = run_backtest(test_df, filters["identity"], strategy, fee_bps=fee_bps)
                end_beta = _pair_end_beta(strategy)
                template = _result_row(
                    window_id,
                    seed,
                    strategy_name,
                    "identity",
                    "none",
                    periods,
                    strategy,
                    result,
                    start_alpha,
                    start_beta,
                    end_beta,
                    persistence,
                    fee_bps,
                    overlay_sizing,
                )
                for filter_name in filters:
                    row = dict(template)
                    row["filter"] = filter_name
                    rows.append(row)
                continue
            for filter_name, filt in filters.items():
                filt.reset()
                strategy = factory(overlay)
                strategy.fit(train_df)
                start_alpha, start_beta, persistence = _pair_start_state(strategy)
                result = run_backtest(test_df, filt, strategy, fee_bps=fee_bps)
                end_beta = _pair_end_beta(strategy)
                rows.append(
                    _result_row(
                        window_id,
                        seed,
                        strategy_name,
                        filter_name,
                        _overlay_row_label(strategy_name, filter_name, overlay),
                        periods,
                        strategy,
                        result,
                        start_alpha,
                        start_beta,
                        end_beta,
                        persistence,
                        fee_bps,
                        overlay_sizing,
                    )
                )
    return rows


def _result_row(
    window_id: int,
    seed: int,
    strategy_name: str,
    filter_name: str,
    overlay: str,
    periods: float,
    strategy,
    result,
    start_alpha: float,
    start_beta: float,
    end_beta: float,
    persistence: dict[str, float],
    fee_bps: float,
    overlay_sizing: str,
) -> dict[str, object]:
    metrics = compute_metrics(result.pnl, result.positions, periods_per_year=periods)
    rebalance = rebalance_fraction(result.positions)
    return {
        "window": window_id,
        "seed": seed,
        "strategy": strategy_name,
        "filter": filter_name,
        "sharpe": metrics.sharpe,
        "total_return": metrics.total_return,
        "max_drawdown": metrics.max_drawdown,
        "turnover": metrics.turnover,
        "win_rate": metrics.win_rate,
        "flat_fraction": position_flat_fraction(result.positions),
        "n_trades": count_trades(result.positions),
        "n_entries": count_entries(result.positions),
        "active_fraction": rebalance,
        "rebalance_fraction": rebalance,
        "invested_fraction": invested_fraction(result.positions),
        "periods_per_year": periods,
        "overlay": overlay,
        "hedge_alpha": start_alpha,
        "hedge_beta": start_beta,
        "beta_end": end_beta,
        "train_spread_adf": persistence["adf_stat"],
        "train_spread_half_life": persistence["half_life"],
        "gross_exposure_mean": (
            gross_exposure_mean(result.positions)
            if getattr(strategy, "trades_two_legs", False)
            else float("nan")
        ),
        "fee_bps": float(fee_bps),
        "overlay_sizing": overlay_sizing,
    }


def _pair_start_state(strategy) -> tuple[float, float, dict[str, float]]:
    """Hedge and train-spread diagnostics after ``fit``, before the test replay."""

    empty = {"adf_stat": float("nan"), "ar1_phi": float("nan"), "half_life": float("nan")}
    if not isinstance(strategy, PairsStatArbStrategy):
        return float("nan"), float("nan"), empty
    persistence = train_spread_persistence(np.asarray(strategy._train_spreads, dtype=np.float64))
    return float(strategy.alpha_), float(strategy.beta_), persistence


def _pair_end_beta(strategy) -> float:
    """Beta after the test replay. ``train_ols`` is frozen, so leave it NaN."""

    if not isinstance(strategy, PairsStatArbStrategy):
        return float("nan")
    if strategy.hedge_mode == "train_ols":
        return float("nan")
    return float(strategy.beta_)


def _full_overlay(windows: pd.DataFrame) -> pd.DataFrame:
    """Keep the full overlay. Ablation rows are reported separately."""

    if windows.empty or "overlay" not in windows.columns:
        return windows
    return windows[windows["overlay"].astype(str) == "full"].reset_index(drop=True)


def _summarize(windows: pd.DataFrame) -> pd.DataFrame:
    records = []
    if windows.empty:
        return pd.DataFrame(
            columns=["strategy", "filter", "sharpe_mean", "sharpe_std", "sharpe_p5", "max_drawdown", "turnover"]
        )
    for (strategy, filt), group in windows.groupby(["strategy", "filter"], sort=False):
        sharpe = group["sharpe"].to_numpy(dtype=np.float64)
        records.append(
            {
                "strategy": strategy,
                "filter": filt,
                "sharpe_mean": float(sharpe.mean()),
                "sharpe_std": float(sharpe.std(ddof=1)) if sharpe.size > 1 else 0.0,
                "sharpe_p5": float(np.percentile(sharpe, 5)),
                "max_drawdown": float(group["max_drawdown"].max()),
                "turnover": float(group["turnover"].mean()),
            }
        )
    return pd.DataFrame(records)


def _sign_counts(delta: np.ndarray, tie_tol: float = _TIE_TOL) -> tuple[int, int, int]:
    """Count positive, negative, and near-zero Sharpe gaps.

    Floating-point noise around zero (for example ``1e-15``) is a tie, not a win.
    """

    values = np.asarray(delta, dtype=np.float64)
    n_zero = int(np.sum(np.abs(values) <= tie_tol))
    n_positive = int(np.sum(values > tie_tol))
    n_negative = int(np.sum(values < -tie_tol))
    return n_positive, n_negative, n_zero


def _baseline_deltas(
    windows: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    tie_tol: float = _TIE_TOL,
) -> pd.DataFrame:
    """LeWM minus each baseline, with per-window deltas and a sign count.

    Seeds are averaged inside each window. The bootstrap 95% CI is omitted
    when fewer than 8 windows are available. Sign counts treat absolute
    Sharpe gaps at or below ``tie_tol`` as ties.
    """

    if windows.empty or "lewm" not in set(windows["filter"]):
        return pd.DataFrame()
    rows = []
    rng = np.random.default_rng(seed)
    for strategy, group in windows.groupby("strategy", sort=False):
        per_window = group.groupby(["window", "filter"], sort=False)["sharpe"].mean().unstack("filter")
        returns = group.groupby(["window", "filter"], sort=False)["total_return"].mean().unstack("filter")
        if "lewm" not in per_window.columns:
            continue
        n_windows = int(len(per_window))
        for baseline in _BASELINES:
            if baseline not in per_window.columns:
                continue
            delta = (per_window["lewm"] - per_window[baseline]).to_numpy(dtype=np.float64)
            n_positive, n_negative, n_zero = _sign_counts(delta, tie_tol=tie_tol)
            return_delta = float("nan")
            if baseline in returns.columns and "lewm" in returns.columns:
                return_delta = float((returns["lewm"] - returns[baseline]).mean())
            record = {
                "strategy": strategy,
                "baseline": baseline,
                "n_windows": n_windows,
                "delta_mean": float(delta.mean()) if delta.size else float("nan"),
                "return_delta_mean": return_delta,
                "n_positive": n_positive,
                "n_negative": n_negative,
                "n_zero": n_zero,
                "per_window": json.dumps([float(value) for value in delta]),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
            }
            if n_windows >= 8 and delta.size:
                draws = rng.choice(delta, size=(n_boot, delta.size), replace=True).mean(axis=1)
                record["ci_low"] = float(np.quantile(draws, 0.025))
                record["ci_high"] = float(np.quantile(draws, 0.975))
            rows.append(record)
    return pd.DataFrame(rows)


def _format_summary(
    summary: pd.DataFrame,
    deltas: pd.DataFrame,
    periods: float,
    spacing_ms: float,
    pair: PairSpec | None = None,
    session: str = "crypto_24x7",
) -> str:
    headers = ["strategy", "filter", "sharpe_mean", "sharpe_std", "sharpe_p5", "max_drawdown", "turnover"]
    lines = [
        f"periods_per_year={periods:.6f}",
        f"bar_spacing_ms={spacing_ms:.6f}",
    ]
    if session != "crypto_24x7":
        lines.append(f"session={session}")
    if pair is not None:
        lines.append(
            f"pair={pair.symbol_a}/{pair.symbol_b} hedge={pair.hedge_mode} filter_on={pair.filter_on}"
        )
    lines.append("")
    lines.append("  ".join(f"{name:>12}" for name in headers))
    for _, row in summary.iterrows():
        lines.append(
            "  ".join(
                [
                    f"{row['strategy']:>12}",
                    f"{row['filter']:>12}",
                    f"{row['sharpe_mean']:12.4f}",
                    f"{row['sharpe_std']:12.4f}",
                    f"{row['sharpe_p5']:12.4f}",
                    f"{row['max_drawdown']:12.4f}",
                    f"{row['turnover']:12.4f}",
                ]
            )
        )
    lines.append("")
    lines.append("lewm_minus_baseline")
    if deltas.empty:
        lines.append("(no comparison)")
    else:
        for _, row in deltas.iterrows():
            values = json.loads(row["per_window"])
            rendered = ", ".join(f"w{index}={value:.4f}" for index, value in enumerate(values))
            lines.append(
                f"{row['strategy']}: lewm - {row['baseline']} N={int(row['n_windows'])} "
                f"mean={row['delta_mean']:.4f} "
                f"return_mean={float(row['return_delta_mean']):.6f} "
                f"signs +{int(row['n_positive'])}/-{int(row['n_negative'])}/0={int(row['n_zero'])} "
                f"(ties within {_TIE_TOL:g} counted as 0)"
            )
            lines.append(f"  per-window deltas: {rendered}")
            if int(row["n_windows"]) >= 8 and np.isfinite(row["ci_low"]):
                lines.append(f"  95% CI [{row['ci_low']:.4f}, {row['ci_high']:.4f}]")
            else:
                lines.append("  bootstrap CI skipped (N < 8)")
    return "\n".join(lines) + "\n"


def _overlay_row_label(strategy: str, filter_name: str, overlay: str) -> str:
    """Label regime variants that cannot fire a pause."""

    if overlay != "regime":
        return overlay
    if strategy == "momentum":
        return "regime(none)"
    if filter_name in ("identity", "kalman"):
        return "regime(no-op)"
    return "regime"


def _canonical_overlay(label: str) -> str:
    text = str(label)
    if text.startswith("regime"):
        return "regime"
    return text


def _paired_ablation_deltas(
    windows: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    tie_tol: float = _TIE_TOL,
) -> pd.DataFrame:
    """Same-overlay LeWM gaps, and each filter's variant versus full and none.

    CSV ``comparison`` strings are ``left - right`` Sharpe (and return) deltas.
    For the whole-overlay contrast the row is ``f_full - f_none`` so a positive
    mean means the full overlay beat the raw book. Partial variants keep
    ``f_v - f_full`` and ``f_v - f_none``.
    """

    if windows.empty or "overlay" not in windows.columns:
        return pd.DataFrame()
    frame = windows.copy()
    frame["overlay_key"] = frame["overlay"].map(_canonical_overlay)
    rows: list[dict[str, object]] = []
    for strategy, group in frame.groupby("strategy", sort=False):
        keys = [key for key in _ABLATION_OVERLAYS if key in set(group["overlay_key"])]
        for key in keys:
            subset = group[group["overlay_key"] == key]
            sharpe = subset.groupby(["window", "filter"], sort=False)["sharpe"].mean().unstack("filter")
            returns = (
                subset.groupby(["window", "filter"], sort=False)["total_return"].mean().unstack("filter")
            )
            if "lewm" in sharpe.columns:
                for baseline in _BASELINES:
                    if baseline not in sharpe.columns:
                        continue
                    rows.append(
                        _delta_record(
                            strategy=str(strategy),
                            comparison=f"lewm_{key} - {baseline}_{key}",
                            left=sharpe["lewm"],
                            right=sharpe[baseline],
                            left_ret=returns.get("lewm"),
                            right_ret=returns.get(baseline),
                            seed=seed,
                            n_boot=n_boot,
                            tie_tol=tie_tol,
                            overlay=key,
                        )
                    )
        full = group[group["overlay_key"] == "full"]
        none = group[group["overlay_key"] == "none"]
        full_sharpe = full.groupby(["window", "filter"], sort=False)["sharpe"].mean().unstack("filter")
        full_ret = full.groupby(["window", "filter"], sort=False)["total_return"].mean().unstack("filter")
        none_sharpe = none.groupby(["window", "filter"], sort=False)["sharpe"].mean().unstack("filter")
        none_ret = none.groupby(["window", "filter"], sort=False)["total_return"].mean().unstack("filter")
        for key in keys:
            if key == "full":
                continue
            subset = group[group["overlay_key"] == key]
            sharpe = subset.groupby(["window", "filter"], sort=False)["sharpe"].mean().unstack("filter")
            returns = (
                subset.groupby(["window", "filter"], sort=False)["total_return"].mean().unstack("filter")
            )
            for filt in _FILTERS:
                if filt not in sharpe.columns:
                    continue
                if key == "none":
                    if filt in full_sharpe.columns and filt in none_sharpe.columns:
                        rows.append(
                            _delta_record(
                                strategy=str(strategy),
                                comparison=f"{filt}_full - {filt}_none",
                                left=full_sharpe[filt],
                                right=none_sharpe[filt],
                                left_ret=full_ret.get(filt),
                                right_ret=none_ret.get(filt),
                                seed=seed,
                                n_boot=n_boot,
                                tie_tol=tie_tol,
                                overlay=key,
                            )
                        )
                    continue
                if filt in full_sharpe.columns:
                    rows.append(
                        _delta_record(
                            strategy=str(strategy),
                            comparison=f"{filt}_{key} - {filt}_full",
                            left=sharpe[filt],
                            right=full_sharpe[filt],
                            left_ret=returns.get(filt),
                            right_ret=full_ret.get(filt),
                            seed=seed,
                            n_boot=n_boot,
                            tie_tol=tie_tol,
                            overlay=key,
                        )
                    )
                if filt in none_sharpe.columns:
                    rows.append(
                        _delta_record(
                            strategy=str(strategy),
                            comparison=f"{filt}_{key} - {filt}_none",
                            left=sharpe[filt],
                            right=none_sharpe[filt],
                            left_ret=returns.get(filt),
                            right_ret=none_ret.get(filt),
                            seed=seed,
                            n_boot=n_boot,
                            tie_tol=tie_tol,
                            overlay=key,
                        )
                    )
    return pd.DataFrame(rows)


def _comparison_rng(seed: int, strategy: str, comparison: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{strategy}:{comparison}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _delta_record(
    *,
    strategy: str,
    comparison: str,
    left: pd.Series,
    right: pd.Series,
    left_ret,
    right_ret,
    seed: int,
    n_boot: int,
    tie_tol: float,
    overlay: str,
) -> dict[str, object]:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    delta = (aligned["left"] - aligned["right"]).to_numpy(dtype=np.float64)
    window_ids = [int(index) for index in aligned.index.to_numpy()]
    n_windows = int(len(aligned))
    n_positive, n_negative, n_zero = _sign_counts(delta, tie_tol=tie_tol)
    return_delta = float("nan")
    if left_ret is not None and right_ret is not None:
        ret_aligned = pd.concat([left_ret.rename("left"), right_ret.rename("right")], axis=1).dropna()
        if not ret_aligned.empty:
            return_delta = float((ret_aligned["left"] - ret_aligned["right"]).mean())
    record = {
        "strategy": strategy,
        "overlay": overlay,
        "comparison": comparison,
        "n_windows": n_windows,
        "delta_mean": float(delta.mean()) if delta.size else float("nan"),
        "return_delta_mean": return_delta,
        "n_positive": n_positive,
        "n_negative": n_negative,
        "n_zero": n_zero,
        "per_window": json.dumps(
            [{"window": window, "delta": float(value)} for window, value in zip(window_ids, delta)]
        ),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
    }
    if n_windows >= 8 and delta.size:
        rng = _comparison_rng(seed, strategy, comparison)
        draws = rng.choice(delta, size=(n_boot, delta.size), replace=True).mean(axis=1)
        record["ci_low"] = float(np.quantile(draws, 0.025))
        record["ci_high"] = float(np.quantile(draws, 0.975))
    return record


def _overlay_activity(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame()
    records = []
    for (strategy, filt, overlay), group in windows.groupby(
        ["strategy", "filter", "overlay"], sort=False
    ):
        rebalance = float(group["rebalance_fraction"].mean()) if "rebalance_fraction" in group else float(
            group["active_fraction"].mean()
        )
        invested = (
            float(group["invested_fraction"].mean())
            if "invested_fraction" in group
            else float(1.0 - group["flat_fraction"].mean())
        )
        records.append(
            {
                "strategy": strategy,
                "filter": filt,
                "overlay": overlay,
                "turnover": float(group["turnover"].mean()),
                "invested_fraction": invested,
                "rebalance_fraction": rebalance,
                "active_fraction": rebalance,
                "total_return": float(group["total_return"].mean()),
                "gross_exposure_mean": float(group["gross_exposure_mean"].mean()),
                "n_trades": float(group["n_trades"].mean()),
                "n_entries": float(group["n_entries"].mean()),
            }
        )
    return pd.DataFrame(records)


def _format_paired_ablation(paired: pd.DataFrame) -> str:
    if paired.empty:
        return ""
    lines = ["overlay_ablation_paired"]
    none_cross = paired["comparison"].astype(str).str.fullmatch(r"lewm_none - .+_none")
    printed = paired.loc[~none_cross] if none_cross.any() else paired
    if none_cross.any():
        lines.append(
            "lewm_none - <baseline>_none: identical by construction "
            "(raw book scored once and reused across filters; see CSV)"
        )
    for _, row in printed.iterrows():
        entries = json.loads(row["per_window"])
        rendered = ", ".join(f"w{int(item['window'])}={float(item['delta']):.4f}" for item in entries)
        lines.append(
            f"{row['strategy']}: {row['comparison']} N={int(row['n_windows'])} "
            f"mean={row['delta_mean']:.4f} "
            f"return_mean={float(row['return_delta_mean']):.6f} "
            f"signs +{int(row['n_positive'])}/-{int(row['n_negative'])}/0={int(row['n_zero'])} "
            f"(ties within {_TIE_TOL:g} counted as 0)"
        )
        lines.append(f"  per-window deltas: {rendered}")
        if int(row["n_windows"]) >= 8 and np.isfinite(row["ci_low"]):
            lines.append(f"  95% CI [{row['ci_low']:.4f}, {row['ci_high']:.4f}]")
        else:
            lines.append("  bootstrap CI skipped (N < 8)")
    return "\n".join(lines) + "\n"


def _format_overlay_activity(activity: pd.DataFrame) -> str:
    if activity.empty:
        return ""
    headers = [
        "strategy",
        "filter",
        "overlay",
        "turnover",
        "invested_fraction",
        "rebalance_fraction",
        "total_return",
        "gross_exposure_mean",
        "n_trades",
        "n_entries",
    ]
    lines = ["overlay_activity", "  ".join(f"{name:>18}" for name in headers)]
    for _, row in activity.iterrows():
        lines.append(
            "  ".join(
                [
                    f"{row['strategy']:>18}",
                    f"{row['filter']:>18}",
                    f"{row['overlay']:>18}",
                    f"{row['turnover']:18.4f}",
                    f"{row['invested_fraction']:18.4f}",
                    f"{row['rebalance_fraction']:18.4f}",
                    f"{row['total_return']:18.6f}",
                    f"{row['gross_exposure_mean']:18.4f}",
                    f"{row['n_trades']:18.2f}",
                    f"{row['n_entries']:18.2f}",
                ]
            )
        )
    return "\n".join(lines) + "\n"


def _reuse_payload(
    config: TrainConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int,
    use_amp: bool,
    pair_meta: dict | None = None,
) -> dict:
    body = {
        "train_config": asdict(config),
        "train_start_ts": int(train_df["ts"].iloc[0]),
        "train_end_ts": int(train_df["ts"].iloc[-1]),
        "test_start_ts": int(test_df["ts"].iloc[0]),
        "test_end_ts": int(test_df["ts"].iloc[-1]),
        "data_fingerprint": _fingerprint(train_df),
        "seed": int(seed),
        "amp": bool(use_amp),
    }
    body.update(pair_meta or _single_meta())
    body["train_config"]["seed"] = int(seed)
    body["train_config"]["amp"] = bool(use_amp)
    body["train_config"]["train_frac"] = 1.0
    body["hash"] = _hash(body)
    return body


def _single_meta() -> dict:
    # Ablation is scoring-only; keep it out of the checkpoint hash so a Phase 4
    # train directory can be reused under --overlay-ablation.
    return {
        "symbol_a": None,
        "symbol_b": None,
        "hedge_mode": None,
        "filter_on": None,
        "z_enter": None,
        "z_exit": None,
        "rolling_bars": None,
        "leg_a_fingerprint": None,
        "leg_b_fingerprint": None,
    }


def _pair_meta(spec: PairSpec, train_df: pd.DataFrame, rolling_bars: int) -> dict:
    leg_a = _fingerprint_columns(
        train_df, ("ts", "open_a", "high_a", "low_a", "close_a", "volume_a", "ret_a")
    )
    leg_b = _fingerprint_columns(
        train_df, ("ts", "open_b", "high_b", "low_b", "close_b", "volume_b", "ret_b")
    )
    return {
        "symbol_a": spec.symbol_a,
        "symbol_b": spec.symbol_b,
        "hedge_mode": spec.hedge_mode,
        "filter_on": spec.filter_on,
        "z_enter": spec.z_enter,
        "z_exit": spec.z_exit,
        "rolling_bars": int(rolling_bars),
        "leg_a_fingerprint": leg_a,
        "leg_b_fingerprint": leg_b,
        "data_fingerprint": _hash({"a": leg_a, "b": leg_b}),
    }


def _config_matches(directory: Path, payload: dict) -> bool:
    path = directory / "config.json"
    best = directory / "best.pt"
    if not path.is_file() or not best.is_file():
        return False
    saved = json.loads(path.read_text())
    saved_hash = saved.get("hash")
    if saved_hash == payload["hash"]:
        return True
    # Phase 4 (main 633b8f5) hashed overlay_ablation into the body even though
    # that flag never affected training. Accept those legacy hashes so a finished
    # Phase 4 checkpoint directory can be re-scored under --overlay-ablation
    # without retraining. Train config, seed, amp, window timestamps, fingerprints,
    # and pair knobs still have to match via the rebuilt body.
    body = {key: value for key, value in payload.items() if key != "hash"}
    for flag in (False, True):
        legacy = dict(body)
        legacy["overlay_ablation"] = bool(flag)
        if saved_hash == _hash(legacy):
            return True
    return False


def _fingerprint(frame: pd.DataFrame) -> str:
    return _fingerprint_columns(
        frame, ("ts", "open", "high", "low", "close", "volume", "ret", "spread")
    )


def _fingerprint_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for column in columns:
        if column not in frame.columns:
            continue
        values = np.ascontiguousarray(frame[column].to_numpy())
        digest.update(column.encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _hash(payload: dict) -> str:
    encoded = json.dumps({key: value for key, value in payload.items() if key != "hash"}, sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _expected_rows(n_strategies: int, overlay_ablation: bool) -> int:
    if overlay_ablation:
        return n_strategies * len(_FILTERS) * len(_ABLATION_OVERLAYS)
    return n_strategies * len(_FILTERS)


def _completed_pairs(
    path: Path,
    expected: int,
    fee_bps: float,
    overlay_sizing: str,
    allowed_strategies: set[str] | None = None,
) -> set[tuple[int, int]]:
    """Return (window, seed) pairs that already match this scoring config.

    Checkpoint hashes ignore fee_bps and overlay_sizing (scoring-only). A prior
    run into the same ``--out`` with a different fee or sizing must still be
    rescored; older rows that lack those columns are never treated as done.
    Rows that include a strategy outside ``allowed_strategies`` are not done.
    """

    if not path.is_file():
        return set()
    frame = pd.read_csv(path)
    if frame.empty:
        return set()
    if "fee_bps" not in frame.columns or "overlay_sizing" not in frame.columns:
        return set()
    done: set[tuple[int, int]] = set()
    for (window, seed), group in frame.groupby(["window", "seed"], sort=False):
        if int(len(group)) < expected:
            continue
        fees = group["fee_bps"].to_numpy(dtype=np.float64)
        if not np.isclose(fees, float(fee_bps)).all():
            continue
        if not (group["overlay_sizing"].astype(str) == overlay_sizing).all():
            continue
        if allowed_strategies is not None:
            present = set(group["strategy"].astype(str))
            if not present.issubset(allowed_strategies):
                continue
        done.add((int(window), int(seed)))
    return done


def _overlay_kwargs(mode: str, regime_cutoff: float | None) -> dict:
    if mode == "regime":
        return {"surprise_scale": 0.0, "vol_overlay": False, "regime_cutoff": regime_cutoff}
    if mode == "surprise":
        return {"regime_cutoff": None, "surprise_scale": 1.0, "vol_overlay": False}
    if mode == "vol":
        return {"regime_cutoff": None, "surprise_scale": 0.0, "vol_overlay": True}
    if mode == "none":
        return {"surprise_scale": 0.0, "vol_overlay": False, "regime_cutoff": None}
    raise ValueError(f"unknown overlay {mode!r}")


def _class_factory(cls, regime_cutoff: float | None, overlay_sizing: str = "every_bar"):
    def factory(overlay: str):
        kwargs = {"overlay_sizing": overlay_sizing}
        if overlay != "full":
            kwargs.update(_overlay_kwargs(overlay, regime_cutoff))
        return cls(**kwargs)

    return factory


def _single_factories(overlay_sizing: str = "every_bar") -> dict:
    return {
        "mean_reversion": _class_factory(MeanReversionStrategy, 0.85, overlay_sizing),
        "momentum": _class_factory(MomentumStrategy, None, overlay_sizing),
        "spread_reversion": _class_factory(SpreadReversionStrategy, 0.85, overlay_sizing),
    }


def _pairs_factory(spec: PairSpec, rolling_bars: int, overlay_sizing: str = "every_bar"):
    def factory(overlay: str) -> PairsStatArbStrategy:
        kwargs = {"overlay_sizing": overlay_sizing}
        if overlay != "full":
            kwargs.update(_overlay_kwargs(overlay, 0.85))
        return PairsStatArbStrategy(
            window=spec.z_window,
            z_enter=spec.z_enter,
            z_exit=spec.z_exit,
            hedge_mode=spec.hedge_mode,
            rolling_bars=rolling_bars,
            **kwargs,
        )

    return factory


def _drop_pair(path: Path, window_id: int, seed: int) -> None:
    if not path.is_file():
        return
    frame = pd.read_csv(path)
    if frame.empty:
        return
    keep = ~((frame["window"] == window_id) & (frame["seed"] == seed))
    if bool(keep.all()):
        return
    _atomic_csv(frame.loc[keep].reset_index(drop=True), path)


def _append_windows(path: Path, rows: list[dict[str, object]]) -> None:
    fresh = pd.DataFrame(rows, columns=_WINDOW_COLUMNS)
    if path.is_file():
        existing = pd.read_csv(path)
        fresh = pd.concat([existing, fresh], ignore_index=True)
    _atomic_csv(fresh, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True))
    os.replace(temporary, path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)
