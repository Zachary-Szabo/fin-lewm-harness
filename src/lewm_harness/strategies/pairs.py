"""Two-leg residual pairs book.

The hedge is estimated from the training split, or updated online with
bars at or before t. The book position is scaled by ``apply_overlay`` and
then split into legs ``(raw, -beta * raw)``. PnL and fees stay in the
backtester so both legs are charged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lewm_harness.strategies.base import Strategy
from lewm_harness.types import Bar, FilterState

_HEDGE_MODES = ("train_ols", "expanding_ols", "rolling_ols")


def ols_alpha_beta(log_a: np.ndarray, log_b: np.ndarray) -> tuple[float, float]:
    """OLS ``log(close_a) ~ alpha + beta * log(close_b)``."""

    y = np.asarray(log_a, dtype=np.float64)
    x = np.asarray(log_b, dtype=np.float64)
    if y.size < 2:
        return 0.0, 1.0
    if float(np.std(x)) < 1e-12:
        return float(np.mean(y)), 0.0
    design = np.column_stack([np.ones(y.size), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(coef[0]), float(coef[1])


def hedge_path(
    log_a: np.ndarray,
    log_b: np.ndarray,
    mode: str,
    train_end: int,
    rolling_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal ``(alpha_t, beta_t)``. Index ``t`` uses only rows ``<= t``.

    ``train_ols`` freezes the coefficients on ``[:train_end]`` and does
    not read the test tail at all. ``expanding_ols`` and ``rolling_ols``
    re-estimate at each t from the lookback that ends at t.
    """

    if mode not in _HEDGE_MODES:
        raise ValueError(f"unknown hedge mode {mode!r}")
    y = np.asarray(log_a, dtype=np.float64)
    x = np.asarray(log_b, dtype=np.float64)
    if y.shape != x.shape or y.ndim != 1:
        raise ValueError("log prices must be 1d and the same length")
    n_rows = y.size
    if not 1 <= train_end <= n_rows:
        raise ValueError("train_end is outside the series")
    if rolling_bars < 2:
        raise ValueError("rolling_bars must be at least 2")
    alpha = np.empty(n_rows, dtype=np.float64)
    beta = np.empty(n_rows, dtype=np.float64)
    if mode == "train_ols":
        frozen_alpha, frozen_beta = ols_alpha_beta(y[:train_end], x[:train_end])
        alpha[:] = frozen_alpha
        beta[:] = frozen_beta
        return alpha, beta
    for t in range(n_rows):
        start = 0 if mode == "expanding_ols" else max(0, t + 1 - rolling_bars)
        alpha[t], beta[t] = ols_alpha_beta(y[start : t + 1], x[start : t + 1])
    return alpha, beta


def rolling_bars_for(ts: np.ndarray, days: int = 30) -> int:
    """How many bars cover ``days`` at this series' median spacing."""

    if days < 1:
        raise ValueError("rolling days must be positive")
    stamps = np.asarray(ts, dtype=np.int64)
    if stamps.size < 3:
        raise ValueError("need at least 3 bars to measure spacing")
    spacing = float(np.median(np.diff(stamps)))
    if spacing <= 0.0:
        raise ValueError("timestamps are not increasing")
    bars_per_day = max(1, int(round(86_400_000.0 / spacing)))
    return max(2, days * bars_per_day)


def _next_side(side: int, z_score: float, z_enter: float, z_exit: float) -> int:
    """Hysteresis. Positive z is a rich spread, faded with a short book."""

    if z_score >= z_enter:
        return -1
    if z_score <= -z_enter:
        return 1
    if abs(z_score) <= z_exit:
        return 0
    return side


def _log_prices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "close_a" not in frame.columns or "close_b" not in frame.columns:
        raise ValueError("pair frame requires close_a and close_b")
    close_a = frame["close_a"].to_numpy(dtype=np.float64)
    close_b = frame["close_b"].to_numpy(dtype=np.float64)
    if np.any(close_a <= 0.0) or np.any(close_b <= 0.0):
        raise ValueError("pair prices must be positive")
    return np.log(close_a), np.log(close_b)


def train_spread_persistence(spreads: np.ndarray) -> dict[str, float]:
    """ADF of the train residual when statsmodels is installed, else AR(1) half-life.

    Half-life is ``-ln(2) / ln(phi)`` for the AR(1) coefficient of the level.
    It is NaN when ``phi`` is outside ``(0, 1)``.
    """

    values = np.asarray(spreads, dtype=np.float64)
    adf_stat = float("nan")
    half_life = float("nan")
    phi = float("nan")
    if values.size >= 8:
        try:
            from statsmodels.tsa.stattools import adfuller

            try:
                adf_stat = float(
                    adfuller(values, maxlag=1, regression="c", autolag=None, result_object=False)[0]
                )
            except TypeError:
                adf_stat = float(adfuller(values, maxlag=1, regression="c", autolag=None)[0])
        except Exception:
            adf_stat = float("nan")
        centered = values - float(values.mean())
        if centered.size >= 3:
            lag = centered[:-1]
            nxt = centered[1:]
            denom = float(np.dot(lag, lag))
            if denom > 1e-18:
                phi = float(np.dot(lag, nxt) / denom)
                if 0.0 < phi < 1.0:
                    half_life = float(-np.log(2.0) / np.log(phi))
    return {"adf_stat": adf_stat, "ar1_phi": phi, "half_life": half_life}


def build_pair_filter_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    hedge_mode: str,
    filter_on: str,
    rolling_bars: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test frames for the filter, using no test bar in the fit.

    ``filter_on="a"`` copies leg A into ``close`` and ``ret``. ``filter_on="spread"``
    builds a positive synthetic close that compounds spread changes, and sets
    ``ret`` to the spread change (the unit-book return when beta is constant
    and the move is a log return). Both frames still carry the two legs so
    the strategy and the two-leg backtest can see them. Hedge coefficients
    at time t do not use rows after t, and ``train_ols`` does not use the
    test block at all.
    """

    if filter_on not in ("spread", "a"):
        raise ValueError("filter_on must be 'spread' or 'a'")
    if filter_on == "a":
        return _leg_frame(train_df), _leg_frame(test_df)
    log_a = np.concatenate([_log_prices(train_df)[0], _log_prices(test_df)[0]])
    log_b = np.concatenate([_log_prices(train_df)[1], _log_prices(test_df)[1]])
    alpha, beta = hedge_path(log_a, log_b, hedge_mode, len(train_df), rolling_bars)
    spread = log_a - beta * log_b - alpha
    change = np.zeros(spread.shape[0], dtype=np.float64)
    change[1:] = np.diff(spread)
    close = 100.0 * np.exp(np.cumsum(change))
    combined = pd.concat([train_df, test_df], ignore_index=True)
    frame = _with_legs(combined)
    frame["close"] = close
    frame["ret"] = change
    train_end = len(train_df)
    return (
        frame.iloc[:train_end].reset_index(drop=True),
        frame.iloc[train_end:].reset_index(drop=True),
    )


def _leg_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Leg A as the filter series. Leg columns stay beside it."""

    out = _with_legs(frame)
    out["close"] = frame["close_a"].to_numpy(dtype=np.float64)
    out["ret"] = frame["ret_a"].to_numpy(dtype=np.float64)
    for source, target in (
        ("open_a", "open"),
        ("high_a", "high"),
        ("low_a", "low"),
        ("volume_a", "volume"),
    ):
        if source in frame.columns:
            out[target] = frame[source].to_numpy(dtype=np.float64)
    return out


def _with_legs(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("ts", "close_a", "close_b", "ret_a", "ret_b")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"pair frame is missing columns: {missing}")
    out = pd.DataFrame(
        {
            "ts": frame["ts"].to_numpy(dtype=np.int64),
            "close_a": frame["close_a"].to_numpy(dtype=np.float64),
            "close_b": frame["close_b"].to_numpy(dtype=np.float64),
            "ret_a": frame["ret_a"].to_numpy(dtype=np.float64),
            "ret_b": frame["ret_b"].to_numpy(dtype=np.float64),
        }
    )
    return out


class PairsStatArbStrategy(Strategy):
    """Fade a residual spread with positions on both legs.

    ``fit`` sees the train split only. ``train_ols`` freezes alpha and beta
    there. ``expanding_ols`` and ``rolling_ols`` append the current bar in
    ``step`` and re-estimate from bars ``<= t``, including the train sample
    stored by ``fit``. ``reset`` restores that train sample and clears the
    z-score hysteresis. It does not drop the fitted hedge.
    """

    trades_two_legs = True

    def __init__(
        self,
        window: int = 30,
        z_enter: float = 2.0,
        z_exit: float = 0.5,
        *,
        hedge_mode: str = "train_ols",
        rolling_bars: int | None = None,
        rolling_days: int = 30,
        surprise_scale: float = 1.0,
        surprise_threshold: float = 0.0,
        regime_cutoff: float | None = 0.85,
        target_vol: float | None = None,
        vol_eps: float = 1e-8,
        vol_overlay: bool = True,
        overlay_sizing: str = "every_bar",
    ) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        if z_enter <= 0.0:
            raise ValueError("z_enter must be positive")
        if not 0.0 <= z_exit < z_enter:
            raise ValueError("z_exit must lie in [0, z_enter)")
        if hedge_mode not in _HEDGE_MODES:
            raise ValueError(f"unknown hedge mode {hedge_mode!r}")
        if rolling_bars is not None and rolling_bars < 2:
            raise ValueError("rolling_bars must be at least 2")
        super().__init__(
            surprise_scale=surprise_scale,
            surprise_threshold=surprise_threshold,
            regime_cutoff=regime_cutoff,
            target_vol=target_vol,
            vol_eps=vol_eps,
            vol_overlay=vol_overlay,
            overlay_sizing=overlay_sizing,
        )
        self.window = int(window)
        self.z_enter = float(z_enter)
        self.z_exit = float(z_exit)
        self.hedge_mode = hedge_mode
        self.rolling_bars = None if rolling_bars is None else int(rolling_bars)
        self.rolling_days = int(rolling_days)
        self.alpha_ = 0.0
        self.beta_ = 1.0
        self._frozen_alpha = 0.0
        self._frozen_beta = 1.0
        self._train_log_a = np.zeros(0, dtype=np.float64)
        self._train_log_b = np.zeros(0, dtype=np.float64)
        self._train_spreads = np.zeros(0, dtype=np.float64)
        self._hist_a: list[float] = []
        self._hist_b: list[float] = []
        self._spreads: list[float] = []
        self._side = 0

    def fit(self, train_df: pd.DataFrame) -> None:
        log_a, log_b = _log_prices(train_df)
        if self.rolling_bars is None and "ts" in train_df.columns:
            self.rolling_bars = rolling_bars_for(train_df["ts"].to_numpy(), self.rolling_days)
        if self.rolling_bars is None:
            self.rolling_bars = max(self.window, 2)
        self._train_log_a = log_a
        self._train_log_b = log_b
        self._frozen_alpha, self._frozen_beta = ols_alpha_beta(log_a, log_b)
        alpha, beta = hedge_path(
            log_a,
            log_b,
            self.hedge_mode,
            len(log_a),
            self.rolling_bars,
        )
        self._train_spreads = log_a - beta * log_b - alpha
        self.alpha_ = float(alpha[-1]) if self.hedge_mode == "train_ols" else float(alpha[-1])
        self.beta_ = float(beta[-1])
        if self.hedge_mode == "train_ols":
            self.alpha_ = self._frozen_alpha
            self.beta_ = self._frozen_beta
        self.reset()

    def reset(self) -> None:
        """Clear the book state. The train hedge sample stays."""

        self._side = 0
        self._spreads = [float(value) for value in self._train_spreads[-self.window :]]
        self._hist_a = [float(value) for value in self._train_log_a]
        self._hist_b = [float(value) for value in self._train_log_b]
        if self.hedge_mode == "train_ols":
            self.alpha_ = self._frozen_alpha
            self.beta_ = self._frozen_beta

    def step(self, obs: Bar, state: FilterState) -> float:
        if obs.close_a is None or obs.close_b is None:
            raise KeyError("PairsStatArbStrategy requires close_a and close_b on the bar")
        if obs.close_a <= 0.0 or obs.close_b <= 0.0:
            raise ValueError("pair prices must be positive")
        log_a = float(np.log(obs.close_a))
        log_b = float(np.log(obs.close_b))
        self._hist_a.append(log_a)
        self._hist_b.append(log_b)
        self.alpha_, self.beta_ = self._coefficients()
        spread = log_a - self.beta_ * log_b - self.alpha_
        self._spreads.append(spread)
        if len(self._spreads) < self.window:
            self._side = 0
            raw = 0.0
        else:
            window = np.asarray(self._spreads[-self.window :], dtype=np.float64)
            scale = float(window.std(ddof=0))
            if scale == 0.0:
                z_score = 0.0
            else:
                z_score = (spread - float(window.mean())) / scale
            self._side = _next_side(self._side, z_score, self.z_enter, self.z_exit)
            raw = float(self._side)
        return self.apply_overlay(raw, state)

    def leg_exposures(self, book: float) -> tuple[float, float]:
        """``pos_a = book``, ``pos_b = -beta * book``. Beta is not clipped."""

        return float(book), float(-self.beta_ * book)

    def _coefficients(self) -> tuple[float, float]:
        if self.hedge_mode == "train_ols":
            return self._frozen_alpha, self._frozen_beta
        hist_a = np.asarray(self._hist_a, dtype=np.float64)
        hist_b = np.asarray(self._hist_b, dtype=np.float64)
        if self.hedge_mode == "rolling_ols":
            width = self.rolling_bars or len(hist_a)
            hist_a = hist_a[-width:]
            hist_b = hist_b[-width:]
        return ols_alpha_beta(hist_a, hist_b)
