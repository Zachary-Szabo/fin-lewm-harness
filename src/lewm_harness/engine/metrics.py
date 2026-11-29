"""Performance statistics for a realized PnL path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceMetrics:
    """Summary of one backtest.

    ``total_return`` is the sum of step PnL (arithmetic, not compounded).
    ``sharpe`` is the mean step PnL over its sample standard deviation,
    scaled by ``sqrt(periods_per_year)``. Synthetic steps are not calendar
    days; the default of 252 only puts numbers on a familiar scale.
    ``max_drawdown`` is the largest peak-to-trough loss of the equity
    curve ``1 + cumsum(pnl)``, expressed as a positive fraction of the
    peak. ``turnover`` is the mean absolute position change, including the
    move from a flat start. ``win_rate`` is the fraction of non-zero PnL
    steps that are positive, or 0 when every step is flat.
    """

    total_return: float
    sharpe: float
    max_drawdown: float
    turnover: float
    win_rate: float


def position_flat_fraction(positions: np.ndarray) -> float:
    """Fraction of decision bars where every leg is flat."""

    values = np.asarray(positions)
    if values.size == 0:
        return 0.0
    if values.ndim == 1:
        return float(np.mean(values == 0.0))
    if values.ndim != 2:
        raise ValueError("positions must be 1d or 2d")
    return float(np.mean(np.all(values == 0.0, axis=1)))


def position_change_sizes(positions: np.ndarray) -> np.ndarray:
    """Absolute turnover per decision bar, including the move off a flat start.

    A scalar book is ``|d pos|``. A two-leg book is ``|d pos_a| + |d pos_b|``.
    """

    values = np.asarray(positions, dtype=np.float64)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    if values.ndim == 1:
        return np.abs(np.diff(values, prepend=0.0))
    if values.ndim != 2:
        raise ValueError("positions must be 1d or 2d")
    prepend = np.zeros((1, values.shape[1]), dtype=np.float64)
    return np.abs(np.diff(values, axis=0, prepend=prepend)).sum(axis=1)


def count_trades(positions: np.ndarray, *, eps: float = 0.0) -> int:
    """Number of bars whose absolute position change exceeds ``eps``.

    This counts rebalances, including size changes while already invested.
    """

    changes = position_change_sizes(positions)
    if changes.size == 0:
        return 0
    return int(np.sum(changes > eps))


def book_magnitudes(positions: np.ndarray) -> np.ndarray:
    """Absolute book size per bar. Two legs use ``|pos_a| + |pos_b|``."""

    values = np.asarray(positions, dtype=np.float64)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    if values.ndim == 1:
        return np.abs(values)
    if values.ndim != 2:
        raise ValueError("positions must be 1d or 2d")
    return np.abs(values).sum(axis=1)


def count_entries(positions: np.ndarray, *, eps: float = 1e-12) -> int:
    """Count flat-to-invested transitions of the book.

    A bar is an entry when the previous absolute size is at most ``eps`` and
    the current size exceeds ``eps``. The book starts flat. A direct sign
    flip (for example ``+1`` to ``-1`` with no flat bar between) is not an
    entry. Magnitudes at or below ``eps`` count as flat.
    """

    sizes = book_magnitudes(positions)
    if sizes.size == 0:
        return 0
    previous = np.concatenate([[0.0], sizes[:-1]])
    return int(np.sum((previous <= eps) & (sizes > eps)))


def rebalance_fraction(positions: np.ndarray, *, eps: float = 0.0) -> float:
    """Fraction of decision bars with a non-zero absolute position change.

    This is a rebalance rate, not time invested. Prefer this name over
    :func:`active_fraction`.
    """

    changes = position_change_sizes(positions)
    if changes.size == 0:
        return 0.0
    return float(np.mean(changes > eps))


def active_fraction(positions: np.ndarray, *, eps: float = 0.0) -> float:
    """Deprecated alias of :func:`rebalance_fraction`.

    Kept for one release so existing ``windows.csv`` readers keep working.
    It is **not** the fraction of bars the book is invested; use
    :func:`invested_fraction` for that.
    """

    return rebalance_fraction(positions, eps=eps)


def invested_fraction(positions: np.ndarray) -> float:
    """Fraction of decision bars with a non-flat book (``1 - flat_fraction``)."""

    return 1.0 - position_flat_fraction(positions)


def gross_exposure_mean(positions: np.ndarray) -> float:
    """Mean absolute exposure. Two legs sum ``|pos_a| + |pos_b|``."""

    values = np.asarray(positions, dtype=np.float64)
    if values.size == 0:
        return 0.0
    if values.ndim == 1:
        return float(np.mean(np.abs(values)))
    if values.ndim != 2:
        raise ValueError("positions must be 1d or 2d")
    return float(np.mean(np.abs(values).sum(axis=1)))


def _turnover(positions: np.ndarray) -> float:
    """Mean absolute position change. Two legs add ``|d pos_a| + |d pos_b|``."""

    changes = position_change_sizes(positions)
    return float(changes.mean()) if changes.size else 0.0


def compute_metrics(
    pnl_series: np.ndarray,
    pos_series: np.ndarray,
    *,
    periods_per_year: float = 252.0,
) -> PerformanceMetrics:
    """Summarize ``pnl_series`` and the positions that produced it."""

    pnl = np.asarray(pnl_series, dtype=np.float64)
    positions = np.asarray(pos_series, dtype=np.float64)
    if pnl.ndim != 1:
        raise ValueError("pnl_series must be one-dimensional")
    if positions.ndim not in (1, 2):
        raise ValueError("pos_series must be one-dimensional or one row per leg")
    if positions.shape[0] != pnl.shape[0]:
        raise ValueError("pos_series and pnl_series must have the same length")
    if periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be positive")
    if pnl.size == 0:
        return PerformanceMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    total_return = float(pnl.sum())
    if pnl.size < 2 or float(pnl.std(ddof=1)) == 0.0:
        sharpe = 0.0
    else:
        sharpe = float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(periods_per_year))

    equity = 1.0 + np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    denominator = np.where(peak > 0.0, peak, 1.0)
    max_drawdown = float(np.max((peak - equity) / denominator))

    turnover = _turnover(positions)
    active = pnl != 0.0
    if np.any(active):
        win_rate = float(np.mean(pnl[active] > 0.0))
    else:
        win_rate = 0.0
    return PerformanceMetrics(
        total_return=total_return,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        turnover=turnover,
        win_rate=win_rate,
    )
