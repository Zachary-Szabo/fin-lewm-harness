"""Strictly causal step-by-step backtest loop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lewm_harness.engine.bars import EXCLUDED_COLUMNS, make_bar
from lewm_harness.engine.metrics import PerformanceMetrics
from lewm_harness.filters.base import RegimeFilter
from lewm_harness.strategies.base import Strategy
from lewm_harness.types import FilterState

# Re-exported so existing readers of this module still see the column rule.
_EXCLUDED_COLUMNS = EXCLUDED_COLUMNS


@dataclass
class BacktestResult:
    """Aligned online outputs of one causal pass.

    ``states[i]`` and ``positions[i]`` are the decision at bar ``i``.
    ``pnl[i]`` is the return that decision earned on bar ``i + 1``, net of
    the turnover fee charged when the position was set. The last bar is
    not a decision: it only supplies the next return.

    A scalar book stores ``positions`` with shape ``(n,)``. A two-leg book
    stores shape ``(n, 2)`` as ``(pos_a, pos_b)``. The legs are not clipped
    again after the book is clipped to ``[-1, 1]``.
    """

    pnl: np.ndarray
    positions: np.ndarray
    states: list[FilterState]
    metrics: PerformanceMetrics | None = None


def run_backtest(
    df: pd.DataFrame,
    filt: RegimeFilter,
    strategy: Strategy,
    fee_bps: float = 1.0,
) -> BacktestResult:
    """Run ``filt`` and ``strategy`` one bar at a time.

    At step ``t`` the engine builds ``Bar(t)`` from row ``t`` only, calls
    ``filt.update`` and ``strategy.step``, and clips the book to
    ``[-1, 1]``. A scalar book earns

        pos_t * ret_{t+1} - fee_bps * 1e-4 * abs(pos_t - pos_{t-1})

    A strategy with ``trades_two_legs`` splits that book into legs and earns

        pos_a_t * ret_a_{t+1} + pos_b_t * ret_b_{t+1}
        - fee_bps * 1e-4 * (abs(d pos_a) + abs(d pos_b))

    with both legs starting at 0. The forward returns are outcomes. They
    are never placed on the bar that the filter or strategy sees.

    ``fit`` is not called here. Walk-forward fits the filter and the
    strategy on the training slice first; ``run_backtest`` only resets
    online state so a fitted model can be replayed from a flat book.
    """

    if fee_bps < 0.0:
        raise ValueError("fee_bps must be non-negative")
    missing = {"ts", "close", "ret"} - set(df.columns)
    if missing:
        raise ValueError(f"backtest frame is missing columns: {sorted(missing)}")
    n_rows = len(df)
    if n_rows < 2:
        raise ValueError("backtest frame must contain at least 2 rows")

    two_leg = bool(getattr(strategy, "trades_two_legs", False))
    returns = df["ret"].to_numpy(dtype=np.float64)
    if two_leg:
        missing_legs = {"ret_a", "ret_b"} - set(df.columns)
        if missing_legs:
            raise ValueError(f"two-leg backtest is missing columns: {sorted(missing_legs)}")
        ret_a = df["ret_a"].to_numpy(dtype=np.float64)
        ret_b = df["ret_b"].to_numpy(dtype=np.float64)

    filt.reset()
    strategy.reset()
    strategy._reset_overlay_state()
    strategy.bind_runtime_vol_target(getattr(filt, "reference_vol_", None))
    n_decisions = n_rows - 1
    positions = np.zeros((n_decisions, 2) if two_leg else n_decisions, dtype=np.float64)
    pnl = np.zeros(n_decisions, dtype=np.float64)
    states: list[FilterState] = []
    previous = 0.0
    prev_a = 0.0
    prev_b = 0.0
    fee_rate = fee_bps * 1e-4

    for t in range(n_decisions):
        bar = make_bar(df, t)
        state = filt.update(bar)
        book = float(np.clip(strategy.step(bar, state), -1.0, 1.0))
        if two_leg:
            legs = strategy.leg_exposures(book)
            if legs is None:
                raise RuntimeError("trades_two_legs strategy did not return leg positions")
            pos_a, pos_b = float(legs[0]), float(legs[1])
            pnl[t] = (
                pos_a * float(ret_a[t + 1])
                + pos_b * float(ret_b[t + 1])
                - fee_rate * (abs(pos_a - prev_a) + abs(pos_b - prev_b))
            )
            positions[t, 0] = pos_a
            positions[t, 1] = pos_b
            prev_a, prev_b = pos_a, pos_b
        else:
            pnl[t] = book * float(returns[t + 1]) - fee_rate * abs(book - previous)
            positions[t] = book
            previous = book
        states.append(state)

    return BacktestResult(pnl=pnl, positions=positions, states=states)
