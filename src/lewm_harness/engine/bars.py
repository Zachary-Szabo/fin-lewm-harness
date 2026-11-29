"""Build one causal bar from a single frame row."""

from __future__ import annotations

import pandas as pd

from lewm_harness.types import Bar

# Evaluation labels stay off the bar. Every other column is a same-timestamp extra.
EXCLUDED_COLUMNS = frozenset({"ts", "close", "ret", "true_regime"})
# Leg prices live on Bar fields so a filter's feature builder does not
# treat them as generic extras.
_LEG_COLUMNS = ("close_a", "close_b", "ret_a", "ret_b")


def make_bar(frame: pd.DataFrame, index: int) -> Bar:
    """Return the bar at ``index`` using only that row.

    Extra columns become ``Bar.extras``. ``true_regime`` is omitted so a
    strategy cannot read the simulator label.
    """

    row = frame.iloc[index]
    extras: dict[str, float] = {}
    for column in frame.columns:
        if column in EXCLUDED_COLUMNS or column in _LEG_COLUMNS:
            continue
        extras[str(column)] = float(row[column])

    def _leg(name: str) -> float | None:
        if name not in frame.columns:
            return None
        return float(row[name])

    return Bar(
        ts=int(row["ts"]),
        close=float(row["close"]),
        ret=float(row["ret"]),
        extras=extras or None,
        close_a=_leg("close_a"),
        close_b=_leg("close_b"),
        ret_a=_leg("ret_a"),
        ret_b=_leg("ret_b"),
    )
