"""Single-asset spread fade.

This is not a two-leg pairs trade. It fades ``obs.extras["spread"]`` on
one series and the backtester multiplies that scalar position by the
series return. On a real walk-forward with no spread column, the runner
fills the column with ``close_t - trailing mean(close)``. On
``generate_pair_series`` the column is ``log(A) - log(B)`` and ``ret`` is
already the scalar ``0.5 * (ret_a - ret_b)``. Neither path charges a fee
on two legs. The two-leg book is :class:`PairsStatArbStrategy`.
"""

from __future__ import annotations

import warnings

import numpy as np

from lewm_harness.strategies.base import Strategy
from lewm_harness.types import Bar, FilterState


class SpreadReversionStrategy(Strategy):
    """Fade a contemporaneous spread on a single series.

    The z-score window includes the current spread. The signal is 0 until
    the window is full. A high spread produces a negative position. Like
    price mean reversion, the high-vol pause defaults on.
    """

    def __init__(
        self,
        window: int = 30,
        z_scale: float = 2.0,
        *,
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
        if z_scale == 0.0:
            raise ValueError("z_scale must be non-zero")
        super().__init__(
            surprise_scale=surprise_scale,
            surprise_threshold=surprise_threshold,
            regime_cutoff=regime_cutoff,
            target_vol=target_vol,
            vol_eps=vol_eps,
            vol_overlay=vol_overlay,
            overlay_sizing=overlay_sizing,
        )
        self.window = window
        self.z_scale = float(z_scale)
        self._spreads: list[float] = []

    def reset(self) -> None:
        self._spreads = []

    def step(self, obs: Bar, state: FilterState) -> float:
        if obs.extras is None or "spread" not in obs.extras:
            raise KeyError("SpreadReversionStrategy requires obs.extras['spread']")
        spread = float(obs.extras["spread"])
        self._spreads.append(spread)
        if len(self._spreads) < self.window:
            raw = 0.0
        else:
            window = np.asarray(self._spreads[-self.window :], dtype=np.float64)
            scale = float(window.std(ddof=0))
            if scale == 0.0:
                raw = 0.0
            else:
                z_score = (spread - float(window.mean())) / scale
                raw = float(np.clip(-z_score / self.z_scale, -1.0, 1.0))
        return self.apply_overlay(raw, state)


class StatArbStrategy(SpreadReversionStrategy):
    """Deprecated name for :class:`SpreadReversionStrategy`.

    The old name suggested a pairs trade. The behavior is the single-asset
    spread fade above.
    """

    def __init__(self, *args, **kwargs) -> None:
        warnings.warn(
            "StatArbStrategy is the single-asset spread fade; use SpreadReversionStrategy",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
