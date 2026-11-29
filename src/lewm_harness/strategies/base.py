"""Strategy interface and the shared filter overlay."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from lewm_harness.types import Bar, FilterState

_OVERLAY_SIZINGS = ("every_bar", "at_entry")


class Strategy(ABC):
    """Map the current bar and filter state to a target position in [-1, 1].

    Subclasses compute a raw signal from past and present observations,
    then pass it through :meth:`apply_overlay`. The overlay is shared, but
    the high-vol pause is strategy-specific via ``regime_cutoff``:

    * if ``regime_cutoff`` is set and ``state.regime_prob`` exceeds it,
      the position is paused at 0 (mean reversion and pairs do this;
      momentum leaves the cutoff unset);
    * otherwise the raw signal is scaled by
      ``1 / (1 + surprise_scale * max(0, surprise - surprise_threshold))``,
      where ``surprise`` is the filter's training-set z-score;
    * if a vol target is active, that result is multiplied by
      ``min(1, target_vol / max(pred_vol, vol_eps))``. An explicit
      ``target_vol`` wins. Otherwise the backtester fills the target with
      the filter's median training ``pred_vol``.

    ``overlay_sizing`` controls when that multiplier is refreshed:

    * ``every_bar`` (default): recompute surprise and vol multipliers each bar;
    * ``at_entry``: freeze the product of those multipliers from the entry bar
      until the book goes flat, the regime pause fires, or the raw sign flips.

    The overlay never opens a flat book: if ``raw`` is 0, the output is 0.
    The backtester clips again, so a strategy that forgets to clip cannot
    publish a position outside ``[-1, 1]``.
    """

    def __init__(
        self,
        *,
        surprise_scale: float = 1.0,
        surprise_threshold: float = 0.0,
        regime_cutoff: float | None = None,
        target_vol: float | None = None,
        vol_eps: float = 1e-8,
        vol_overlay: bool = True,
        overlay_sizing: str = "every_bar",
    ) -> None:
        if surprise_scale < 0.0:
            raise ValueError("surprise_scale must be non-negative")
        if regime_cutoff is not None and not 0.0 <= regime_cutoff <= 1.0:
            raise ValueError("regime_cutoff must be in [0, 1] when set")
        if target_vol is not None and target_vol <= 0.0:
            raise ValueError("target_vol must be positive")
        if vol_eps <= 0.0:
            raise ValueError("vol_eps must be positive")
        if overlay_sizing not in _OVERLAY_SIZINGS:
            raise ValueError(f"overlay_sizing must be one of {_OVERLAY_SIZINGS}")
        self.surprise_scale = float(surprise_scale)
        self.surprise_threshold = float(surprise_threshold)
        self.regime_cutoff = None if regime_cutoff is None else float(regime_cutoff)
        self.target_vol = None if target_vol is None else float(target_vol)
        self.vol_eps = float(vol_eps)
        self.vol_overlay = bool(vol_overlay)
        self.overlay_sizing = overlay_sizing
        self._runtime_target_vol: float | None = None
        self._reset_overlay_state()

    def fit(self, train_df: pd.DataFrame) -> None:
        """Estimate parameters from the training split only.

        The default is a no-op. Walk-forward calls this on the train
        months and then ``run_backtest`` on the test months. ``run_backtest``
        does not call ``fit``, so a strategy cannot refit on the test slice.
        """

        del train_df

    def leg_exposures(self, book: float) -> tuple[float, float] | None:
        """Map a clipped book position to two legs, or ``None`` for one leg.

        The scalar backtest ignores this. A two-leg book returns
        ``(pos_a, pos_b)`` after ``apply_overlay`` has already scaled
        ``book``.
        """

        del book
        return None

    def bind_runtime_vol_target(self, reference_vol: float | None) -> None:
        """Select this run's inverse-vol target.

        ``target_vol`` is the caller's override. Otherwise a positive
        ``reference_vol`` from the fitted filter is the calibrated target.
        ``vol_overlay=False`` leaves the multiplier at 1 so an ablation
        can turn the vol leg off without changing the default.
        """

        if not self.vol_overlay:
            self._runtime_target_vol = None
            return
        if self.target_vol is not None:
            self._runtime_target_vol = self.target_vol
        elif reference_vol is not None and reference_vol > 0.0:
            self._runtime_target_vol = float(reference_vol)
        else:
            self._runtime_target_vol = None

    def _reset_overlay_state(self) -> None:
        """Clear held overlay multipliers. Called at the start of every replay."""

        self._held_multiplier: float | None = None
        self._held_sign: float = 0.0

    @abstractmethod
    def reset(self) -> None:
        """Forget rolling signal state. Overlay settings stay in place."""

    @abstractmethod
    def step(self, obs: Bar, state: FilterState) -> float:
        """Return the target position for the current bar."""

    def _overlay_multipliers(self, state: FilterState) -> tuple[float, float]:
        excess = max(0.0, state.surprise - self.surprise_threshold)
        surprise_multiplier = 1.0 / (1.0 + self.surprise_scale * excess)
        target = self.target_vol if self.target_vol is not None else self._runtime_target_vol
        if target is None:
            vol_multiplier = 1.0
        else:
            vol_multiplier = min(1.0, target / max(state.pred_vol, self.vol_eps))
        return surprise_multiplier, vol_multiplier

    def apply_overlay(self, raw_position: float, state: FilterState) -> float:
        """Scale or pause ``raw_position`` using the current filter state.

        Held multipliers for ``at_entry`` use only the current bar's state
        when an entry (or sign flip) is detected. Bars after that reuse the
        held product; the overlay never invents a non-zero book from a flat
        raw signal.
        """

        raw = float(raw_position)
        if raw == 0.0:
            self._reset_overlay_state()
            return 0.0
        if self.regime_cutoff is not None and state.regime_prob > self.regime_cutoff:
            self._reset_overlay_state()
            return 0.0
        if self.overlay_sizing == "every_bar":
            surprise_multiplier, vol_multiplier = self._overlay_multipliers(state)
            return float(np.clip(raw * surprise_multiplier * vol_multiplier, -1.0, 1.0))
        sign = 1.0 if raw > 0.0 else -1.0
        if self._held_multiplier is None or self._held_sign != sign:
            surprise_multiplier, vol_multiplier = self._overlay_multipliers(state)
            self._held_multiplier = surprise_multiplier * vol_multiplier
            self._held_sign = sign
        return float(np.clip(raw * self._held_multiplier, -1.0, 1.0))
