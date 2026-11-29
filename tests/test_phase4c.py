"""Phase 4c: overlay sizing (every_bar vs at_entry) and metric naming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from lewm_harness.data.markov import generate_pair_series
from lewm_harness.engine import monthly_walk
from lewm_harness.engine.backtester import run_backtest
from lewm_harness.engine.metrics import (
    count_entries,
    count_trades,
    invested_fraction,
    rebalance_fraction,
)
from lewm_harness.engine.monthly_walk import PairSpec, run_monthly_walk_forward
from lewm_harness.filters.identity import IdentityFilter
from lewm_harness.strategies.mean_reversion import MeanReversionStrategy
from lewm_harness.strategies.pairs import PairsStatArbStrategy
from lewm_harness.types import FilterState
from lewm_harness.world_model.train import TrainConfig, resolve_device

_INVARIANT_DRAWS = 2500
_OVERLAY_MODES = ("full", "regime", "surprise", "vol", "none")
_SIZINGS = ("every_bar", "at_entry")


def _mode_kwargs(mode: str) -> dict:
    if mode == "full":
        return {"surprise_scale": 1.0, "vol_overlay": True, "regime_cutoff": 0.85}
    if mode == "regime":
        return {"surprise_scale": 0.0, "vol_overlay": False, "regime_cutoff": 0.85}
    if mode == "surprise":
        return {"surprise_scale": 1.0, "vol_overlay": False, "regime_cutoff": None}
    if mode == "vol":
        return {"surprise_scale": 0.0, "vol_overlay": True, "regime_cutoff": None}
    if mode == "none":
        return {"surprise_scale": 0.0, "vol_overlay": False, "regime_cutoff": None}
    raise ValueError(mode)


def _strategy(mode: str, sizing: str) -> MeanReversionStrategy:
    return MeanReversionStrategy(window=5, **_mode_kwargs(mode), overlay_sizing=sizing, target_vol=0.02)


def _random_state(rng: np.random.Generator) -> FilterState:
    return FilterState(
        filtered_price=100.0,
        regime_prob=float(rng.choice([0.0, 0.2, 0.5, 0.9, 0.99, 1.0])),
        surprise=float(rng.choice([0.0, 0.1, 1.0, 3.0, 10.0, -0.5])),
        pred_vol=float(rng.choice([0.0, 1e-12, 1e-8, 0.01, 0.05, 1.0])),
    )


def test_overlay_never_opens_or_flips_sign_property() -> None:
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(_INVARIANT_DRAWS):
        mode = str(rng.choice(_OVERLAY_MODES))
        sizing = str(rng.choice(_SIZINGS))
        strategy = _strategy(mode, sizing)
        strategy.bind_runtime_vol_target(0.02)
        raw = float(rng.choice([-1.0, 0.0, 1.0]))
        if rng.random() < 0.5:
            raw = float(rng.uniform(-1.0, 1.0))
        state = _random_state(rng)
        out = strategy.apply_overlay(raw, state)
        checked += 1
        if raw == 0.0:
            assert out == 0.0
        assert abs(out) <= abs(raw) + 1e-15
        if out != 0.0:
            assert np.sign(out) == np.sign(raw)
    assert checked == _INVARIANT_DRAWS


def test_at_entry_holds_size_while_raw_stays_invested() -> None:
    strategy = MeanReversionStrategy(
        window=5,
        surprise_scale=1.0,
        vol_overlay=True,
        regime_cutoff=None,
        target_vol=0.02,
        overlay_sizing="at_entry",
    )
    strategy.bind_runtime_vol_target(0.02)
    strategy._reset_overlay_state()
    outs = []
    for surprise, pred_vol in [
        (0.0, 0.02),
        (2.0, 0.04),
        (5.0, 0.01),
        (0.5, 0.08),
        (3.0, 0.03),
        (1.0, 0.06),
        (4.0, 0.015),
        (0.2, 0.05),
        (2.5, 0.025),
        (1.5, 0.07),
    ]:
        state = FilterState(filtered_price=100.0, regime_prob=0.0, surprise=surprise, pred_vol=pred_vol)
        outs.append(strategy.apply_overlay(1.0, state))
    assert len(outs) == 10
    assert all(value == pytest.approx(outs[0]) for value in outs)
    raw_path = np.ones(10, dtype=np.float64)
    held_path = np.asarray(outs, dtype=np.float64)
    assert count_trades(held_path) == count_trades(raw_path)


def test_at_entry_resizes_after_regime_pause() -> None:
    strategy = MeanReversionStrategy(
        window=5,
        surprise_scale=1.0,
        vol_overlay=True,
        regime_cutoff=0.85,
        target_vol=0.02,
        overlay_sizing="at_entry",
    )
    strategy.bind_runtime_vol_target(0.02)
    strategy._reset_overlay_state()
    path = []
    # Entry with calm vol.
    path.append(
        strategy.apply_overlay(
            1.0, FilterState(filtered_price=100.0, regime_prob=0.0, surprise=0.0, pred_vol=0.02)
        )
    )
    # Still invested; hold first multiplier even if surprise jumps.
    path.append(
        strategy.apply_overlay(
            1.0, FilterState(filtered_price=100.0, regime_prob=0.0, surprise=4.0, pred_vol=0.02)
        )
    )
    assert path[1] == pytest.approx(path[0])
    # Regime pause clears the hold.
    paused = strategy.apply_overlay(
        1.0, FilterState(filtered_price=100.0, regime_prob=0.95, surprise=0.0, pred_vol=0.02)
    )
    assert paused == 0.0
    # Fresh entry after the pause with a different surprise → new multiplier.
    after = strategy.apply_overlay(
        1.0, FilterState(filtered_price=100.0, regime_prob=0.0, surprise=4.0, pred_vol=0.02)
    )
    assert after != pytest.approx(path[0])
    assert after > 0.0
    positions = np.asarray(path + [paused, after], dtype=np.float64)
    assert count_entries(positions) == 2


def test_invested_vs_rebalance_fraction_on_toy_path() -> None:
    raw = np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    overlaid = np.array([0.0, 1.0, 0.7, 0.4, 0.0], dtype=np.float64)
    assert invested_fraction(raw) == pytest.approx(0.6)
    assert invested_fraction(overlaid) == pytest.approx(0.6)
    assert rebalance_fraction(overlaid) > rebalance_fraction(raw)
    assert count_entries(raw) == count_entries(overlaid)


def test_fee_zero_matches_gross_two_leg_and_fee_four_matches_turnover() -> None:
    n = 40
    idx = np.arange(n)
    close_a = 100.0 * np.exp(0.001 * idx)
    close_b = 80.0 * np.exp(0.0012 * idx + 0.0003 * np.sin(idx))
    ret_a = np.zeros(n)
    ret_b = np.zeros(n)
    ret_a[1:] = close_a[1:] / close_a[:-1] - 1.0
    ret_b[1:] = close_b[1:] / close_b[:-1] - 1.0
    frame = pd.DataFrame(
        {
            "ts": np.arange(n, dtype=np.int64) * 60_000,
            "close": close_a,
            "ret": ret_a,
            "close_a": close_a,
            "close_b": close_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
        }
    )
    strategy = PairsStatArbStrategy(
        window=8,
        z_enter=0.5,
        z_exit=0.1,
        hedge_mode="expanding_ols",
        rolling_bars=12,
        surprise_scale=0.0,
        vol_overlay=False,
        regime_cutoff=None,
    )
    strategy.fit(frame.iloc[:20])
    filt = IdentityFilter()
    filt.fit(frame.iloc[:20])
    zero = run_backtest(frame.iloc[20:], filt, strategy, fee_bps=0.0)
    strategy.fit(frame.iloc[:20])
    filt.fit(frame.iloc[:20])
    four = run_backtest(frame.iloc[20:], filt, strategy, fee_bps=4.0)
    pos = zero.positions
    test = frame.iloc[20:].reset_index(drop=True)
    ra = test["ret_a"].to_numpy(dtype=np.float64)
    rb = test["ret_b"].to_numpy(dtype=np.float64)
    gross = pos[:, 0] * ra[1:] + pos[:, 1] * rb[1:]
    np.testing.assert_allclose(zero.pnl, gross, atol=0.0, rtol=0.0)
    dpos = np.abs(np.diff(pos, axis=0, prepend=np.zeros((1, 2)))).sum(axis=1)
    np.testing.assert_allclose(four.pnl, gross - 4e-4 * dpos, atol=1e-12, rtol=0.0)


def _stamp_months(n_months: int = 3, bars: int = 40) -> list[int]:
    stamps: list[int] = []
    for month in range(n_months):
        start = pd.Timestamp("2024-01-01", tz="UTC") + pd.DateOffset(months=month)
        for step in range(bars):
            stamps.append(int((start + pd.Timedelta(minutes=5 * step)).timestamp() * 1000))
    return stamps


def _pair_frame(seed: int = 6, n_months: int = 3, bars: int = 40) -> pd.DataFrame:
    raw = generate_pair_series(n_months * bars, seed=seed)
    close_a = raw["close"].to_numpy(dtype=np.float64)
    close_b = raw["close_b"].to_numpy(dtype=np.float64)
    ret_a = np.zeros(len(close_a))
    ret_b = np.zeros(len(close_b))
    ret_a[1:] = close_a[1:] / close_a[:-1] - 1.0
    ret_b[1:] = close_b[1:] / close_b[:-1] - 1.0
    return pd.DataFrame(
        {
            "ts": _stamp_months(n_months=n_months, bars=bars),
            "close_a": close_a,
            "close_b": close_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
        }
    )


_OLD_CORE = [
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
    "periods_per_year",
    "overlay",
]


def test_default_matches_explicit_every_bar(tmp_path: Path) -> None:
    frame = _pair_frame(seed=3)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    kwargs = dict(
        config=TrainConfig(epochs=1, n_steps=120, seq_len=8, patience=2, batch_size=32, pred_hop=1),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        fee_bps=4.0,
        interval="5m",
        pair=spec,
    )
    run_monthly_walk_forward(frame, tmp_path / "default", **kwargs)
    run_monthly_walk_forward(
        frame, tmp_path / "explicit", overlay_sizing="every_bar", **kwargs
    )
    left = pd.read_csv(tmp_path / "default" / "windows.csv")
    right = pd.read_csv(tmp_path / "explicit" / "windows.csv")
    pd.testing.assert_frame_equal(left[_OLD_CORE], right[_OLD_CORE], atol=0.0, rtol=0.0)
    assert (right["overlay_sizing"] == "every_bar").all()
    assert (right["fee_bps"] == 4.0).all()


def test_fee_and_sizing_do_not_bust_checkpoint_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _pair_frame(seed=4)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    out = tmp_path / "hash"
    base = dict(
        config=TrainConfig(epochs=1, n_steps=120, seq_len=8, patience=2, batch_size=32, pred_hop=1),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        interval="5m",
        pair=spec,
    )
    run_monthly_walk_forward(frame, out, fee_bps=4.0, overlay_sizing="every_bar", **base)

    def _boom(*_args, **_kwargs):
        raise AssertionError("run_training must not run when only fee/sizing change")

    monkeypatch.setattr(monthly_walk, "run_training", _boom)
    run_monthly_walk_forward(
        frame,
        out,
        fee_bps=0.0,
        overlay_sizing="at_entry",
        reuse_checkpoints=True,
        overlay_ablation=True,
        **base,
    )


def test_synthetic_smoke_at_entry_ablation(tmp_path: Path) -> None:
    frame = _pair_frame(seed=5)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    out = tmp_path / "smoke"
    run_monthly_walk_forward(
        frame,
        out,
        config=TrainConfig(epochs=1, n_steps=120, seq_len=8, patience=2, batch_size=32, pred_hop=1),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        fee_bps=4.0,
        interval="5m",
        pair=spec,
        overlay_ablation=True,
        overlay_sizing="at_entry",
    )
    summary = (out / "summary.txt").read_text()
    assert "overlay_activity" in summary
    assert "invested_fraction" in summary
    assert "rebalance_fraction" in summary
    activity = pd.read_csv(out / "overlay_activity.csv")
    assert {"invested_fraction", "rebalance_fraction"} <= set(activity.columns)
