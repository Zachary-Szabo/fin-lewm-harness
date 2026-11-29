"""Phase 4: two-leg residual pairs, and the single-asset spread fade."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import torch

from lewm_harness.data.markov import generate_pair_series, generate_regime_series
from lewm_harness.engine.backtester import run_backtest
from lewm_harness.engine.monthly_walk import (
    PairSpec,
    ensure_spread,
    month_labels,
    run_monthly_walk_forward,
)
from lewm_harness.filters.identity import IdentityFilter
from lewm_harness.filters.lewm import LeWMFilter
from lewm_harness.strategies.pairs import (
    PairsStatArbStrategy,
    _next_side,
    build_pair_filter_frames,
    hedge_path,
)
from lewm_harness.strategies.stat_arb import SpreadReversionStrategy, StatArbStrategy
from lewm_harness.types import Bar, FilterState
from lewm_harness.world_model.train import TrainConfig, resolve_device


def _logs(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    log_b = np.cumsum(rng.normal(0.0, 0.01, n))
    log_a = 0.4 + 0.8 * log_b + rng.normal(0.0, 0.003, n)
    return log_a, log_b


def test_overlay_ablation_preserves_the_pause_contract() -> None:
    from lewm_harness.engine.monthly_walk import _pairs_factory

    factory = _pairs_factory(PairSpec("BTCUSDT", "ETHUSDT"), 24)
    full = factory("full")
    assert full.regime_cutoff == 0.85
    assert full.surprise_scale == 1.0
    assert full.vol_overlay is True
    regime = factory("regime")
    assert regime.regime_cutoff == 0.85
    assert regime.surprise_scale == 0.0
    assert regime.vol_overlay is False
    surprise = factory("surprise")
    assert surprise.regime_cutoff is None
    assert surprise.vol_overlay is False
    vol = factory("vol")
    assert vol.regime_cutoff is None
    assert vol.surprise_scale == 0.0
    assert vol.vol_overlay is True


def test_hysteresis_fades_and_holds() -> None:
    assert _next_side(0, 2.5, 2.0, 0.5) == -1
    assert _next_side(0, -2.5, 2.0, 0.5) == 1
    assert _next_side(0, 1.0, 2.0, 0.5) == 0
    assert _next_side(-1, 1.0, 2.0, 0.5) == -1
    assert _next_side(-1, 0.4, 2.0, 0.5) == 0
    assert _next_side(-1, -2.2, 2.0, 0.5) == 1
    assert _next_side(1, -1.0, 2.0, 0.5) == 1


def test_train_ols_hedge_ignores_both_test_legs() -> None:
    log_a, log_b = _logs(80, 1)
    alpha, beta = hedge_path(log_a, log_b, "train_ols", 50, 10)
    for leg in ("a", "b"):
        pert_a = log_a.copy()
        pert_b = log_b.copy()
        if leg == "a":
            pert_a[50:] += 3.0
        else:
            pert_b[50:] += 3.0
        alpha_b, beta_b = hedge_path(pert_a, pert_b, "train_ols", 50, 10)
        np.testing.assert_array_equal(alpha, alpha_b)
        np.testing.assert_array_equal(beta, beta_b)


def test_expanding_and_rolling_beta_are_causal() -> None:
    log_a, log_b = _logs(40, 2)
    for mode, width in (("rolling_ols", 8), ("expanding_ols", 8)):
        _, beta = hedge_path(log_a, log_b, mode, 20, width)
        future_a = log_a.copy()
        future_a[20:] += 2.0
        _, beta_future = hedge_path(future_a, log_b, mode, 20, width)
        np.testing.assert_array_equal(beta[:20], beta_future[:20])
        past_a = log_a.copy()
        past_a[6] += 2.0
        _, beta_past = hedge_path(past_a, log_b, mode, 20, width)
        assert beta_past[10] != pytest.approx(beta[10])


def test_online_rolling_beta_matches_the_path_and_ignores_the_future() -> None:
    log_a, log_b = _logs(40, 3)
    close_a = np.exp(log_a)
    close_b = np.exp(log_b)
    frame = pd.DataFrame(
        {
            "ts": np.arange(40) * 3_600_000,
            "close_a": close_a,
            "close_b": close_b,
            "ret_a": np.zeros(40),
            "ret_b": np.zeros(40),
        }
    )
    state = FilterState(1.0, 0.0, 0.0, 0.01)

    def stepped(source: pd.DataFrame) -> list[float]:
        strategy = PairsStatArbStrategy(
            window=5,
            hedge_mode="rolling_ols",
            rolling_bars=8,
            surprise_scale=0.0,
            regime_cutoff=None,
            vol_overlay=False,
        )
        strategy.fit(source.iloc[:20])
        values = []
        for index in range(20, 30):
            bar = Bar(
                ts=int(source["ts"].iloc[index]),
                close=float(source["close_a"].iloc[index]),
                ret=0.0,
                close_a=float(source["close_a"].iloc[index]),
                close_b=float(source["close_b"].iloc[index]),
            )
            strategy.step(bar, state)
            values.append(strategy.beta_)
        return values

    betas = stepped(frame)
    _, path = hedge_path(log_a[:30], log_b[:30], "rolling_ols", 20, 8)
    np.testing.assert_allclose(betas, path[20:30])
    future = frame.copy()
    future.loc[30:, "close_a"] = future.loc[30:, "close_a"] * 5.0
    np.testing.assert_allclose(stepped(future), betas)
    lookback = frame.copy()
    lookback.loc[24, "close_a"] = lookback.loc[24, "close_a"] * 4.0
    assert stepped(lookback)[-1] != pytest.approx(betas[-1])


def test_position_stays_flat_until_the_z_window_is_full() -> None:
    log_a, log_b = _logs(20, 4)
    frame = pd.DataFrame(
        {
            "ts": np.arange(20) * 300_000,
            "close_a": np.exp(log_a),
            "close_b": np.exp(log_b),
            "ret_a": np.zeros(20),
            "ret_b": np.zeros(20),
        }
    )
    strategy = PairsStatArbStrategy(
        window=30,
        hedge_mode="train_ols",
        rolling_bars=10,
        surprise_scale=0.0,
        regime_cutoff=None,
        vol_overlay=False,
    )
    strategy.fit(frame.iloc[:5])
    state = FilterState(1.0, 0.0, 0.0, 0.01)
    for index in range(5, 15):
        bar = Bar(
            ts=int(frame["ts"].iloc[index]),
            close=float(frame["close_a"].iloc[index]),
            ret=0.0,
            close_a=float(frame["close_a"].iloc[index]),
            close_b=float(frame["close_b"].iloc[index]),
        )
        assert strategy.step(bar, state) == 0.0


def test_spread_reversion_still_runs_on_one_series_and_the_simulator() -> None:
    single = ensure_spread(generate_regime_series(80, seed=1))
    filt = IdentityFilter()
    filt.fit(single.iloc[:40])
    single_result = run_backtest(
        single.iloc[40:],
        filt,
        SpreadReversionStrategy(window=10, surprise_scale=0.0, regime_cutoff=None),
        fee_bps=1.0,
    )
    assert single_result.positions.ndim == 1
    assert np.isfinite(single_result.pnl).all()

    pair = generate_pair_series(80, seed=2)
    filt = IdentityFilter()
    filt.fit(pair.iloc[:40])
    pair_result = run_backtest(
        pair.iloc[40:],
        filt,
        SpreadReversionStrategy(window=10, surprise_scale=0.0, regime_cutoff=None),
        fee_bps=0.0,
    )
    assert pair_result.positions.ndim == 1
    assert np.isfinite(pair_result.pnl).all()


def test_stat_arb_alias_warns() -> None:
    with pytest.warns(DeprecationWarning, match="SpreadReversionStrategy"):
        strategy = StatArbStrategy(window=5)
    assert isinstance(strategy, SpreadReversionStrategy)


def _monthly_pair(seed: int) -> pd.DataFrame:
    raw = generate_pair_series(160, seed=seed)
    stamps: list[int] = []
    for month in range(4):
        start = pd.Timestamp("2024-01-01", tz="UTC") + pd.DateOffset(months=month)
        for step in range(40):
            stamps.append(int((start + pd.Timedelta(minutes=5 * step)).timestamp() * 1000))
    close_a = raw["close"].to_numpy(dtype=np.float64)
    close_b = raw["close_b"].to_numpy(dtype=np.float64)
    ret_a = np.zeros(len(close_a))
    ret_b = np.zeros(len(close_b))
    ret_a[1:] = close_a[1:] / close_a[:-1] - 1.0
    ret_b[1:] = close_b[1:] / close_b[:-1] - 1.0
    return pd.DataFrame(
        {
            "ts": stamps,
            "close_a": close_a,
            "close_b": close_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
        }
    )


def _run_pair(frame: pd.DataFrame, out: Path) -> None:
    run_monthly_walk_forward(
        frame,
        out,
        TrainConfig(epochs=1, n_steps=160, seq_len=8, patience=2, batch_size=32, pred_hop=1),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        fee_bps=4.0,
        interval="5m",
        pair=PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread"),
    )


def test_pair_walk_forward_ignores_perturbed_test_legs(tmp_path: Path) -> None:
    frame = _monthly_pair(7)
    _run_pair(frame, tmp_path / "base")
    labels = month_labels(frame)
    months = list(dict.fromkeys(labels.tolist()))
    test_month = labels.isin([months[2]]).to_numpy()
    train = frame.loc[labels.isin(months[:2])].reset_index(drop=True)
    held_out = frame.loc[test_month].reset_index(drop=True)
    base_fit, _ = build_pair_filter_frames(
        train, held_out, hedge_mode="train_ols", filter_on="spread", rolling_bars=48
    )

    for column in ("close_a", "close_b"):
        perturbed = frame.copy()
        perturbed.loc[test_month, column] = perturbed.loc[test_month, column].to_numpy() * 3.0 + 11.0
        ret_name = "ret_a" if column.endswith("a") else "ret_b"
        perturbed.loc[test_month, ret_name] = 0.25
        _run_pair(perturbed, tmp_path / column)
        left = torch.load(tmp_path / "base" / "checkpoints" / "w0_s0" / "best.pt", map_location="cpu", weights_only=False)
        right = torch.load(tmp_path / column / "checkpoints" / "w0_s0" / "best.pt", map_location="cpu", weights_only=False)
        for key in left["model"]:
            assert torch.equal(left["model"][key], right["model"][key])
        np.testing.assert_array_equal(np.asarray(left["feature_mean"]), np.asarray(right["feature_mean"]))
        np.testing.assert_array_equal(np.asarray(left["feature_std"]), np.asarray(right["feature_std"]))
        train_b = perturbed.loc[labels.isin(months[:2])].reset_index(drop=True)
        test_b = perturbed.loc[test_month].reset_index(drop=True)
        other_fit, _ = build_pair_filter_frames(
            train_b, test_b, hedge_mode="train_ols", filter_on="spread", rolling_bars=48
        )
        pd.testing.assert_frame_equal(base_fit, other_fit)
        filt_left = LeWMFilter(tmp_path / "base" / "checkpoints" / "w0_s0" / "best.pt")
        filt_right = LeWMFilter(tmp_path / column / "checkpoints" / "w0_s0" / "best.pt")
        filt_left.fit(base_fit)
        filt_right.fit(base_fit)
        assert filt_left._surprise_mean == filt_right._surprise_mean
        assert filt_left._surprise_std == filt_right._surprise_std
        hedge = PairsStatArbStrategy(hedge_mode="train_ols", window=10, rolling_bars=48)
        other_hedge = PairsStatArbStrategy(hedge_mode="train_ols", window=10, rolling_bars=48)
        hedge.fit(train)
        other_hedge.fit(train_b)
        assert hedge.beta_ == other_hedge.beta_
        assert hedge.alpha_ == other_hedge.alpha_


def test_two_symbol_root_without_pair_still_raises(tmp_path: Path) -> None:
    (tmp_path / "BTCUSDT" / "5m").mkdir(parents=True)
    (tmp_path / "ETHUSDT" / "5m").mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_walk_forward.py",
            "--data",
            str(tmp_path),
            "--seeds",
            "0",
            "--train-months",
            "2",
            "--test-months",
            "1",
            "--step-months",
            "1",
            "--out",
            str(tmp_path / "out"),
        ],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "more than one symbol" in completed.stderr + completed.stdout


def test_synthetic_two_leg_walk_forward_finishes(tmp_path: Path) -> None:
    frame = _monthly_pair(6)
    for symbol, column in (("BTCUSDT", "close_a"), ("ETHUSDT", "close_b")):
        close = frame[column].to_numpy()
        leg = pd.DataFrame(
            {
                "ts": frame["ts"],
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": np.ones(len(close)),
                "ret": 0.0,
            }
        )
        folder = tmp_path / "cache" / symbol / "5m"
        folder.mkdir(parents=True)
        leg.to_parquet(folder / "sample.parquet", index=False)
    out = tmp_path / "walk"
    repo = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_walk_forward.py",
            "--data",
            str(tmp_path / "cache"),
            "--pair",
            "BTCUSDT",
            "ETHUSDT",
            "--interval",
            "5m",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--seeds",
            "0",
            "--train-months",
            "2",
            "--test-months",
            "1",
            "--step-months",
            "1",
            "--seq-len",
            "8",
            "--patience",
            "2",
            "--hedge-mode",
            "train_ols",
            "--filter-on",
            "spread",
            "--fee-bps",
            "4",
            "--out",
            str(out),
        ],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    summary = (out / "summary.txt").read_text()
    assert "pairs_stat_arb" in summary
    assert "lewm_minus_baseline" in summary
    assert "bootstrap CI skipped" in summary
    windows = pd.read_csv(out / "windows.csv")
    assert set(windows["strategy"]) == {"pairs_stat_arb"}
    assert set(windows["filter"]) == {"identity", "kalman", "hmm", "lewm"}
    assert "flat_fraction" in windows.columns
