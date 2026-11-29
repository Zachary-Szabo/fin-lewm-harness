"""Phase 4b: overlay ablation across every filter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from lewm_harness.data.markov import generate_pair_series, generate_regime_series
from lewm_harness.engine.metrics import count_entries
from lewm_harness.engine.monthly_walk import (
    PairSpec,
    _canonical_overlay,
    _overlay_row_label,
    _paired_ablation_deltas,
    ensure_spread,
    run_monthly_walk_forward,
)
from lewm_harness.world_model.train import TrainConfig, resolve_device


def _tiny_config() -> TrainConfig:
    return TrainConfig(epochs=1, n_steps=160, seq_len=8, patience=2, batch_size=32, pred_hop=1)


def _stamp_months(n_months: int = 4, bars: int = 40) -> list[int]:
    stamps: list[int] = []
    for month in range(n_months):
        start = pd.Timestamp("2024-01-01", tz="UTC") + pd.DateOffset(months=month)
        for step in range(bars):
            stamps.append(int((start + pd.Timedelta(minutes=5 * step)).timestamp() * 1000))
    return stamps


def _single_frame(seed: int = 6) -> pd.DataFrame:
    frame = generate_regime_series(160, seed=seed)
    frame["ts"] = _stamp_months()
    frame["volume"] = np.linspace(5.0, 9.0, len(frame))
    return frame


def _pair_frame(seed: int = 6) -> pd.DataFrame:
    raw = generate_pair_series(160, seed=seed)
    close_a = raw["close"].to_numpy(dtype=np.float64)
    close_b = raw["close_b"].to_numpy(dtype=np.float64)
    ret_a = np.zeros(len(close_a))
    ret_b = np.zeros(len(close_b))
    ret_a[1:] = close_a[1:] / close_a[:-1] - 1.0
    ret_b[1:] = close_b[1:] / close_b[:-1] - 1.0
    return pd.DataFrame(
        {
            "ts": _stamp_months(),
            "close_a": close_a,
            "close_b": close_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
        }
    )


_CORE = ["window", "seed", "strategy", "filter", "sharpe", "total_return", "max_drawdown", "turnover"]


def _core(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["overlay"].astype(str) == "full", _CORE].sort_values(
        ["window", "strategy", "filter"]
    ).reset_index(drop=True)


def test_count_entries_on_a_toy_path() -> None:
    path = np.array([0.0, 0.5, 0.7, 0.0, 0.0, -1.0, 0.0], dtype=np.float64)
    assert count_entries(path) == 2
    two_leg = np.column_stack([path, -0.5 * path])
    assert count_entries(two_leg) == 2


def test_regime_labels_mark_no_ops() -> None:
    assert _overlay_row_label("momentum", "lewm", "regime") == "regime(none)"
    assert _overlay_row_label("pairs_stat_arb", "identity", "regime") == "regime(no-op)"
    assert _overlay_row_label("pairs_stat_arb", "kalman", "regime") == "regime(no-op)"
    assert _overlay_row_label("pairs_stat_arb", "hmm", "regime") == "regime"
    assert _canonical_overlay("regime(no-op)") == "regime"
    assert _canonical_overlay("regime(none)") == "regime"


def test_default_run_matches_ablation_full_rows(tmp_path: Path) -> None:
    frame = ensure_spread(_single_frame(3))
    kwargs = dict(
        config=_tiny_config(),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        fee_bps=1.0,
        interval="5m",
    )
    run_monthly_walk_forward(frame, tmp_path / "plain", overlay_ablation=False, **kwargs)
    run_monthly_walk_forward(frame, tmp_path / "ablate", overlay_ablation=True, **kwargs)
    plain = pd.read_csv(tmp_path / "plain" / "windows.csv")
    ablated = pd.read_csv(tmp_path / "ablate" / "windows.csv")
    pd.testing.assert_frame_equal(_core(plain), _core(ablated), atol=0.0, rtol=0.0)
    none = ablated[ablated["overlay"].astype(str) == "none"]
    assert set(none["filter"]) == {"identity", "kalman", "hmm", "lewm"}
    for strategy, group in none.groupby("strategy"):
        sharpes = group.groupby("filter")["sharpe"].mean()
        assert sharpes.nunique() == 1, strategy
        returns = group.groupby("filter")["total_return"].mean()
        assert returns.nunique() == 1, strategy
    identity_regime = ablated[
        (ablated["filter"] == "identity") & (ablated["overlay"].astype(str) == "regime(no-op)")
    ]
    identity_none = ablated[(ablated["filter"] == "identity") & (ablated["overlay"] == "none")]
    merged = identity_regime.merge(
        identity_none,
        on=["window", "seed", "strategy"],
        suffixes=("_regime", "_none"),
    )
    np.testing.assert_allclose(merged["sharpe_regime"], merged["sharpe_none"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        merged["total_return_regime"], merged["total_return_none"], atol=0.0, rtol=0.0
    )


def test_pair_default_matches_ablation_full_and_paired_summary(tmp_path: Path) -> None:
    frame = _pair_frame(4)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    kwargs = dict(
        config=_tiny_config(),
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
    run_monthly_walk_forward(frame, tmp_path / "plain", overlay_ablation=False, **kwargs)
    run_monthly_walk_forward(frame, tmp_path / "ablate", overlay_ablation=True, **kwargs)
    plain = pd.read_csv(tmp_path / "plain" / "windows.csv")
    ablated = pd.read_csv(tmp_path / "ablate" / "windows.csv")
    pd.testing.assert_frame_equal(_core(plain), _core(ablated), atol=0.0, rtol=0.0)
    summary = (tmp_path / "ablate" / "summary.txt").read_text()
    assert "overlay_ablation_paired" in summary
    assert "lewm_vol - kalman_vol" in summary
    assert "bootstrap CI skipped" in summary
    assert "overlay_activity" in summary
    paired = pd.read_csv(tmp_path / "ablate" / "overlay_ablation_paired.csv")
    assert any(paired["comparison"].astype(str).str.contains("lewm_vol - kalman_vol"))
    assert (paired["n_windows"] < 8).all()
    activity = pd.read_csv(tmp_path / "ablate" / "overlay_activity.csv")
    assert {"turnover", "active_fraction", "n_trades", "n_entries"} <= set(activity.columns)
    deltas = _paired_ablation_deltas(ablated)
    assert not deltas.empty
