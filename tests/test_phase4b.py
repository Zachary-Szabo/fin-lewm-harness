"""Phase 4b: overlay ablation across every filter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from lewm_harness.data.markov import generate_pair_series, generate_regime_series
from lewm_harness.engine.metrics import count_entries
from lewm_harness.engine import monthly_walk
from lewm_harness.engine.monthly_walk import (
    PairSpec,
    _canonical_overlay,
    _hash,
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


def _pair_frame(seed: int = 6, n_months: int = 4, bars: int = 40) -> pd.DataFrame:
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


def _rewrite_legacy_hash(config_path: Path, overlay_ablation: bool) -> None:
    payload = json.loads(config_path.read_text())
    body = {key: value for key, value in payload.items() if key != "hash"}
    body["overlay_ablation"] = bool(overlay_ablation)
    payload = dict(body)
    payload["hash"] = _hash(body)
    config_path.write_text(json.dumps(payload, sort_keys=True))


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
    assert count_entries(np.array([0.0, 1.0, -1.0, 0.0, 1.0], dtype=np.float64)) == 2
    assert count_entries(np.array([0.0, 1e-13, 0.5], dtype=np.float64)) == 1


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
    assert any(paired["comparison"].astype(str) == "identity_full - identity_none")
    assert any(paired["comparison"].astype(str).str.fullmatch(r"lewm_none - .+_none"))
    assert "identical by construction" in summary
    assert "lewm_none - identity_none N=" not in summary
    assert (paired["n_windows"] < 8).all()
    sample = json.loads(paired.iloc[0]["per_window"])
    assert {"window", "delta"} <= set(sample[0])
    activity = pd.read_csv(tmp_path / "ablate" / "overlay_activity.csv")
    assert {
        "turnover",
        "active_fraction",
        "invested_fraction",
        "rebalance_fraction",
        "n_trades",
        "n_entries",
    } <= set(activity.columns)
    deltas = _paired_ablation_deltas(ablated)
    assert not deltas.empty


@pytest.mark.parametrize("legacy_flag", [False, True])
def test_legacy_phase4_checkpoint_hash_reuses_without_retraining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_flag: bool
) -> None:
    frame = _pair_frame(seed=8, n_months=3, bars=40)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    out = tmp_path / "legacy_reuse"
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
    run_monthly_walk_forward(frame, out, overlay_ablation=True, **kwargs)
    first = pd.read_csv(out / "windows.csv")
    config_path = out / "checkpoints" / "w0_s0" / "config.json"
    _rewrite_legacy_hash(config_path, legacy_flag)

    def _boom(*_args, **_kwargs):
        raise AssertionError("run_training must not be called for a legacy hash match")

    monkeypatch.setattr(monthly_walk, "run_training", _boom)
    run_monthly_walk_forward(
        frame, out, overlay_ablation=True, reuse_checkpoints=True, **kwargs
    )
    second = pd.read_csv(out / "windows.csv")
    pd.testing.assert_frame_equal(_core(first), _core(second), atol=0.0, rtol=0.0)
    print(
        f"legacy_reuse overlay_ablation={legacy_flag}: "
        f"run_training skipped; full rows identical ({len(_core(second))} rows)"
    )


def test_reuse_negative_control_retrains_when_train_config_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _pair_frame(seed=8, n_months=3, bars=40)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    out = tmp_path / "reuse_neg"
    base_kwargs = dict(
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
    )
    run_monthly_walk_forward(frame, out, config=_tiny_config(), **base_kwargs)
    _rewrite_legacy_hash(out / "checkpoints" / "w0_s0" / "config.json", False)
    calls = {"n": 0}
    real_train = monthly_walk.run_training

    def _count(*args, **kwargs):
        calls["n"] += 1
        return real_train(*args, **kwargs)

    monkeypatch.setattr(monthly_walk, "run_training", _count)
    changed = _tiny_config()
    changed = TrainConfig(**{**changed.__dict__, "epochs": 2})
    run_monthly_walk_forward(
        frame, out, config=changed, reuse_checkpoints=True, **base_kwargs
    )
    assert calls["n"] >= 1
    print(f"reuse_negative_control: run_training called {calls['n']} time(s)")


def test_plain_to_ablation_same_out_reuses_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _pair_frame(seed=9, n_months=3, bars=40)
    spec = PairSpec("BTCUSDT", "ETHUSDT", hedge_mode="train_ols", filter_on="spread")
    out = tmp_path / "plain_to_ablate"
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
    run_monthly_walk_forward(frame, out, overlay_ablation=False, **kwargs)
    plain = pd.read_csv(out / "windows.csv")

    def _boom(*_args, **_kwargs):
        raise AssertionError("run_training must not be called when reusing plain checkpoints")

    monkeypatch.setattr(monthly_walk, "run_training", _boom)
    run_monthly_walk_forward(
        frame, out, overlay_ablation=True, reuse_checkpoints=True, **kwargs
    )
    ablated = pd.read_csv(out / "windows.csv")
    pd.testing.assert_frame_equal(_core(plain), _core(ablated), atol=0.0, rtol=0.0)
    counts = ablated.groupby(["window", "seed"]).size()
    assert (counts == 20).all()
    print(
        f"plain_to_ablation_reuse: run_training skipped; "
        f"windows.csv has {int(counts.iloc[0])} rows per (window, seed)"
    )
