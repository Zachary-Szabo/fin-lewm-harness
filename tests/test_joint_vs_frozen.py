"""Joint-vs-frozen data guard, augmentations, training, probes, and runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lewm_harness.data.binance import load_ohlcv_parquet
from lewm_harness.world_model.augment import time_warp, warp_source_positions
from lewm_harness.world_model.jvf_guard import (
    GuardError,
    assert_allowed_frame,
    check_month_files,
    load_months,
)


def _month_frame(year: int, month: int, n: int = 8, start_close: float = 100.0) -> pd.DataFrame:
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    ts = (start.value // 1_000_000) + np.arange(n, dtype=np.int64) * 300_000
    close = start_close + np.arange(n, dtype=np.float64)
    return pd.DataFrame(
        {
            "ts": ts,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.ones(n, dtype=np.float64),
            "ret": np.zeros(n, dtype=np.float64),
        }
    )


def _write_month(folder: Path, year: int, month: int, **kwargs) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"BTCUSDT-5m-{year:04d}-{month:02d}.parquet"
    _month_frame(year, month, **kwargs).to_parquet(path, index=False)
    return path


def test_guard_rejects_qqq_alpaca_and_holdout_paths(tmp_path: Path) -> None:
    for name in ("qqq_cache", "AlpacaBars", "phase5_holdout"):
        folder = tmp_path / name
        folder.mkdir()
        _write_month(folder, 2024, 1)
        with pytest.raises(GuardError, match="QQQ, Alpaca, and holdout"):
            check_month_files(folder, "2024-01", "2024-12")


def test_guard_ignores_2025_file_without_reading_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "BTCUSDT" / "5m"
    kept = _write_month(folder, 2024, 12)
    ignored = folder / "BTCUSDT-5m-2025-01.parquet"
    ignored.write_bytes(b"this file must never be opened")

    opened: list[str] = []
    original = pd.read_parquet

    def _guarded(path, *args, **kwargs):
        opened.append(str(path))
        if Path(path).name == ignored.name:
            raise AssertionError(f"opened ignored file {path}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", _guarded)
    selected = check_month_files(folder, "2024-01", "2024-12")
    assert selected == [kept]
    loaded = load_months(folder, "2024-01", "2024-12")
    assert len(loaded) == 8
    assert all(Path(item).name != ignored.name for item in opened)


def test_guard_refuses_range_that_reaches_2025(tmp_path: Path) -> None:
    folder = tmp_path / "5m"
    _write_month(folder, 2024, 12)
    with pytest.raises(GuardError, match="2025"):
        check_month_files(folder, "2024-01", "2025-01")
    with pytest.raises(GuardError, match="2025"):
        check_month_files(folder, "2025-01", "2025-02")


def test_guard_rejects_ranges_outside_2022_2024(tmp_path: Path) -> None:
    folder = tmp_path / "5m"
    _write_month(folder, 2024, 1)
    with pytest.raises(GuardError, match="outside 2022-01..2024-12"):
        check_month_files(folder, "2021-12", "2022-01")
    with pytest.raises(GuardError, match="outside 2022-01..2024-12"):
        check_month_files(folder, "2024-12", "2025-01")


def test_guard_rejects_single_parquet_file(tmp_path: Path) -> None:
    path = _write_month(tmp_path / "5m", 2024, 1)
    with pytest.raises(GuardError, match="single parquet file"):
        check_month_files(path, "2024-01", "2024-12")


def test_guard_accepts_2024_btc_months(tmp_path: Path) -> None:
    folder = tmp_path / "BTCUSDT" / "5m"
    first = _write_month(folder, 2024, 1, start_close=100.0)
    second = _write_month(folder, 2024, 2, start_close=200.0)
    selected = check_month_files(folder, "2024-01", "2024-12")
    assert selected == [first, second]
    loaded = load_months(folder, "2024-01", "2024-12")
    assert_allowed_frame(loaded, "2024-01", "2024-12")
    assert len(loaded) == 16


def test_assert_allowed_frame_rejects_2025_bars() -> None:
    frame = _month_frame(2024, 12)
    frame.loc[len(frame) - 1, "ts"] = int(pd.Timestamp("2025-01-01", tz="UTC").value // 1_000_000)
    with pytest.raises(GuardError, match="2025-01-01"):
        assert_allowed_frame(frame, "2024-01", "2024-12")


def test_assert_allowed_frame_rejects_alpaca_attrs() -> None:
    frame = _month_frame(2024, 1)
    frame.attrs["source"] = "alpaca"
    with pytest.raises(GuardError, match="Alpaca or equity"):
        assert_allowed_frame(frame, "2024-01", "2024-12")
    frame.attrs["source"] = "binance"
    frame.attrs["session"] = "us_equity_rth"
    with pytest.raises(GuardError, match="Alpaca or equity"):
        assert_allowed_frame(frame, "2024-01", "2024-12")


def test_recomputed_ret_matches_load_ohlcv_parquet(tmp_path: Path) -> None:
    folder = tmp_path / "5m"
    _write_month(folder, 2024, 1, start_close=100.0)
    _write_month(folder, 2024, 2, start_close=130.0)
    guarded = load_months(folder, "2024-01", "2024-02")
    baseline = load_ohlcv_parquet(folder, interval="5m")
    np.testing.assert_allclose(guarded["ret"].to_numpy(), baseline["ret"].to_numpy(), atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(guarded["ts"].to_numpy(), baseline["ts"].to_numpy())
    # Month boundary return is rebuilt from the previous close, not left as 0.
    assert guarded["ret"].iloc[8] == pytest.approx(130.0 / 107.0 - 1.0)


def test_time_warp_shape_and_pinned_ends() -> None:
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(5, 16, 5))
    warped = time_warp(windows, np.random.default_rng(1))
    assert warped.shape == windows.shape
    np.testing.assert_allclose(warped[:, 0, :], windows[:, 0, :], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(warped[:, -1, :], windows[:, -1, :], atol=0.0, rtol=0.0)


def test_time_warp_mapping_is_strictly_increasing() -> None:
    generator = np.random.default_rng(7)
    for _ in range(50):
        source = warp_source_positions(16, generator)
        assert source[0] == 0.0
        assert source[-1] == 15.0
        assert np.all(np.diff(source) > 0.0)


def test_time_warp_ignores_data_outside_the_window() -> None:
    rng = np.random.default_rng(3)
    series = rng.normal(size=(40, 5))
    window = series[8:24][None, :, :]
    isolated = time_warp(window, np.random.default_rng(11))
    padded = np.concatenate([series[:8], series[8:24], series[24:]], axis=0)
    from_slice = time_warp(padded[8:24][None, :, :], np.random.default_rng(11))
    np.testing.assert_allclose(isolated, from_slice, atol=0.0, rtol=0.0)
    # Changing bars outside [8, 24) cannot change the warp of that window.
    padded[0] = 99.0
    padded[-1] = -99.0
    again = time_warp(padded[8:24][None, :, :], np.random.default_rng(11))
    np.testing.assert_allclose(isolated, again, atol=0.0, rtol=0.0)


def test_time_warp_same_seed_repeats() -> None:
    windows = np.random.default_rng(0).normal(size=(4, 16, 5))
    first = time_warp(windows, np.random.default_rng(21))
    second = time_warp(windows, np.random.default_rng(21))
    np.testing.assert_allclose(first, second, atol=0.0, rtol=0.0)


def test_time_warp_stays_inside_channel_min_max() -> None:
    windows = np.random.default_rng(4).normal(size=(6, 16, 5))
    warped = time_warp(windows, np.random.default_rng(5))
    for row in range(windows.shape[0]):
        for channel in range(windows.shape[2]):
            low = windows[row, :, channel].min()
            high = windows[row, :, channel].max()
            assert np.all(warped[row, :, channel] >= low - 1e-12)
            assert np.all(warped[row, :, channel] <= high + 1e-12)
