"""Binance kline parsing and the crypto bar-count helper."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lewm_harness.data.binance import (
    align_pair_frames,
    frame_from_klines,
    kline_zip_url,
    load_aligned_pair,
    load_ohlcv_parquet,
    parse_kline_zip,
    periods_per_year,
)


def test_periods_per_year_for_five_minute_crypto() -> None:
    assert periods_per_year("5m") == 365 * 24 * 12
    assert periods_per_year("1m") == 365 * 24 * 60


def test_monthly_archive_url() -> None:
    assert kline_zip_url("BTCUSDT", "5m", 2023, 1) == (
        "https://data.binance.vision/data/futures/um/monthly/klines/"
        "BTCUSDT/5m/BTCUSDT-5m-2023-01.zip"
    )


def test_zip_round_trip_and_parquet_loader(tmp_path: Path) -> None:
    csv = (
        "1609459200000,100,101,99,100.5,12,1609459499999,1,1,1,1,0\n"
        "1609459500000,100.5,102,100,101.0,15,1609459799999,1,1,1,1,0\n"
        "1609459200000,100,101,99,100.5,12,1609459499999,1,1,1,1,0\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BTCUSDT-5m-2023-01.csv", csv)
    frame = parse_kline_zip(buffer.getvalue())
    assert list(frame.columns) == ["ts", "open", "high", "low", "close", "volume", "ret"]
    assert len(frame) == 2
    assert frame["ts"].is_monotonic_increasing
    assert not frame.isna().any().any()
    expected_ret = 101.0 / 100.5 - 1.0
    assert frame["ret"].iloc[1] == pytest.approx(expected_ret)
    target = tmp_path / "5m" / "BTCUSDT-5m-2023-01.parquet"
    target.parent.mkdir(parents=True)
    frame.to_parquet(target, index=False)
    loaded = load_ohlcv_parquet(tmp_path, interval="5m")
    assert loaded.attrs["periods_per_year"] == 365 * 24 * 12
    assert len(loaded) == 2


def test_multi_month_concat_recomputes_boundary_return(tmp_path: Path) -> None:
    close_m1_last = 110.0
    close_m2_0 = 121.0
    month_1 = pd.DataFrame(
        {
            "ts": [1, 2],
            "open": [100.0, close_m1_last],
            "high": [101.0, 111.0],
            "low": [99.0, 109.0],
            "close": [100.0, close_m1_last],
            "volume": [1.0, 1.0],
            "ret": [0.0, close_m1_last / 100.0 - 1.0],
        }
    )
    month_2 = pd.DataFrame(
        {
            "ts": [3, 4],
            "open": [close_m2_0, 130.0],
            "high": [122.0, 131.0],
            "low": [120.0, 129.0],
            "close": [close_m2_0, 133.1],
            "volume": [2.0, 2.0],
            "ret": [0.0, 0.1],
        }
    )
    folder = tmp_path / "5m"
    folder.mkdir()
    month_1.to_parquet(folder / "m1.parquet", index=False)
    month_2.to_parquet(folder / "m2.parquet", index=False)
    loaded = load_ohlcv_parquet(folder, interval="5m")
    assert loaded["ret"].iloc[2] == close_m2_0 / close_m1_last - 1.0


def _five_minute_leg(ts: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": ts.astype(np.int64),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.ones(len(close)),
            "ret": np.zeros(len(close)),
        }
    )


def test_aligned_pair_drops_a_missing_bar_and_does_not_fill() -> None:
    step = 300_000
    ts = np.arange(6) * step
    close_a = np.array([100.0, 110.0, 999.0, 121.0, 130.0, 140.0])
    close_b = np.array([50.0, 55.0, 60.0, 66.0, 70.0, 77.0])
    leg_a = _five_minute_leg(ts, close_a)
    keep = np.array([0, 1, 3, 4, 5])
    leg_b = _five_minute_leg(ts[keep], close_b[keep])
    aligned = align_pair_frames(leg_a, leg_b, interval="5m")
    assert list(aligned["ts"]) == list(ts[keep])
    assert 999.0 not in set(aligned["close_a"])
    # The bar after the gap earns the ratio across the kept closes, not across 999.
    gap = aligned["ts"].tolist().index(ts[3])
    assert aligned["ret_a"].iloc[gap] == pytest.approx(121.0 / 110.0 - 1.0)
    assert aligned["ret_b"].iloc[gap] == pytest.approx(66.0 / 55.0 - 1.0)


def test_aligned_pair_rejects_duplicates_unsorted_and_spacing() -> None:
    step = 300_000
    ts = np.arange(4) * step
    close = np.array([100.0, 101.0, 102.0, 103.0])
    good = _five_minute_leg(ts, close)
    duplicate = good.copy()
    duplicate.loc[1, "ts"] = duplicate.loc[0, "ts"]
    with pytest.raises(ValueError, match="duplicate timestamps"):
        align_pair_frames(duplicate, good, interval="5m")
    backwards = good.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="not strictly increasing"):
        align_pair_frames(backwards, good, interval="5m")
    hourly = good.copy()
    hourly["ts"] = np.arange(4) * 3_600_000
    with pytest.raises(ValueError, match="different median bar spacing"):
        align_pair_frames(good, hourly)


def test_pair_month_boundary_return_is_recomputed_for_both_legs(tmp_path: Path) -> None:
    step = 300_000
    ts_1 = np.arange(3) * step
    ts_2 = ts_1[-1] + step + np.arange(3) * step
    close_a = np.array([100.0, 110.0, 121.0, 133.1, 140.0, 150.0])
    close_b = np.array([40.0, 44.0, 50.0, 55.0, 60.0, 66.0])
    for symbol, close in (("BTCUSDT", close_a), ("ETHUSDT", close_b)):
        folder = tmp_path / symbol / "5m"
        folder.mkdir(parents=True)
        _five_minute_leg(ts_1, close[:3]).to_parquet(folder / "m1.parquet", index=False)
        second = _five_minute_leg(ts_2, close[3:])
        second["ret"] = 0.0
        second.to_parquet(folder / "m2.parquet", index=False)
    loaded = load_aligned_pair(tmp_path, "BTCUSDT", "ETHUSDT", "5m")
    assert loaded["ret_a"].iloc[3] == pytest.approx(133.1 / 121.0 - 1.0)
    assert loaded["ret_b"].iloc[3] == pytest.approx(55.0 / 50.0 - 1.0)
    assert list(loaded["ts"]) == list(np.concatenate([ts_1, ts_2]))


def test_ret_matches_close_ratio() -> None:
    raw = pd.DataFrame(
        {
            "open_time": [1, 2],
            "open": [10.0, 11.0],
            "high": [11.0, 12.0],
            "low": [9.0, 10.0],
            "close": [10.0, 12.0],
            "volume": [1.0, 1.0],
        }
    )
    frame = frame_from_klines(raw)
    np.testing.assert_allclose(frame["ret"].to_numpy(), [0.0, 0.2], atol=1e-12, rtol=0.0)
