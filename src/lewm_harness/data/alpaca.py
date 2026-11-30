"""Alpaca SIP equity bars for Phase 5 QQQ walks.

Downloads 30-minute regular-session bars into the same parquet layout the
Binance loader already understands: ``{out}/{symbol}/30m/{symbol}-30m-YYYY-MM.parquet``.

Only ``30Min`` is supported. Alpaca ``1Hour`` bars sit on clock hours and mix
pre-market into the 09:00 bar, so they disagree with ``periods_per_year=1638``.

The last kept RTH bar starts at 15:30 ET; the 16:00:00 closing-auction print
falls in the next (dropped) bar and is excluded.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from lewm_harness.data.binance import iter_months

EQUITY_HOLDOUT_START = "2025-01"
_NY = ZoneInfo("America/New_York")
_ALPACA_BARS = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"


def download_alpaca_bars(
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    out: str | Path,
    *,
    feed: str = "sip",
    adjustment: str = "all",
    rth_only: bool = True,
    allow_holdout: bool = False,
    holdout_start: str = EQUITY_HOLDOUT_START,
    session=None,
    api_key_id: str | None = None,
    api_secret_key: str | None = None,
) -> list[Path]:
    """Fetch SIP bars, filter to RTH, and write one parquet per calendar month."""

    if timeframe != "30Min":
        raise ValueError(
            f"unsupported Alpaca timeframe {timeframe!r}; Phase 5 only supports 30Min "
            "(Alpaca 1Hour mixes pre-market into the 09:00 clock bar)"
        )
    months = iter_months(start, end)
    if not allow_holdout:
        blocked = [f"{year:04d}-{month:02d}" for year, month in months if f"{year:04d}-{month:02d}" >= holdout_start]
        if blocked:
            raise ValueError(
                "2025+ is the pre-registered holdout; pass --holdout only in the holdout cell "
                f"(blocked months: {', '.join(blocked)})"
            )
    key_id = api_key_id or os.environ.get("ALPACA_API_KEY_ID")
    secret = api_secret_key or os.environ.get("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise RuntimeError(
            "Alpaca credentials missing. Set environment variables "
            "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY "
            "(Kaggle: Add-ons → Secrets with those names)."
        )
    if session is None:
        import requests

        session = requests.Session()
    start_ts, end_ts = _month_range_utc(start, end)
    start_ms = _rfc3339_to_ms(start_ts)
    end_ms = _rfc3339_to_ms(end_ts)
    rows = _fetch_all_bars(
        session,
        symbol=symbol,
        timeframe=timeframe,
        start=start_ts,
        end=end_ts,
        feed=feed,
        adjustment=adjustment,
        key_id=key_id,
        secret=secret,
    )
    frame = _bars_to_frame(rows, rth_only=rth_only)
    if not frame.empty:
        # Defensive: drop any row outside [start, end) even if the API already filtered.
        frame = frame[(frame["ts"] >= start_ms) & (frame["ts"] < end_ms)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"no bars returned for {symbol} {timeframe} {start}..{end}")
    interval_dir = "30m"
    root = Path(out) / symbol / interval_dir
    root.mkdir(parents=True, exist_ok=True)
    source_path = root / "SOURCE.json"
    source_path.write_text(
        json.dumps(
            {
                "source": "alpaca",
                "session": "us_equity_rth",
                "symbol": symbol,
                "feed": feed,
                "adjustment": adjustment,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    written: list[Path] = []
    counts: dict[str, int] = {}
    stamps = pd.to_datetime(frame["ts"], unit="ms", utc=True)
    for (year, month), group in frame.groupby([stamps.dt.year, stamps.dt.month], sort=True):
        label = f"{int(year):04d}-{int(month):02d}"
        path = root / f"{symbol}-{interval_dir}-{label}.parquet"
        month_frame = group.reset_index(drop=True).copy()
        month_frame["ret"] = _simple_returns(month_frame["close"].to_numpy(dtype=np.float64))
        month_frame.to_parquet(path, index=False)
        written.append(path)
        counts[label] = int(len(month_frame))
    _print_month_stats(counts, frame)
    return written


def _month_range_utc(start: str, end: str) -> tuple[str, str]:
    start_year, start_month = (int(part) for part in start.split("-"))
    end_year, end_month = (int(part) for part in end.split("-"))
    start_dt = datetime(start_year, start_month, 1, tzinfo=timezone.utc)
    if end_month == 12:
        end_dt = datetime(end_year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end_dt = datetime(end_year, end_month + 1, 1, tzinfo=timezone.utc)
    return start_dt.isoformat().replace("+00:00", "Z"), end_dt.isoformat().replace("+00:00", "Z")


def _rfc3339_to_ms(stamp: str) -> int:
    return int(pd.Timestamp(stamp).value // 1_000_000)


def _fetch_all_bars(
    session,
    *,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    feed: str,
    adjustment: str,
    key_id: str,
    secret: str,
) -> list[dict[str, Any]]:
    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    params: dict[str, Any] = {
        "timeframe": timeframe,
        "start": start,
        "end": end,
        "limit": 10000,
        "feed": feed,
        "adjustment": adjustment,
    }
    url = _ALPACA_BARS.format(symbol=symbol)
    rows: list[dict[str, Any]] = []
    page_token = None
    while True:
        query = dict(params)
        if page_token:
            query["page_token"] = page_token
        payload = _get_json(session, url, headers=headers, params=query)
        batch = payload.get("bars") or []
        rows.extend(batch)
        page_token = payload.get("next_page_token")
        if not page_token:
            break
    return rows


def _get_json(session, url: str, *, headers: dict, params: dict) -> dict:
    last_error: Exception | None = None
    for attempt in range(5):
        response = session.get(url, headers=headers, params=params, timeout=60)
        if response.status_code == 429 or response.status_code >= 500:
            last_error = RuntimeError(f"Alpaca HTTP {response.status_code}: {response.text[:200]}")
            time.sleep(2**attempt)
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"Alpaca HTTP {response.status_code}: {response.text[:500]}")
        return response.json()
    raise RuntimeError(f"Alpaca request failed after retries: {last_error}")


def _bars_to_frame(rows: list[dict[str, Any]], *, rth_only: bool) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "ret"])
    records = []
    for row in rows:
        stamp = pd.Timestamp(row["t"])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
        local = stamp.tz_convert(_NY)
        if rth_only:
            minutes = local.hour * 60 + local.minute
            if minutes < 9 * 60 + 30 or minutes >= 16 * 60:
                continue
        records.append(
            {
                "ts": int(stamp.value // 1_000_000),
                "open": float(row["o"]),
                "high": float(row["h"]),
                "low": float(row["l"]),
                "close": float(row["c"]),
                "volume": float(row["v"]),
            }
        )
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    return frame.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)


def _simple_returns(close: np.ndarray) -> np.ndarray:
    returns = np.zeros(len(close), dtype=np.float64)
    if len(close) > 1:
        previous = close[:-1]
        valid = previous != 0.0
        returns[1:] = np.where(valid, close[1:] / previous - 1.0, 0.0)
    return returns


def _print_month_stats(counts: dict[str, int], frame: pd.DataFrame) -> None:
    for label, count in counts.items():
        print(f"{label}: {count} bars")
    print(f"total: {len(frame)} bars")
    stamps = pd.to_datetime(frame["ts"], unit="ms", utc=True).dt.tz_convert(_NY)
    day_counts = stamps.groupby(stamps.dt.floor("D")).size()
    full = day_counts[day_counts >= 10]
    if not full.empty:
        median_bars = float(np.median(full.to_numpy()))
        print(f"median_bars_per_full_day={median_bars:.0f}")
        if abs(median_bars - 13.0) > 0.5:
            print("warning: expected about 13 RTH 30m bars per full day")
