"""Data guard for the joint-vs-frozen encoder experiment.

``load_ohlcv_parquet`` reads every parquet under a directory, and the
existing holdout guard only checks equity frames. This module lists
monthly files by name, opens only months inside ``[start, end]``, and
refuses QQQ, Alpaca, holdout, and any range outside 2022-01..2024-12.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_FILE_MONTH_RE = re.compile(r"(\d{4})-(\d{2})\.parquet$", re.IGNORECASE)
_FORBIDDEN_PATH_TOKENS = ("qqq", "alpaca", "holdout")
_ALLOWED_START = (2022, 1)
_ALLOWED_END = (2024, 12)
_HOLD_OUT_MS = int(pd.Timestamp("2025-01-01", tz="UTC").value // 1_000_000)
_PRICE_COLUMNS = ("ts", "open", "high", "low", "close", "volume")


class GuardError(ValueError):
    """Raised when a path, range, or frame is outside the experiment's data limits."""


def parse_month(text: str) -> tuple[int, int]:
    """Parse inclusive ``YYYY-MM``."""

    match = _MONTH_RE.fullmatch(str(text).strip())
    if match is None:
        raise GuardError(f"month must be YYYY-MM, got {text!r}")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise GuardError(f"invalid month in {text!r}")
    return year, month


def month_start_ms(year: int, month: int) -> int:
    stamp = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    return int(stamp.value // 1_000_000)


def month_end_exclusive_ms(year: int, month: int) -> int:
    if month == 12:
        stamp = pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC")
    else:
        stamp = pd.Timestamp(year=year, month=month + 1, day=1, tz="UTC")
    return int(stamp.value // 1_000_000)


def _refuse_forbidden_path(path: str | Path) -> None:
    text = str(path).lower()
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in text:
            raise GuardError(
                f"path {path!s} contains {token!r}; QQQ, Alpaca, and holdout data are not allowed"
            )


def _refuse_range(start: str, end: str) -> tuple[tuple[int, int], tuple[int, int]]:
    start_ym = parse_month(start)
    end_ym = parse_month(end)
    if start_ym > end_ym:
        raise GuardError("start month is after end month")
    if start_ym < _ALLOWED_START or end_ym > _ALLOWED_END:
        raise GuardError(
            f"range {start}..{end} is outside 2022-01..2024-12; 2025 and earlier years are refused"
        )
    if start_ym[0] >= 2025 or end_ym[0] >= 2025:
        raise GuardError(f"range {start}..{end} reaches 2025 or later")
    return start_ym, end_ym


def _month_from_name(name: str) -> tuple[int, int] | None:
    match = _FILE_MONTH_RE.search(name)
    if match is None:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return None
    return year, month


def _list_parquet_names(directory: Path) -> list[Path]:
    """List parquet files by name only. Nested monthly caches are included."""

    direct = sorted(path for path in directory.glob("*.parquet") if path.is_file())
    if direct:
        return direct
    nested = sorted(path for path in directory.rglob("*.parquet") if path.is_file())
    return nested


def check_month_files(path: str | Path, start: str, end: str) -> list[Path]:
    """Select monthly parquet files whose ``YYYY-MM`` lies in ``[start, end]``.

    The check runs before anything is read. Files outside the range, including
    2025 months sitting in a shared cache, are ignored and never opened.
    """

    _refuse_forbidden_path(path)
    start_ym, end_ym = _refuse_range(start, end)
    root = Path(path)
    if root.is_file() or str(path).lower().endswith(".parquet"):
        raise GuardError(
            f"{path} is a single parquet file; pass a monthly-file directory instead"
        )
    if not root.is_dir():
        raise GuardError(f"monthly-file directory not found: {path}")
    selected: list[Path] = []
    for file in _list_parquet_names(root):
        month = _month_from_name(file.name)
        if month is None:
            continue
        if start_ym <= month <= end_ym:
            selected.append(file)
    if not selected:
        raise GuardError(f"no monthly parquet files in {path} fall inside {start}..{end}")
    return selected


def _normalize_month_frame(raw: pd.DataFrame, source: Path) -> pd.DataFrame:
    frame = raw.copy()
    if "open_time" in frame.columns and "ts" not in frame.columns:
        frame = frame.rename(columns={"open_time": "ts"})
    if "ts" not in frame.columns or "close" not in frame.columns:
        raise GuardError(f"{source} is missing ts/open_time or close")
    keep = [name for name in _PRICE_COLUMNS if name in frame.columns]
    if "ret" in frame.columns:
        keep.append("ret")
    return frame.loc[:, keep]


def _recompute_ret(frame: pd.DataFrame) -> pd.DataFrame:
    """``ret[0] = 0``, then ``close[t] / close[t-1] - 1``, matching ``frame_from_klines``."""

    close = frame["close"].to_numpy(dtype=np.float64)
    returns = np.zeros(len(frame), dtype=np.float64)
    if len(frame) > 1:
        previous = close[:-1]
        valid = previous != 0.0
        returns[1:] = np.where(valid, close[1:] / previous - 1.0, 0.0)
    out = frame.copy()
    out["ret"] = returns
    return out


def load_months(path: str | Path, start: str, end: str) -> pd.DataFrame:
    """Read only the guarded monthly files, then rebuild ``ret`` from ``close``.

    Column names of the first selected file are printed so the run log can
    record whether the cache used ``ts`` or ``open_time``.
    """

    files = check_month_files(path, start, end)
    frames: list[pd.DataFrame] = []
    printed = False
    for file in files:
        raw = pd.read_parquet(file)
        if not printed:
            print(f"jvf parquet columns ({file.name}): {list(raw.columns)}")
            printed = True
        frames.append(_normalize_month_frame(raw, file))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("ts").drop_duplicates("ts", keep="last")
    price_columns = [name for name in _PRICE_COLUMNS if name in combined.columns]
    cleaned = combined.replace([np.inf, -np.inf], np.nan).dropna(subset=price_columns)
    cleaned = cleaned.reset_index(drop=True)
    cleaned = _recompute_ret(cleaned)
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    assert_allowed_frame(cleaned, start, end)
    return cleaned


def _ts_milliseconds(frame: pd.DataFrame) -> np.ndarray:
    stamps = frame["ts"]
    if np.issubdtype(stamps.dtype, np.datetime64):
        converted = pd.to_datetime(stamps, utc=True)
        return (converted.astype("int64") // 1_000_000).to_numpy(dtype=np.int64)
    values = pd.to_numeric(stamps, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise GuardError("frame has non-finite timestamps")
    # Binance open_time is milliseconds. Seconds would be ~1e9; ns would be ~1e18.
    median = float(np.median(values))
    if median > 1e16:
        values = values / 1_000_000.0
    elif median < 1e11:
        values = values * 1000.0
    return values.astype(np.int64)


def assert_allowed_frame(frame: pd.DataFrame, start: str, end: str) -> None:
    """Refuse Alpaca/equity attrs and timestamps outside the allowed window."""

    start_ym, end_ym = _refuse_range(start, end)
    source = str(frame.attrs.get("source", "")).lower()
    session = str(frame.attrs.get("session", "")).lower()
    for label, value in (("source", source), ("session", session)):
        if "alpaca" in value or "equity" in value:
            raise GuardError(f"frame attrs {label}={value!r} look like Alpaca or equity data")
    if "ts" not in frame.columns:
        raise GuardError("frame is missing ts")
    if len(frame) == 0:
        raise GuardError("frame is empty")
    stamps = _ts_milliseconds(frame)
    first = month_start_ms(*start_ym)
    last_exclusive = month_end_exclusive_ms(*end_ym)
    if np.any(stamps >= _HOLD_OUT_MS):
        raise GuardError("frame has a timestamp at or after 2025-01-01 UTC")
    if np.any(stamps < first):
        raise GuardError(f"frame has a timestamp before the first day of {start}")
    if np.any(stamps >= last_exclusive):
        raise GuardError(f"frame has a timestamp after the last bar of {end}")
