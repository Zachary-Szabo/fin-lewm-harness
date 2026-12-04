"""Phase 5: QQQ equity session, Alpaca loader, holdout guards, selection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("requests")

from lewm_harness.data.alpaca import download_alpaca_bars
from lewm_harness.data.binance import equity_rth_periods_per_year, load_ohlcv_parquet, periods_per_year
from lewm_harness.data.markov import generate_pair_series, generate_regime_series
from lewm_harness.engine.holdout import (
    assert_dev_frame_has_no_holdout,
    assert_session_matches_frame,
    prepare_holdout_run,
    slice_holdout_frame,
    write_holdout_manifest,
)
from lewm_harness.engine.monthly_walk import (
    PairSpec,
    _completed_pairs,
    _expected_rows,
    ensure_spread,
    resolve_bar_clock,
    run_monthly_walk_forward,
)
from lewm_harness.engine.phase5 import (
    PREREG,
    assert_prereg_dev_args,
    build_selection,
    decide_proceed,
    file_sha256,
    select_candidate,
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


_CORE = [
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


def test_crypto_periods_per_year_unchanged() -> None:
    assert periods_per_year("1h") == 8760.0


def test_equity_rth_periods() -> None:
    assert equity_rth_periods_per_year("30m") == 3276.0
    assert equity_rth_periods_per_year("1h") == 1638.0
    assert equity_rth_periods_per_year("1d") == 252.0


def test_default_summary_has_no_session_line(tmp_path: Path) -> None:
    frame = ensure_spread(_single_frame(1))
    run_monthly_walk_forward(
        frame,
        tmp_path / "plain",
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
    text = (tmp_path / "plain" / "summary.txt").read_text()
    assert "session=" not in text


def test_bit_identity_default_vs_explicit_crypto_flags(tmp_path: Path) -> None:
    frame = ensure_spread(_single_frame(2))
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
    run_monthly_walk_forward(frame, tmp_path / "default", **kwargs)
    run_monthly_walk_forward(
        frame,
        tmp_path / "explicit",
        session="crypto_24x7",
        strategies=None,
        **kwargs,
    )
    left = pd.read_csv(tmp_path / "default" / "windows.csv")
    right = pd.read_csv(tmp_path / "explicit" / "windows.csv")
    pd.testing.assert_frame_equal(left[_CORE], right[_CORE], atol=0.0, rtol=0.0)
    assert (tmp_path / "default" / "summary.txt").read_text() == (
        tmp_path / "explicit" / "summary.txt"
    ).read_text()


def test_rth_frame_resolves_30m_clock() -> None:
    stamps = []
    for day in range(5):
        base = pd.Timestamp("2024-03-04", tz="America/New_York") + pd.Timedelta(days=day)
        if base.day_of_week >= 5:
            continue
        for hour, minute in [
            (9, 30),
            (10, 0),
            (10, 30),
            (11, 0),
            (11, 30),
            (12, 0),
            (12, 30),
            (13, 0),
            (13, 30),
            (14, 0),
            (14, 30),
            (15, 0),
            (15, 30),
        ]:
            local = base.replace(hour=hour, minute=minute)
            stamps.append(int(local.tz_convert("UTC").value // 1_000_000))
    frame = pd.DataFrame(
        {
            "ts": stamps,
            "close": np.linspace(100.0, 110.0, len(stamps)),
            "ret": np.zeros(len(stamps)),
        }
    )
    periods, spacing = resolve_bar_clock(frame, "30m", session="us_equity_rth")
    assert periods == 3276.0
    assert spacing == pytest.approx(1_800_000.0, rel=0.01)


def _mock_session(pages: list[dict]):
    calls = {"n": 0}

    class _Resp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _Session:
        def get(self, url, headers=None, params=None, timeout=60):
            idx = calls["n"]
            calls["n"] += 1
            return _Resp(pages[min(idx, len(pages) - 1)])

    return _Session(), calls


def test_download_alpaca_mock_pagination_and_rth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # EDT (after 2024-03-10): 13:30Z = 09:30 ET kept; 12:00Z pre-market dropped.
    pages = [
        {
            "bars": [
                {"t": "2024-03-11T13:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10},
                {"t": "2024-03-11T14:00:00Z", "o": 1.5, "h": 2.5, "l": 1.0, "c": 2.0, "v": 11},
                {"t": "2024-03-11T12:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1},
            ],
            "next_page_token": "page2",
        },
        {
            "bars": [
                {"t": "2024-03-11T14:30:00Z", "o": 2, "h": 3, "l": 1.5, "c": 2.5, "v": 12},
            ],
            "next_page_token": None,
        },
    ]
    session, calls = _mock_session(pages)
    # Fix pagination: first call returns page1, second returns page2 based on token.
    class _Resp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _Session:
        def get(self, url, headers=None, params=None, timeout=60):
            calls["n"] += 1
            if params.get("page_token") == "page2":
                return _Resp(pages[1])
            return _Resp(pages[0])

    monkeypatch.setenv("ALPACA_API_KEY_ID", "id")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret")
    paths = download_alpaca_bars(
        "QQQ",
        "30Min",
        "2024-03",
        "2024-03",
        tmp_path / "alpaca",
        session=_Session(),
    )
    assert calls["n"] == 2
    assert len(paths) == 1
    frame = pd.read_parquet(paths[0])
    assert list(frame.columns) == ["ts", "open", "high", "low", "close", "volume", "ret"]
    assert len(frame) == 3
    assert (tmp_path / "alpaca" / "QQQ" / "30m" / "SOURCE.json").is_file()


def test_download_alpaca_winter_est_rth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # EST (January): 14:30Z = 09:30 ET kept; 14:00Z = 09:00 ET dropped;
    # 20:30Z = 15:30 ET kept; 21:00Z = 16:00 ET dropped.
    page = {
        "bars": [
            {"t": "2024-01-08T14:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1},
            {"t": "2024-01-08T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10},
            {"t": "2024-01-08T20:30:00Z", "o": 2, "h": 3, "l": 1.5, "c": 2.5, "v": 12},
            {"t": "2024-01-08T21:00:00Z", "o": 3, "h": 3, "l": 3, "c": 3, "v": 1},
        ],
        "next_page_token": None,
    }
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret")

    class _Resp:
        status_code = 200
        text = json.dumps(page)

        def json(self):
            return page

    class _Session:
        def get(self, *args, **kwargs):
            return _Resp()

    paths = download_alpaca_bars(
        "QQQ",
        "30Min",
        "2024-01",
        "2024-01",
        tmp_path / "alpaca",
        session=_Session(),
    )
    frame = pd.read_parquet(paths[0])
    assert len(frame) == 2
    stamps = pd.to_datetime(frame["ts"], unit="ms", utc=True)
    assert stamps.iloc[0].isoformat().startswith("2024-01-08T14:30")
    assert stamps.iloc[1].isoformat().startswith("2024-01-08T20:30")


def test_download_alpaca_missing_key_and_holdout_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ALPACA_API_KEY_ID"):
        download_alpaca_bars("QQQ", "30Min", "2022-01", "2022-01", tmp_path)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret")

    class _Session:
        def get(self, *args, **kwargs):
            raise AssertionError("should not fetch when holdout blocked")

    with pytest.raises(ValueError, match="pre-registered holdout"):
        download_alpaca_bars(
            "QQQ",
            "30Min",
            "2025-01",
            "2025-01",
            tmp_path,
            session=_Session(),
            allow_holdout=False,
        )


def test_load_ohlcv_rebuilds_ret_and_source_attrs(tmp_path: Path) -> None:
    root = tmp_path / "QQQ" / "30m"
    root.mkdir(parents=True)
    (root / "SOURCE.json").write_text(
        json.dumps({"source": "alpaca", "session": "us_equity_rth", "symbol": "QQQ"})
    )
    jan = pd.DataFrame(
        {
            "ts": [1_700_000_000_000, 1_700_000_000_000 + 1_800_000],
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.0, 110.0],
            "volume": [1.0, 1.0],
            "ret": [0.0, 0.1],
        }
    )
    feb = pd.DataFrame(
        {
            "ts": [1_700_000_000_000 + 2_600_000_000, 1_700_000_000_000 + 2_601_800_000],
            "open": [110.0, 121.0],
            "high": [111.0, 122.0],
            "low": [109.0, 120.0],
            "close": [121.0, 133.1],
            "volume": [1.0, 1.0],
            "ret": [0.0, 0.1],
        }
    )
    jan.to_parquet(root / "QQQ-30m-2023-11.parquet", index=False)
    feb.to_parquet(root / "QQQ-30m-2023-12.parquet", index=False)
    loaded = load_ohlcv_parquet(root, interval="30m")
    assert loaded.attrs["interval"] == "30m"
    assert loaded.attrs["source"] == "alpaca"
    assert loaded.attrs["session"] == "us_equity_rth"
    assert loaded["ret"].iloc[2] == pytest.approx(121.0 / 110.0 - 1.0)


def test_strategies_subset_and_pair_rejection(tmp_path: Path) -> None:
    frame = ensure_spread(_single_frame(3))
    run_monthly_walk_forward(
        frame,
        tmp_path / "subset",
        config=_tiny_config(),
        seeds=[0],
        train_months=2,
        test_months=1,
        step_months=1,
        device=resolve_device("cpu"),
        use_amp=False,
        fee_bps=1.0,
        interval="5m",
        strategies=["mean_reversion", "momentum"],
    )
    windows = pd.read_csv(tmp_path / "subset" / "windows.csv")
    assert set(windows["strategy"]) == {"mean_reversion", "momentum"}
    assert _expected_rows(2, False) == 8
    with pytest.raises(ValueError, match="not supported with --pair"):
        run_monthly_walk_forward(
            _pair_frame(1),
            tmp_path / "pair",
            config=_tiny_config(),
            seeds=[0],
            train_months=2,
            test_months=1,
            step_months=1,
            device=resolve_device("cpu"),
            use_amp=False,
            fee_bps=4.0,
            interval="5m",
            pair=PairSpec("BTCUSDT", "ETHUSDT"),
            strategies=["mean_reversion"],
        )


def test_completed_pairs_rejects_extra_strategy(tmp_path: Path) -> None:
    path = tmp_path / "windows.csv"
    rows = []
    for strategy in ("mean_reversion", "momentum", "spread_reversion"):
        for filt in ("identity", "kalman", "hmm", "lewm"):
            rows.append(
                {
                    "window": 0,
                    "seed": 0,
                    "strategy": strategy,
                    "filter": filt,
                    "fee_bps": 1.0,
                    "overlay_sizing": "every_bar",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    done = _completed_pairs(path, 8, 1.0, "every_bar", {"mean_reversion", "momentum"})
    assert done == set()


def test_dev_holdout_guard_default_session_with_alpaca_attrs() -> None:
    frame = pd.DataFrame({"ts": [int(pd.Timestamp("2025-02-01", tz="UTC").value // 1_000_000)], "close": [1.0]})
    frame.attrs["source"] = "alpaca"
    frame.attrs["session"] = "us_equity_rth"
    with pytest.raises(SystemExit, match="pre-registered holdout"):
        assert_dev_frame_has_no_holdout(frame, "crypto_24x7")
    with pytest.raises(SystemExit, match="us_equity_rth"):
        assert_session_matches_frame(frame, "crypto_24x7")


def test_selection_argmax_and_stop_rules() -> None:
    table = pd.DataFrame(
        [
            {
                "strategy": "mean_reversion",
                "comparison": "lewm_surprise - identity_surprise",
                "delta_mean": 0.10,
                "ci_low": 0.02,
                "ci_high": 0.20,
                "n_windows": 30,
            },
            {
                "strategy": "mean_reversion",
                "comparison": "lewm_surprise - lewm_none",
                "delta_mean": 0.50,
                "ci_low": -0.10,
                "ci_high": 1.0,
                "n_windows": 30,
            },
            {
                "strategy": "momentum",
                "comparison": "lewm_surprise - identity_surprise",
                "delta_mean": 0.40,
                "ci_low": 0.05,
                "ci_high": 0.80,
                "n_windows": 30,
            },
            {
                "strategy": "momentum",
                "comparison": "lewm_surprise - lewm_none",
                "delta_mean": 0.20,
                "ci_low": 0.01,
                "ci_high": 0.40,
                "n_windows": 30,
            },
        ]
    )
    chosen = select_candidate(table)
    assert chosen["strategy"] == "mean_reversion"
    assert chosen["comparison"] == "lewm_surprise - lewm_none"
    assert not decide_proceed(chosen)

    stop_n = table.copy()
    stop_n.loc[:, "delta_mean"] = [0.9, 0.1, 0.2, 0.3]
    stop_n.loc[:, "ci_low"] = [0.1, 0.1, 0.1, 0.1]
    stop_n.loc[:, "n_windows"] = [29, 30, 30, 30]
    chosen_n = select_candidate(stop_n)
    assert not decide_proceed(chosen_n)

    runner = table.copy()
    runner.loc[1, "delta_mean"] = 1.0
    runner.loc[1, "ci_low"] = float("nan")
    runner.loc[2, "delta_mean"] = 0.2
    runner.loc[2, "ci_low"] = 0.05
    chosen_r = select_candidate(runner)
    assert chosen_r["comparison"] == "lewm_surprise - lewm_none"
    assert not decide_proceed(chosen_r)


def test_prereg_dev_args_rejects_fee0_and_every_bar() -> None:
    good = dict(PREREG)
    assert_prereg_dev_args(good)
    bad_fee = dict(PREREG, fee_bps=0.0)
    with pytest.raises(SystemExit, match="fee_bps"):
        assert_prereg_dev_args(bad_fee)
    bad_sizing = dict(PREREG, overlay_sizing="every_bar")
    with pytest.raises(SystemExit, match="overlay_sizing"):
        assert_prereg_dev_args(bad_sizing)


def test_slice_holdout_months() -> None:
    stamps = []
    for year, month in [(2024, m) for m in range(7, 13)] + [(2025, m) for m in range(1, 13)]:
        start = pd.Timestamp(f"{year}-{month:02d}-02", tz="UTC")
        for step in range(3):
            stamps.append(int((start + pd.Timedelta(hours=step)).value // 1_000_000))
    frame = pd.DataFrame({"ts": stamps, "close": np.ones(len(stamps))})
    sliced = slice_holdout_frame(frame, train_months=6)
    months = list(
        dict.fromkeys(
            pd.to_datetime(sliced["ts"], unit="ms", utc=True)
            .dt.tz_localize(None)
            .dt.to_period("M")
            .astype(str)
        )
    )
    assert months[0] == "2024-07"
    assert months[-1] == "2025-12"
    assert len(months) == 18


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "prereg").mkdir()
    (repo / "prereg" / "phase5_qqq.md").write_text("prereg\n")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x=1\n")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "b.py").write_text("y=1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "prereg"], cwd=repo, check=True, capture_output=True)
    return repo


def _write_source(path: Path, symbol: str = "QQQ") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "SOURCE.json").write_text(
        json.dumps(
            {
                "source": "alpaca",
                "session": "us_equity_rth",
                "symbol": symbol,
                "feed": "sip",
                "adjustment": "all",
            }
        )
        + "\n"
    )


def _prereg_run_args(data: str, prereg: str, *, fee_bps: float = 1.0) -> dict:
    return {
        **PREREG,
        "fee_bps": float(fee_bps),
        "data": data,
        "device": "cpu",
        "amp": False,
        "out": "/tmp/dev",
        "reuse_checkpoints": False,
        "pair": None,
        "hedge_mode": None,
        "filter_on": None,
        "z_enter": 2.0,
        "z_exit": 0.5,
        "holdout": False,
        "selection": None,
        "git_head": prereg,
        "git_dirty": False,
        "prereg_commit": prereg,
    }


def _candidate_rows(*, n_windows: int = 30, ci_low: float = 0.05, delta_mean: float = 0.4) -> pd.DataFrame:
    rows = []
    for i, (strategy, comparison) in enumerate(
        [
            ("mean_reversion", "lewm_surprise - identity_surprise"),
            ("mean_reversion", "lewm_surprise - lewm_none"),
            ("momentum", "lewm_surprise - identity_surprise"),
            ("momentum", "lewm_surprise - lewm_none"),
        ]
    ):
        rows.append(
            {
                "strategy": strategy,
                "comparison": comparison,
                "delta_mean": delta_mean - 0.05 * i,
                "ci_low": ci_low if i == 0 else -0.1,
                "ci_high": 1.0,
                "n_windows": n_windows,
                "n_positive": 20,
                "n_negative": 10,
                "n_zero": 0,
            }
        )
    return pd.DataFrame(rows)


def _write_dev_out(
    path: Path,
    *,
    data: str,
    prereg: str,
    fee_bps: float = 1.0,
    n_windows: int = 30,
    ci_low: float = 0.05,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    paired = _candidate_rows(n_windows=n_windows, ci_low=ci_low)
    paired_path = path / "overlay_ablation_paired.csv"
    paired.to_csv(paired_path, index=False)
    run_args = _prereg_run_args(data, prereg, fee_bps=fee_bps)
    (path / "run_args.json").write_text(json.dumps(run_args, sort_keys=True, indent=2) + "\n")
    return path


def _selection_from_dev(dev_out: Path, repo: Path) -> dict:
    payload = build_selection(dev_out, repo_root=repo)
    payload.pop("candidates")
    return payload


def _holdout_frame() -> pd.DataFrame:
    stamps = []
    for year, month in [(2024, m) for m in range(7, 13)] + [(2025, m) for m in range(1, 13)]:
        start = pd.Timestamp(f"{year}-{month:02d}-02", tz="UTC")
        for step in range(3):
            stamps.append(int((start + pd.Timedelta(hours=step)).value // 1_000_000))
    return pd.DataFrame({"ts": stamps, "close": np.ones(len(stamps)), "ret": np.zeros(len(stamps))})


def _cli_from_dev(dev_args: dict, data: str, *, out: str = "/tmp/holdout") -> dict:
    return {
        **{k: dev_args[k] for k in (
            "interval",
            "session",
            "device",
            "amp",
            "epochs",
            "patience",
            "seeds",
            "train_months",
            "test_months",
            "step_months",
            "seq_len",
            "fee_bps",
            "overlay_ablation",
            "overlay_sizing",
            "pred_hop",
        )},
        "data": data,
        "out": out,
        "holdout": True,
        "holdout_resume": False,
        "selection": "sel.json",
        "reuse_checkpoints": False,
        "strategies": None,
    }


def test_holdout_refuses_hand_flipped_proceed(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=-0.2)
    selection = _selection_from_dev(dev_out, repo)
    assert selection["proceed"] is False
    selection["proceed"] = True
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="proceed"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out1",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=_cli_from_dev(selection["dev_args"], str(holdout_data)),
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_holdout_refuses_tampered_dev_args(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    assert selection["proceed"] is True
    selection["dev_args"] = dict(selection["dev_args"], epochs=99)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="dev_args"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out1",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=_cli_from_dev(selection["dev_args"], str(holdout_data)),
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_holdout_refuses_edited_paired_csv(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    paired = pd.read_csv(dev_out / "overlay_ablation_paired.csv")
    paired.loc[0, "delta_mean"] = 99.0
    paired.to_csv(dev_out / "overlay_ablation_paired.csv", index=False)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="paired_sha256"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out1",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=_cli_from_dev(selection["dev_args"], str(holdout_data)),
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_holdout_refuses_prereg_set_to_head_after_src_change(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "a.py").write_text("x=2\n")
    subprocess.run(["git", "add", "src/a.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "change"], cwd=repo, check=True, capture_output=True)
    head = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    # Dev claims the new HEAD as prereg (adversarial), while git log for prereg file is still old.
    # build_selection would STOP; here we craft a selection that points prereg_commit at HEAD.
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    # Force both selection and run_args to claim HEAD as prereg (the reviewer's bypass).
    run_args = json.loads((dev_out / "run_args.json").read_text())
    run_args["prereg_commit"] = head
    (dev_out / "run_args.json").write_text(json.dumps(run_args, sort_keys=True, indent=2) + "\n")
    selection["prereg_commit"] = head
    selection["dev_args"] = run_args
    selection["run_args_sha256"] = file_sha256(dev_out / "run_args.json")
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="pre-registration|prereg_commit|changed since"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out1",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=_cli_from_dev(run_args, str(holdout_data)),
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_select_refuses_prereg_edited_after_dev(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    (repo / "prereg" / "phase5_qqq.md").write_text("edited after dev\n")
    subprocess.run(["git", "add", "prereg/phase5_qqq.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "edit prereg"], cwd=repo, check=True, capture_output=True)
    with pytest.raises(SystemExit, match="edited after the dev run"):
        build_selection(dev_out, repo_root=repo)


def test_select_refuses_non_prereg_dev_dir(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    fee0 = _write_dev_out(tmp_path / "fee0", data=str(data), prereg=prereg, fee_bps=0.0, ci_low=0.05)
    with pytest.raises(SystemExit, match="fee_bps|pre-registration"):
        build_selection(fee0, repo_root=repo)
    short = _write_dev_out(tmp_path / "short", data=str(data), prereg=prereg, n_windows=12, ci_low=0.05)
    payload = build_selection(short, repo_root=repo)
    assert payload["proceed"] is False


def test_second_holdout_refuses_via_ledger(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    cli = _cli_from_dev(selection["dev_args"], str(holdout_data))
    prepare_holdout_run(
        frame=_holdout_frame(),
        selection_path=selection_path,
        out_dir=tmp_path / "out1",
        reuse_checkpoints=False,
        strategies=None,
        cli_args=cli,
        repo_root=repo,
        train_months=6,
        test_months=1,
        step_months=1,
    )
    assert (dev_out / "HOLDOUT_STARTED.json").is_file()
    with pytest.raises(SystemExit, match="HOLDOUT_STARTED"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out2",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=cli,
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_holdout_refuses_different_symbol(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data, "QQQ")
    holdout_data = tmp_path / "holdout_data" / "SPY" / "30m"
    _write_source(holdout_data, "SPY")
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="symbol"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=tmp_path / "out1",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=_cli_from_dev(selection["dev_args"], str(holdout_data)),
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )


def test_crypto_run_without_git_writes_null_git_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    frame = ensure_spread(_single_frame(4))
    data = tmp_path / "bars.parquet"
    frame.to_parquet(data, index=False)
    out = tmp_path / "out"

    def _no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("lewm_harness.engine.phase5.subprocess.run", _no_git)
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_walk_forward.py"
    spec = importlib.util.spec_from_file_location("run_walk_forward_phase5", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_REPO_ROOT", tmp_path)
    mod.main(
        [
            "--data",
            str(data),
            "--interval",
            "5m",
            "--seeds",
            "0",
            "--train-months",
            "2",
            "--test-months",
            "1",
            "--step-months",
            "1",
            "--epochs",
            "1",
            "--patience",
            "1",
            "--seq-len",
            "8",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    run_args = json.loads((out / "run_args.json").read_text())
    assert run_args["git_head"] is None
    assert run_args["git_dirty"] is None
    assert run_args["prereg_commit"] is None
    assert (out / "windows.csv").is_file()


def test_select_refuses_null_git_dirty(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    run_args = json.loads((dev_out / "run_args.json").read_text())
    run_args["git_dirty"] = None
    (dev_out / "run_args.json").write_text(json.dumps(run_args, sort_keys=True, indent=2) + "\n")
    with pytest.raises(SystemExit, match="git checkout"):
        build_selection(dev_out, repo_root=repo)


def _start_holdout_with_manifest(
    tmp_path: Path,
) -> tuple[Path, Path, Path, dict, dict, Path, pd.DataFrame]:
    repo = _init_repo(tmp_path)
    prereg = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "data" / "QQQ" / "30m"
    _write_source(data)
    holdout_data = tmp_path / "holdout_data" / "QQQ" / "30m"
    _write_source(holdout_data)
    dev_out = _write_dev_out(tmp_path / "dev", data=str(data), prereg=prereg, ci_low=0.05)
    selection = _selection_from_dev(dev_out, repo)
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    out = tmp_path / "out1"
    frame = _holdout_frame()
    cli = _cli_from_dev(selection["dev_args"], str(holdout_data), out=str(out))
    sliced, strategies, selection = prepare_holdout_run(
        frame=frame,
        selection_path=selection_path,
        out_dir=out,
        reuse_checkpoints=False,
        strategies=None,
        cli_args=cli,
        repo_root=repo,
        train_months=6,
        test_months=1,
        step_months=1,
    )
    cli_written = dict(cli, strategies=strategies)
    write_holdout_manifest(
        out,
        selection_path=selection_path,
        selection=selection,
        cli_args=cli_written,
        frame=sliced,
        head_commit=prereg,
    )
    (out / "windows.csv").write_text("window,seed\n0,0\n")
    return repo, selection_path, out, selection, cli_written, holdout_data, sliced


def test_holdout_resume_matching_allowed(tmp_path: Path) -> None:
    repo, selection_path, out, selection, cli, holdout_data, sliced = _start_holdout_with_manifest(
        tmp_path
    )
    resume_cli = dict(cli, holdout_resume=True, reuse_checkpoints=True)
    prepare_holdout_run(
        frame=_holdout_frame(),
        selection_path=selection_path,
        out_dir=out,
        reuse_checkpoints=True,
        strategies=None,
        cli_args=resume_cli,
        repo_root=repo,
        train_months=6,
        test_months=1,
        step_months=1,
        holdout_resume=True,
    )
    ledger = json.loads((Path(selection["dev_out"]) / "HOLDOUT_STARTED.json").read_text())
    assert ledger["resumed_at_utc"]
    write_holdout_manifest(
        out,
        selection_path=selection_path,
        selection=selection,
        cli_args=resume_cli,
        frame=sliced,
        head_commit=_git(repo, "rev-parse", "HEAD"),
        resume=True,
    )
    manifest = json.loads((out / "holdout_manifest.json").read_text())
    assert manifest["resumed_at_utc"]


def test_holdout_resume_different_out_refused(tmp_path: Path) -> None:
    repo, selection_path, out, selection, cli, holdout_data, _ = _start_holdout_with_manifest(
        tmp_path
    )
    other = tmp_path / "out2"
    resume_cli = dict(cli, holdout_resume=True, reuse_checkpoints=True, out=str(other))
    with pytest.raises(SystemExit, match="out_dir mismatch"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=other,
            reuse_checkpoints=True,
            strategies=None,
            cli_args=resume_cli,
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
            holdout_resume=True,
        )


def test_holdout_resume_edited_selection_refused(tmp_path: Path) -> None:
    repo, selection_path, out, selection, cli, holdout_data, _ = _start_holdout_with_manifest(
        tmp_path
    )
    edited = dict(selection, note="tamper")
    selection_path.write_text(json.dumps(edited))
    resume_cli = dict(cli, holdout_resume=True, reuse_checkpoints=True)
    with pytest.raises(SystemExit, match="selection_sha256"):
        prepare_holdout_run(
            frame=_holdout_frame(),
            selection_path=selection_path,
            out_dir=out,
            reuse_checkpoints=True,
            strategies=None,
            cli_args=resume_cli,
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
            holdout_resume=True,
        )
