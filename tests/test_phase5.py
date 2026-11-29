"""Phase 5: QQQ equity session, Alpaca loader, holdout guards, selection."""

from __future__ import annotations

import importlib.util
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
    prepare_holdout_run,
    slice_holdout_frame,
)
from lewm_harness.engine.monthly_walk import (
    PairSpec,
    _completed_pairs,
    _expected_rows,
    ensure_spread,
    resolve_bar_clock,
    run_monthly_walk_forward,
)
from lewm_harness.world_model.train import TrainConfig, resolve_device

_SELECT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase5_select.py"
_SPEC = importlib.util.spec_from_file_location("phase5_select", _SELECT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
phase5_select = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(phase5_select)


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


def test_download_alpaca_mock_pagination_and_rth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 2024-03-11 is after US DST spring forward: 13:30Z = 09:30 ET, 14:00Z = 10:00 ET.
    page1 = {
        "bars": [
            {"t": "2024-03-11T13:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10},
            {"t": "2024-03-11T14:00:00Z", "o": 1.5, "h": 2.5, "l": 1.0, "c": 2.0, "v": 11},
            {"t": "2024-03-11T12:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1},  # pre-market ET
        ],
        "next_page_token": "page2",
    }
    page2 = {
        "bars": [
            {"t": "2024-03-11T14:30:00Z", "o": 2, "h": 3, "l": 1.5, "c": 2.5, "v": 12},
        ],
        "next_page_token": None,
    }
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
            calls["n"] += 1
            if params.get("page_token") == "page2":
                return _Resp(page2)
            return _Resp(page1)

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
    assert paths[0].name == "QQQ-30m-2024-03.parquet"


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


def test_load_ohlcv_rebuilds_ret_across_months(tmp_path: Path) -> None:
    root = tmp_path / "QQQ" / "30m"
    root.mkdir(parents=True)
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


def test_dev_holdout_guard_and_prepare_errors(tmp_path: Path) -> None:
    frame = pd.DataFrame({"ts": [int(pd.Timestamp("2025-02-01", tz="UTC").value // 1_000_000)], "close": [1.0]})
    with pytest.raises(SystemExit, match="pre-registered holdout"):
        assert_dev_frame_has_no_holdout(frame, "us_equity_rth")
    assert_dev_frame_has_no_holdout(frame, "crypto_24x7")
    with pytest.raises(SystemExit, match="refused"):
        prepare_holdout_run(
            frame=frame,
            selection_path=tmp_path / "missing.json",
            out_dir=tmp_path / "out",
            reuse_checkpoints=True,
            strategies=None,
            cli_args={},
            repo_root=tmp_path,
            train_months=6,
            test_months=1,
            step_months=1,
        )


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
    chosen = phase5_select.select_candidate(table)
    assert chosen["strategy"] == "mean_reversion"
    assert chosen["comparison"] == "lewm_surprise - lewm_none"
    assert not (chosen["n_windows"] >= 8 and chosen["ci_low"] > 0.0)

    stop_n = table.copy()
    stop_n.loc[:, "delta_mean"] = [0.9, 0.1, 0.2, 0.3]
    stop_n.loc[:, "ci_low"] = [0.1, 0.1, 0.1, 0.1]
    stop_n.loc[:, "n_windows"] = [7, 30, 30, 30]
    chosen_n = phase5_select.select_candidate(stop_n)
    assert chosen_n["n_windows"] < 8

    # Runner-up alone has ci_low > 0; still pick argmax mean.
    runner = table.copy()
    runner.loc[1, "delta_mean"] = 1.0
    runner.loc[1, "ci_low"] = float("nan")
    runner.loc[2, "delta_mean"] = 0.2
    runner.loc[2, "ci_low"] = 0.05
    chosen_r = phase5_select.select_candidate(runner)
    assert chosen_r["comparison"] == "lewm_surprise - lewm_none"
    assert not (chosen_r["n_windows"] >= 8 and chosen_r["ci_low"] > 0.0)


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


def test_holdout_refuses_dirty_src_change(tmp_path: Path) -> None:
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
    prereg = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (repo / "src" / "a.py").write_text("x=2\n")
    subprocess.run(["git", "add", "src/a.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "change"], cwd=repo, check=True, capture_output=True)
    selection = {
        "proceed": True,
        "strategy": "momentum",
        "prereg_commit": prereg,
        "dev_args": {
            "interval": "30m",
            "session": "us_equity_rth",
            "device": "cpu",
            "amp": False,
            "epochs": 1,
            "patience": 1,
            "seeds": [0],
            "train_months": 6,
            "test_months": 1,
            "step_months": 1,
            "seq_len": 16,
            "fee_bps": 1.0,
            "overlay_ablation": True,
            "overlay_sizing": "at_entry",
            "pred_hop": 1,
        },
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    frame = pd.DataFrame({"ts": [1], "close": [1.0]})
    with pytest.raises(SystemExit, match="changed since pre-registration"):
        prepare_holdout_run(
            frame=frame,
            selection_path=selection_path,
            out_dir=tmp_path / "holdout_out",
            reuse_checkpoints=False,
            strategies=None,
            cli_args=selection["dev_args"],
            repo_root=repo,
            train_months=6,
            test_months=1,
            step_months=1,
        )
