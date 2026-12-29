"""Joint-vs-frozen data guard, augmentations, training, probes, and runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lewm_harness.data.binance import load_ohlcv_parquet
from lewm_harness.filters.lewm import LeWMFilter
from lewm_harness.world_model.augment import time_warp, warp_source_positions
from lewm_harness.world_model.features import prepare_feature_matrix
from lewm_harness.world_model.direction_probes import (
    evaluate_probes,
    next_window_return,
    probe_windows,
)
from lewm_harness.world_model.jvf_compare import (
    WindowPredictions,
    paired_block_bootstrap,
)
from lewm_harness.world_model.frozen_train import (
    run_frozen_training,
    train_stage1,
    train_stage2,
)
from lewm_harness.world_model.probes import evaluate_gate1
from lewm_harness.world_model.jvf_guard import (
    GuardError,
    assert_allowed_frame,
    check_month_files,
    load_months,
)
from lewm_harness.world_model.train import (
    TrainConfig,
    jepa_starts,
    load_checkpoint,
    make_time_split,
    resolve_device,
    synthetic_frame,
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


def _cpu_config(**kwargs) -> TrainConfig:
    values = dict(epochs=1, n_steps=320, seed=0, patience=5, pred_hop=1)
    values.update(kwargs)
    return TrainConfig(**values)


def test_stage1_windows_never_reach_validation() -> None:
    config = _cpu_config()
    frame = synthetic_frame(config.n_steps, config.seed)
    split = make_time_split(
        len(frame), config.seq_len, config.pred_hop, config.train_frac, config.val_frac
    )
    train_starts = jepa_starts(0, split.train_limit, config.seq_len, config.pred_hop)
    val_starts = jepa_starts(split.val_start, split.test_start, config.seq_len, config.pred_hop)
    last_train_target = int(train_starts.max()) + config.seq_len + config.pred_hop
    assert last_train_target <= split.train_limit
    assert split.train_limit + split.embargo == split.val_start
    assert int(val_starts.min()) >= split.val_start
    assert int(train_starts.max()) + config.seq_len <= split.train_limit


def test_frozen_stage2_keeps_stage1_encoder(tmp_path: Path) -> None:
    import torch

    config = _cpu_config(epochs=1, n_steps=320, seed=1)
    frame = synthetic_frame(config.n_steps, config.seed)
    split = make_time_split(
        len(frame), config.seq_len, config.pred_hop, config.train_frac, config.val_frac
    )
    prepared = prepare_feature_matrix(frame, split.train_limit, config.vol_window)
    scaled = np.asarray(prepared["scaled"], dtype=np.float64)
    raw = np.asarray(prepared["raw"], dtype=np.float64)
    device = resolve_device("cpu")
    encoder, _history, _best, _steps = train_stage1(
        config, scaled, split, device, False, config.seed, raw=raw
    )
    stage1_state = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}
    model, _stage2_history, _stage2_best, _stage2_steps = train_stage2(
        config, encoder, scaled, split, device, False, config.seed, raw=raw
    )
    for key, value in stage1_state.items():
        torch.testing.assert_close(model.encoder.state_dict()[key].cpu(), value, atol=0.0, rtol=0.0)
        torch.testing.assert_close(model.target_encoder.state_dict()[key].cpu(), value, atol=0.0, rtol=0.0)
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(not parameter.requires_grad for parameter in model.target_encoder.parameters())
    predictor_before = {
        key: value.detach().cpu().clone() for key, value in model.predictor.state_dict().items()
    }
    windows = torch.as_tensor(scaled[: config.seq_len][None, ...], dtype=torch.float32)
    nxt = torch.as_tensor(scaled[1 : 1 + config.seq_len][None, ...], dtype=torch.float32)
    batch = torch.cat([windows, windows], dim=0)
    batch_next = torch.cat([nxt, nxt], dim=0)
    model.predictor.train()
    model.encoder.eval()
    model.target_encoder.eval()
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=config.lr)
    optimizer.zero_grad(set_to_none=True)
    loss, _parts = model.forward_loss(batch, batch_next)
    loss.backward()
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert all(parameter.grad is None for parameter in model.target_encoder.parameters())
    optimizer.step()
    for key, value in stage1_state.items():
        torch.testing.assert_close(model.encoder.state_dict()[key].cpu(), value, atol=0.0, rtol=0.0)
        torch.testing.assert_close(model.target_encoder.state_dict()[key].cpu(), value, atol=0.0, rtol=0.0)
    changed = False
    for key, value in model.predictor.state_dict().items():
        if not torch.equal(value.cpu(), predictor_before[key]):
            changed = True
    assert changed


def test_changing_test_tail_does_not_change_frozen_weights(tmp_path: Path) -> None:
    import torch

    config = _cpu_config(epochs=1, n_steps=320, seed=2)
    frame = synthetic_frame(config.n_steps, config.seed)
    device = resolve_device("cpu")
    first = run_frozen_training(config, frame, tmp_path / "a", device, False)
    perturbed = frame.copy(deep=True)
    tail = first.split.test_start
    perturbed.loc[tail:, "close"] = perturbed.loc[tail:, "close"] * 1.7
    perturbed.loc[tail:, "ret"] = 0.05
    second = run_frozen_training(config, perturbed, tmp_path / "b", device, False)
    assert first.stage1_best_epoch == second.stage1_best_epoch
    assert first.stage2_best_epoch == second.stage2_best_epoch
    for key, value in first.model.state_dict().items():
        torch.testing.assert_close(value.cpu(), second.model.state_dict()[key].cpu(), atol=0.0, rtol=0.0)


def test_frozen_checkpoint_loads_with_filter(tmp_path: Path) -> None:
    config = _cpu_config(epochs=1, n_steps=320, seed=3)
    frame = synthetic_frame(config.n_steps, config.seed)
    result = run_frozen_training(config, frame, tmp_path / "B", resolve_device("cpu"), False)
    model, blob = load_checkpoint(result.checkpoint_path)
    assert blob["version"] == 2
    assert "vol_head" in blob and "regime_head" in blob
    filt = LeWMFilter(result.checkpoint_path)
    filt.fit(frame.iloc[: result.split.train_limit])
    from lewm_harness.engine.bars import make_bar

    state = None
    for index in range(result.split.train_limit):
        state = filt.update(make_bar(frame, index))
    assert state is not None
    assert np.isfinite(state.surprise)
    assert model.encode is not None
    assert (tmp_path / "B" / "stage1_encoder.pt").is_file()
    assert (tmp_path / "B" / "stage1_history.csv").is_file()
    assert (tmp_path / "B" / "stage2_history.csv").is_file()


def test_probe_labels_use_only_the_next_window() -> None:
    raw = np.zeros((80, 5), dtype=np.float64)
    raw[:, 0] = np.linspace(-0.02, 0.03, 80)
    seq_len = 16
    starts = np.array([0, 5, 10], dtype=np.int64)
    returns = next_window_return(raw, starts, seq_len)
    for index, start in enumerate(starts):
        expected = float(raw[int(start) + seq_len : int(start) + 2 * seq_len, 0].sum())
        assert returns[index] == pytest.approx(expected)
        # Context rows are not part of the label.
        context_sum = float(raw[int(start) : int(start) + seq_len, 0].sum())
        assert returns[index] != pytest.approx(context_sum)


def test_changing_rows_after_label_window_does_not_change_label() -> None:
    raw = np.random.default_rng(0).normal(size=(80, 5))
    seq_len = 16
    starts = np.array([3], dtype=np.int64)
    before = next_window_return(raw, starts, seq_len)
    perturbed = raw.copy()
    perturbed[3 + 2 * seq_len :, 0] = 9.0
    after = next_window_return(perturbed, starts, seq_len)
    np.testing.assert_allclose(before, after, atol=0.0, rtol=0.0)


def test_probe_fit_ignores_the_test_tail(tmp_path: Path) -> None:
    config = _cpu_config(epochs=1, n_steps=320, seed=4)
    frame = synthetic_frame(config.n_steps, config.seed)
    result = run_frozen_training(config, frame, tmp_path / "probe", resolve_device("cpu"), False)
    prepared = prepare_feature_matrix(frame, result.split.train_limit, config.vol_window)
    scaled = np.asarray(prepared["scaled"], dtype=np.float64)
    raw = np.asarray(prepared["raw"], dtype=np.float64)
    device = resolve_device("cpu")
    first = evaluate_probes(
        result.model,
        scaled,
        raw,
        result.split.train_limit,
        config.seq_len,
        device,
        result.split.test_start,
        result.split.n_rows,
    )
    raw_tail = raw.copy()
    scaled_tail = scaled.copy()
    raw_tail[result.split.test_start :] = 3.0
    scaled_tail[result.split.test_start :] = 3.0
    # Refit uses train windows only. Changing the test tail can change test
    # scores, but the train-window count and the Gate 1 match still hold.
    second = evaluate_probes(
        result.model,
        scaled_tail,
        raw_tail,
        result.split.train_limit,
        config.seq_len,
        device,
        result.split.test_start,
        result.split.n_rows,
    )
    assert first.n_train == second.n_train
    train_starts, _ = probe_windows(
        result.split.train_limit, result.split.test_start, result.split.n_rows, config.seq_len
    )
    assert int(train_starts.max()) + 2 * config.seq_len <= result.split.train_limit
    # Train labels come from rows before train_limit, so they are unchanged.
    np.testing.assert_allclose(
        next_window_return(raw, train_starts, config.seq_len),
        next_window_return(raw_tail, train_starts, config.seq_len),
        atol=0.0,
        rtol=0.0,
    )


def test_probes_match_gate1_and_drop_zero_returns_only_for_direction(tmp_path: Path) -> None:
    config = _cpu_config(epochs=1, n_steps=320, seed=5)
    frame = synthetic_frame(config.n_steps, config.seed)
    result = run_frozen_training(config, frame, tmp_path / "gate", resolve_device("cpu"), False)
    prepared = prepare_feature_matrix(frame, result.split.train_limit, config.vol_window)
    scaled = np.asarray(prepared["scaled"], dtype=np.float64)
    raw = np.asarray(prepared["raw"], dtype=np.float64)
    # Force one exact-zero next-window return on the test tail.
    test_starts, = (probe_windows(
        result.split.train_limit, result.split.test_start, result.split.n_rows, config.seq_len
    )[1],)
    zero_start = int(test_starts[0])
    raw = raw.copy()
    raw[zero_start + config.seq_len : zero_start + 2 * config.seq_len, 0] = 0.0
    device = resolve_device("cpu")
    report = evaluate_probes(
        result.model,
        scaled,
        raw,
        result.split.train_limit,
        config.seq_len,
        device,
        result.split.test_start,
        result.split.n_rows,
    )
    gate1 = evaluate_gate1(
        result.model,
        scaled,
        raw,
        result.split.train_limit,
        config.seq_len,
        device,
        eval_start=result.split.test_start,
        eval_end=result.split.n_rows,
    )
    if np.isnan(gate1.vol_r2):
        assert np.isnan(report.vol_r2)
    else:
        assert report.vol_r2 == pytest.approx(gate1.vol_r2, abs=1e-9)
    if np.isnan(gate1.regime_auc):
        assert np.isnan(report.regime_auc)
    else:
        assert report.regime_auc == pytest.approx(gate1.regime_auc, abs=1e-9)
    assert report.n_test == gate1.n_test
    assert report.n_direction_dropped_test >= 1
    assert report.n_direction_test == report.n_test - report.n_direction_dropped_test
    assert np.isfinite(report.return_r2)


def _dummy_predictions(n: int = 40, shift: float = 0.0) -> WindowPredictions:
    rng = np.random.default_rng(0)
    vol_true = rng.random(n)
    return WindowPredictions(
        vol_true=vol_true,
        vol_pred=vol_true + shift,
        regime_true=(vol_true > 0.5).astype(np.int64),
        regime_score=vol_true + shift,
        return_true=rng.normal(size=n),
        return_pred=rng.normal(size=n),
        direction_true=rng.integers(0, 2, size=n),
        direction_score=rng.random(n),
        direction_keep=np.ones(n, dtype=bool),
    )


def test_paired_bootstrap_identical_inputs_have_zero_width_ci() -> None:
    pred = _dummy_predictions()
    result = paired_block_bootstrap([pred], [pred], draws=40, block_len=8, seed=12345)
    for contrast in result.values():
        assert contrast.mean == pytest.approx(0.0, abs=1e-12)
        assert contrast.ci_low == pytest.approx(0.0, abs=1e-12)
        assert contrast.ci_high == pytest.approx(0.0, abs=1e-12)


def test_blank_predictions_block_a_real_data_run(tmp_path: Path) -> None:
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_joint_vs_frozen.py",
            "--data",
            str(tmp_path / "BTCUSDT" / "5m"),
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
    combined = completed.stdout + completed.stderr
    assert "blank template" in combined or "predictions" in combined.lower()


def test_synthetic_smoke_writes_outputs_and_resume_skips(tmp_path: Path) -> None:
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    log_path = repo / "docs" / "joint_vs_frozen_log.md"
    log_before = log_path.read_bytes() if log_path.is_file() else None
    out = tmp_path / "smoke"
    command = [
        sys.executable,
        "scripts/run_joint_vs_frozen.py",
        "--synthetic-smoke",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--n-steps",
        "400",
        "--seeds",
        "0",
        "--bootstrap-draws",
        "20",
        "--block-len",
        "32",
        "--out",
        str(out),
    ]
    try:
        first = subprocess.run(
            command, cwd=repo, check=False, capture_output=True, text=True, timeout=120
        )
        assert first.returncode == 0, first.stderr + first.stdout
        for name in (
            "per_seed.csv",
            "summary.csv",
            "contrasts.csv",
            "summary.txt",
            "run_args.json",
            "pred_A_seed0.npz",
            "pred_B_seed0.npz",
            "pred_Alast_seed0.npz",
        ):
            assert (out / name).is_file(), name
        assert (out / "A_seed0" / "best.pt").is_file()
        assert (out / "B_seed0" / "best.pt").is_file()
        resumed = subprocess.run(
            command + ["--resume"],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert resumed.returncode == 0, resumed.stderr + resumed.stdout
        assert "skipping finished seed 0" in resumed.stdout
    finally:
        if log_before is not None:
            log_path.write_bytes(log_before)
