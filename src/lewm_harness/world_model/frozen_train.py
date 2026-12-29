"""Two-stage frozen-encoder training for variant B.

Stage 1 trains a ``PatchTSTEncoder`` on pairs of time-warped views of the
same window. Stage 2 freezes that encoder and trains only the predictor.
The saved checkpoint uses the same format as joint ``run_training``.
"""

from __future__ import annotations

import csv
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lewm_harness.world_model.augment import time_warp
from lewm_harness.world_model.encoder import PatchTSTEncoder
from lewm_harness.world_model.features import prepare_feature_matrix
from lewm_harness.world_model.model import FinancialLeWM
from lewm_harness.world_model.probes import Gate1Report, evaluate_gate1
from lewm_harness.world_model.sigreg import sigreg
from lewm_harness.world_model.train import (
    TimeSplit,
    TrainConfig,
    amp_dtype,
    build_model,
    jepa_starts,
    make_time_split,
    save_checkpoint,
)


@dataclass(frozen=True)
class StageEpochLog:
    epoch: int
    train_loss: float
    val_loss: float
    val_vol_r2: float


@dataclass(frozen=True)
class FrozenTrainResult:
    checkpoint_path: Path
    report: Gate1Report
    device: str
    stage1_best_epoch: int
    stage2_best_epoch: int
    stage1_history: tuple[StageEpochLog, ...]
    stage2_history: tuple[StageEpochLog, ...]
    stage1_history_path: Path
    stage2_history_path: Path
    stage1_encoder_path: Path
    stage1_steps: int
    stage2_steps: int
    stage1_seconds: float
    stage2_seconds: float
    split: TimeSplit
    model: FinancialLeWM


def stage1_loss(
    encoder: PatchTSTEncoder,
    view1: torch.Tensor,
    view2: torch.Tensor,
    lambda_reg: float,
) -> torch.Tensor:
    """``MSE(z1, z2) + lambda_reg * 0.5 * (sigreg(z1) + sigreg(z2))``.

    Both views receive gradients. There is no stop-gradient and no predictor.
    """

    z1 = encoder(view1)
    z2 = encoder(view2)
    invariance = F.mse_loss(z1, z2)
    regularizer = 0.5 * (sigreg(z1) + sigreg(z2))
    return invariance + float(lambda_reg) * regularizer


def _seed_torch(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _new_encoder(config: TrainConfig, device: torch.device, seed: int) -> PatchTSTEncoder:
    """Build the encoder after the same seed path ``train_model`` uses."""

    _seed_torch(seed, device)
    model = build_model(config).to(device)
    return model.encoder


def _batch_windows(
    scaled: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    return np.stack([scaled[int(start) : int(start) + seq_len] for start in starts]).astype(np.float32)


def _to_device(windows: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(windows, dtype=torch.float32, device=device)


def _diagnostic_vol_r2(
    encoder: PatchTSTEncoder,
    config: TrainConfig,
    scaled: np.ndarray,
    raw: np.ndarray,
    split: TimeSplit,
    device: torch.device,
) -> float:
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    model = build_model(config).to(device)
    model.encoder.load_state_dict(encoder.state_dict())
    model.target_encoder.load_state_dict(encoder.state_dict())
    model.eval()
    visible = split.test_start
    report = evaluate_gate1(
        model,
        scaled[:visible],
        raw[:visible],
        split.train_limit,
        config.seq_len,
        device,
        eval_start=split.val_start,
        eval_end=split.test_start,
    )
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    return float(report.vol_r2)


def _precompute_val_views(
    scaled: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    seed: int,
    batch_size: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fixed validation warps, seeded from the run seed only."""

    batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    generator = np.random.default_rng(seed)
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        if batch_starts.size < 2:
            continue
        windows = _batch_windows(scaled, batch_starts, seq_len)
        view1 = time_warp(windows, generator).astype(np.float32)
        view2 = time_warp(windows, generator).astype(np.float32)
        batches.append((batch_starts, view1, view2))
    if not batches:
        raise RuntimeError("no validation batches of size at least 2")
    return batches


def train_stage1(
    config: TrainConfig,
    scaled: np.ndarray,
    split: TimeSplit,
    device: torch.device,
    use_amp: bool,
    seed: int,
    raw: np.ndarray | None = None,
) -> tuple[PatchTSTEncoder, list[StageEpochLog], int, int]:
    """Pretrain the encoder. Checkpoint by lowest validation stage-1 loss."""

    encoder = _new_encoder(config, device, seed)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.lr)
    cast_dtype = amp_dtype(device) if use_amp else None
    scaler = torch.amp.GradScaler("cuda") if cast_dtype == torch.float16 else None
    train_starts = jepa_starts(0, split.train_limit, config.seq_len, config.pred_hop)
    val_starts = jepa_starts(split.val_start, split.test_start, config.seq_len, config.pred_hop)
    visible = split.test_start
    val_batches = _precompute_val_views(
        scaled[:visible], val_starts, config.seq_len, seed, config.batch_size
    )
    shuffle_rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    since_best = 0
    history: list[StageEpochLog] = []
    steps = 0
    for epoch in range(1, config.epochs + 1):
        encoder.train()
        order = shuffle_rng.permutation(train_starts)
        train_total = 0.0
        train_seen = 0
        batch_index = 0
        for offset in range(0, len(order), config.batch_size):
            batch_starts = order[offset : offset + config.batch_size]
            if batch_starts.size < 2:
                continue
            windows = _batch_windows(scaled[:visible], batch_starts, config.seq_len)
            warp_rng = np.random.default_rng([seed, epoch, batch_index])
            view1 = _to_device(time_warp(windows, warp_rng).astype(np.float32), device)
            view2 = _to_device(time_warp(windows, warp_rng).astype(np.float32), device)
            context = (
                torch.autocast(device_type="cuda", dtype=cast_dtype)
                if cast_dtype is not None
                else nullcontext()
            )
            optimizer.zero_grad(set_to_none=True)
            with context:
                loss = stage1_loss(encoder, view1, view2, config.lambda_reg)
            if not torch.isfinite(loss):
                raise RuntimeError("stage-1 loss became non-finite")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            train_total += float(loss.detach()) * int(batch_starts.size)
            train_seen += int(batch_starts.size)
            steps += 1
            batch_index += 1
        if train_seen == 0:
            raise RuntimeError("stage 1 saw no batches of size at least 2")
        encoder.eval()
        val_total = 0.0
        val_seen = 0
        with torch.no_grad():
            for batch_starts, view1_np, view2_np in val_batches:
                view1 = _to_device(view1_np, device)
                view2 = _to_device(view2_np, device)
                loss = stage1_loss(encoder, view1, view2, config.lambda_reg)
                val_total += float(loss.detach()) * int(batch_starts.size)
                val_seen += int(batch_starts.size)
        val_loss = val_total / val_seen
        if raw is None:
            val_vol_r2 = float("nan")
        else:
            val_vol_r2 = _diagnostic_vol_r2(encoder, config, scaled, raw, split, device)
        history.append(StageEpochLog(epoch, train_total / train_seen, val_loss, val_vol_r2))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            since_best = 0
            best_state = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}
        else:
            since_best += 1
            if since_best >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("stage 1 produced no validation epoch")
    encoder.load_state_dict(best_state)
    encoder.eval()
    return encoder, history, best_epoch, steps


def _freeze_encoder_pair(model: FinancialLeWM) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    for parameter in model.target_encoder.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    model.encoder.eval()
    model.target_encoder.eval()


def _stage2_epoch(
    model: FinancialLeWM,
    scaled: np.ndarray,
    starts: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    cast_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | None,
    optimizer: torch.optim.Optimizer | None,
    shuffle_rng: np.random.Generator | None,
    train: bool,
) -> tuple[float, int]:
    if train:
        model.predictor.train()
        order = shuffle_rng.permutation(starts) if shuffle_rng is not None else starts
    else:
        model.predictor.eval()
        order = starts
    model.encoder.eval()
    model.target_encoder.eval()
    total = 0.0
    seen = 0
    steps = 0
    for offset in range(0, len(order), config.batch_size):
        batch_starts = order[offset : offset + config.batch_size]
        if batch_starts.size < 2:
            continue
        current = _to_device(_batch_windows(scaled, batch_starts, config.seq_len), device)
        nxt = _to_device(
            np.stack(
                [
                    scaled[int(start) + config.pred_hop : int(start) + config.pred_hop + config.seq_len]
                    for start in batch_starts
                ]
            ).astype(np.float32),
            device,
        )
        context = (
            torch.autocast(device_type="cuda", dtype=cast_dtype)
            if cast_dtype is not None
            else nullcontext()
        )
        if train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            with context:
                loss, _parts = model.forward_loss(current, nxt)
            if not torch.isfinite(loss):
                raise RuntimeError("stage-2 loss became non-finite")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            steps += 1
        else:
            with torch.no_grad(), context:
                loss, _parts = model.forward_loss(current, nxt)
        total += float(loss.detach()) * int(batch_starts.size)
        seen += int(batch_starts.size)
    if seen == 0:
        raise RuntimeError("stage 2 saw no batches of size at least 2")
    return total / seen, steps


def train_stage2(
    config: TrainConfig,
    encoder: PatchTSTEncoder,
    scaled: np.ndarray,
    split: TimeSplit,
    device: torch.device,
    use_amp: bool,
    seed: int,
    raw: np.ndarray | None = None,
) -> tuple[FinancialLeWM, list[StageEpochLog], int, int]:
    """Train only the predictor on frozen encoder embeddings."""

    _seed_torch(seed, device)
    model = build_model(config).to(device)
    state = {key: value.detach().clone() for key, value in encoder.state_dict().items()}
    model.encoder.load_state_dict(state)
    model.target_encoder.load_state_dict(state)
    _freeze_encoder_pair(model)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=config.lr)
    cast_dtype = amp_dtype(device) if use_amp else None
    scaler = torch.amp.GradScaler("cuda") if cast_dtype == torch.float16 else None
    train_starts = jepa_starts(0, split.train_limit, config.seq_len, config.pred_hop)
    val_starts = jepa_starts(split.val_start, split.test_start, config.seq_len, config.pred_hop)
    visible = split.test_start
    shuffle_rng = np.random.default_rng(seed + 17)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    since_best = 0
    history: list[StageEpochLog] = []
    steps = 0
    for epoch in range(1, config.epochs + 1):
        train_loss, epoch_steps = _stage2_epoch(
            model,
            scaled[:visible],
            train_starts,
            config,
            device,
            cast_dtype,
            scaler,
            optimizer,
            shuffle_rng,
            train=True,
        )
        steps += epoch_steps
        val_loss, _ = _stage2_epoch(
            model,
            scaled[:visible],
            val_starts,
            config,
            device,
            cast_dtype,
            scaler,
            None,
            None,
            train=False,
        )
        if raw is None:
            val_vol_r2 = float("nan")
        else:
            val_vol_r2 = _diagnostic_vol_r2(model.encoder, config, scaled, raw, split, device)
        history.append(StageEpochLog(epoch, train_loss, val_loss, val_vol_r2))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            since_best = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= config.patience:
                break
        _freeze_encoder_pair(model)
    if best_state is None:
        raise RuntimeError("stage 2 produced no validation epoch")
    model.load_state_dict(best_state)
    _freeze_encoder_pair(model)
    model.eval()
    return model, history, best_epoch, steps


def _write_stage_history(path: Path, history: list[StageEpochLog]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "val_loss", "val_vol_r2"],
        )
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "epoch": row.epoch,
                    "train_loss": row.train_loss,
                    "val_loss": row.val_loss,
                    "val_vol_r2": row.val_vol_r2,
                }
            )


def run_frozen_training(
    config: TrainConfig,
    frame,
    out_dir: str | Path,
    device: torch.device,
    use_amp: bool,
) -> FrozenTrainResult:
    """Train variant B with the same split and features as ``run_training``."""

    split = make_time_split(
        len(frame),
        config.seq_len,
        config.pred_hop,
        train_frac=config.train_frac,
        val_frac=config.val_frac,
    )
    prepared = prepare_feature_matrix(frame, split.train_limit, config.vol_window)
    scaled = np.asarray(prepared["scaled"], dtype=np.float64)
    raw = np.asarray(prepared["raw"], dtype=np.float64)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    encoder, stage1_history, stage1_best, stage1_steps = train_stage1(
        config, scaled, split, device, use_amp, config.seed, raw=raw
    )
    stage1_seconds = time.perf_counter() - started
    stage1_encoder_path = directory / "stage1_encoder.pt"
    torch.save(
        {
            "encoder": {key: value.detach().cpu() for key, value in encoder.state_dict().items()},
            "best_epoch": stage1_best,
            "seed": config.seed,
        },
        stage1_encoder_path,
    )
    stage1_history_path = directory / "stage1_history.csv"
    _write_stage_history(stage1_history_path, stage1_history)

    started = time.perf_counter()
    model, stage2_history, stage2_best, stage2_steps = train_stage2(
        config, encoder, scaled, split, device, use_amp, config.seed, raw=raw
    )
    stage2_seconds = time.perf_counter() - started
    stage2_history_path = directory / "stage2_history.csv"
    _write_stage_history(stage2_history_path, stage2_history)

    if split.test_start < split.n_rows:
        report = evaluate_gate1(
            model,
            scaled,
            raw,
            split.train_limit,
            config.seq_len,
            device,
            eval_start=split.test_start,
            eval_end=split.n_rows,
        )
    else:
        report = evaluate_gate1(
            model,
            scaled[: split.test_start],
            raw[: split.test_start],
            split.train_limit,
            config.seq_len,
            device,
            eval_start=split.val_start,
            eval_end=split.test_start,
        )
    checkpoint_path = directory / "best.pt"
    save_checkpoint(checkpoint_path, model, config, prepared, report)
    return FrozenTrainResult(
        checkpoint_path=checkpoint_path,
        report=report,
        device=str(device),
        stage1_best_epoch=stage1_best,
        stage2_best_epoch=stage2_best,
        stage1_history=tuple(stage1_history),
        stage2_history=tuple(stage2_history),
        stage1_history_path=stage1_history_path,
        stage2_history_path=stage2_history_path,
        stage1_encoder_path=stage1_encoder_path,
        stage1_steps=stage1_steps,
        stage2_steps=stage2_steps,
        stage1_seconds=stage1_seconds,
        stage2_seconds=stage2_seconds,
        split=split,
        model=model,
    )
