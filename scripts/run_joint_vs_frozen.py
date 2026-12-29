"""Compare joint (A) and frozen (B) encoders on the preregistered probes.

Synthetic smoke is allowed while Zach's prediction lines are blank. A real
data run refuses to start until those lines are filled in and the
preregistration file has no uncommitted changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
_REPO = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lewm_harness.world_model.direction_probes import ProbeReport, evaluate_probes
from lewm_harness.world_model.features import prepare_feature_matrix
from lewm_harness.world_model.frozen_train import run_frozen_training
from lewm_harness.world_model.jvf_compare import (
    WindowPredictions,
    evaluate_decision_rule,
    metric_bundle,
    paired_block_bootstrap,
)
from lewm_harness.world_model.jvf_guard import assert_allowed_frame, load_months
from lewm_harness.world_model.train import (
    TrainConfig,
    jepa_starts,
    load_checkpoint,
    make_time_split,
    resolve_device,
    run_training,
    synthetic_frame,
)

PREREG_PATH = _REPO / "prereg" / "joint_vs_frozen.md"
LOG_PATH = _REPO / "docs" / "joint_vs_frozen_log.md"
BLANK_PREDICTION_LINES = (
    "1. Direction AUC, frozen (B) minus joint (A): I expect ...",
    "2. Next-window return R², frozen (B) minus joint (A): I expect ...",
    "3. Vol R² and regime AUC, joint (A) minus frozen (B): I expect ...",
    "4. Will variant A reproduce Gate 1 (vol R² about 0.447, regime AUC about 0.859, best_epoch 1) for seed 0? ...",
    "5. What result would change my mind about the story? ...",
)
README_GATE1 = {"vol_r2": 0.447, "regime_auc": 0.859, "best_epoch": 1}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def git_output(args: list[str]) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def prereg_commit() -> str:
    return git_output(["log", "-1", "--format=%H", "--", "prereg/joint_vs_frozen.md"])


def prereg_is_dirty() -> bool:
    status = git_output(["status", "--porcelain", "--", "prereg/joint_vs_frozen.md"])
    return bool(status)


def predictions_are_blank(text: str) -> bool:
    lines = {line.strip() for line in text.splitlines()}
    return any(blank in lines for blank in BLANK_PREDICTION_LINES)


def require_filled_predictions() -> None:
    if not PREREG_PATH.is_file():
        raise SystemExit("prereg/joint_vs_frozen.md is missing")
    if prereg_is_dirty():
        raise SystemExit(
            "prereg/joint_vs_frozen.md has uncommitted changes; commit Zach's predictions before a real-data run"
        )
    text = PREREG_PATH.read_text()
    if predictions_are_blank(text):
        raise SystemExit(
            "Zach's predictions in prereg/joint_vs_frozen.md are still the blank template. "
            "Fill in lines 1-5 and commit that change before any real-data run. "
            "Synthetic smoke (--synthetic-smoke) is allowed without predictions."
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="monthly parquet directory")
    parser.add_argument("--start", default="2024-01")
    parser.add_argument("--end", default="2024-12")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--pred-hop", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--block-len", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.synthetic_smoke and not args.data:
        parser.error("pass --synthetic-smoke or --data")
    return args


def _optimizer_steps(n_starts: int, batch_size: int, epochs_run: int) -> int:
    if n_starts <= 0 or epochs_run <= 0:
        return 0
    full, rem = divmod(n_starts, batch_size)
    per_epoch = full + (1 if rem >= 2 else 0)
    return int(per_epoch * epochs_run)


def _predictions_from_report(report: ProbeReport) -> WindowPredictions:
    return WindowPredictions(
        vol_true=np.asarray(report.vol_true, dtype=np.float64),
        vol_pred=np.asarray(report.vol_pred, dtype=np.float64),
        regime_true=np.asarray(report.regime_true, dtype=np.int64),
        regime_score=np.asarray(report.regime_score, dtype=np.float64),
        return_true=np.asarray(report.return_true, dtype=np.float64),
        return_pred=np.asarray(report.return_pred, dtype=np.float64),
        direction_true=np.asarray(report.direction_true, dtype=np.int64),
        direction_score=np.asarray(report.direction_score, dtype=np.float64),
        direction_keep=np.asarray(report.direction_keep, dtype=bool),
    )


def _save_predictions(path: Path, report: ProbeReport) -> None:
    np.savez(
        path,
        test_starts=report.test_starts,
        vol_true=report.vol_true,
        vol_pred=report.vol_pred,
        vol_base_pred=report.vol_base_pred,
        regime_true=report.regime_true,
        regime_score=report.regime_score,
        regime_base_score=report.regime_base_score,
        return_true=report.return_true,
        return_pred=report.return_pred,
        return_base_pred=report.return_base_pred,
        direction_true=report.direction_true,
        direction_score=report.direction_score,
        direction_base_score=report.direction_base_score,
        direction_keep=report.direction_keep,
    )


def _load_predictions(path: Path) -> WindowPredictions:
    blob = np.load(path)
    return WindowPredictions(
        vol_true=blob["vol_true"],
        vol_pred=blob["vol_pred"],
        regime_true=blob["regime_true"],
        regime_score=blob["regime_score"],
        return_true=blob["return_true"],
        return_pred=blob["return_pred"],
        direction_true=blob["direction_true"],
        direction_score=blob["direction_score"],
        direction_keep=blob["direction_keep"].astype(bool),
    )


def _row_from_report(
    seed: int,
    variant: str,
    report: ProbeReport,
    extra: dict[str, float | int | str],
) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "seed": seed,
        "variant": variant,
        "vol_r2": report.vol_r2,
        "baseline_vol_r2": report.baseline_vol_r2,
        "regime_auc": report.regime_auc,
        "baseline_regime_auc": report.baseline_regime_auc,
        "direction_auc": report.direction_auc,
        "baseline_direction_auc": report.baseline_direction_auc,
        "return_r2": report.return_r2,
        "baseline_return_r2": report.baseline_return_r2,
        "n_train": report.n_train,
        "n_test": report.n_test,
        "n_direction_test": report.n_direction_test,
        "n_direction_dropped_test": report.n_direction_dropped_test,
    }
    row.update(extra)
    return row


def _append_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    write_header = not path.is_file()
    fieldnames = list(rows[0].keys())
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _finished_seeds(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    finished: set[int] = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        counts: dict[int, set[str]] = {}
        for row in reader:
            seed = int(row["seed"])
            counts.setdefault(seed, set()).add(row["variant"])
        for seed, variants in counts.items():
            if {"A", "B", "A-last"} <= variants:
                finished.add(seed)
    return finished


def _probe_model(model, scaled, raw, split, seq_len, device) -> ProbeReport:
    return evaluate_probes(
        model,
        scaled,
        raw,
        split.train_limit,
        seq_len,
        device,
        split.test_start,
        split.n_rows,
    )


def _write_summary(
    out_dir: Path,
    per_seed_rows: list[dict[str, str]],
    contrasts,
    contrasts_last,
    decision,
    sanity: str,
    args: argparse.Namespace,
) -> None:
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as handle:
        if per_seed_rows:
            writer = csv.DictWriter(handle, fieldnames=list(per_seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_seed_rows)
    contrasts_csv = out_dir / "contrasts.csv"
    with contrasts_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "contrast",
                "which",
                "mean",
                "ci_low",
                "ci_high",
                "n_agree_positive",
                "n_seeds",
                "per_seed",
            ],
        )
        writer.writeheader()
        for which, block in (("best", contrasts), ("A-last", contrasts_last)):
            for result in block.values():
                writer.writerow(
                    {
                        "contrast": result.name,
                        "which": which,
                        "mean": result.mean,
                        "ci_low": result.ci_low,
                        "ci_high": result.ci_high,
                        "n_agree_positive": result.n_agree_positive,
                        "n_seeds": result.n_seeds,
                        "per_seed": " ".join(f"{value:.6f}" for value in result.per_seed),
                    }
                )
    lines = [
        "Joint vs frozen encoder",
        f"synthetic_smoke={args.synthetic_smoke}",
        f"seeds={' '.join(str(seed) for seed in args.seeds)}",
        f"bootstrap_draws={args.bootstrap_draws} block_len={args.block_len} bootstrap_seed=12345",
        sanity,
        f"decision={decision['outcome']}",
        f"reason={decision['reason']}",
        "The CI covers test-window sampling for these trained models. It does not cover training-seed variation beyond the seeds that were run.",
        "Results can be consistent with or not consistent with the paper. They cannot prove the paper's causal claim.",
        "",
        "Primary contrasts (A best checkpoint):",
    ]
    for result in contrasts.values():
        lines.append(
            f"{result.name}: mean={result.mean:.6f} ci=[{result.ci_low:.6f}, {result.ci_high:.6f}] "
            f"sign_agree={result.n_agree_positive}/{result.n_seeds} per_seed={list(result.per_seed)}"
        )
    lines.append("")
    lines.append("Diagnostic contrasts (A-last):")
    for result in contrasts_last.values():
        lines.append(
            f"{result.name}: mean={result.mean:.6f} ci=[{result.ci_low:.6f}, {result.ci_high:.6f}] "
            f"sign_agree={result.n_agree_positive}/{result.n_seeds} per_seed={list(result.per_seed)}"
        )
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")


def _append_log(out_dir: Path, text: str) -> None:
    block = "\n## Run results\n\n" + text.strip() + "\n"
    try:
        if LOG_PATH.is_file() and LOG_PATH.parent.is_dir():
            with LOG_PATH.open("a") as handle:
                handle.write(block)
            return
    except OSError:
        pass
    (out_dir / "log_append.md").write_text(block)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.synthetic_smoke:
        require_filled_predictions()
    prereg_hash = file_sha256(PREREG_PATH) if PREREG_PATH.is_file() else ""
    prereg_rev = prereg_commit()
    git_head = git_output(["rev-parse", "HEAD"])
    run_args = {
        "flags": vars(args),
        "git_head": git_head,
        "prereg_commit": prereg_rev,
        "prereg_sha256": prereg_hash,
    }
    (out_dir / "run_args.json").write_text(json.dumps(run_args, indent=2, default=str) + "\n")

    if args.synthetic_smoke:
        frame = synthetic_frame(args.n_steps, 0)
    else:
        frame = load_months(args.data, args.start, args.end)
        assert_allowed_frame(frame, args.start, args.end)

    device = resolve_device(args.device)
    split = make_time_split(len(frame), 16, args.pred_hop, train_frac=0.7, val_frac=0.1)
    prepared = prepare_feature_matrix(frame, split.train_limit, 8)
    scaled = np.asarray(prepared["scaled"], dtype=np.float64)
    raw = np.asarray(prepared["raw"], dtype=np.float64)
    n_train_starts = len(jepa_starts(0, split.train_limit, 16, args.pred_hop))

    per_seed_path = out_dir / "per_seed.csv"
    if not args.resume and per_seed_path.is_file():
        per_seed_path.unlink()
    finished = _finished_seeds(per_seed_path) if args.resume else set()
    sanity = "seed 0 Gate 1 sanity: not run"
    for seed in args.seeds:
        pred_a = out_dir / f"pred_A_seed{seed}.npz"
        pred_b = out_dir / f"pred_B_seed{seed}.npz"
        pred_last = out_dir / f"pred_Alast_seed{seed}.npz"
        if args.resume and seed in finished and pred_a.is_file() and pred_b.is_file() and pred_last.is_file():
            print(f"resume: skipping finished seed {seed}")
            continue
        config = TrainConfig(
            epochs=args.epochs,
            patience=args.patience,
            pred_hop=args.pred_hop,
            seed=seed,
            n_steps=args.n_steps,
            amp=args.amp,
        )
        a_dir = out_dir / f"A_seed{seed}"
        b_dir = out_dir / f"B_seed{seed}"
        started = time.perf_counter()
        result_a = run_training(config, frame, a_dir, device, use_amp=args.amp)
        a_seconds = time.perf_counter() - started
        result_b = run_frozen_training(config, frame, b_dir, device, use_amp=args.amp)
        report_a = _probe_model(result_a_model(result_a, device), scaled, raw, split, config.seq_len, device)
        report_b = _probe_model(result_b.model, scaled, raw, split, config.seq_len, device)
        last_model, _blob = load_checkpoint(result_a.last_checkpoint_path, device=device)
        report_last = _probe_model(last_model, scaled, raw, split, config.seq_len, device)
        _save_predictions(pred_a, report_a)
        _save_predictions(pred_b, report_b)
        _save_predictions(pred_last, report_last)
        a_steps = _optimizer_steps(n_train_starts, config.batch_size, len(result_a.history))
        rows = [
            _row_from_report(
                seed,
                "A",
                report_a,
                {
                    "best_epoch": result_a.best_epoch,
                    "epochs_run": len(result_a.history),
                    "optimizer_steps": a_steps,
                    "wall_seconds": a_seconds,
                    "stage1_best_epoch": "",
                    "stage2_best_epoch": "",
                    "stage1_steps": "",
                    "stage2_steps": "",
                    "stage1_seconds": "",
                    "stage2_seconds": "",
                },
            ),
            _row_from_report(
                seed,
                "B",
                report_b,
                {
                    "best_epoch": result_b.stage2_best_epoch,
                    "epochs_run": len(result_b.stage1_history) + len(result_b.stage2_history),
                    "optimizer_steps": result_b.stage1_steps + result_b.stage2_steps,
                    "wall_seconds": result_b.stage1_seconds + result_b.stage2_seconds,
                    "stage1_best_epoch": result_b.stage1_best_epoch,
                    "stage2_best_epoch": result_b.stage2_best_epoch,
                    "stage1_steps": result_b.stage1_steps,
                    "stage2_steps": result_b.stage2_steps,
                    "stage1_seconds": result_b.stage1_seconds,
                    "stage2_seconds": result_b.stage2_seconds,
                },
            ),
            _row_from_report(
                seed,
                "A-last",
                report_last,
                {
                    "best_epoch": len(result_a.history),
                    "epochs_run": len(result_a.history),
                    "optimizer_steps": a_steps,
                    "wall_seconds": a_seconds,
                    "stage1_best_epoch": "",
                    "stage2_best_epoch": "",
                    "stage1_steps": "",
                    "stage2_steps": "",
                    "stage1_seconds": "",
                    "stage2_seconds": "",
                },
            ),
        ]
        _append_csv(per_seed_path, rows)
        if seed == 0:
            sanity = (
                "seed 0 Gate 1 sanity: "
                f"A vol_r2={report_a.vol_r2:.4f} (README {README_GATE1['vol_r2']}) "
                f"regime_auc={report_a.regime_auc:.4f} (README {README_GATE1['regime_auc']}) "
                f"best_epoch={result_a.best_epoch} (README {README_GATE1['best_epoch']})"
            )
            print(sanity)
        print(
            f"seed={seed} A vol_r2={report_a.vol_r2:.4f} dir_auc={report_a.direction_auc:.4f} "
            f"B vol_r2={report_b.vol_r2:.4f} dir_auc={report_b.direction_auc:.4f}"
        )

    per_seed_rows: list[dict[str, str]] = []
    with per_seed_path.open(newline="") as handle:
        per_seed_rows = list(csv.DictReader(handle))
    variant_a = []
    variant_b = []
    variant_last = []
    direction_aucs: list[float] = []
    for seed in args.seeds:
        pred_a = _load_predictions(out_dir / f"pred_A_seed{seed}.npz")
        pred_b = _load_predictions(out_dir / f"pred_B_seed{seed}.npz")
        pred_last = _load_predictions(out_dir / f"pred_Alast_seed{seed}.npz")
        variant_a.append(pred_a)
        variant_b.append(pred_b)
        variant_last.append(pred_last)
        direction_aucs.append(metric_bundle(pred_a)["direction_auc"])
        direction_aucs.append(metric_bundle(pred_b)["direction_auc"])
    contrasts = paired_block_bootstrap(
        variant_a, variant_b, draws=args.bootstrap_draws, block_len=args.block_len
    )
    contrasts_last = paired_block_bootstrap(
        variant_last, variant_b, draws=args.bootstrap_draws, block_len=args.block_len
    )
    decision = evaluate_decision_rule(contrasts, direction_aucs)
    _write_summary(out_dir, per_seed_rows, contrasts, contrasts_last, decision, sanity, args)
    log_text = (
        f"out={out_dir}\n"
        f"synthetic_smoke={args.synthetic_smoke}\n"
        f"{sanity}\n"
        f"decision={decision['outcome']}\n"
        f"reason={decision['reason']}\n"
    )
    _append_log(out_dir, log_text)
    print((out_dir / "summary.txt").read_text())


def result_a_model(result, device):
    model, _blob = load_checkpoint(result.checkpoint_path, device=device)
    return model


if __name__ == "__main__":
    main()
