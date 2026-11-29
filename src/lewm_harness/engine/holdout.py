"""Pre-registered equity holdout guards for Phase 5."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from lewm_harness.data.alpaca import EQUITY_HOLDOUT_START

HOLDOUT_MS = int(pd.Timestamp(f"{EQUITY_HOLDOUT_START}-01", tz="UTC").value // 1_000_000)


def assert_dev_frame_has_no_holdout(frame: pd.DataFrame, session: str) -> None:
    """Refuse a us_equity_rth dev run that already contains 2025+ bars."""

    if session != "us_equity_rth":
        return
    stamps = frame["ts"].to_numpy(dtype="int64")
    if stamps.size and int(stamps.max()) >= HOLDOUT_MS:
        raise SystemExit(
            "dev us_equity_rth frames must end before 2025-01-01; "
            "2025 is the pre-registered holdout (use --holdout with --selection)"
        )


def load_selection(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise SystemExit(f"selection file must be a JSON object: {path}")
    return payload


def prepare_holdout_run(
    *,
    frame: pd.DataFrame,
    selection_path: str | Path,
    out_dir: str | Path,
    reuse_checkpoints: bool,
    strategies: list[str] | None,
    cli_args: dict[str, Any],
    repo_root: Path,
    train_months: int,
    test_months: int,
    step_months: int,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Validate holdout mode and return the sliced frame, strategies, and selection."""

    if reuse_checkpoints:
        raise SystemExit("--reuse-checkpoints is refused in holdout mode")
    out = Path(out_dir)
    if (out / "windows.csv").exists():
        raise SystemExit(f"holdout out dir already has windows.csv: {out / 'windows.csv'}")
    selection = load_selection(selection_path)
    if not selection.get("proceed"):
        raise SystemExit("selection.proceed is false; holdout is refused")
    chosen = selection.get("strategy")
    if not isinstance(chosen, str) or not chosen:
        raise SystemExit("selection.strategy is missing")
    if strategies is None:
        strategies = [chosen]
    elif list(strategies) != [chosen]:
        raise SystemExit(
            f"--strategies must equal [{chosen!r}] from the selection file; got {strategies!r}"
        )
    _assert_clean_tree_since_prereg(repo_root, str(selection["prereg_commit"]))
    _assert_cli_matches_dev_args(cli_args, selection.get("dev_args") or {})
    if test_months != 1 or step_months != 1:
        raise SystemExit("holdout requires --test-months 1 --step-months 1")
    sliced = slice_holdout_frame(frame, train_months=train_months)
    _assert_holdout_test_months(sliced, train_months=train_months)
    return sliced, strategies, selection


def slice_holdout_frame(frame: pd.DataFrame, *, train_months: int) -> pd.DataFrame:
    """Keep months [2025-01 − train_months, 2025-12]."""

    start_month = _shift_month(EQUITY_HOLDOUT_START, -train_months)
    start_ms = int(pd.Timestamp(f"{start_month}-01", tz="UTC").value // 1_000_000)
    end_ms = int(pd.Timestamp("2026-01-01", tz="UTC").value // 1_000_000)
    stamps = frame["ts"].to_numpy(dtype="int64")
    mask = (stamps >= start_ms) & (stamps < end_ms)
    sliced = frame.loc[mask].reset_index(drop=True)
    if sliced.empty:
        raise SystemExit("holdout slice is empty; download 2024-07..2025-12 before running")
    return sliced


def _assert_holdout_test_months(frame: pd.DataFrame, *, train_months: int) -> None:
    stamps = pd.to_datetime(frame["ts"].to_numpy(dtype="int64"), unit="ms", utc=True)
    months = list(dict.fromkeys(stamps.tz_convert("UTC").tz_localize(None).to_period("M").astype(str)))
    expected_train = [_shift_month(EQUITY_HOLDOUT_START, -train_months + offset) for offset in range(train_months)]
    expected_test = [f"2025-{month:02d}" for month in range(1, 13)]
    expected = expected_train + expected_test
    if months != expected:
        raise SystemExit(
            "holdout frame months must be "
            f"{expected[0]}..2025-12 with train={train_months}; got {months[0]}..{months[-1]} ({len(months)} months)"
        )


def write_holdout_manifest(
    out_dir: str | Path,
    *,
    selection_path: str | Path,
    selection: dict[str, Any],
    cli_args: dict[str, Any],
    frame: pd.DataFrame,
    head_commit: str,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selection_bytes = Path(selection_path).read_bytes()
    payload = {
        "prereg_commit": selection.get("prereg_commit"),
        "head": head_commit,
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "selection_path": str(selection_path),
        "flags": cli_args,
        "data_fingerprint": _frame_fingerprint(frame),
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path = out / "holdout_manifest.json"
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    return path


def _assert_clean_tree_since_prereg(repo_root: Path, prereg_commit: str) -> None:
    porcelain = _git(repo_root, "status", "--porcelain")
    if porcelain.stdout.strip():
        raise SystemExit("holdout requires a clean git tree (git status --porcelain must be empty)")
    diff = _git(
        repo_root,
        "diff",
        "--quiet",
        prereg_commit,
        "HEAD",
        "--",
        "src",
        "scripts",
        "prereg",
        check=False,
    )
    if diff.returncode != 0:
        raise SystemExit(
            f"src/, scripts/, or prereg/ changed since pre-registration commit {prereg_commit}"
        )


def _assert_cli_matches_dev_args(cli_args: dict[str, Any], dev_args: dict[str, Any]) -> None:
    ignore = {
        "holdout",
        "selection",
        "out",
        "data",
        "reuse_checkpoints",
        "strategies",
        "fee_bps",  # holdout may still require exact fee from selection; use stored
    }
    # Fee and all scoring flags must match; out/data/holdout/selection differ by design.
    required = {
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
    }
    for key in required:
        if key not in dev_args:
            raise SystemExit(f"selection.dev_args is missing {key!r}")
        left = cli_args.get(key)
        right = dev_args.get(key)
        if key == "seeds":
            left = list(left) if left is not None else left
            right = list(right) if right is not None else right
        if left != right:
            raise SystemExit(f"holdout flag {key}={left!r} does not match dev_args {right!r}")


def current_head(repo_root: Path) -> str:
    return _git(repo_root, "rev-parse", "HEAD").stdout.strip()


def _git(repo_root: Path, *args: str, check: bool = True):
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result


def _shift_month(label: str, delta: int) -> str:
    stamp = pd.Period(label, freq="M") + delta
    return f"{stamp.year:04d}-{stamp.month:02d}"


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for column in ("ts", "open", "high", "low", "close", "volume", "ret"):
        if column not in frame.columns:
            continue
        values = frame[column].to_numpy()
        digest.update(column.encode())
        digest.update(values.tobytes())
    return digest.hexdigest()
