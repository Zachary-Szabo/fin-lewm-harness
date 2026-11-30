"""Pre-registered equity holdout guards for Phase 5.

The selection JSON is a pointer. Every decision is re-derived from the
dev outputs and from git; a hand-edited selection file cannot bypass the gate.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from lewm_harness.data.alpaca import EQUITY_HOLDOUT_START
from lewm_harness.engine.phase5 import (
    file_sha256,
    recompute_from_dev_out,
    resolve_prereg_commit,
)

HOLDOUT_MS = int(pd.Timestamp(f"{EQUITY_HOLDOUT_START}-01", tz="UTC").value // 1_000_000)
HOLDOUT_LEDGER = "HOLDOUT_STARTED.json"


def assert_session_matches_frame(frame: pd.DataFrame, session: str) -> None:
    """Refuse when parquet SOURCE.json says equity RTH but --session differs."""

    attrs_session = frame.attrs.get("session")
    if attrs_session == "us_equity_rth" and session != "us_equity_rth":
        raise SystemExit(
            f"--session must be us_equity_rth for this data (attrs.session={attrs_session!r})"
        )


def assert_dev_frame_has_no_holdout(frame: pd.DataFrame, session: str) -> None:
    """Refuse a peek at 2025 bars on Alpaca/equity frames (any --session)."""

    is_alpaca = frame.attrs.get("source") == "alpaca"
    is_equity = session == "us_equity_rth" or frame.attrs.get("session") == "us_equity_rth"
    if not (is_alpaca or is_equity):
        return
    stamps = frame["ts"].to_numpy(dtype="int64")
    if stamps.size and int(stamps.max()) >= HOLDOUT_MS:
        raise SystemExit(
            "dev frames must end before 2025-01-01; "
            "2025 is the pre-registered holdout (use --holdout with --selection)"
        )


def load_selection(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise SystemExit(f"selection file must be a JSON object: {path}")
    return payload


def read_source_meta(data_path: str | Path) -> dict[str, Any]:
    root = Path(data_path)
    if root.is_file():
        root = root.parent
    path = root / "SOURCE.json"
    if not path.is_file():
        raise SystemExit(f"missing SOURCE.json under {root}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise SystemExit(f"SOURCE.json must be an object: {path}")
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
    if "dev_out" not in selection:
        raise SystemExit("selection.dev_out is missing")
    dev_out = Path(selection["dev_out"])
    ledger = dev_out / HOLDOUT_LEDGER
    if ledger.is_file():
        raise SystemExit(
            f"holdout already started ({ledger}); delete HOLDOUT_STARTED.json by hand to retry "
            "(that deletion is a visible trace)"
        )
    paired_path = dev_out / "overlay_ablation_paired.csv"
    run_args_path = dev_out / "run_args.json"
    if not paired_path.is_file() or not run_args_path.is_file():
        raise SystemExit(f"dev_out is missing paired CSV or run_args.json: {dev_out}")
    if selection.get("paired_sha256") != file_sha256(paired_path):
        raise SystemExit("selection.paired_sha256 does not match overlay_ablation_paired.csv")
    if selection.get("run_args_sha256") != file_sha256(run_args_path):
        raise SystemExit("selection.run_args_sha256 does not match run_args.json")
    chosen, dev_args, proceed = recompute_from_dev_out(dev_out)
    if selection.get("dev_args") != dev_args:
        raise SystemExit("selection.dev_args does not match dev_out/run_args.json")
    if selection.get("strategy") != chosen["strategy"] or selection.get("comparison") != chosen["comparison"]:
        raise SystemExit("selection strategy/comparison does not match re-derived choice")
    if bool(selection.get("proceed")) != bool(proceed):
        raise SystemExit("selection.proceed does not match re-derived proceed")
    if not proceed:
        raise SystemExit("re-derived proceed is false; holdout is refused")
    prereg = resolve_prereg_commit(repo_root)
    if selection.get("prereg_commit") != prereg:
        raise SystemExit(
            f"selection.prereg_commit={selection.get('prereg_commit')!r} != git {prereg!r}"
        )
    if dev_args.get("prereg_commit") != prereg:
        raise SystemExit(
            f"dev run_args.prereg_commit={dev_args.get('prereg_commit')!r} != git {prereg!r}"
        )
    _assert_clean_tree_since_prereg(repo_root, prereg)
    _assert_cli_matches_dev_args(cli_args, dev_args)
    _assert_holdout_data_identity(cli_args.get("data"), dev_args)
    chosen_strategy = str(chosen["strategy"])
    if strategies is None:
        strategies = [chosen_strategy]
    elif list(strategies) != [chosen_strategy]:
        raise SystemExit(
            f"--strategies must equal [{chosen_strategy!r}] from the re-derived selection; got {strategies!r}"
        )
    if test_months != 1 or step_months != 1:
        raise SystemExit("holdout requires --test-months 1 --step-months 1")
    sliced = slice_holdout_frame(frame, train_months=train_months)
    _assert_holdout_test_months(sliced, train_months=train_months)
    selection = dict(selection)
    selection["strategy"] = chosen_strategy
    selection["comparison"] = chosen["comparison"]
    selection["proceed"] = True
    selection["prereg_commit"] = prereg
    selection["dev_args"] = dev_args
    _write_holdout_ledger(
        ledger,
        selection_path=selection_path,
        out_dir=out,
    )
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


def _write_holdout_ledger(ledger: Path, *, selection_path: str | Path, out_dir: Path) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection_sha256": file_sha256(selection_path),
        "out_dir": str(out_dir),
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    ledger.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")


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
    # Fee and all scoring flags must match; out / data / holdout / selection differ by design.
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
            raise SystemExit(f"dev_args is missing {key!r}")
        left = cli_args.get(key)
        right = dev_args.get(key)
        if key == "seeds":
            left = list(left) if left is not None else left
            right = list(right) if right is not None else right
        if left != right:
            raise SystemExit(f"holdout flag {key}={left!r} does not match dev_args {right!r}")


def _assert_holdout_data_identity(cli_data: Any, dev_args: dict[str, Any]) -> None:
    if not cli_data:
        raise SystemExit("holdout --data is missing")
    if "data" not in dev_args:
        raise SystemExit("dev_args.data is missing")
    holdout_meta = read_source_meta(cli_data)
    dev_meta = read_source_meta(dev_args["data"])
    if holdout_meta.get("source") != "alpaca" or dev_meta.get("source") != "alpaca":
        raise SystemExit("holdout and dev data must both be Alpaca SOURCE.json caches")
    if holdout_meta.get("symbol") != dev_meta.get("symbol"):
        raise SystemExit(
            f"holdout symbol {holdout_meta.get('symbol')!r} != dev symbol {dev_meta.get('symbol')!r}"
        )
    holdout_root = Path(cli_data).resolve()
    dev_root = Path(dev_args["data"]).resolve()
    if holdout_root == dev_root:
        return
    # Dividend as-of fix: cell 4 re-downloads into a separate holdout root.
    if holdout_meta.get("session") != "us_equity_rth":
        raise SystemExit("holdout SOURCE.json session must be us_equity_rth")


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
