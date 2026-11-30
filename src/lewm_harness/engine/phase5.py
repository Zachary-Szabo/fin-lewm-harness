"""Phase 5 selection rule and pre-registration constants.

The selection file is a pointer. Holdout re-derives the choice from
``overlay_ablation_paired.csv`` and ``run_args.json`` under ``dev_out``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

CANDIDATES = (
    ("mean_reversion", "lewm_surprise - identity_surprise"),
    ("mean_reversion", "lewm_surprise - lewm_none"),
    ("momentum", "lewm_surprise - identity_surprise"),
    ("momentum", "lewm_surprise - lewm_none"),
)

# Exact flags required for a Phase 5 QQQ pre-registration-compliant dev run.
PREREG = {
    "session": "us_equity_rth",
    "interval": "30m",
    "strategies": ["mean_reversion", "momentum"],
    "overlay_ablation": True,
    "overlay_sizing": "at_entry",
    "fee_bps": 1.0,
    "train_months": 6,
    "test_months": 1,
    "step_months": 1,
    "seeds": [0, 1, 2],
    "epochs": 10,
    "patience": 3,
    "seq_len": 16,
    "pred_hop": 1,
}

PREREG_N_WINDOWS = 30
PREREG_PATH = "prereg/phase5_qqq.md"


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_candidate(table: pd.DataFrame) -> dict[str, Any]:
    """Argmax mean delta; ties by ci_low then (strategy, comparison). No runner-up."""

    ordered = table.sort_values(
        by=["delta_mean", "ci_low", "strategy", "comparison"],
        ascending=[False, False, True, True],
        kind="mergesort",
    )
    return ordered.iloc[0].to_dict()


def decide_proceed(chosen: dict[str, Any]) -> bool:
    """Proceed only when the chosen row has N == 30 and ci_low > 0."""

    try:
        n_windows = int(chosen["n_windows"])
        ci_low = float(chosen["ci_low"])
    except (KeyError, TypeError, ValueError):
        return False
    return n_windows == PREREG_N_WINDOWS and ci_low > 0.0


def candidate_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, comparison in CANDIDATES:
        match = paired[
            (paired["strategy"].astype(str) == strategy)
            & (paired["comparison"].astype(str) == comparison)
        ]
        if match.empty:
            raise SystemExit(f"missing candidate row {strategy} / {comparison}")
        row = match.iloc[0]
        rows.append(
            {
                "strategy": strategy,
                "comparison": comparison,
                "delta_mean": float(row["delta_mean"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "n_windows": int(row["n_windows"]),
                "n_positive": int(row.get("n_positive", 0)),
                "n_negative": int(row.get("n_negative", 0)),
                "n_zero": int(row.get("n_zero", 0)),
            }
        )
    return pd.DataFrame(rows)


def assert_prereg_dev_args(dev_args: dict[str, Any]) -> None:
    """Refuse a selection on a fee-0 / every_bar / wrong-clock / etc. run."""

    for key, expected in PREREG.items():
        if key not in dev_args:
            raise SystemExit(f"STOP: run_args.json missing {key!r} (pre-registration)")
        left = dev_args[key]
        right = expected
        if key in ("strategies", "seeds"):
            left = list(left) if left is not None else left
            right = list(right)
        if key == "fee_bps":
            if float(left) != float(right):
                raise SystemExit(
                    f"STOP: run_args.{key}={left!r} does not match pre-registration {right!r}"
                )
            continue
        if left != right:
            raise SystemExit(
                f"STOP: run_args.{key}={left!r} does not match pre-registration {right!r}"
            )


def resolve_prereg_commit(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", PREREG_PATH],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise SystemExit(f"could not resolve prereg commit for {PREREG_PATH}")
    return result.stdout.strip()


def git_head(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit("git rev-parse HEAD failed")
    return result.stdout.strip()


def git_dirty(repo_root: Path) -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit("git status --porcelain failed")
    return bool(result.stdout.strip())


def build_selection(dev_out: str | Path, *, repo_root: Path) -> dict[str, Any]:
    """Re-derive the Phase 5 selection from a finished 1 bp QQQ dev run."""

    root = Path(dev_out)
    paired_path = root / "overlay_ablation_paired.csv"
    run_args_path = root / "run_args.json"
    if not paired_path.is_file():
        raise SystemExit(f"missing {paired_path}")
    if not run_args_path.is_file():
        raise SystemExit(f"missing {run_args_path}")
    dev_args = json.loads(run_args_path.read_text())
    assert_prereg_dev_args(dev_args)
    if not dev_args.get("prereg_commit"):
        raise SystemExit(
            "STOP: run_args.prereg_commit is missing; re-run the dev walk after pre-registration"
        )
    current = resolve_prereg_commit(repo_root)
    if str(dev_args["prereg_commit"]) != current:
        raise SystemExit(
            "STOP: pre-registration was edited after the dev run "
            f"(run_args.prereg_commit={dev_args['prereg_commit']}, git={current})"
        )
    if bool(dev_args.get("git_dirty")):
        raise SystemExit(
            "STOP: dev run_args.git_dirty is true; holdout requires a clean dev commit"
        )
    table = candidate_table(pd.read_csv(paired_path))
    chosen = select_candidate(table)
    proceed = decide_proceed(chosen)
    if int(chosen["n_windows"]) != PREREG_N_WINDOWS:
        # Still write selection with proceed=false, but surface the reason on STOP.
        pass
    return {
        "strategy": chosen["strategy"],
        "comparison": chosen["comparison"],
        "delta_mean": float(chosen["delta_mean"]),
        "ci_low": float(chosen["ci_low"]),
        "ci_high": float(chosen["ci_high"]),
        "n_windows": int(chosen["n_windows"]),
        "proceed": proceed,
        "prereg_commit": current,
        "dev_out": str(root),
        "dev_args": dev_args,
        "paired_sha256": file_sha256(paired_path),
        "run_args_sha256": file_sha256(run_args_path),
        "candidates": table,
    }


def recompute_from_dev_out(dev_out: str | Path) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Recompute chosen row and proceed from files on disk (holdout trust root)."""

    root = Path(dev_out)
    paired_path = root / "overlay_ablation_paired.csv"
    run_args_path = root / "run_args.json"
    table = candidate_table(pd.read_csv(paired_path))
    chosen = select_candidate(table)
    proceed = decide_proceed(chosen)
    dev_args = json.loads(run_args_path.read_text())
    return chosen, dev_args, proceed
