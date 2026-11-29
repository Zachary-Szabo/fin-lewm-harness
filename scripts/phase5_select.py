"""Select the Phase 5 holdout candidate from a finished QQQ dev run.

Pre-registered rule: among the four surprise-only comparisons, pick the
highest mean paired Sharpe delta. Proceed only if that row's CI lower bound
is strictly positive and N >= 8. No runner-up.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_CANDIDATES = (
    ("mean_reversion", "lewm_surprise - identity_surprise"),
    ("mean_reversion", "lewm_surprise - lewm_none"),
    ("momentum", "lewm_surprise - identity_surprise"),
    ("momentum", "lewm_surprise - lewm_none"),
)
_REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-out", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    dev_out = Path(args.dev_out)
    paired_path = dev_out / "overlay_ablation_paired.csv"
    if not paired_path.is_file():
        raise SystemExit(f"missing {paired_path}")
    paired = pd.read_csv(paired_path)
    rows = []
    for strategy, comparison in _CANDIDATES:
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
                "n_positive": int(row["n_positive"]),
                "n_negative": int(row["n_negative"]),
                "n_zero": int(row["n_zero"]),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    chosen = select_candidate(table)
    proceed = bool(chosen["n_windows"] >= 8 and chosen["ci_low"] > 0.0)
    prereg_commit = _prereg_commit()
    run_args_path = dev_out / "run_args.json"
    if not run_args_path.is_file():
        raise SystemExit(f"missing {run_args_path}")
    dev_args = json.loads(run_args_path.read_text())
    payload = {
        "strategy": chosen["strategy"],
        "comparison": chosen["comparison"],
        "delta_mean": chosen["delta_mean"],
        "ci_low": chosen["ci_low"],
        "ci_high": chosen["ci_high"],
        "n_windows": chosen["n_windows"],
        "proceed": proceed,
        "prereg_commit": prereg_commit,
        "dev_out": str(dev_out),
        "dev_args": dev_args,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    print(
        f"chosen={chosen['strategy']} / {chosen['comparison']} "
        f"mean={chosen['delta_mean']:.4f} ci=[{chosen['ci_low']:.4f}, {chosen['ci_high']:.4f}] "
        f"N={chosen['n_windows']}"
    )
    print("PROCEED" if proceed else "STOP")


def select_candidate(table: pd.DataFrame) -> dict:
    ordered = table.sort_values(
        by=["delta_mean", "ci_low", "strategy", "comparison"],
        ascending=[False, False, True, True],
        kind="mergesort",
    )
    return ordered.iloc[0].to_dict()


def _prereg_commit() -> str:
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "prereg/phase5_qqq.md"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise SystemExit("could not resolve prereg commit for prereg/phase5_qqq.md")
    return result.stdout.strip()


if __name__ == "__main__":
    main()
