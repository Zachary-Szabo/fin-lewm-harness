"""Plot LeWM-minus-baseline Sharpe gaps from a walk-forward windows.csv.

Seeds are averaged inside each window, matching ``summary.txt``. The bar
chart is the per-window gap. The second chart is the cumulative sum of those
gaps, not an equity curve.

Run from the repository root::

    python scripts/plot_walk_forward.py --windows /path/to/windows.csv --out docs/figures

Requires matplotlib. Images are written only to ``--out``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_BASELINES = ("identity", "kalman", "hmm")
_COLORS = {"identity": "#0072B2", "kalman": "#E69F00", "hmm": "#009E73"}
_REQUIRED = {"window", "strategy", "filter", "sharpe"}


def window_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy, window, and baseline: LeWM Sharpe minus that baseline.

    Seeds are averaged inside the window before the subtraction.
    """

    if "overlay" in frame.columns:
        frame = frame[frame["overlay"].astype(str) == "full"]
    missing = _REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"windows.csv is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("windows.csv has no rows")
    if "lewm" not in set(frame["filter"]):
        raise ValueError("windows.csv has no lewm rows")
    records: list[dict[str, object]] = []
    for strategy, group in frame.groupby("strategy", sort=False):
        per_window = group.groupby(["window", "filter"], sort=True)["sharpe"].mean().unstack("filter")
        if "lewm" not in per_window.columns:
            continue
        per_window = per_window.sort_index()
        for baseline in _BASELINES:
            if baseline not in per_window.columns:
                continue
            delta = per_window["lewm"] - per_window[baseline]
            for window, value in delta.items():
                records.append(
                    {
                        "strategy": strategy,
                        "window": int(window),
                        "baseline": baseline,
                        "delta": float(value),
                    }
                )
    if not records:
        raise ValueError("no LeWM-minus-baseline rows could be formed")
    return pd.DataFrame(records)


def plot_walk_forward(frame: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Write one bar chart and one cumulative chart per strategy. Return the paths."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required: pip install matplotlib") from exc

    deltas = window_deltas(frame)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for strategy, group in deltas.groupby("strategy", sort=False):
        written.append(_bars(plt, strategy, group, out))
        written.append(_cumulative(plt, strategy, group, out))
    return written


def _bars(plt, strategy: str, group: pd.DataFrame, out: Path) -> Path:
    windows = sorted(group["window"].unique())
    baselines = [name for name in _BASELINES if name in set(group["baseline"])]
    x = np.arange(len(windows))
    width = 0.8 / max(len(baselines), 1)
    figure, axis = plt.subplots(figsize=(max(8.0, 0.35 * len(windows) + 3.0), 4.2))
    for index, baseline in enumerate(baselines):
        values = group.loc[group["baseline"] == baseline].set_index("window").loc[windows, "delta"]
        offset = (index - (len(baselines) - 1) / 2) * width
        axis.bar(x + offset, values.to_numpy(dtype=np.float64), width=width, label=baseline, color=_COLORS[baseline])
    axis.axhline(0.0, color="#444444", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([str(window) for window in windows], rotation=90 if len(windows) > 12 else 0)
    axis.set_xlabel("window")
    axis.set_ylabel("LeWM Sharpe minus baseline")
    axis.set_title(f"{strategy}: per-window Sharpe gap")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = out / f"{strategy}_window_deltas.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _cumulative(plt, strategy: str, group: pd.DataFrame, out: Path) -> Path:
    baselines = [name for name in _BASELINES if name in set(group["baseline"])]
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for baseline in baselines:
        series = group.loc[group["baseline"] == baseline].sort_values("window")
        running = np.cumsum(series["delta"].to_numpy(dtype=np.float64))
        axis.plot(
            series["window"].to_numpy(),
            running,
            label=baseline,
            color=_COLORS[baseline],
            linewidth=1.6,
            marker="o",
            markersize=3,
        )
    axis.axhline(0.0, color="#444444", linewidth=0.8)
    axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axis.set_xlabel("window")
    axis.set_ylabel("cumulative sum of Sharpe gaps")
    axis.set_title(f"{strategy}: cumulative LeWM minus baseline")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = out / f"{strategy}_cumulative_delta.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, help="windows.csv from run_walk_forward.py")
    parser.add_argument("--out", default="docs/figures", help="directory for the png files")
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.windows)
    for path in plot_walk_forward(frame, args.out):
        print(path)


if __name__ == "__main__":
    main()
