"""Rolling monthly walk-forward of Identity, Kalman, HMM, and LeWM.

Example (Kaggle T4)::

    python scripts/run_walk_forward.py --data /kaggle/working/data/BTCUSDT/5m --device cuda --amp --epochs 20 --seeds 0 1 2 --train-months 6 --test-months 1 --step-months 1 --out /kaggle/working/walk_forward
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lewm_harness.data.binance import assert_single_symbol, load_aligned_pair, load_ohlcv_parquet
from lewm_harness.engine.holdout import (
    assert_dev_frame_has_no_holdout,
    assert_session_matches_frame,
    current_head,
    prepare_holdout_run,
    write_holdout_manifest,
)
from lewm_harness.engine.monthly_walk import PairSpec, run_monthly_walk_forward
from lewm_harness.engine.phase5 import git_dirty, git_head, resolve_prereg_commit
from lewm_harness.world_model.train import TrainConfig, resolve_device

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STRATEGY_CHOICES = ("mean_reversion", "momentum", "spread_reversion")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="OHLCV parquet file or directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--train-months", type=int, required=True)
    parser.add_argument("--test-months", type=int, required=True)
    parser.add_argument("--step-months", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reuse-checkpoints", action="store_true")
    parser.add_argument("--pred-hop", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--interval", default=None, help="Override the bar size, e.g. 5m")
    parser.add_argument("--pair", nargs=2, metavar=("SYMBOL_A", "SYMBOL_B"), default=None)
    parser.add_argument("--hedge-mode", choices=("train_ols", "expanding_ols", "rolling_ols"), default=None)
    parser.add_argument("--filter-on", choices=("spread", "a"), default=None)
    parser.add_argument("--z-enter", type=float, default=2.0)
    parser.add_argument("--z-exit", type=float, default=0.5)
    parser.add_argument("--overlay-ablation", action="store_true")
    parser.add_argument(
        "--overlay-sizing",
        choices=("every_bar", "at_entry"),
        default="every_bar",
        help="Refresh overlay multipliers every bar, or freeze them at entry",
    )
    parser.add_argument(
        "--session",
        choices=("crypto_24x7", "us_equity_rth"),
        default="crypto_24x7",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=_STRATEGY_CHOICES,
        default=None,
        help="Subset of single-asset strategies (default: all three)",
    )
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument(
        "--holdout-resume",
        action="store_true",
        help="Resume an interrupted holdout into the same --out (requires matching ledger)",
    )
    parser.add_argument("--selection", default=None, help="phase5_selection.json for --holdout")
    args = parser.parse_args(argv)
    if (args.seq_len - 4) % 4 != 0:
        parser.error("--seq-len must satisfy (seq_len - 4) % 4 == 0 for the default patch size")
    if args.holdout_resume and not args.holdout:
        parser.error("--holdout-resume requires --holdout")
    if args.holdout and not args.selection:
        parser.error("--holdout requires --selection")
    if args.holdout_resume:
        # Continue the same out dir; reuse checkpoints so partial windows survive.
        args.reuse_checkpoints = True
    if args.pair is None:
        if args.hedge_mode is not None or args.filter_on is not None:
            parser.error("--hedge-mode and --filter-on require --pair")
        assert_single_symbol(args.data)
        frame = load_ohlcv_parquet(args.data, interval=args.interval)
        pair = None
    else:
        if args.interval is None:
            parser.error("--pair requires --interval")
        if args.strategies is not None:
            parser.error("--strategies is not supported with --pair")
        frame = load_aligned_pair(args.data, args.pair[0], args.pair[1], args.interval)
        pair = PairSpec(
            symbol_a=args.pair[0],
            symbol_b=args.pair[1],
            hedge_mode=args.hedge_mode or "train_ols",
            filter_on=args.filter_on or "spread",
            z_enter=args.z_enter,
            z_exit=args.z_exit,
        )
    strategies = list(args.strategies) if args.strategies is not None else None
    cli_args = _cli_args_dict(args)
    cli_args.update(_git_meta(_REPO_ROOT))
    selection = None
    if args.holdout:
        frame, strategies, selection = prepare_holdout_run(
            frame=frame,
            selection_path=args.selection,
            out_dir=args.out,
            reuse_checkpoints=args.reuse_checkpoints,
            strategies=strategies,
            cli_args=cli_args,
            repo_root=_REPO_ROOT,
            train_months=args.train_months,
            test_months=args.test_months,
            step_months=args.step_months,
            holdout_resume=bool(args.holdout_resume),
        )
        cli_args["strategies"] = strategies
    else:
        assert_session_matches_frame(frame, args.session)
        assert_dev_frame_has_no_holdout(frame, args.session)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_args.json").write_text(json.dumps(cli_args, sort_keys=True, indent=2) + "\n")
    if args.holdout and selection is not None:
        write_holdout_manifest(
            out,
            selection_path=args.selection,
            selection=selection,
            cli_args=cli_args,
            frame=frame,
            head_commit=current_head(_REPO_ROOT),
            resume=bool(args.holdout_resume),
        )
    config = TrainConfig(
        epochs=args.epochs,
        seq_len=args.seq_len,
        pred_hop=args.pred_hop,
        patience=args.patience,
        amp=args.amp,
    )
    result = run_monthly_walk_forward(
        frame,
        args.out,
        config,
        seeds=args.seeds,
        train_months=args.train_months,
        test_months=args.test_months,
        step_months=args.step_months,
        device=resolve_device(args.device),
        use_amp=args.amp,
        fee_bps=args.fee_bps,
        interval=args.interval or frame.attrs.get("interval"),
        reuse_checkpoints=args.reuse_checkpoints,
        pair=pair,
        overlay_ablation=args.overlay_ablation,
        overlay_sizing=args.overlay_sizing,
        session=args.session,
        strategies=strategies,
    )
    print(result.summary_text, end="")
    print(f"windows={result.windows_path}")
    print(f"summary={result.summary_path}")


def _git_meta(repo_root: Path) -> dict:
    """Best-effort git fingerprint. Missing git must not break default crypto runs."""

    null = {"git_head": None, "git_dirty": None, "prereg_commit": None}
    try:
        meta = {
            "git_head": git_head(repo_root),
            "git_dirty": git_dirty(repo_root),
            "prereg_commit": None,
        }
        try:
            meta["prereg_commit"] = resolve_prereg_commit(repo_root)
        except SystemExit:
            meta["prereg_commit"] = None
        return meta
    except (SystemExit, OSError, subprocess.SubprocessError):
        return null


def _cli_args_dict(args: argparse.Namespace) -> dict:
    return {
        "data": args.data,
        "device": args.device,
        "amp": bool(args.amp),
        "epochs": int(args.epochs),
        "seeds": [int(seed) for seed in args.seeds],
        "train_months": int(args.train_months),
        "test_months": int(args.test_months),
        "step_months": int(args.step_months),
        "out": args.out,
        "reuse_checkpoints": bool(args.reuse_checkpoints),
        "pred_hop": int(args.pred_hop),
        "patience": int(args.patience),
        "seq_len": int(args.seq_len),
        "fee_bps": float(args.fee_bps),
        "interval": args.interval,
        "pair": list(args.pair) if args.pair is not None else None,
        "hedge_mode": args.hedge_mode,
        "filter_on": args.filter_on,
        "z_enter": float(args.z_enter),
        "z_exit": float(args.z_exit),
        "overlay_ablation": bool(args.overlay_ablation),
        "overlay_sizing": args.overlay_sizing,
        "session": args.session,
        "strategies": list(args.strategies) if args.strategies is not None else None,
        "holdout": bool(args.holdout),
        "holdout_resume": bool(getattr(args, "holdout_resume", False)),
        "selection": args.selection,
    }


if __name__ == "__main__":
    main()
