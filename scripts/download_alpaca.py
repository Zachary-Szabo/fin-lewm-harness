"""Download Alpaca SIP equity bars into a parquet cache.

Example::

    python scripts/download_alpaca.py --symbol QQQ --timeframe 30Min --start 2022-01 --end 2024-12 --out data/alpaca
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lewm_harness.data.alpaca import download_alpaca_bars


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument(
        "--timeframe",
        default="30Min",
        choices=("30Min",),
        help="Only 30Min is supported (Alpaca 1Hour mixes pre-market)",
    )
    parser.add_argument("--start", required=True, help="YYYY-MM, inclusive")
    parser.add_argument("--end", required=True, help="YYYY-MM, inclusive")
    parser.add_argument("--out", default="data/alpaca")
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Allow months on or after 2025-01 (pre-registered holdout only)",
    )
    args = parser.parse_args(argv)
    paths = download_alpaca_bars(
        args.symbol,
        args.timeframe,
        args.start,
        args.end,
        args.out,
        allow_holdout=args.holdout,
    )
    print(f"wrote {len(paths)} monthly parquet file(s) under {args.out}/{args.symbol}")


if __name__ == "__main__":
    main()
