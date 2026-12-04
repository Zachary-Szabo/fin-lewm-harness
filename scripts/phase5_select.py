"""Select the Phase 5 holdout candidate from a finished QQQ dev run.

Thin CLI around ``lewm_harness.engine.phase5``. The selection file is a
pointer; holdout re-derives the choice from the paired CSV and run_args.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lewm_harness.engine.phase5 import build_selection

_REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-out", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    payload = build_selection(args.dev_out, repo_root=_REPO_ROOT)
    table = payload.pop("candidates")
    print(table.to_string(index=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    print(
        f"chosen={payload['strategy']} / {payload['comparison']} "
        f"mean={payload['delta_mean']:.4f} ci=[{payload['ci_low']:.4f}, {payload['ci_high']:.4f}] "
        f"N={payload['n_windows']}"
    )
    if payload["proceed"]:
        print("PROCEED")
    else:
        reason = []
        if int(payload["n_windows"]) != 30:
            reason.append(f"n_windows={payload['n_windows']} (need 30)")
        if not (float(payload["ci_low"]) > 0.0):
            reason.append(f"ci_low={payload['ci_low']} (need > 0)")
        print("STOP" + (f": {'; '.join(reason)}" if reason else ""))


if __name__ == "__main__":
    main()
