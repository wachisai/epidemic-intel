#!/usr/bin/env python3
"""Generate a synthetic outbreak and load it into the store.

    python scripts/generate_outbreak.py
    python scripts/generate_outbreak.py --days 200 --r0 2.4 --seed 7

Every case produced is fabricated. See src/simulate.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulate import OutbreakParams, simulate_outbreak  # noqa: E402
from src.store import Store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=140)
    parser.add_argument("--r0", type=float, default=1.9)
    parser.add_argument("--cfr", type=float, default=0.30)
    parser.add_argument("--ascertainment", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20260302)
    parser.add_argument("--db", default="data/outbreak.db")
    args = parser.parse_args()

    params = OutbreakParams(
        days=args.days,
        r0=args.r0,
        cfr=args.cfr,
        ascertainment=args.ascertainment,
        random_seed=args.seed,
    )
    cases, zones = simulate_outbreak(params)
    written = Store(args.db).replace_all(cases, zones)

    print(f"Simulated {written} reported cases across {len(zones)} health zones.")
    print(f"Onset range   {min(c.onset_date for c in cases)} to {max(c.onset_date for c in cases)}")
    print(f"Report range  {min(c.report_date for c in cases)} to {max(c.report_date for c in cases)}")
    print(f"Written to    {args.db}")
    print()
    print("All cases are synthetic. Run scripts/report.py for the situation report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
