#!/usr/bin/env python3
"""Print a situation report from the store.

    python scripts/report.py
    python scripts/report.py --as-of 2026-06-01

``--as-of`` rebuilds the report as the response could have seen it on that
date, filtering on report_date rather than onset_date. That is the only fair
way to ask whether an estimate would have been useful at the time.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.epi import (  # noqa: E402
    case_fatality_ratio,
    epidemic_curve,
    estimate_rt,
)
from src.nowcast import (  # noqa: E402
    fit_delay_distribution,
    incomplete_days,
    nowcast,
)
from src.spatial import classification_mix, summarise_zones  # noqa: E402
from src.store import Store  # noqa: E402

RULE = "-" * 74


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/outbreak.db")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    store = Store(args.db)
    as_of = args.as_of or store.latest_report_date()
    if as_of is None:
        print("No cases in the store. Run scripts/generate_outbreak.py first.")
        return 1

    cases = store.cases(as_of=as_of)
    zones = store.zones()
    if not cases:
        print(f"No cases reported on or before {as_of}.")
        return 1

    print(RULE)
    print(f"SITUATION REPORT  as of {as_of}    (synthetic data)")
    print(RULE)

    # --- burden ---------------------------------------------------------
    cfr = case_fatality_ratio(cases)
    mix = classification_mix(cases)
    print(f"Cases reported          {len(cases)}")
    print(f"  confirmed             {mix.get('confirmed', 0)}")
    print(f"  probable              {mix.get('probable', 0)}")
    print(f"  suspected             {mix.get('suspected', 0)}")
    print(f"Deaths                  {cfr.deaths}")
    print(f"Recoveries              {cfr.recoveries}")
    print(f"Outcome not yet known   {cfr.unresolved}")
    print()
    print(f"CFR, naive              {cfr.naive:6.1%}   deaths / all cases")
    print(f"CFR, resolved outcomes  {cfr.resolved:6.1%}   deaths / (deaths + recoveries)")
    if cfr.spread > 3:
        print(
            f"  The two differ by {cfr.spread:.1f} points because {cfr.unresolved} cases "
            "have no recorded outcome.\n"
            "  Briefing the naive figure alone would understate the ratio."
        )

    # --- reporting delay ------------------------------------------------
    delays = fit_delay_distribution(cases)
    axis, observed = epidemic_curve(cases, by="onset_date")
    incomplete = incomplete_days(axis, delays, as_of=as_of)
    print()
    print(RULE)
    print("REPORTING DELAY")
    print(RULE)
    print(f"Median onset to report  {delays.median_days} days")
    print(f"90th percentile         {delays.p90_days} days")
    print(f"Fitted on               {delays.n_observations} cases")

    nc = nowcast(axis, observed, delays, as_of=as_of)
    print()
    if incomplete:
        print(
            f"The last {len(incomplete)} days of the epidemic curve are incomplete "
            f"(from {incomplete[0]})."
        )
        print(
            f"Estimated cases with onset already but not yet reported: "
            f"{nc.unreported_estimate:.0f}"
        )
        print("Any apparent decline in that window is a reporting artefact until proven otherwise.")

    print()
    print(f"  {'onset date':<13}{'observed':>9}{'reported so far':>17}   nowcast (95%)")
    offset = len(axis) - 10
    for i, day in enumerate(axis[-10:], start=max(offset, 0)):
        coverage = delays.coverage((as_of - day).days)
        if coverage >= 0.999:
            note = "complete"
        elif coverage < nc.coverage_floor:
            note = f"below the {nc.coverage_floor:.0%} floor, not adjusted"
        elif nc.observed[i] == 0:
            note = "no cases reported yet"
        else:
            note = f"{nc.estimate[i]:.1f}  [{nc.lower[i]:.1f}, {nc.upper[i]:.1f}]"
        print(
            f"  {str(day):<13}{int(nc.observed[i]):>9}{coverage:>16.0%}   {note}"
        )

    # --- transmission ---------------------------------------------------
    rt = estimate_rt(axis, observed)
    print()
    print(RULE)
    print("TRANSMISSION")
    print(RULE)
    if len(rt.mean) == 0:
        print("Too few days of data to estimate Rt.")
    else:
        print(f"Rt, {rt.window_days}-day window, Cori method. Final windows suppressed:")
        print("  the right-hand edge is truncated and would bias Rt downwards.")
        print()
        for i in range(max(0, len(rt.dates) - 6), len(rt.dates)):
            direction = "above 1, growing" if rt.lower[i] > 1 else (
                "below 1, declining" if rt.upper[i] < 1 else "consistent with 1"
            )
            print(
                f"  {rt.dates[i]}   Rt {rt.mean[i]:.2f}  "
                f"[{rt.lower[i]:.2f}, {rt.upper[i]:.2f}]   {direction}"
            )

    # --- geography ------------------------------------------------------
    print()
    print(RULE)
    print("HEALTH ZONES  (ordered by cases in the last 21 days)")
    print(RULE)
    print(f"  {'zone':<14}{'cases':>7}{'21d':>6}{'AR/100k':>10}{'CFR':>8}{'km to ETC':>11}  status")
    for summary in summarise_zones(cases, zones, as_of=as_of):
        km = (
            f"{summary.median_km_to_treatment:.1f}"
            if summary.median_km_to_treatment is not None
            else "-"
        )
        status = "ACTIVE" if summary.is_active else "no case 21d"
        print(
            f"  {summary.zone:<14}{summary.cases:>7}{summary.cases_last_21_days:>6}"
            f"{summary.attack_rate_per_100k:>10.1f}{summary.naive_cfr:>8.1%}{km:>11}  {status}"
        )

    print()
    print(RULE)
    print("All figures derived from synthetic data. Not a real outbreak.")
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
