"""Read-only HTTP API over the outbreak store.

Every endpoint takes ``as_of``. That is deliberate: an epidemic intelligence
system whose numbers cannot be reconstructed for a past date cannot be audited,
and an outbreak response revises its figures constantly. Being able to answer
"what did we believe on 12 June, and were we right" is the difference between a
system that is trusted and one that is argued with.

    uvicorn src.api:app --reload
    open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from datetime import date
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from .epi import case_fatality_ratio, epidemic_curve, estimate_rt
from .models import Case, Classification
from .nowcast import fit_delay_distribution, incomplete_days, nowcast
from .spatial import classification_mix, summarise_zones
from .store import Store

app = FastAPI(
    title="Epidemic intelligence",
    version="0.1.0",
    description=(
        "Outbreak analytics over a line list. All data served by this instance "
        "is synthetic. See the repository README."
    ),
)


def get_store() -> Store:
    return Store(os.getenv("OUTBREAK_DB", "data/outbreak.db"))


def resolve_as_of(store: Store, as_of: Optional[date]) -> date:
    resolved = as_of or store.latest_report_date()
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail="No cases in the store. Run scripts/generate_outbreak.py.",
        )
    return resolved


class Summary(BaseModel):
    as_of: date
    cases: int
    by_classification: dict[str, int]
    deaths: int
    recoveries: int
    outcome_unknown: int
    cfr_naive: float
    cfr_resolved: float
    median_reporting_delay_days: int
    p90_reporting_delay_days: int
    incomplete_days: int
    estimated_unreported_cases: float
    synthetic: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/cases", response_model=list[Case])
def list_cases(
    store: Store = Depends(get_store),
    as_of: Optional[date] = None,
    zone: Optional[str] = None,
    classification: Optional[list[Classification]] = Query(None),
    limit: int = Query(500, le=5000),
) -> list[Case]:
    resolved = resolve_as_of(store, as_of)
    return store.cases(zone=zone, classifications=classification, as_of=resolved)[:limit]


@app.get("/summary", response_model=Summary)
def summary(store: Store = Depends(get_store), as_of: Optional[date] = None) -> Summary:
    resolved = resolve_as_of(store, as_of)
    cases = store.cases(as_of=resolved)
    if not cases:
        raise HTTPException(404, f"No cases reported on or before {resolved}.")

    cfr = case_fatality_ratio(cases)
    delays = fit_delay_distribution(cases)
    axis, observed = epidemic_curve(cases)
    nc = nowcast(axis, observed, delays, as_of=resolved)

    return Summary(
        as_of=resolved,
        cases=len(cases),
        by_classification=dict(classification_mix(cases)),
        deaths=cfr.deaths,
        recoveries=cfr.recoveries,
        outcome_unknown=cfr.unresolved,
        cfr_naive=round(cfr.naive, 4),
        cfr_resolved=round(cfr.resolved, 4),
        median_reporting_delay_days=delays.median_days,
        p90_reporting_delay_days=delays.p90_days,
        incomplete_days=len(incomplete_days(axis, delays, as_of=resolved)),
        estimated_unreported_cases=round(nc.unreported_estimate, 1),
    )


@app.get("/epicurve")
def epicurve(
    store: Store = Depends(get_store),
    as_of: Optional[date] = None,
    zone: Optional[str] = None,
) -> dict:
    """Daily counts by onset date, with the truncated tail adjusted.

    ``complete`` marks days whose counts are still materially incomplete.
    Rendering those without the marker is how a reporting artefact gets
    briefed as a decline.
    """
    resolved = resolve_as_of(store, as_of)
    cases = store.cases(zone=zone, as_of=resolved)
    if not cases:
        raise HTTPException(404, "No cases match.")

    delays = fit_delay_distribution(store.cases(as_of=resolved))
    axis, observed = epidemic_curve(cases)
    nc = nowcast(axis, observed, delays, as_of=resolved)
    incomplete = set(incomplete_days(axis, delays, as_of=resolved))

    return {
        "as_of": resolved,
        "zone": zone,
        "days": [
            {
                "date": day,
                "observed": int(nc.observed[i]),
                "estimate": round(float(nc.estimate[i]), 2),
                "lower": round(float(nc.lower[i]), 2),
                "upper": round(float(nc.upper[i]), 2),
                "reported_fraction": round(delays.coverage((resolved - day).days), 3),
                "complete": day not in incomplete,
            }
            for i, day in enumerate(axis)
        ],
    }


@app.get("/rt")
def reproduction_number(
    store: Store = Depends(get_store),
    as_of: Optional[date] = None,
    window_days: int = Query(7, ge=3, le=21),
) -> dict:
    """Cori-method Rt. The truncated tail is suppressed, not estimated."""
    resolved = resolve_as_of(store, as_of)
    cases = store.cases(as_of=resolved)
    axis, observed = epidemic_curve(cases)
    estimate = estimate_rt(axis, observed, window_days=window_days)

    return {
        "as_of": resolved,
        "method": "Cori et al. 2013, gamma prior shape 1 scale 5",
        "serial_interval": "Ebola, mean 15.3 d, SD 9.3 d (WHO Ebola Response Team 2014)",
        "window_days": estimate.window_days,
        "note": (
            "Windows overlapping the reporting-delay tail are omitted. Estimates "
            "from small case counts are pulled towards the prior mean of 5, so "
            "read the interval, not the point."
        ),
        "series": [
            {
                "date": d,
                "mean": round(float(m), 3),
                "lower": round(float(lo), 3),
                "upper": round(float(hi), 3),
            }
            for d, m, lo, hi in zip(
                estimate.dates, estimate.mean, estimate.lower, estimate.upper
            )
        ],
    }


@app.get("/zones")
def zones(store: Store = Depends(get_store), as_of: Optional[date] = None) -> dict:
    resolved = resolve_as_of(store, as_of)
    cases = store.cases(as_of=resolved)
    summaries = summarise_zones(cases, store.zones(), as_of=resolved)
    return {
        "as_of": resolved,
        "active_definition": "at least one case with onset in the last 21 days",
        "zones": [
            {
                "zone": s.zone,
                "population": s.population,
                "cases": s.cases,
                "deaths": s.deaths,
                "cases_last_21_days": s.cases_last_21_days,
                "attack_rate_per_100k": round(s.attack_rate_per_100k, 2),
                "naive_cfr": round(s.naive_cfr, 4),
                "has_treatment_centre": s.has_treatment_centre,
                "median_km_to_treatment": (
                    round(s.median_km_to_treatment, 1)
                    if s.median_km_to_treatment is not None
                    else None
                ),
                "active": s.is_active,
            }
            for s in summaries
        ],
    }
