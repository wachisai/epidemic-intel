"""Synthetic outbreak generator.

Every case in this repository is fabricated. The generator is parameterised on
published characteristics of Bundibugyo ebolavirus so that the synthetic data
behaves like outbreak data rather than like random numbers, but no real case,
person, place or line list appears anywhere in this project.

Realism that matters for the analytics, and is therefore simulated:

- A branching process, so incidence has the autocorrelation Rt estimation
  assumes, rather than being drawn independently per day.
- Reporting delay, so the right-hand edge of the curve is genuinely truncated
  and the nowcasting code has something real to correct.
- Day-of-week reporting effects, because surveillance systems have weekends.
- Outcome delay, so the naive and resolved case fatality ratios actually
  diverge the way they do mid-response.
- Under-ascertainment, because not every case reaches the line list.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .epi import discretise_serial_interval
from .models import Case, Classification, HealthZone, Outcome

# Case fatality ratio for Bundibugyo ebolavirus is lower than for Zaire
# ebolavirus. Roughly 0.3 is a defensible synthetic value.
DEFAULT_CFR = 0.30


@dataclass
class OutbreakParams:
    start: date = date(2026, 3, 2)
    days: int = 110
    seed_cases: int = 5
    r0: float = 2.2
    # Response effect: Rt declines towards this once control measures land.
    rt_floor: float = 0.7
    intervention_day: int = 55
    intervention_ramp_days: int = 30

    cfr: float = DEFAULT_CFR
    ascertainment: float = 0.75

    mean_reporting_delay: float = 5.0
    reporting_delay_sd: float = 4.0
    weekend_delay_penalty: float = 1.6

    # Deaths resolve faster than recoveries, which is why the naive and
    # resolved case fatality ratios diverge during a live response rather
    # than only in textbooks.
    mean_onset_to_death: float = 9.0
    onset_to_death_sd: float = 4.5
    mean_onset_to_recovery: float = 16.0
    onset_to_recovery_sd: float = 6.0

    # Conditioning on establishment. With negative binomial offspring most
    # introductions of a filovirus fade out in the first few generations, and
    # a simulator that returns those is technically correct and useless for
    # exercising outbreak analytics. The generator resamples until the
    # outbreak establishes, which is the same conditioning an epidemiologist
    # applies when they plan against the introductions that took hold.
    min_cases: int = 250
    max_attempts: int = 60

    random_seed: int = 20260302
    zones: list[HealthZone] = field(default_factory=list)


def default_zones() -> list[HealthZone]:
    """Fictional health zones. Names and coordinates are invented."""
    specs = [
        ("Bunia Nord", 412_000, 1.560, 30.240, True),
        ("Komanda", 188_000, 1.370, 29.780, True),
        ("Nyakunde", 96_000, 1.470, 30.030, False),
        ("Tchomia", 141_000, 1.480, 30.520, False),
        ("Lolwa", 74_000, 1.230, 29.560, False),
        ("Mandima", 233_000, 1.100, 29.320, True),
    ]
    return [
        HealthZone(
            name=name,
            population=population,
            latitude=lat,
            longitude=lon,
            has_treatment_centre=etc,
        )
        for name, population, lat, lon, etc in specs
    ]


def _rt_on(day: int, params: OutbreakParams) -> float:
    """Rt declining after the intervention, on a logistic ramp."""
    if day < params.intervention_day:
        return params.r0
    progress = (day - params.intervention_day) / max(params.intervention_ramp_days, 1)
    weight = 1 / (1 + math.exp(-6 * (progress - 0.5)))
    return params.r0 + (params.rt_floor - params.r0) * weight


def simulate_outbreak(
    params: OutbreakParams | None = None,
) -> tuple[list[Case], list[HealthZone]]:
    """Generate a synthetic line list of an established outbreak.

    Returns cases that have been *reported* as of ``params.start + days``, so
    the tail is genuinely right-truncated. Cases whose report date falls after
    the cut-off exist in the simulation and are withheld, which is exactly the
    situation the nowcasting module is written for.

    Resamples until the outbreak reaches ``min_cases``. The returned seed is
    deterministic for a given ``random_seed``, so results reproduce.
    """
    params = params or OutbreakParams()
    for attempt in range(params.max_attempts):
        cases, zones = _simulate_once(params, params.random_seed + attempt * 7919)
        if len(cases) >= params.min_cases:
            return cases, zones
    raise RuntimeError(
        f"No outbreak reached {params.min_cases} cases in {params.max_attempts} "
        f"attempts at R0={params.r0}. Raise r0, seed_cases or days, or lower "
        "min_cases."
    )


def _simulate_once(
    params: OutbreakParams, seed: int
) -> tuple[list[Case], list[HealthZone]]:
    zones = params.zones or default_zones()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    serial_interval = discretise_serial_interval()
    si_days = np.arange(len(serial_interval))

    # Branching process on onset days.
    onsets = np.zeros(params.days + 1, dtype=int)
    onsets[0] = params.seed_cases

    for day in range(params.days + 1):
        if onsets[day] == 0:
            continue
        rt = _rt_on(day, params)
        # Negative binomial offspring, k=0.6, gives the superspreading that
        # filoviruses show. Poisson would understate the variance.
        k = 0.6
        offspring = np_rng.negative_binomial(
            n=k, p=k / (k + rt), size=int(onsets[day])
        ).sum()
        if offspring == 0:
            continue
        gaps = np_rng.choice(si_days, size=int(offspring), p=serial_interval)
        for gap in gaps:
            target = day + int(gap)
            if target <= params.days:
                onsets[target] += 1

    cut_off = params.start + timedelta(days=params.days)
    cases: list[Case] = []
    zone_weights = np.array([z.population for z in zones], dtype=float)
    zone_weights /= zone_weights.sum()
    counter = 0

    for day, count in enumerate(onsets):
        onset = params.start + timedelta(days=day)
        for _ in range(int(count)):
            if rng.random() > params.ascertainment:
                continue  # case never reaches the line list

            delay = max(
                0,
                int(round(np_rng.gamma(
                    shape=(params.mean_reporting_delay / params.reporting_delay_sd) ** 2,
                    scale=params.reporting_delay_sd**2 / params.mean_reporting_delay,
                ))),
            )
            report = onset + timedelta(days=delay)
            # Weekend reports slip to Monday, which is where the day-of-week
            # sawtooth in real surveillance data comes from.
            while report.weekday() >= 5:
                report += timedelta(days=1)
            if report > cut_off:
                continue  # not yet in the system as of the cut-off

            counter += 1
            zone = zones[int(np_rng.choice(len(zones), p=zone_weights))]

            died = rng.random() < params.cfr
            delay_mean, delay_sd = (
                (params.mean_onset_to_death, params.onset_to_death_sd)
                if died
                else (params.mean_onset_to_recovery, params.onset_to_recovery_sd)
            )
            outcome_delay = max(
                1,
                int(round(np_rng.gamma(
                    shape=(delay_mean / delay_sd) ** 2,
                    scale=delay_sd**2 / delay_mean,
                ))),
            )
            outcome_date = onset + timedelta(days=outcome_delay)
            if outcome_date > cut_off:
                outcome, outcome_date = Outcome.unknown, None
            else:
                outcome = Outcome.died if died else Outcome.recovered

            classification = Classification.confirmed
            roll = rng.random()
            if roll > 0.82:
                classification = Classification.probable
            if roll > 0.94:
                classification = Classification.suspected

            cases.append(
                Case(
                    case_id=f"C{counter:05d}",
                    onset_date=onset,
                    report_date=report,
                    classification=classification,
                    outcome=outcome,
                    outcome_date=outcome_date,
                    age_years=int(np_rng.gamma(shape=4.2, scale=6.4)),
                    sex=rng.choice(["M", "F"]),
                    health_zone=zone.name,
                    latitude=round(zone.latitude + np_rng.normal(0, 0.045), 5),
                    longitude=round(zone.longitude + np_rng.normal(0, 0.045), 5),
                )
            )

    return cases, zones
