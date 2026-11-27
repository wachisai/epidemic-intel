"""Spatial operations at outbreak scale.

Two questions carry operational weight during a filovirus response: which
health zones are generating cases now, and how far cases are from a treatment
centre. Distance to care predicts both survival and onward transmission,
because a case that stays home for four days infects the household.

Implemented with the haversine formula rather than a projection. At the
distances involved, tens of kilometres, the error against a proper geodesic is
well under a percent, and it removes a dependency that would otherwise have to
be installed before anyone could run the code.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .epi import attack_rate_per_100k, case_fatality_ratio
from .models import Case, HealthZone, Outcome

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def distance_to_nearest_treatment_centre(
    case: Case, zones: Sequence[HealthZone]
) -> float | None:
    centres = [z for z in zones if z.has_treatment_centre]
    if not centres:
        return None
    return min(
        haversine_km(case.latitude, case.longitude, z.latitude, z.longitude)
        for z in centres
    )


@dataclass(frozen=True)
class ZoneSummary:
    zone: str
    population: int
    cases: int
    deaths: int
    attack_rate_per_100k: float
    naive_cfr: float
    cases_last_21_days: int
    has_treatment_centre: bool
    median_km_to_treatment: float | None

    @property
    def is_active(self) -> bool:
        """Active transmission, by the 21-day rule.

        Two maximum incubation periods without a case is the WHO criterion for
        declaring a chain closed. Twenty-one days without a case is the weaker
        working signal used day to day.
        """
        return self.cases_last_21_days > 0


def summarise_zones(
    cases: Iterable[Case], zones: Sequence[HealthZone], as_of=None
) -> list[ZoneSummary]:
    cases = list(cases)
    if not cases:
        return []
    reference = as_of or max(c.report_date for c in cases)

    by_zone: dict[str, list[Case]] = {z.name: [] for z in zones}
    for case in cases:
        by_zone.setdefault(case.health_zone, []).append(case)

    summaries: list[ZoneSummary] = []
    for zone in zones:
        zone_cases = by_zone.get(zone.name, [])
        cfr = case_fatality_ratio(zone_cases)
        recent = sum(
            1 for c in zone_cases if (reference - c.onset_date).days <= 21
        )
        distances = sorted(
            d
            for d in (
                distance_to_nearest_treatment_centre(c, zones) for c in zone_cases
            )
            if d is not None
        )
        median_km = distances[len(distances) // 2] if distances else None

        summaries.append(
            ZoneSummary(
                zone=zone.name,
                population=zone.population,
                cases=len(zone_cases),
                deaths=sum(1 for c in zone_cases if c.outcome is Outcome.died),
                attack_rate_per_100k=attack_rate_per_100k(
                    len(zone_cases), zone.population
                ),
                naive_cfr=cfr.naive,
                cases_last_21_days=recent,
                has_treatment_centre=zone.has_treatment_centre,
                median_km_to_treatment=median_km,
            )
        )

    return sorted(summaries, key=lambda s: s.cases_last_21_days, reverse=True)


def classification_mix(cases: Iterable[Case]) -> Counter:
    return Counter(case.classification.value for case in cases)
