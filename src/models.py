"""Core data model for outbreak line lists.

A line list is one row per case. It is the substrate of every outbreak
response, and almost every analytical mistake in outbreak dashboards traces
back to confusing two of its dates.

Three dates matter and they are not interchangeable:

``onset_date``   when the case became ill. The epidemic curve is drawn on this.
``report_date``  when the case entered the surveillance system. Always later,
                 sometimes by weeks, and the gap is what makes the last two
                 weeks of any epidemic curve untrustworthy.
``outcome_date`` when the case died or recovered.

Counting by report date and calling it an epidemic curve is the single most
common error in outbreak reporting. It produces a curve that reflects the
reporting system's working week rather than transmission.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class Classification(str, Enum):
    """WHO standard case classification."""

    confirmed = "confirmed"
    probable = "probable"
    suspected = "suspected"


class Outcome(str, Enum):
    died = "died"
    recovered = "recovered"
    unknown = "unknown"


class Case(BaseModel):
    case_id: str
    onset_date: date
    report_date: date
    classification: Classification
    outcome: Outcome = Outcome.unknown
    outcome_date: Optional[date] = None

    age_years: Optional[int] = Field(None, ge=0, le=120)
    sex: Optional[str] = Field(None, pattern="^[MF]$")

    health_zone: str
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)

    # Set when contact tracing links this case to an earlier one. Used to
    # sanity-check the serial interval, never to impute it.
    infector_case_id: Optional[str] = None

    @model_validator(mode="after")
    def check_date_order(self) -> "Case":
        if self.report_date < self.onset_date:
            raise ValueError(
                f"{self.case_id}: report_date precedes onset_date. This is a data "
                "quality failure, not something to silently correct."
            )
        if self.outcome_date is not None and self.outcome_date < self.onset_date:
            raise ValueError(f"{self.case_id}: outcome_date precedes onset_date.")
        if self.outcome is Outcome.unknown and self.outcome_date is not None:
            raise ValueError(f"{self.case_id}: outcome_date set with unknown outcome.")
        return self

    @property
    def reporting_delay_days(self) -> int:
        return (self.report_date - self.onset_date).days


class HealthZone(BaseModel):
    """An administrative health zone, the unit response is organised around."""

    name: str
    population: int = Field(..., gt=0)
    latitude: float
    longitude: float
    has_treatment_centre: bool = False
