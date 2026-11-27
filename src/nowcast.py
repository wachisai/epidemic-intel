"""Right-truncation adjustment for the tail of the epidemic curve.

This module exists because of one recurring failure. An outbreak dashboard
counts cases by onset date. Cases with recent onset have not all been reported
yet. The curve therefore falls away at the right-hand edge, every single day,
whether or not transmission is falling. Someone briefs that the outbreak is
declining, and two weeks later the same days have twice the cases.

The fix is not complicated. If cases take a known distribution of days to be
reported, then for an onset date d days ago you would expect to have seen
F(d) of them, where F is the cumulative reporting delay distribution. Divide
the observed count by F(d) and you have an estimate of the eventual count.

The honesty requirement is the uncertainty. When F(d) is 0.2 you are
multiplying by five, and the interval on that estimate is wide enough that
presenting the point estimate alone would be worse than presenting nothing.
So ``nowcast`` returns an interval and refuses to adjust at all below a
coverage floor.

Reference: Lawless JF. Adjustments for reporting delays and the prediction of
occurred but not reported events. Canadian Journal of Statistics 1994;22(1).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

from .models import Case


@dataclass(frozen=True)
class DelayDistribution:
    """Empirical cumulative distribution of reporting delay in days."""

    cdf: np.ndarray  # cdf[d] = P(delay <= d)
    n_observations: int

    def coverage(self, days_elapsed: int) -> float:
        if days_elapsed < 0:
            return 0.0
        if days_elapsed >= len(self.cdf):
            return 1.0
        return float(self.cdf[days_elapsed])

    @property
    def median_days(self) -> int:
        return int(np.searchsorted(self.cdf, 0.5))

    @property
    def p90_days(self) -> int:
        return int(np.searchsorted(self.cdf, 0.9))


def fit_delay_distribution(
    cases: Iterable[Case], max_delay: int = 60
) -> DelayDistribution:
    """Empirical delay distribution from cases that have already been reported.

    Deliberately empirical rather than parametric. Reporting delay in an
    outbreak response is driven by how many teams are in the field this week,
    not by a distributional family, and it shifts when the response scales up.
    A fitted gamma looks more sophisticated and is more wrong.
    """
    delays = [
        min(case.reporting_delay_days, max_delay)
        for case in cases
        if case.reporting_delay_days >= 0
    ]
    if not delays:
        raise ValueError("No cases with a valid reporting delay.")

    counts = np.bincount(np.array(delays), minlength=max_delay + 1).astype(float)
    cdf = np.cumsum(counts) / counts.sum()
    return DelayDistribution(cdf=cdf, n_observations=len(delays))


@dataclass(frozen=True)
class Nowcast:
    dates: list[date]
    observed: np.ndarray
    estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    adjusted_from: date | None
    coverage_floor: float

    @property
    def unreported_estimate(self) -> float:
        """Cases with onset already, not yet in the system."""
        return float(np.sum(self.estimate - self.observed))


def nowcast(
    axis: Sequence[date],
    observed: np.ndarray,
    delays: DelayDistribution,
    as_of: date | None = None,
    coverage_floor: float = 0.15,
    credible_mass: float = 0.95,
) -> Nowcast:
    """Adjust the tail of an onset curve for cases not yet reported.

    ``coverage_floor`` is the refusal threshold. Below it, so few of the cases
    with that onset date have been reported that the multiplier is not
    informative, and the day is returned unadjusted and should be shown as
    incomplete rather than as an estimate.

    The interval treats the observed count as binomial with probability
    ``coverage``, which understates uncertainty because it holds the delay
    distribution itself fixed. Stated here so nobody mistakes it for a full
    posterior.
    """
    observed = np.asarray(observed, dtype=float)
    if len(observed) != len(axis):
        raise ValueError("axis and observed must be the same length")
    if not axis:
        return Nowcast([], observed, observed, observed, observed, None, coverage_floor)

    reference = as_of or axis[-1]

    estimate = observed.copy()
    lower = observed.copy()
    upper = observed.copy()
    adjusted_from: date | None = None

    z = float(stats.norm.ppf(1 - (1 - credible_mass) / 2))

    for i, day in enumerate(axis):
        elapsed = (reference - day).days
        coverage = delays.coverage(elapsed)
        if coverage >= 0.999:
            continue  # fully reported, nothing to adjust
        if coverage < coverage_floor:
            continue  # too little information to adjust honestly
        if adjusted_from is None:
            adjusted_from = day

        point = observed[i] / coverage
        estimate[i] = point
        # Binomial uncertainty on the observed count given coverage.
        spread = z * np.sqrt(max(point * coverage * (1 - coverage), 0.0)) / coverage
        lower[i] = max(observed[i], point - spread)
        upper[i] = point + spread

    return Nowcast(
        dates=list(axis),
        observed=observed,
        estimate=estimate,
        lower=lower,
        upper=upper,
        adjusted_from=adjusted_from,
        coverage_floor=coverage_floor,
    )


def incomplete_days(
    axis: Sequence[date], delays: DelayDistribution, as_of: date | None = None,
    threshold: float = 0.95,
) -> list[date]:
    """Days whose counts are still materially incomplete.

    These are the days that should carry a visible marker on any chart. The
    marker is the whole point: a reader who can see where the data stops being
    trustworthy will not read a reporting artefact as a decline.
    """
    if not axis:
        return []
    reference = as_of or axis[-1]
    return [
        day for day in axis if delays.coverage((reference - day).days) < threshold
    ]
