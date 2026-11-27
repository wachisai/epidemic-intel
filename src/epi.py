"""Epidemiological estimators.

Each function here implements a published method and says which one. Rolling
your own outbreak metrics is how dashboards end up reporting a case fatality
ratio that is wrong by a factor of two in the middle of a response, so the
methods are cited and the assumptions are stated in the docstrings rather than
buried.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

from .models import Case, Outcome

# Serial interval for Ebola virus disease: mean 15.3 days, SD 9.3 days.
# WHO Ebola Response Team, N Engl J Med 2014;371:1481-1495.
EBOLA_SERIAL_INTERVAL_MEAN = 15.3
EBOLA_SERIAL_INTERVAL_SD = 9.3


def discretise_serial_interval(
    mean: float = EBOLA_SERIAL_INTERVAL_MEAN,
    sd: float = EBOLA_SERIAL_INTERVAL_SD,
    max_days: int = 60,
) -> np.ndarray:
    """Discrete serial interval distribution w[k] for k = 0, 1, 2, ... days.

    Fits a gamma to the given mean and SD and integrates it over daily
    intervals. w[0] is fixed at zero: a case cannot infect another on the same
    day it develops symptoms, and allowing it inflates Rt at the start of an
    outbreak where the numbers are smallest and the noise is largest.
    """
    shape = (mean / sd) ** 2
    scale = sd**2 / mean
    edges = np.arange(0, max_days + 2)
    cdf = stats.gamma.cdf(edges, a=shape, scale=scale)
    weights = np.diff(cdf)
    weights[0] = 0.0
    total = weights.sum()
    if total <= 0:
        raise ValueError("Degenerate serial interval distribution.")
    return weights / total


def epidemic_curve(
    cases: Iterable[Case], by: str = "onset_date"
) -> tuple[list[date], np.ndarray]:
    """Daily counts over a gap-free date range.

    ``by`` defaults to onset_date. Passing "report_date" is supported because
    the comparison between the two curves is itself diagnostic of how far
    behind the surveillance system is running, but the onset curve is the
    epidemic curve.
    """
    if by not in {"onset_date", "report_date"}:
        raise ValueError("by must be 'onset_date' or 'report_date'")

    dates = sorted(getattr(case, by) for case in cases)
    if not dates:
        return [], np.array([], dtype=int)

    span = (dates[-1] - dates[0]).days + 1
    axis = [dates[0] + timedelta(days=i) for i in range(span)]
    index = {day: i for i, day in enumerate(axis)}
    counts = np.zeros(span, dtype=int)
    for day in dates:
        counts[index[day]] += 1
    return axis, counts


@dataclass(frozen=True)
class RtEstimate:
    dates: list[date]
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    window_days: int


def estimate_rt(
    axis: Sequence[date],
    incidence: np.ndarray,
    serial_interval: np.ndarray | None = None,
    window_days: int = 7,
    prior_shape: float = 1.0,
    prior_scale: float = 5.0,
    credible_mass: float = 0.95,
) -> RtEstimate:
    """Time-varying reproduction number by the Cori method.

    Cori A, Ferguson NM, Fraser C, Cauchemez S. A new framework and software to
    estimate time-varying reproduction numbers during epidemics.
    Am J Epidemiol 2013;178(9):1505-1512.

    Rt over a window ending at t has a Gamma posterior with

        shape = prior_shape + sum of incidence over the window
        rate  = 1 / prior_scale + sum of total infectiousness over the window

    where total infectiousness at s is the incidence before s weighted by the
    serial interval.

    Two assumptions the caller inherits and should be able to defend:

    1. Reporting is complete over the window. It is not, at the right-hand
       edge, which is why ``nowcast`` exists and why the last window is
       suppressed here.
    2. The serial interval is known and constant. For a pathogen with a serial
       interval as long as Ebola's, early estimates are unstable, so no
       estimate is produced until enough of the distribution has elapsed.
    """
    if serial_interval is None:
        serial_interval = discretise_serial_interval()

    incidence = np.asarray(incidence, dtype=float)
    n = len(incidence)
    if n != len(axis):
        raise ValueError("axis and incidence must be the same length")

    # Total infectiousness at each day: past incidence weighted by the SI.
    infectiousness = np.zeros(n)
    max_lag = min(len(serial_interval) - 1, n - 1)
    for t in range(n):
        lags = np.arange(1, min(max_lag, t) + 1)
        if lags.size:
            infectiousness[t] = float(
                np.dot(incidence[t - lags], serial_interval[lags])
            )

    # Do not estimate until the serial interval has had room to act, and do not
    # estimate the final window, which is contaminated by reporting delay.
    warmup = int(np.ceil(EBOLA_SERIAL_INTERVAL_MEAN))
    first = max(window_days, warmup)
    last = n - window_days

    dates: list[date] = []
    means: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []

    tail = (1.0 - credible_mass) / 2.0
    for t in range(first, max(first, last)):
        window = slice(t - window_days + 1, t + 1)
        cases_in_window = incidence[window].sum()
        infectiousness_in_window = infectiousness[window].sum()
        if infectiousness_in_window <= 0 or cases_in_window < 1:
            continue
        shape = prior_shape + cases_in_window
        scale = 1.0 / (1.0 / prior_scale + infectiousness_in_window)
        dates.append(axis[t])
        means.append(shape * scale)
        lowers.append(float(stats.gamma.ppf(tail, a=shape, scale=scale)))
        uppers.append(float(stats.gamma.ppf(1 - tail, a=shape, scale=scale)))

    return RtEstimate(
        dates=dates,
        mean=np.array(means),
        lower=np.array(lowers),
        upper=np.array(uppers),
        window_days=window_days,
    )


@dataclass(frozen=True)
class CfrEstimate:
    naive: float
    resolved: float
    deaths: int
    recoveries: int
    unresolved: int

    @property
    def spread(self) -> float:
        """How far apart the two estimates are, in percentage points.

        A wide spread means most cases have no recorded outcome yet, and the
        naive figure is understating the true ratio. Reporting the naive
        figure alone during an active outbreak is how a response ends up
        briefing a number that halves on revision.
        """
        return abs(self.resolved - self.naive) * 100


def case_fatality_ratio(cases: Iterable[Case]) -> CfrEstimate:
    """Naive and resolved-outcome case fatality ratios.

    The naive ratio, deaths over all cases, is biased downwards during an
    ongoing outbreak because cases counted today may die tomorrow. The
    resolved ratio, deaths over deaths plus recoveries, removes that bias and
    introduces a smaller upward one when deaths are ascertained faster than
    recoveries. Reporting both, with the count of unresolved cases, is more
    honest than picking one.

    Ghani AC et al. Methods for estimating the case fatality ratio for a novel,
    emerging infectious disease. Am J Epidemiol 2005;162(5):479-486.
    """
    cases = list(cases)
    total = len(cases)
    deaths = sum(1 for c in cases if c.outcome is Outcome.died)
    recoveries = sum(1 for c in cases if c.outcome is Outcome.recovered)
    resolved = deaths + recoveries

    return CfrEstimate(
        naive=deaths / total if total else 0.0,
        resolved=deaths / resolved if resolved else 0.0,
        deaths=deaths,
        recoveries=recoveries,
        unresolved=total - resolved,
    )


def attack_rate_per_100k(case_count: int, population: int) -> float:
    if population <= 0:
        raise ValueError("population must be positive")
    return case_count / population * 100_000
