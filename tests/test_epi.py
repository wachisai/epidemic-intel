"""Tests for the epidemiological estimators.

The estimators are the part of this repository that can be quietly wrong. A
dashboard that renders is not evidence that the number on it is right, so the
tests below check each method against a case where the correct answer is known
independently rather than against its own output.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.epi import (  # noqa: E402
    EBOLA_SERIAL_INTERVAL_MEAN,
    case_fatality_ratio,
    discretise_serial_interval,
    epidemic_curve,
    estimate_rt,
)
from src.models import Case, Classification, Outcome  # noqa: E402
from src.nowcast import fit_delay_distribution, incomplete_days, nowcast  # noqa: E402
from src.spatial import haversine_km  # noqa: E402

START = date(2026, 3, 2)


def make_case(
    case_id: str,
    onset_offset: int,
    delay: int = 4,
    outcome: Outcome = Outcome.unknown,
    outcome_offset: int | None = None,
    zone: str = "Bunia Nord",
) -> Case:
    onset = START + timedelta(days=onset_offset)
    return Case(
        case_id=case_id,
        onset_date=onset,
        report_date=onset + timedelta(days=delay),
        classification=Classification.confirmed,
        outcome=outcome,
        outcome_date=(onset + timedelta(days=outcome_offset)) if outcome_offset else None,
        health_zone=zone,
        latitude=1.56,
        longitude=30.24,
    )


# --------------------------------------------------------------------------
# Serial interval
# --------------------------------------------------------------------------

def test_serial_interval_is_a_distribution():
    w = discretise_serial_interval()
    assert w[0] == 0.0, "same-day transmission would inflate early Rt"
    assert np.all(w >= 0)
    assert w.sum() == pytest.approx(1.0)


def test_serial_interval_mean_matches_the_literature_value():
    w = discretise_serial_interval()
    mean = float(np.dot(np.arange(len(w)), w))
    assert mean == pytest.approx(EBOLA_SERIAL_INTERVAL_MEAN, rel=0.05)


# --------------------------------------------------------------------------
# Rt
# --------------------------------------------------------------------------

def renewal_series(r: float, days: int = 150, seed: float = 5000.0) -> np.ndarray:
    """Deterministic incidence from the renewal equation at constant R.

    I_t = R * sum_k I_{t-k} w_k. The Cori estimator applied to this must
    recover R, so it is a proper independent check rather than a snapshot.
    """
    w = discretise_serial_interval()
    incidence = np.zeros(days)
    incidence[0] = seed
    for t in range(1, days):
        lags = np.arange(1, min(len(w) - 1, t) + 1)
        incidence[t] = r * float(np.dot(incidence[t - lags], w[lags]))
    return incidence


@pytest.mark.parametrize("true_r", [0.7, 1.0, 1.5, 2.2])
def test_rt_recovers_a_known_reproduction_number(true_r):
    incidence = renewal_series(true_r)
    axis = [START + timedelta(days=i) for i in range(len(incidence))]
    estimate = estimate_rt(axis, incidence)
    assert len(estimate.mean) > 0
    # Take the middle of the series, away from warm-up and suppression.
    middle = estimate.mean[len(estimate.mean) // 2]
    assert middle == pytest.approx(true_r, rel=0.05)


def test_rt_is_pulled_towards_the_prior_when_case_counts_are_small():
    """A known and deliberate property, recorded so it is not mistaken for a bug.

    The Gamma(1, 5) prior has mean 5. When a window contains very few cases it
    dominates the likelihood and drags Rt upwards. On a decaying outbreak with
    a handful of cases a week, Rt reads high. This is why the situation report
    shows the credible interval rather than the point estimate, and why nobody
    should call a chain closed off a single Rt figure.
    """
    sparse = renewal_series(0.7, seed=60.0)
    axis = [START + timedelta(days=i) for i in range(len(sparse))]
    biased = estimate_rt(axis, sparse).mean
    unbiased = estimate_rt(axis, renewal_series(0.7, seed=5000.0)).mean
    middle = len(biased) // 2
    assert biased[middle] > unbiased[middle]
    assert unbiased[middle] == pytest.approx(0.7, rel=0.02)


def test_rt_credible_interval_contains_the_estimate():
    incidence = renewal_series(1.4)
    axis = [START + timedelta(days=i) for i in range(len(incidence))]
    estimate = estimate_rt(axis, incidence)
    assert np.all(estimate.lower <= estimate.mean)
    assert np.all(estimate.mean <= estimate.upper)


def test_rt_suppresses_the_truncated_tail():
    """The final window is contaminated by reporting delay and must not be estimated."""
    incidence = renewal_series(1.4, days=120)
    axis = [START + timedelta(days=i) for i in range(len(incidence))]
    estimate = estimate_rt(axis, incidence, window_days=7)
    assert estimate.dates[-1] <= axis[-8]


def test_rt_intervals_narrow_as_case_counts_grow():
    small = estimate_rt(
        [START + timedelta(days=i) for i in range(150)], renewal_series(1.4, seed=5.0)
    )
    large = estimate_rt(
        [START + timedelta(days=i) for i in range(150)], renewal_series(1.4, seed=500.0)
    )
    small_width = float(np.mean(small.upper - small.lower))
    large_width = float(np.mean(large.upper - large.lower))
    assert large_width < small_width


# --------------------------------------------------------------------------
# Epidemic curve
# --------------------------------------------------------------------------

def test_epidemic_curve_has_no_gaps():
    cases = [make_case("C1", 0), make_case("C2", 5), make_case("C3", 5)]
    axis, counts = epidemic_curve(cases)
    assert len(axis) == 6
    assert list(counts) == [1, 0, 0, 0, 0, 2]
    assert (axis[-1] - axis[0]).days == len(axis) - 1


def test_onset_and_report_curves_differ():
    """If they were the same the reporting delay work would be pointless."""
    cases = [make_case(f"C{i}", i, delay=6) for i in range(10)]
    onset_axis, _ = epidemic_curve(cases, by="onset_date")
    report_axis, _ = epidemic_curve(cases, by="report_date")
    assert report_axis[0] == onset_axis[0] + timedelta(days=6)


def test_empty_curve_is_empty_not_an_error():
    axis, counts = epidemic_curve([])
    assert axis == [] and len(counts) == 0


# --------------------------------------------------------------------------
# Case fatality ratio
# --------------------------------------------------------------------------

def test_naive_cfr_understates_when_outcomes_are_pending():
    cases = (
        [make_case(f"D{i}", i, outcome=Outcome.died, outcome_offset=9) for i in range(3)]
        + [make_case(f"R{i}", i, outcome=Outcome.recovered, outcome_offset=16) for i in range(3)]
        + [make_case(f"U{i}", i) for i in range(6)]
    )
    cfr = case_fatality_ratio(cases)
    assert cfr.naive == pytest.approx(3 / 12)
    assert cfr.resolved == pytest.approx(3 / 6)
    assert cfr.resolved > cfr.naive
    assert cfr.unresolved == 6
    assert cfr.spread == pytest.approx(25.0)


def test_cfr_of_an_empty_line_list_is_zero_not_a_crash():
    cfr = case_fatality_ratio([])
    assert cfr.naive == 0.0 and cfr.resolved == 0.0


# --------------------------------------------------------------------------
# Nowcasting
# --------------------------------------------------------------------------

def test_delay_distribution_recovers_the_median():
    cases = [make_case(f"C{i}", i, delay=d) for i, d in enumerate([1, 2, 3, 4, 5, 6, 7])]
    delays = fit_delay_distribution(cases)
    assert delays.median_days == 4
    assert delays.coverage(7) == pytest.approx(1.0)
    assert delays.coverage(0) == 0.0


def test_nowcast_inflates_the_truncated_tail_and_leaves_the_rest_alone():
    cases = [make_case(f"C{i}", i % 30, delay=d % 12) for i, d in enumerate(range(300))]
    delays = fit_delay_distribution(cases)
    axis = [START + timedelta(days=i) for i in range(40)]
    observed = np.full(40, 10.0)
    as_of = axis[-1]

    result = nowcast(axis, observed, delays, as_of=as_of)
    assert result.estimate[0] == pytest.approx(observed[0]), "old days are complete"
    # Delays here are uniform over 0 to 11 days. Five days back, 42 percent has
    # been reported, so the day is adjustable and must be inflated. The final
    # day sits below the coverage floor and is left alone by design, which the
    # refusal test covers.
    assert delays.coverage(4) == pytest.approx(5 / 12, abs=0.02)
    assert result.estimate[-5] > observed[-5], "an adjustable recent day must be inflated"
    assert result.unreported_estimate > 0
    assert result.adjusted_from is not None


def test_nowcast_never_estimates_below_what_was_already_observed():
    cases = [make_case(f"C{i}", i % 20, delay=i % 10) for i in range(200)]
    delays = fit_delay_distribution(cases)
    axis = [START + timedelta(days=i) for i in range(30)]
    observed = np.arange(30, dtype=float)
    result = nowcast(axis, observed, delays, as_of=axis[-1])
    assert np.all(result.lower >= observed - 1e-9)
    assert np.all(result.estimate >= observed - 1e-9)


def test_nowcast_refuses_to_adjust_below_the_coverage_floor():
    """A day where 5 percent has been reported would need a 20x multiplier.

    Publishing that as an estimate would be worse than publishing nothing.
    """
    cases = [make_case(f"C{i}", 0, delay=30) for i in range(50)]
    delays = fit_delay_distribution(cases)
    axis = [START + timedelta(days=i) for i in range(5)]
    observed = np.ones(5)
    result = nowcast(axis, observed, delays, as_of=axis[-1], coverage_floor=0.15)
    assert np.allclose(result.estimate, observed), "should decline to adjust"


def test_incomplete_days_are_the_recent_ones():
    cases = [make_case(f"C{i}", i % 20, delay=i % 9) for i in range(200)]
    delays = fit_delay_distribution(cases)
    axis = [START + timedelta(days=i) for i in range(40)]
    flagged = incomplete_days(axis, delays, as_of=axis[-1])
    assert flagged, "some recent days must be flagged"
    assert axis[-1] in flagged
    assert axis[0] not in flagged


# --------------------------------------------------------------------------
# Spatial
# --------------------------------------------------------------------------

def test_haversine_against_a_known_distance():
    """Nairobi to Mombasa, roughly 440 km great-circle."""
    km = haversine_km(-1.2921, 36.8219, -4.0435, 39.6682)
    assert km == pytest.approx(440, abs=15)


def test_haversine_is_zero_for_the_same_point():
    assert haversine_km(1.5, 30.2, 1.5, 30.2) == pytest.approx(0.0)
