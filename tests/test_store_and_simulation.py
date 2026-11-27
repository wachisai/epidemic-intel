"""Tests for persistence and the synthetic outbreak generator.

The generator is test-critical: if it does not produce right-truncated,
autocorrelated data with realistic delays, then the nowcasting and Rt tests
are exercising a straight line and prove nothing.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.epi import case_fatality_ratio  # noqa: E402
from src.models import Case, Classification, Outcome  # noqa: E402
from src.simulate import OutbreakParams, simulate_outbreak  # noqa: E402
from src.spatial import distance_to_nearest_treatment_centre, summarise_zones  # noqa: E402
from src.store import Store  # noqa: E402

SMALL = OutbreakParams(days=110, min_cases=200, random_seed=99)


@pytest.fixture(scope="module")
def outbreak():
    return simulate_outbreak(SMALL)


# --------------------------------------------------------------------------
# Model invariants
# --------------------------------------------------------------------------

def test_report_date_before_onset_is_rejected():
    """A data quality failure must surface, not be silently corrected."""
    with pytest.raises(ValueError, match="precedes onset_date"):
        Case(
            case_id="BAD",
            onset_date=SMALL.start + timedelta(days=10),
            report_date=SMALL.start,
            classification=Classification.confirmed,
            health_zone="Bunia Nord",
            latitude=1.5,
            longitude=30.2,
        )


def test_outcome_date_without_an_outcome_is_rejected():
    with pytest.raises(ValueError, match="unknown outcome"):
        Case(
            case_id="BAD2",
            onset_date=SMALL.start,
            report_date=SMALL.start,
            classification=Classification.confirmed,
            outcome=Outcome.unknown,
            outcome_date=SMALL.start + timedelta(days=5),
            health_zone="Bunia Nord",
            latitude=1.5,
            longitude=30.2,
        )


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

def test_generator_conditions_on_establishment(outbreak):
    cases, _ = outbreak
    assert len(cases) >= SMALL.min_cases


def test_generator_is_deterministic():
    a, _ = simulate_outbreak(SMALL)
    b, _ = simulate_outbreak(SMALL)
    assert [c.case_id for c in a] == [c.case_id for c in b]
    assert [c.onset_date for c in a] == [c.onset_date for c in b]


def test_no_case_is_reported_before_onset(outbreak):
    cases, _ = outbreak
    assert all(c.reporting_delay_days >= 0 for c in cases)


def test_line_list_is_right_truncated(outbreak):
    """The most recent onset dates must be under-represented.

    Without this the nowcasting module has nothing to correct and its tests
    would pass against a flat line.
    """
    cases, _ = outbreak
    cut_off = max(c.report_date for c in cases)
    last_week = [c for c in cases if (cut_off - c.onset_date).days <= 7]
    prior_week = [c for c in cases if 8 <= (cut_off - c.onset_date).days <= 14]
    assert len(last_week) < len(prior_week)


def test_some_outcomes_are_still_pending(outbreak):
    """Otherwise the naive and resolved CFR would be identical by construction."""
    cases, _ = outbreak
    cfr = case_fatality_ratio(cases)
    assert cfr.unresolved > 0
    assert cfr.resolved > cfr.naive


def test_deaths_resolve_faster_than_recoveries(outbreak):
    cases, _ = outbreak
    died = [
        (c.outcome_date - c.onset_date).days
        for c in cases
        if c.outcome is Outcome.died and c.outcome_date
    ]
    recovered = [
        (c.outcome_date - c.onset_date).days
        for c in cases
        if c.outcome is Outcome.recovered and c.outcome_date
    ]
    assert sum(died) / len(died) < sum(recovered) / len(recovered)


def test_reports_never_land_on_a_weekend(outbreak):
    """Surveillance systems have working weeks, and the sawtooth is real."""
    cases, _ = outbreak
    assert all(c.report_date.weekday() < 5 for c in cases)


def test_all_case_ids_are_unique(outbreak):
    cases, _ = outbreak
    assert len({c.case_id for c in cases}) == len(cases)


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------

def test_store_round_trips_the_line_list(tmp_path, outbreak):
    cases, zones = outbreak
    store = Store(tmp_path / "t.db")
    written = store.replace_all(cases, zones)
    assert written == len(cases)

    loaded = store.cases()
    assert len(loaded) == len(cases)
    original = {c.case_id: c for c in cases}
    for case in loaded:
        source = original[case.case_id]
        assert case.onset_date == source.onset_date
        assert case.report_date == source.report_date
        assert case.outcome == source.outcome
        assert case.latitude == pytest.approx(source.latitude)


def test_replace_all_is_idempotent(tmp_path, outbreak):
    cases, zones = outbreak
    store = Store(tmp_path / "t.db")
    store.replace_all(cases, zones)
    store.replace_all(cases, zones)
    assert len(store.cases()) == len(cases)


def test_as_of_filters_on_report_date_not_onset(tmp_path, outbreak):
    """Reconstructing what the response could actually see on a past day."""
    cases, zones = outbreak
    store = Store(tmp_path / "t.db")
    store.replace_all(cases, zones)

    latest = store.latest_report_date()
    midpoint = latest - timedelta(days=30)
    visible = store.cases(as_of=midpoint)

    assert all(c.report_date <= midpoint for c in visible)
    # Cases with onset before the midpoint but reported after it must be absent,
    # which is the whole point of the distinction.
    hidden = [
        c for c in cases if c.onset_date <= midpoint and c.report_date > midpoint
    ]
    assert hidden, "the fixture should contain late-reported cases"
    visible_ids = {c.case_id for c in visible}
    assert not any(c.case_id in visible_ids for c in hidden)


def test_zone_filter(tmp_path, outbreak):
    cases, zones = outbreak
    store = Store(tmp_path / "t.db")
    store.replace_all(cases, zones)
    target = zones[0].name
    assert all(c.health_zone == target for c in store.cases(zone=target))


def test_classification_filter(tmp_path, outbreak):
    cases, zones = outbreak
    store = Store(tmp_path / "t.db")
    store.replace_all(cases, zones)
    confirmed = store.cases(classifications=[Classification.confirmed])
    assert confirmed
    assert all(c.classification is Classification.confirmed for c in confirmed)
    assert len(confirmed) < len(cases)


# --------------------------------------------------------------------------
# Spatial
# --------------------------------------------------------------------------

def test_zone_summary_covers_every_zone(outbreak):
    cases, zones = outbreak
    summaries = summarise_zones(cases, zones)
    assert {s.zone for s in summaries} == {z.name for z in zones}
    assert sum(s.cases for s in summaries) == len(cases)


def test_zone_summary_is_ordered_by_recent_activity(outbreak):
    cases, zones = outbreak
    recent = [s.cases_last_21_days for s in summarise_zones(cases, zones)]
    assert recent == sorted(recent, reverse=True)


def test_distance_to_treatment_centre_is_zero_at_a_centre(outbreak):
    cases, zones = outbreak
    centre = next(z for z in zones if z.has_treatment_centre)
    case = Case(
        case_id="AT_CENTRE",
        onset_date=SMALL.start,
        report_date=SMALL.start,
        classification=Classification.confirmed,
        health_zone=centre.name,
        latitude=centre.latitude,
        longitude=centre.longitude,
    )
    assert distance_to_nearest_treatment_centre(case, zones) == pytest.approx(0.0)
