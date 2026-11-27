"""Persistence.

SQLite, not PostGIS, for the default local run. That is a right-sizing
decision and it is worth stating rather than hiding: an outbreak line list is
thousands of rows, not millions, and the spatial operations the response
actually needs are aggregation by health zone and distance to the nearest
treatment centre. Both are exact in a few lines of Python at this scale, and
neither justifies making a reviewer stand up a spatial database before they
can run the code.

``docs/postgis-schema.sql`` carries the deployment schema for when it does
not fit in memory, or when other systems need to query the same store. The
repository interface below is the seam: swapping the backend does not touch
the analytics.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence

from .models import Case, Classification, HealthZone, Outcome

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id          TEXT PRIMARY KEY,
    onset_date       TEXT NOT NULL,
    report_date      TEXT NOT NULL,
    classification   TEXT NOT NULL,
    outcome          TEXT NOT NULL,
    outcome_date     TEXT,
    age_years        INTEGER,
    sex              TEXT,
    health_zone      TEXT NOT NULL,
    latitude         REAL NOT NULL,
    longitude        REAL NOT NULL,
    infector_case_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_cases_onset ON cases(onset_date);
CREATE INDEX IF NOT EXISTS idx_cases_report ON cases(report_date);
CREATE INDEX IF NOT EXISTS idx_cases_zone ON cases(health_zone);

CREATE TABLE IF NOT EXISTS health_zones (
    name                 TEXT PRIMARY KEY,
    population           INTEGER NOT NULL,
    latitude             REAL NOT NULL,
    longitude            REAL NOT NULL,
    has_treatment_centre INTEGER NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path = "data/outbreak.db") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    # -- writes -----------------------------------------------------------

    def replace_all(self, cases: Iterable[Case], zones: Iterable[HealthZone]) -> int:
        rows = [
            (
                c.case_id,
                c.onset_date.isoformat(),
                c.report_date.isoformat(),
                c.classification.value,
                c.outcome.value,
                c.outcome_date.isoformat() if c.outcome_date else None,
                c.age_years,
                c.sex,
                c.health_zone,
                c.latitude,
                c.longitude,
                c.infector_case_id,
            )
            for c in cases
        ]
        zone_rows = [
            (z.name, z.population, z.latitude, z.longitude, int(z.has_treatment_centre))
            for z in zones
        ]
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM cases")
            conn.execute("DELETE FROM health_zones")
            conn.executemany(
                "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows
            )
            conn.executemany("INSERT INTO health_zones VALUES (?,?,?,?,?)", zone_rows)
        return len(rows)

    # -- reads ------------------------------------------------------------

    def cases(
        self,
        zone: str | None = None,
        classifications: Sequence[Classification] | None = None,
        as_of: date | None = None,
    ) -> list[Case]:
        """Cases known to the system.

        ``as_of`` filters on report_date, not onset_date. That is what makes
        it possible to reconstruct exactly what the response could see on a
        past day, which is the only fair way to evaluate whether an estimate
        would have been useful at the time.
        """
        sql = "SELECT * FROM cases WHERE 1=1"
        params: list[object] = []
        if zone:
            sql += " AND health_zone = ?"
            params.append(zone)
        if classifications:
            sql += f" AND classification IN ({','.join('?' * len(classifications))})"
            params.extend(c.value for c in classifications)
        if as_of:
            sql += " AND report_date <= ?"
            params.append(as_of.isoformat())
        sql += " ORDER BY onset_date, case_id"

        with closing(self._connect()) as conn:
            return [_to_case(row) for row in conn.execute(sql, params)]

    def zones(self) -> list[HealthZone]:
        with closing(self._connect()) as conn:
            return [
                HealthZone(
                    name=row["name"],
                    population=row["population"],
                    latitude=row["latitude"],
                    longitude=row["longitude"],
                    has_treatment_centre=bool(row["has_treatment_centre"]),
                )
                for row in conn.execute("SELECT * FROM health_zones ORDER BY name")
            ]

    def latest_report_date(self) -> date | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT MAX(report_date) AS d FROM cases").fetchone()
        return date.fromisoformat(row["d"]) if row and row["d"] else None


def _to_case(row: sqlite3.Row) -> Case:
    return Case(
        case_id=row["case_id"],
        onset_date=date.fromisoformat(row["onset_date"]),
        report_date=date.fromisoformat(row["report_date"]),
        classification=Classification(row["classification"]),
        outcome=Outcome(row["outcome"]),
        outcome_date=date.fromisoformat(row["outcome_date"]) if row["outcome_date"] else None,
        age_years=row["age_years"],
        sex=row["sex"],
        health_zone=row["health_zone"],
        latitude=row["latitude"],
        longitude=row["longitude"],
        infector_case_id=row["infector_case_id"],
    )
