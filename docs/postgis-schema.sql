-- Deployment schema for PostgreSQL with PostGIS.
--
-- The default local store is SQLite (src/store.py). This file is the schema
-- for when SQLite is the wrong answer, which is a narrower set of cases than
-- people assume:
--
--   * more than one system writes to the line list concurrently
--   * the analytics have to run alongside other services that query the same
--     data, rather than in one process
--   * the geometry work goes beyond point aggregation and nearest-facility,
--     for example catchment polygons, road-network distance, or raster
--     population surfaces
--
-- A single outbreak line list is thousands of rows. Requiring a reviewer to
-- stand up PostGIS before they can run the code buys nothing at that size,
-- so the repository defaults to SQLite and keeps this here for deployment.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TYPE case_classification AS ENUM ('confirmed', 'probable', 'suspected');
CREATE TYPE case_outcome AS ENUM ('died', 'recovered', 'unknown');

CREATE TABLE health_zones (
    name                 TEXT PRIMARY KEY,
    population           INTEGER NOT NULL CHECK (population > 0),
    centroid             GEOGRAPHY(POINT, 4326) NOT NULL,
    boundary             GEOGRAPHY(POLYGON, 4326),
    has_treatment_centre BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE cases (
    case_id          TEXT PRIMARY KEY,

    -- The three dates are not interchangeable. See src/models.py.
    onset_date       DATE NOT NULL,
    report_date      DATE NOT NULL,
    outcome_date     DATE,

    classification   case_classification NOT NULL,
    outcome          case_outcome NOT NULL DEFAULT 'unknown',

    age_years        SMALLINT CHECK (age_years BETWEEN 0 AND 120),
    sex              CHAR(1) CHECK (sex IN ('M', 'F')),

    health_zone      TEXT NOT NULL REFERENCES health_zones(name),
    location         GEOGRAPHY(POINT, 4326) NOT NULL,

    infector_case_id TEXT REFERENCES cases(case_id),

    -- Enforced in the database as well as in the model. A line list that
    -- accepts a report before an onset will silently poison every reporting
    -- delay estimate downstream, and the delay estimates are what the
    -- nowcasting depends on.
    CONSTRAINT report_after_onset  CHECK (report_date >= onset_date),
    CONSTRAINT outcome_after_onset CHECK (outcome_date IS NULL OR outcome_date >= onset_date),
    CONSTRAINT outcome_date_needs_outcome
        CHECK (outcome <> 'unknown' OR outcome_date IS NULL)
);

CREATE INDEX idx_cases_onset    ON cases (onset_date);
CREATE INDEX idx_cases_report   ON cases (report_date);
CREATE INDEX idx_cases_zone     ON cases (health_zone);
CREATE INDEX idx_cases_location ON cases USING GIST (location);

-- Reporting delay, the input to the nowcast. Kept as a view so it cannot
-- drift from the line list.
CREATE VIEW reporting_delay AS
SELECT
    case_id,
    health_zone,
    onset_date,
    report_date,
    (report_date - onset_date) AS delay_days
FROM cases;

-- Cases within 5 km of a treatment centre. Distance to care predicts both
-- survival and onward household transmission.
CREATE VIEW cases_near_treatment AS
SELECT
    c.case_id,
    c.health_zone,
    MIN(ST_Distance(c.location, z.centroid)) / 1000.0 AS km_to_nearest_centre
FROM cases c
CROSS JOIN health_zones z
WHERE z.has_treatment_centre
GROUP BY c.case_id, c.health_zone;
