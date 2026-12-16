-- Serving tables hold aggregates; raw GDELT and NOAA data stay in Parquet.
CREATE TABLE IF NOT EXISTS historical_daily (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL CHECK (btrim(disaster_type) <> ''),
    within_noaa_window BOOLEAN NOT NULL DEFAULT FALSE,
    noaa_event_count BIGINT NOT NULL DEFAULT 0 CHECK (noaa_event_count >= 0),
    noaa_event_types TEXT[] NOT NULL DEFAULT '{}',
    property_damage_usd NUMERIC(18, 2),
    crop_damage_usd NUMERIC(18, 2),
    deaths BIGINT,
    injuries BIGINT,
    observed_article_count BIGINT,
    article_count BIGINT,
    observed_source_count BIGINT,
    baseline_article_count BIGINT,
    observed_baseline_article_count BIGINT CHECK (observed_baseline_article_count >= 0),
    high_confidence_article_count BIGINT CHECK (high_confidence_article_count >= 0),
    gkg_files_received INTEGER,
    gkg_day_complete BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT historical_daily_counts_nonnegative CHECK (
        observed_article_count >= 0 AND article_count >= 0
        AND observed_source_count >= 0 AND baseline_article_count >= 0
        AND gkg_files_received BETWEEN 0 AND 96
    ),
    CONSTRAINT historical_daily_complete_count CHECK (
        article_count IS NULL OR gkg_day_complete
    ),
    CONSTRAINT historical_daily_complete_files CHECK (
        NOT gkg_day_complete OR gkg_files_received IS NOT DISTINCT FROM 96
    ),
    CONSTRAINT historical_daily_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type)
);

CREATE INDEX IF NOT EXISTS historical_daily_by_date
    ON historical_daily (coverage_date DESC, state, disaster_type);

CREATE TABLE IF NOT EXISTS historical_followup (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL CHECK (btrim(disaster_type) <> ''),
    event_start_date DATE NOT NULL,
    coverage_lag_days INTEGER NOT NULL,
    noaa_event_count BIGINT NOT NULL DEFAULT 0 CHECK (noaa_event_count >= 0),
    noaa_event_types TEXT[] NOT NULL DEFAULT '{}',
    property_damage_usd NUMERIC(18, 2),
    crop_damage_usd NUMERIC(18, 2),
    deaths BIGINT,
    injuries BIGINT,
    observed_article_count BIGINT,
    article_count BIGINT,
    observed_source_count BIGINT,
    baseline_article_count BIGINT,
    observed_baseline_article_count BIGINT CHECK (observed_baseline_article_count >= 0),
    high_confidence_article_count BIGINT CHECK (high_confidence_article_count >= 0),
    gkg_files_received INTEGER,
    gkg_day_complete BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT historical_followup_lag_matches_date CHECK (
        coverage_lag_days = coverage_date - event_start_date
        AND coverage_lag_days >= 0
    ),
    CONSTRAINT historical_followup_counts_nonnegative CHECK (
        observed_article_count >= 0 AND article_count >= 0
        AND observed_source_count >= 0 AND baseline_article_count >= 0
        AND gkg_files_received BETWEEN 0 AND 96
    ),
    CONSTRAINT historical_followup_complete_count CHECK (
        article_count IS NULL OR gkg_day_complete
    ),
    CONSTRAINT historical_followup_complete_files CHECK (
        NOT gkg_day_complete OR gkg_files_received IS NOT DISTINCT FROM 96
    ),
    CONSTRAINT historical_followup_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, event_start_date)
);

CREATE INDEX IF NOT EXISTS historical_followup_by_date
    ON historical_followup (coverage_date DESC, state, disaster_type);

CREATE INDEX IF NOT EXISTS historical_followup_by_event_start
    ON historical_followup (event_start_date DESC, state, disaster_type);

CREATE TABLE IF NOT EXISTS live_coverage (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL CHECK (btrim(disaster_type) <> ''),
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    observed_article_count BIGINT NOT NULL CHECK (observed_article_count >= 0),
    baseline_article_count BIGINT,
    observed_source_count BIGINT,
    high_confidence_article_count BIGINT CHECK (high_confidence_article_count >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT live_window_order CHECK (window_end > window_start),
    CONSTRAINT live_coverage_date_matches_window CHECK (
        coverage_date = (window_start AT TIME ZONE 'UTC')::date
    ),
    CONSTRAINT live_optional_counts_nonnegative CHECK (
        baseline_article_count >= 0 AND observed_source_count >= 0
    ),
    CONSTRAINT live_coverage_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, window_start, window_end)
);

CREATE INDEX IF NOT EXISTS live_coverage_by_date
    ON live_coverage (coverage_date DESC, state, disaster_type);

-- Every state-window with news, including windows with no disaster article, which have no
-- live_coverage row. Daily live news volume is summed from here, not from hazard rows.
CREATE TABLE IF NOT EXISTS live_baseline (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    coverage_date DATE NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    baseline_article_count BIGINT NOT NULL CHECK (baseline_article_count >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT live_baseline_window_order CHECK (window_end > window_start),
    CONSTRAINT live_baseline_date_matches_window CHECK (
        coverage_date = (window_start AT TIME ZONE 'UTC')::date
    ),
    CONSTRAINT live_baseline_key UNIQUE (state, window_start, window_end)
);

CREATE INDEX IF NOT EXISTS live_baseline_by_date ON live_baseline (coverage_date, state);

CREATE TABLE IF NOT EXISTS coverage_scores (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL CHECK (btrim(disaster_type) <> ''),
    source TEXT NOT NULL CHECK (source IN ('historical', 'live')),
    model_version TEXT NOT NULL CHECK (btrim(model_version) <> ''),
    predicted_article_count NUMERIC(18, 4) NOT NULL CHECK (predicted_article_count >= 0),
    observed_article_count BIGINT CHECK (observed_article_count >= 0),
    baseline_article_count BIGINT CHECK (baseline_article_count >= 0),
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT coverage_scores_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, source, model_version)
);

CREATE INDEX IF NOT EXISTS coverage_scores_by_date
    ON coverage_scores (coverage_date DESC, state, disaster_type);

-- disaster_type stores the lowercase hazards.py key, so "Flood" can never sit beside "flood".
-- Added by name so rerunning this file on an existing database adds it once.
DO $$
DECLARE
    table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'historical_daily', 'historical_followup', 'live_coverage', 'coverage_scores'
    ] LOOP
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint
            WHERE conrelid = to_regclass(table_name)
              AND conname = table_name || '_disaster_type_lowercase'
        ) THEN
            EXECUTE format(
                'ALTER TABLE %I ADD CONSTRAINT %I CHECK (disaster_type = lower(disaster_type))',
                table_name,
                table_name || '_disaster_type_lowercase'
            );
        END IF;
    END LOOP;
END
$$;

-- Query one geography view, never add county detail to its overlapping state totals.
CREATE OR REPLACE VIEW historical_daily_state AS
    SELECT *, 'state'::text AS geography_level FROM historical_daily WHERE county_fips IS NULL;
CREATE OR REPLACE VIEW historical_daily_county AS
    SELECT *, 'county'::text AS geography_level FROM historical_daily WHERE county_fips IS NOT NULL;
CREATE OR REPLACE VIEW historical_followup_state AS
    SELECT *, 'state'::text AS geography_level FROM historical_followup WHERE county_fips IS NULL;
CREATE OR REPLACE VIEW historical_followup_county AS
    SELECT *, 'county'::text AS geography_level FROM historical_followup WHERE county_fips IS NOT NULL;

-- Every GDELT article per state (or county) and day, about anything. historical_daily only has a
-- row when a hazard is active, so shares of the state's news must divide by this table instead.
CREATE TABLE IF NOT EXISTS historical_baseline (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    coverage_date DATE NOT NULL,
    baseline_article_count BIGINT CHECK (baseline_article_count >= 0),
    observed_baseline_article_count BIGINT CHECK (observed_baseline_article_count >= 0),
    gkg_files_received INTEGER CHECK (gkg_files_received BETWEEN 0 AND 96),
    gkg_day_complete BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT historical_baseline_complete_count CHECK (
        baseline_article_count IS NULL OR gkg_day_complete
    ),
    CONSTRAINT historical_baseline_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date)
);

CREATE INDEX IF NOT EXISTS historical_baseline_by_date
    ON historical_baseline (coverage_date DESC, state);

-- Where the loaded historical rows came from ('synthetic' from seed-dashboard, or a batch run).
CREATE TABLE IF NOT EXISTS serving_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Bundle 9: Census population estimates (state rows have county_fips NULL), for per-capita reads.
CREATE TABLE IF NOT EXISTS population_estimates (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    year INTEGER NOT NULL CHECK (year BETWEEN 1990 AND 2100),
    population BIGINT NOT NULL CHECK (population >= 0),
    vintage INTEGER NOT NULL,
    source TEXT NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT population_estimates_key UNIQUE NULLS NOT DISTINCT (state, county_fips, year)
);

-- Per-capita views: each coverage row gets the estimate for its own geography and year,
-- clamped to the loaded years (dates past the newest estimate use the newest one).
-- Dropped and recreated so they pick up any columns later added to the base tables.
DROP VIEW IF EXISTS historical_daily_per_capita;
CREATE VIEW historical_daily_per_capita AS
    WITH bounds AS (SELECT min(year) AS low, max(year) AS high FROM population_estimates)
    SELECT
        h.*,
        p.population,
        p.year AS population_year,
        CASE WHEN p.population > 0 THEN h.article_count * 100000.0 / p.population END
            AS articles_per_100k,
        CASE WHEN p.population > 0 THEN h.observed_article_count * 100000.0 / p.population END
            AS observed_articles_per_100k
    FROM historical_daily AS h
    CROSS JOIN bounds AS b
    LEFT JOIN population_estimates AS p
        ON p.state = h.state
        AND p.county_fips IS NOT DISTINCT FROM h.county_fips
        AND p.year = LEAST(GREATEST(EXTRACT(YEAR FROM h.coverage_date)::int, b.low), b.high);

DROP VIEW IF EXISTS historical_followup_per_capita;
CREATE VIEW historical_followup_per_capita AS
    WITH bounds AS (SELECT min(year) AS low, max(year) AS high FROM population_estimates)
    SELECT
        h.*,
        p.population,
        p.year AS population_year,
        CASE WHEN p.population > 0 THEN h.article_count * 100000.0 / p.population END
            AS articles_per_100k,
        CASE WHEN p.population > 0 THEN h.observed_article_count * 100000.0 / p.population END
            AS observed_articles_per_100k
    FROM historical_followup AS h
    CROSS JOIN bounds AS b
    LEFT JOIN population_estimates AS p
        ON p.state = h.state
        AND p.county_fips IS NOT DISTINCT FROM h.county_fips
        AND p.year = LEAST(GREATEST(EXTRACT(YEAR FROM h.coverage_date)::int, b.low), b.high);
