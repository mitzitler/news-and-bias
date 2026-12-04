-- Serving tables hold aggregates; raw GDELT and NOAA data stay in Parquet.
CREATE TABLE IF NOT EXISTS historical_coverage (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL,
    event_start_date DATE,
    coverage_lag_days INTEGER,
    noaa_event_count BIGINT NOT NULL DEFAULT 0 CHECK (noaa_event_count >= 0),
    property_damage_usd NUMERIC(18, 2),
    crop_damage_usd NUMERIC(18, 2),
    deaths BIGINT,
    injuries BIGINT,
    observed_article_count BIGINT,
    article_count BIGINT,
    observed_source_count BIGINT,
    baseline_article_count BIGINT,
    observed_baseline_article_count BIGINT CHECK (observed_baseline_article_count >= 0),
    gkg_files_received INTEGER,
    gkg_day_complete BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT historical_lag_matches_date CHECK (
        (event_start_date IS NULL AND coverage_lag_days IS NULL)
        OR (
            event_start_date IS NOT NULL
            AND coverage_lag_days IS NOT NULL
            AND coverage_lag_days = coverage_date - event_start_date
            AND coverage_lag_days >= 0
        )
    ),
    CONSTRAINT historical_counts_nonnegative CHECK (
        observed_article_count >= 0 AND article_count >= 0
        AND observed_source_count >= 0 AND baseline_article_count >= 0
        AND gkg_files_received BETWEEN 0 AND 96
    ),
    CONSTRAINT historical_complete_count CHECK (
        article_count IS NULL OR gkg_day_complete
    ),
    CONSTRAINT historical_complete_files CHECK (
        NOT gkg_day_complete OR gkg_files_received IS NOT DISTINCT FROM 96
    ),
    CONSTRAINT historical_coverage_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, event_start_date)
);

CREATE INDEX IF NOT EXISTS historical_coverage_by_date
    ON historical_coverage (coverage_date DESC, state, disaster_type);

CREATE TABLE IF NOT EXISTS live_coverage (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    observed_article_count BIGINT NOT NULL CHECK (observed_article_count >= 0),
    baseline_article_count BIGINT,
    observed_source_count BIGINT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT live_window_order CHECK (window_end > window_start),
    CONSTRAINT live_optional_counts_nonnegative CHECK (
        baseline_article_count >= 0 AND observed_source_count >= 0
    ),
    CONSTRAINT live_coverage_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, window_start, window_end)
);

CREATE INDEX IF NOT EXISTS live_coverage_by_date
    ON live_coverage (coverage_date DESC, state, disaster_type);

CREATE TABLE IF NOT EXISTS coverage_scores (
    state TEXT NOT NULL CHECK (state ~ '^[A-Z]{2}$'),
    county_fips TEXT CHECK (county_fips ~ '^[0-9]{5}$'),
    county_name TEXT CHECK (county_name IS NULL OR county_fips IS NOT NULL),
    coverage_date DATE NOT NULL,
    disaster_type TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('historical', 'live')),
    model_version TEXT NOT NULL,
    predicted_article_count NUMERIC(18, 4) NOT NULL CHECK (predicted_article_count >= 0),
    observed_article_count BIGINT CHECK (observed_article_count >= 0),
    baseline_article_count BIGINT CHECK (baseline_article_count >= 0),
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT coverage_scores_key UNIQUE NULLS NOT DISTINCT
        (state, county_fips, coverage_date, disaster_type, source, model_version)
);

CREATE INDEX IF NOT EXISTS coverage_scores_by_date
    ON coverage_scores (coverage_date DESC, state, disaster_type);
