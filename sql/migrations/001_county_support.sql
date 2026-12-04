-- Existing state totals keep a null county; no rows need to be removed.
DO $$
DECLARE
    target RECORD;
    oldKey RECORD;
BEGIN
    FOR target IN
        SELECT * FROM (VALUES
            ('historical_coverage', 'historical_coverage_key',
             ARRAY['state', 'coverage_date', 'disaster_type', 'event_start_date'],
             'state, county_fips, coverage_date, disaster_type, event_start_date'),
            ('live_coverage', 'live_coverage_key',
             ARRAY['state', 'coverage_date', 'disaster_type', 'window_start', 'window_end'],
             'state, county_fips, coverage_date, disaster_type, window_start, window_end'),
            ('coverage_scores', 'coverage_scores_key',
             ARRAY['state', 'coverage_date', 'disaster_type', 'source', 'model_version'],
             'state, county_fips, coverage_date, disaster_type, source, model_version')
        ) AS tables(table_name, key_name, old_columns, new_columns)
    LOOP
        EXECUTE format(
            'ALTER TABLE %I ADD COLUMN IF NOT EXISTS county_fips TEXT, '
            'ADD COLUMN IF NOT EXISTS county_name TEXT', target.table_name
        );
        FOR oldKey IN
            SELECT constraintInfo.conname
            FROM pg_constraint AS constraintInfo
            WHERE constraintInfo.conrelid = to_regclass(target.table_name)
              AND constraintInfo.contype IN ('p', 'u')
              AND (
                  SELECT array_agg(attribute.attname::text ORDER BY columnInfo.position)
                  FROM unnest(constraintInfo.conkey) WITH ORDINALITY
                      AS columnInfo(number, position)
                  JOIN pg_attribute AS attribute
                    ON attribute.attrelid = constraintInfo.conrelid
                   AND attribute.attnum = columnInfo.number
              ) = target.old_columns
        LOOP
            EXECUTE format('ALTER TABLE %I DROP CONSTRAINT %I',
                           target.table_name, oldKey.conname);
        END LOOP;
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint
            WHERE conrelid = to_regclass(target.table_name) AND conname = target.key_name
        ) THEN
            EXECUTE format('ALTER TABLE %I ADD CONSTRAINT %I UNIQUE NULLS NOT DISTINCT (%s)',
                           target.table_name, target.key_name, target.new_columns);
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint
            WHERE conrelid = to_regclass(target.table_name)
              AND conname = target.table_name || '_county_valid'
        ) THEN
            EXECUTE format(
                'ALTER TABLE %I ADD CONSTRAINT %I CHECK '
                '((county_fips IS NULL OR county_fips ~ ''^[0-9]{5}$'') '
                'AND (county_name IS NULL OR county_fips IS NOT NULL))',
                target.table_name, target.table_name || '_county_valid'
            );
        END IF;
    END LOOP;
END $$;

ALTER TABLE historical_coverage ADD COLUMN IF NOT EXISTS
    observed_baseline_article_count BIGINT CHECK (observed_baseline_article_count >= 0);
