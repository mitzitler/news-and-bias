"""Score today's live coverage with the newest batch model and write it to coverage_scores.

The stream job writes 15-minute state windows to ``live_coverage``. This job rolls them up to
state-day rows per hazard, scores them with ``score_coverage(source="live")`` and upserts the
result, so the dashboard's Model check can compare today's coverage with the prediction.

Live rows have no NOAA record yet, so the model scores them as having no confirmed impact: the
prediction is the coverage expected for that hazard from the day's news volume and the state's
population. ``unmapped_gdelt`` rows are skipped because the hazard has no NOAA counterpart.
"""

import os
import sys
import time
from argparse import ArgumentParser
from datetime import UTC, date, datetime
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from news_and_bias.batch.train import latest_model_dir, load_model, models_root, score_coverage
from news_and_bias.population import population_frame, population_path, read_population
from news_and_bias.serving.postgres import connect_postgres, upsert_coverage_scores

UNSCORED_TYPES = ("unmapped_gdelt",)
LIVE_TARGET = "article_count"
STATE_DAY_COLUMNS = (
    "state",
    "coverage_date",
    "disaster_type",
    "observed_article_count",
    "baseline_article_count",
)
STATE_DAY_SCHEMA = (
    "state string, coverage_date date, disaster_type string, "
    "observed_article_count long, baseline_article_count long"
)
# The day's news volume is summed from live_baseline, which has every state-window with news,
# including windows with no disaster article. Hazard counts come only from windows with a stored
# baseline, so a window whose baseline is missing (say, written before live_baseline existed)
# is left out of both sides instead of counting as zero news.
STATE_DAYS_SQL = """
WITH days AS (
    SELECT state, sum(baseline_article_count)::bigint AS baseline_article_count
    FROM live_baseline
    WHERE coverage_date = %(day)s
    GROUP BY state
)
SELECT l.state, l.coverage_date, l.disaster_type,
       sum(l.observed_article_count)::bigint AS observed_article_count,
       d.baseline_article_count
FROM live_coverage l
JOIN live_baseline b
  ON b.state = l.state AND b.window_start = l.window_start AND b.window_end = l.window_end
JOIN days d ON d.state = l.state
WHERE l.county_fips IS NULL AND l.coverage_date = %(day)s
  AND NOT (l.disaster_type = ANY(%(skip)s))
GROUP BY l.state, l.coverage_date, l.disaster_type, d.baseline_article_count
"""


def check_live_target(metadata: dict) -> None:
    """Live windows only count all-tag articles, so only an article_count model can score them."""
    target = metadata.get("target", LIVE_TARGET)
    if target != LIVE_TARGET:
        raise SystemExit(
            f"Model {metadata.get('version')} predicts {target}, but live rows only have "
            f"{LIVE_TARGET}; pass --model with an {LIVE_TARGET} model"
        )


def read_live_state_days(connection, day: date) -> list[dict]:
    """State-day totals per hazard from the live windows of one UTC day."""
    with connection.cursor() as cursor:
        cursor.execute(STATE_DAYS_SQL, {"day": day, "skip": list(UNSCORED_TYPES)})
        return [{column: row[column] for column in STATE_DAY_COLUMNS} for row in cursor]


def state_day_frame(spark: SparkSession, rows: list[dict]) -> DataFrame:
    return spark.createDataFrame(
        [tuple(row[column] for column in STATE_DAY_COLUMNS) for row in rows], STATE_DAY_SCHEMA
    )


def score_day(spark, model, version: str, day: date, population: DataFrame | None) -> int:
    """Score one day's live state rows and upsert them; returns the rows written."""
    with connect_postgres() as connection:
        rows = read_live_state_days(connection, day)
    if not rows:
        return 0
    scores = score_coverage(
        model,
        state_day_frame(spark, rows),
        target=LIVE_TARGET,
        source="live",
        model_version=version,
        population=population,
    )
    with connect_postgres() as connection:
        return upsert_coverage_scores(connection, scores.toLocalIterator())


def main() -> None:
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Model directory. Default: the newest under DATA_ROOT")
    parser.add_argument(
        "--population", type=Path, help="Census CSV. Default: the make population file"
    )
    parser.add_argument(
        "--date", type=date.fromisoformat, help="UTC day to score. Default: the current day"
    )
    parser.add_argument("--every", type=int, default=0, help="Rescore every N seconds")
    args = parser.parse_args()
    if args.every < 0:
        parser.error("--every must not be negative")

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Score live coverage")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        model_dir = args.model or latest_model_dir(spark)
        if model_dir is None:
            raise SystemExit(f"No trained model under {models_root()}; run make train")
        model, metadata = load_model(spark, model_dir)
        check_live_target(metadata)
        census = args.population or population_path()
        population = None
        if census.is_file():
            population = population_frame(spark, read_population(census)).cache()
        elif args.population:
            parser.error(f"{census} does not exist")
        while True:
            day = args.date or datetime.now(UTC).date()
            written = score_day(spark, model, metadata["version"], day, population)
            now = datetime.now(UTC)
            print(f"{now:%H:%M} UTC: scored {written} live rows for {day}", flush=True)
            if not args.every:
                break
            time.sleep(args.every)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
