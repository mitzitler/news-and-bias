import json
import math
import random
import sys
from datetime import date, timedelta

import pytest
from pyspark.sql import SparkSession

from news_and_bias.batch.train import (
    baseline_rate,
    discover_runs,
    evaluate,
    latest_model_dir,
    load_latest_model,
    read_daily,
    score_coverage,
    split_by_date,
    train_model,
    training_rows,
)
from news_and_bias.population import parse_population, population_frame
from news_and_bias.serving.postgres import SCORE_COLUMNS

DAILY_SCHEMA = (
    "state string, county_fips string, county_name string, coverage_date date, "
    "disaster_type string, within_noaa_window boolean, noaa_event_count long, "
    "property_damage_usd double, crop_damage_usd double, deaths long, injuries long, "
    "observed_article_count long, article_count long, baseline_article_count long, "
    "high_confidence_article_count long"
)


@pytest.fixture(scope="module")
def spark():
    import os

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield session


def poisson(rng: random.Random, mean: float) -> int:
    # Knuth's method; the means here stay small enough for it to be exact and quick.
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def synthetic_daily(
    n_days: int = 40, seed: int = 7, state_factor: dict[str, float] | None = None
) -> list[tuple]:
    """Coverage grows with baseline volume and damage; floods draw more than heat.

    ``state_factor`` scales one state's coverage, to plant a known under-covered state.
    """
    rng = random.Random(seed)
    rows = []
    start = date(2025, 7, 1)
    for offset in range(n_days):
        day = start + timedelta(days=offset)
        for state in ("TX", "CA", "FL", "NY"):
            for hazard, rate in (("flood", 0.004), ("heat", 0.0015)):
                baseline = rng.randint(2_000, 9_000)
                hit = rng.random() < 0.4
                damage = float(rng.choice([1e4, 1e5, 1e6, 1e7])) if hit else None
                deaths = rng.randint(0, 3) if hit else None
                boost = 1 + 0.25 * math.log1p(damage or 0) / math.log(10)
                factor = (state_factor or {}).get(state, 1.0)
                count = poisson(rng, baseline * rate * boost * factor)
                rows.append(
                    (
                        state,
                        None,
                        None,
                        day,
                        hazard,
                        hit,
                        1 if hit else 0,
                        damage,
                        0.0 if hit else None,
                        deaths,
                        0 if hit else None,
                        count,
                        count,
                        baseline,
                        None,
                    )
                )
    # County detail and incomplete days are never training rows.
    rows.append(("TX", "48201", "HARRIS", start, "flood", True, 1, 1e6, 0.0, 0, 0, 5, 5, 900, None))
    rows.append(("TX", None, None, start - timedelta(days=1), "flood", False, 0, None, None,
                 None, None, 3, None, 1_000, None))  # fmt: skip
    return rows


def test_training_rows_keep_complete_state_days(spark):
    daily = spark.createDataFrame(synthetic_daily(n_days=2), DAILY_SCHEMA)
    rows = training_rows(daily).collect()
    assert len(rows) == 2 * 4 * 2
    assert all(row.county_fips is None and row.label is not None for row in rows)
    no_impact = next(row for row in rows if not row.within_noaa_window)
    assert no_impact.log_damage_usd == 0 and no_impact.log_deaths == 0
    with pytest.raises(ValueError, match="target"):
        training_rows(daily, "observed_article_count")


def test_train_save_load_and_score(spark, tmp_path):
    daily = spark.createDataFrame(synthetic_daily(), DAILY_SCHEMA)
    models = tmp_path / "models"
    output, model, metadata = train_model(daily, str(models), version="20251201T000000Z")

    assert output.endswith("20251201T000000Z")
    saved = json.loads((tmp_path / "models/20251201T000000Z/metadata.json").read_text())
    assert saved["training_rows"] == 40 * 4 * 2
    assert saved["holdout_metrics"]["rows"] > 0
    # The model should beat a flat share-of-baseline guess, since hazard and damage matter.
    holdout = saved["holdout_metrics"]
    # The holdout is the last 7 dates (Aug 3-9), never days that are also in training.
    assert saved["holdout_method"] == "last_dates"
    assert saved["holdout_start_date"] == "2025-08-03"
    assert holdout["rows"] == 7 * 4 * 2
    train, _, _ = split_by_date(training_rows(daily), 7)
    assert saved["holdout_naive_rate"] == pytest.approx(baseline_rate(train))
    # State is left out by default so the residuals can still show state gaps.
    assert saved["categorical_features"] == ["disaster_type"]
    assert "log_population" not in saved["numeric_features"]
    assert saved["in_sample_naive_rate"] == pytest.approx(baseline_rate(training_rows(daily)))
    assert holdout["mean_poisson_deviance"] < holdout["naive_mean_poisson_deviance"]
    assert saved["numeric_coefficients"]["log_baseline"] > 0
    assert saved["numeric_coefficients"]["log_damage_usd"] > 0

    # A directory without metadata.json is an interrupted run and is skipped.
    (models / "29990101T000000Z").mkdir()
    assert latest_model_dir(spark, str(tmp_path)).endswith("20251201T000000Z")
    loaded, loaded_metadata = load_latest_model(spark, str(tmp_path))
    assert loaded_metadata["version"] == "20251201T000000Z"

    day = date(2025, 9, 1)
    live = spark.createDataFrame(
        [
            ("TX", day, "flood", 40, 5_000),
            ("TX", day, "heat", 40, 5_000),
            ("WY", day, "earthquake", 1, 2_000),  # unseen state and hazard still score
            ("CA", day, "flood", 3, None),  # no baseline: not scored
        ],
        "state string, coverage_date date, disaster_type string, "
        "observed_article_count long, baseline_article_count long",
    )
    scores = {
        (row.state, row.disaster_type): row
        for row in score_coverage(
            loaded, live, source="live", model_version=loaded_metadata["version"]
        ).collect()
    }
    assert set(scores) == {("TX", "flood"), ("TX", "heat"), ("WY", "earthquake")}
    flood = scores[("TX", "flood")]
    assert tuple(flood.asDict()) == SCORE_COLUMNS
    assert flood.source == "live" and flood.observed_article_count == 40
    assert flood.predicted_article_count > scores[("TX", "heat")].predicted_article_count > 0

    damaged = spark.createDataFrame(
        [("TX", None, None, day, "flood", True, 1, d, 0.0, 0, 0, 10, 10, 5_000, None)
         for d in (1e4, 1e7)],
        DAILY_SCHEMA,
    )  # fmt: skip
    low, high = (
        row.predicted_article_count
        for row in score_coverage(model, damaged, source="historical", model_version="v")
        .orderBy("predicted_article_count")
        .collect()
    )
    assert high > low

    # Historical scores report the complete-day target, so a partial day is never "missing".
    partial = spark.createDataFrame(
        [("TX", None, None, day, "flood", False, 0, None, None, None, None, 4, None, 5_000, 2)],
        DAILY_SCHEMA,
    )
    [historical] = score_coverage(model, partial, source="historical", model_version="v").collect()
    assert historical.observed_article_count is None
    [high_confidence] = score_coverage(
        model,
        partial,
        source="historical",
        model_version="v",
        target="high_confidence_article_count",
    ).collect()
    assert high_confidence.observed_article_count == 2
    with pytest.raises(ValueError, match="target"):
        score_coverage(model, partial, source="live", model_version="v", target="deaths")
    with pytest.raises(ValueError, match="source"):
        score_coverage(model, damaged, source="batch", model_version="v")


def test_too_few_rows_is_an_error(spark, tmp_path):
    daily = spark.createDataFrame(synthetic_daily(n_days=1), DAILY_SCHEMA)
    with pytest.raises(ValueError, match="at least 30"):
        train_model(daily, str(tmp_path / "models"))
    assert not (tmp_path / "models").exists()


def test_discover_and_read_runs_prefer_newest(spark, tmp_path):
    base = tmp_path / "curated/disaster_coverage"
    day = date(2025, 7, 5)

    def write_run(date_range: str, run: str, count: int) -> str:
        path = base / date_range / run
        spark.createDataFrame(
            [("TX", None, None, day, "flood", False, 0, None, None, None, None, count, count,
              1_000, None)],
            DAILY_SCHEMA,
        ).write.parquet(str(path / "daily"))  # fmt: skip
        (path / "followup").mkdir()
        (path / "followup/_SUCCESS").touch()
        return str(path)

    old = write_run("2025-07-05_2025-07-05", "run-a", 1)
    new = write_run("2025-07-05_2025-07-06", "run-b", 2)
    incomplete = base / "2025-07-07_2025-07-07/run-c/daily"
    incomplete.mkdir(parents=True)

    runs = discover_runs(spark, str(tmp_path))
    assert [run.rsplit("/", 2)[-2:] for run in runs] == [
        old.rsplit("/", 2)[-2:],
        new.rsplit("/", 2)[-2:],
    ]
    assert discover_runs(spark, str(tmp_path / "missing")) == []
    # A URI root (as with hdfs:// or gs://) goes through Hadoop's FileSystem, not local paths.
    assert len(discover_runs(spark, f"file://{tmp_path}")) == 2
    rows = read_daily(spark, runs).collect()
    assert [row.article_count for row in rows] == [2]
    with pytest.raises(ValueError, match="_SUCCESS"):
        read_daily(spark, [str(incomplete.parent)])


def test_historical_scores_round_trip_through_postgres(spark, tmp_path):
    import os
    from uuid import uuid4

    from psycopg import sql

    from news_and_bias.serving.postgres import (
        connect_postgres,
        initialize_postgres,
        read_coverage_scores,
        upsert_coverage_scores,
    )

    if not os.getenv("POSTGRES_TEST_DSN"):
        pytest.skip("Set POSTGRES_TEST_DSN")
    daily = spark.createDataFrame(synthetic_daily(n_days=10), DAILY_SCHEMA)
    _, model, metadata = train_model(daily, str(tmp_path / "models"), holdout_days=0)
    scores = score_coverage(
        model, daily, source="historical", model_version=metadata["version"]
    ).collect()
    with connect_postgres(os.environ["POSTGRES_TEST_DSN"]) as connection:
        with connection.cursor() as cursor:
            schema_name = f"test_{uuid4().hex}"
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        try:
            initialize_postgres(connection)
            assert upsert_coverage_scores(connection, scores) == len(scores)
            # Rescoring the same model version replaces rows instead of duplicating them.
            assert upsert_coverage_scores(connection, scores) == len(scores)
            stored = read_coverage_scores(
                connection, date(2025, 6, 1), date(2025, 12, 31), geography="all"
            )
            assert len(stored) == len(scores)
            assert {row["model_version"] for row in stored} == {metadata["version"]}
            assert sum(1 for row in stored if row["county_fips"] is not None) == 1
        finally:
            connection.rollback()


def test_live_state_days_score_as_live_rows(spark, tmp_path):
    from news_and_bias.stream.score_live import state_day_frame

    daily = spark.createDataFrame(synthetic_daily(n_days=10), DAILY_SCHEMA)
    _, model, metadata = train_model(daily, str(tmp_path / "models"), holdout_days=0)
    rows = [
        {
            "state": "TX",
            "coverage_date": date(2030, 1, 15),
            "disaster_type": "flood",
            "observed_article_count": 12,
            "baseline_article_count": 3_000,
        }
    ]
    [score] = score_coverage(
        model, state_day_frame(spark, rows), source="live", model_version=metadata["version"]
    ).collect()
    assert score.source == "live" and score.county_fips is None
    assert score.observed_article_count == 12 and score.baseline_article_count == 3_000
    assert score.predicted_article_count > 0


def test_holdout_comparator_keeps_the_training_rate(spark):
    train = spark.createDataFrame([(10.0, 100.0)], "label double, baseline_article_count double")
    test = spark.createDataFrame(
        [(100.0, 100.0, 10.0), (100.0, 100.0, 10.0)],
        "label double, baseline_article_count double, prediction double",
    )
    rate = baseline_rate(train)
    assert rate == 0.1
    metrics = evaluate(test, naive_rate=rate)
    assert metrics["naive_rmse"] == pytest.approx(90)
    assert metrics["naive_mean_poisson_deviance"] == pytest.approx(metrics["mean_poisson_deviance"])


def test_new_snapshot_removes_old_keys_and_empty_dates(spark, tmp_path):
    schema = (
        "state string, county_fips string, coverage_date date, "
        "disaster_type string, article_count long"
    )

    def write(bounds, name, rows):
        run = tmp_path / bounds / name
        spark.createDataFrame(rows, schema).write.parquet(str(run / "daily"))
        return run.as_uri()

    old = write(
        "2025-07-01_2025-07-31",
        "run-old",
        [
            ("TX", None, date(2025, 7, 4), "flood", 9),
            ("TX", None, date(2025, 7, 5), "thunderstorm_wind", 99),
            ("TX", "48201", date(2025, 7, 5), "thunderstorm_wind", 40),
            ("TX", None, date(2025, 7, 6), "heat", 8),
            ("TX", None, date(2025, 7, 20), "flood", 7),
        ],
    )
    new = write(
        "2025-07-05_2025-07-19",
        "run-new",
        [
            ("TX", None, date(2025, 7, 5), "severe_storm", 2),
        ],
    )
    empty = write("2025-07-20_2025-07-20", "run-empty", [])
    rows = read_daily(spark, [old, new, empty]).orderBy("coverage_date").collect()
    assert [(r.coverage_date, r.disaster_type, r.article_count) for r in rows] == [
        (date(2025, 7, 4), "flood", 9),
        (date(2025, 7, 5), "severe_storm", 2),
    ]
    out_of_range = write(
        "2025-07-01_2025-07-01",
        "run-invalid",
        [
            ("TX", None, date(2025, 7, 2), "flood", 1),
        ],
    )
    with pytest.raises(ValueError, match="outside the declared range"):
        read_daily(spark, [out_of_range])
    no_bounds = write("copied-run", "run-unknown", [])
    with pytest.raises(ValueError, match="parent directory"):
        read_daily(spark, [no_bounds])


def test_date_split_never_shares_a_day(spark):
    rows = training_rows(spark.createDataFrame(synthetic_daily(n_days=10), DAILY_SCHEMA))
    train, test, start = split_by_date(rows, 3)
    train_dates = {row.coverage_date for row in train.select("coverage_date").collect()}
    test_dates = {row.coverage_date for row in test.select("coverage_date").collect()}
    assert start == date(2025, 7, 8)
    assert test_dates == {date(2025, 7, 8), date(2025, 7, 9), date(2025, 7, 10)}
    assert max(train_dates) < min(test_dates)
    # Too few dates (or 0) means no holdout rather than an empty training set.
    assert split_by_date(rows, 10)[2] is None
    assert split_by_date(rows, 0)[2] is None


def _state_ratio(spark, tmp_path, name, categorical):
    """observed / expected for FL, which the synthetic data covers at half the normal rate."""
    daily = spark.createDataFrame(
        synthetic_daily(n_days=40, state_factor={"FL": 0.5}), DAILY_SCHEMA
    )
    _, model, _ = train_model(
        daily, str(tmp_path / name), categorical=categorical, holdout_days=0, reg_param=0.0
    )
    scored = score_coverage(model, daily, source="historical", model_version="v")
    totals = (
        scored.where("state = 'FL' AND observed_article_count IS NOT NULL")
        .agg({"observed_article_count": "sum", "predicted_article_count": "sum"})
        .first()
    )
    return totals["sum(observed_article_count)"] / totals["sum(predicted_article_count)"]


def test_state_dummies_would_hide_an_under_covered_state(spark, tmp_path):
    # Mitzi's PR 15 review: with a log link, a state intercept absorbs the state's gap.
    with_state = _state_ratio(spark, tmp_path, "with_state", ("state", "disaster_type"))
    default = _state_ratio(spark, tmp_path, "default", ("disaster_type",))
    assert with_state == pytest.approx(1.0, abs=0.02)
    assert default < 0.75


def test_population_feature_is_trained_and_required_to_score(spark, tmp_path):
    from news_and_bias.population import add_population

    census = population_frame(
        spark,
        parse_population(
            "SUMLEV,STATE,COUNTY,CTYNAME,POPESTIMATE2025\n"
            "040,48,000,Texas,31709821\n040,06,000,California,39431263\n"
            "040,12,000,Florida,23372215\n040,36,000,New York,19867248\n"
        ),
    )
    daily = add_population(spark.createDataFrame(synthetic_daily(), DAILY_SCHEMA), census)
    _, model, metadata = train_model(daily, str(tmp_path / "models"), holdout_days=0)
    assert metadata["numeric_features"][-1] == "log_population"
    assert "log_population" in metadata["numeric_coefficients"]

    day = date(2025, 9, 1)
    live = spark.createDataFrame(
        [("TX", day, "flood", 40, 5_000), ("WY", day, "flood", 1, 2_000)],
        "state string, coverage_date date, disaster_type string, "
        "observed_article_count long, baseline_article_count long",
    )
    with pytest.raises(ValueError, match="population"):
        score_coverage(model, live, source="live", model_version="v")
    scored = score_coverage(model, live, source="live", model_version="v", population=census)
    # WY has no estimate in this table, so it is not scored instead of being scored as 0 people.
    assert [row.state for row in scored.collect()] == ["TX"]


def test_high_confidence_target_skips_incomplete_days(spark):
    rows = spark.createDataFrame(
        [
            ("TX", None, date(2025, 7, 5), "flood", 10, 4, 1_000, True),
            ("TX", None, date(2025, 7, 6), "flood", None, 2, 1_000, False),
        ],
        "state string, county_fips string, coverage_date date, disaster_type string, "
        "article_count long, high_confidence_article_count long, "
        "baseline_article_count long, gkg_day_complete boolean",
    )
    kept = training_rows(rows, "high_confidence_article_count").collect()
    assert [row.coverage_date for row in kept] == [date(2025, 7, 5)]
