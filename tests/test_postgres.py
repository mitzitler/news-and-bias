"""Run with POSTGRES_TEST_DSN against an isolated Postgres instance."""

import os
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from news_and_bias.serving.postgres import (
    HISTORICAL_COLUMNS,
    _prepareRow,
    connectPostgres,
    initializePostgres,
    readCoverageScores,
    readHistoricalCoverage,
    readLiveCoverage,
    upsertCoverageScores,
    upsertHistoricalCoverage,
    upsertLiveCoverage,
)


@pytest.fixture
def schemaConnection():
    if not os.getenv("POSTGRES_TEST_DSN"):
        pytest.skip("Set POSTGRES_TEST_DSN")
    with connectPostgres(os.environ["POSTGRES_TEST_DSN"]) as connection:
        schemaName = f"test_{uuid4().hex}"
        with connection.cursor() as cursor:
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schemaName)))
            # Everything in this schema is rolled back when the test finishes.
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schemaName))
            )
        try:
            yield connection
        finally:
            connection.rollback()


@pytest.fixture
def pgConnection(schemaConnection):
    initializePostgres(schemaConnection)
    return schemaConnection


def testServingContract(pgConnection) -> None:
    connection = pgConnection
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT to_regclass('historical_coverage'), "
            "to_regclass('live_coverage'), to_regclass('coverage_scores')"
        )
        assert all(cursor.fetchone().values())

    day = date(2030, 1, 15)
    historical = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "Flood",
        "event_start_date": None,
        "coverage_lag_days": None,
        "noaa_flood_records": 2,
        "gkg_files_received": 0,
        "gkg_day_complete": False,
        "article_count": None,
    }
    assert upsertHistoricalCoverage(connection, [historical]) == 1
    historical["observed_article_count"] = 0
    historical["gkg_files_received"] = 1
    assert upsertHistoricalCoverage(connection, [historical]) == 1
    rows = readHistoricalCoverage(connection, day, day, "NY")
    assert len(rows) == 1
    assert rows[0]["noaa_event_count"] == 2
    assert rows[0]["observed_article_count"] == 0
    assert rows[0]["article_count"] is None

    complete = dict(historical)
    complete.update(
        event_start_date=date(2030, 1, 1),
        coverage_lag_days=14,
        gkg_files_received=96,
        gkg_day_complete=True,
        article_count=4,
    )
    upsertHistoricalCoverage(connection, [complete])
    assert len(readHistoricalCoverage(connection, day, day, "NY")) == 2

    windowStart = datetime(2030, 1, 15, tzinfo=UTC)
    windowEnd = datetime(2030, 1, 16, tzinfo=UTC)
    live = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "Flood",
        "window_start": windowStart,
        "window_end": windowEnd,
        "observed_article_count": 2,
    }
    upsertLiveCoverage(connection, [live])
    live["observed_article_count"] = 3
    upsertLiveCoverage(connection, [live])
    liveRows = readLiveCoverage(connection, day, day, "NY")
    assert len(liveRows) == 1
    assert liveRows[0]["observed_article_count"] == 3

    score = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "Flood",
        "source": "live",
        "model_version": "test-v1",
        "predicted_article_count": Decimal("5.25"),
        "observed_article_count": 3,
    }
    upsertCoverageScores(connection, [score])
    score["predicted_article_count"] = Decimal("4.75")
    upsertCoverageScores(connection, [score])
    scoreRows = readCoverageScores(connection, day, day, "NY")
    assert len(scoreRows) == 1
    assert scoreRows[0]["predicted_article_count"] == Decimal("4.7500")


def testSchemaCanRunTwice(pgConnection) -> None:
    initializePostgres(pgConnection)
    day = date(2030, 1, 15)
    row = {"state": "TX", "coverage_date": day, "noaa_flood_records": 1}
    upsertHistoricalCoverage(pgConnection, [row])
    initializePostgres(pgConnection)
    assert len(readHistoricalCoverage(pgConnection, day, day)) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"gkg_day_complete": True, "gkg_files_received": 95},
        {"article_count": 1},
        {"observed_article_count": -1},
        {"event_start_date": date(2030, 1, 1), "coverage_lag_days": 13},
    ],
)
def testInvalidHistoricalRowsRollBack(pgConnection, changes) -> None:
    day = date(2030, 1, 15)
    row = {"state": "TX", "coverage_date": day, "noaa_flood_records": 1, **changes}
    with pytest.raises(psycopg.errors.CheckViolation), pgConnection.transaction():
        upsertHistoricalCoverage(pgConnection, [row])
    assert readHistoricalCoverage(pgConnection, day, day) == []


def testBatchFailureRollsBackEarlierRows(pgConnection) -> None:
    day = date(2030, 1, 15)
    rows = [
        {"state": "TX", "coverage_date": day, "noaa_flood_records": 1},
        {"state": "INVALID", "coverage_date": day, "noaa_flood_records": 1},
    ]
    with pytest.raises(psycopg.errors.CheckViolation), pgConnection.transaction():
        upsertHistoricalCoverage(pgConnection, rows, batchSize=1)
    assert readHistoricalCoverage(pgConnection, day, day) == []


def testWriterAcceptsSparkRows() -> None:
    from pyspark.sql import Row

    row = Row(state="TX", coverage_date=date(2030, 1, 15), noaa_flood_records=2)
    prepared = _prepareRow("historical_coverage", row)
    assert prepared[:3] == ("TX", date(2030, 1, 15), "Flood")
    assert prepared[5] == 2


def testBadArgumentsFailBeforeQuery() -> None:
    day = date(2030, 1, 15)
    with pytest.raises(ValueError, match="Missing historical_coverage key columns: state"):
        _prepareRow("historical_coverage", {"coverage_date": day})
    with pytest.raises(ValueError, match="batchSize must be positive"):
        upsertHistoricalCoverage(None, [], batchSize=0)
    with pytest.raises(ValueError, match="startDate must be on or before endDate"):
        readHistoricalCoverage(None, date(2030, 1, 16), day)
    with pytest.raises(ValueError, match="limit must be positive"):
        readLiveCoverage(None, day, day, limit=0)


@pytest.mark.parametrize(
    ("writer", "reader", "extraValues"),
    [
        (upsertHistoricalCoverage, readHistoricalCoverage, {}),
        (
            upsertLiveCoverage,
            readLiveCoverage,
            {
                "window_start": datetime(2030, 1, 15, tzinfo=UTC),
                "window_end": datetime(2030, 1, 16, tzinfo=UTC),
            },
        ),
        (
            upsertCoverageScores,
            readCoverageScores,
            {"source": "live", "model_version": "county-v1", "predicted_article_count": 5},
        ),
    ],
)
def testCountyRowsDoNotReplaceStateOrOtherCounty(pgConnection, writer, reader, extraValues) -> None:
    day = date(2030, 1, 15)
    stateRow = {
        "state": "AL",
        "coverage_date": day,
        "disaster_type": "Flood",
        "observed_article_count": 100,
        **extraValues,
    }
    firstCounty = {
        **stateRow,
        "county_fips": "01001",
        "county_name": "Autauga",
        "observed_article_count": 2,
    }
    secondCounty = {**stateRow, "county_fips": "01003", "observed_article_count": 3}
    writer(pgConnection, [stateRow, firstCounty, secondCounty])
    firstCounty["observed_article_count"] = 7
    writer(pgConnection, [firstCounty])
    assert len(reader(pgConnection, day, day, geography="all")) == 3
    assert reader(pgConnection, day, day)[0]["observed_article_count"] == 100
    assert len(reader(pgConnection, day, day, geography="county")) == 2
    selected = reader(pgConnection, day, day, countyFips="01001")
    assert len(selected) == 1
    assert selected[0]["county_name"] == "Autauga"
    assert selected[0]["observed_article_count"] == 7
    assert reader(pgConnection, day, day, state="TX", countyFips="01001") == []


def testBatchV2FieldsKeepLagAndBaseline(pgConnection) -> None:
    day = date(2030, 1, 15)
    row = {
        "state": "AL",
        "coverage_date": day,
        "hazard": "flood",
        "event_start_date": date(2030, 1, 1),
        "lag_days": 14,
        "noaa_event_count": 2,
        "total_article_count": 200,
        "observed_total_article_count": 200,
        "county_fips": "01001",
        "cz_type": "C",
        "cz_name": "AUTAUGA",
    }
    upsertHistoricalCoverage(pgConnection, [row])
    result = readHistoricalCoverage(pgConnection, day, day, countyFips="01001")[0]
    assert result["county_name"] == "AUTAUGA"
    assert result["disaster_type"] == "Flood"
    assert result["coverage_lag_days"] == 14
    assert result["baseline_article_count"] == 200
    assert result["observed_baseline_article_count"] == 200


@pytest.mark.parametrize("countyFips", [1001, "1001", "AR139", "１２３４５", ""])
def testAmbiguousCountyIdentifiersFailBeforeWrite(countyFips) -> None:
    with pytest.raises(ValueError, match="five-digit string"):
        _prepareRow(
            "historical_coverage",
            {"state": "AL", "coverage_date": date(2030, 1, 15), "county_fips": countyFips},
        )


def testCountyMetadataCannotBecomeAStateAggregate() -> None:
    row = {"state": "AL", "coverage_date": date(2030, 1, 15)}
    with pytest.raises(ValueError, match="county_name requires county_fips"):
        _prepareRow("historical_coverage", {**row, "county_name": "Autauga"})
    with pytest.raises(ValueError, match="Forecast-zone and marine"):
        _prepareRow("historical_coverage", {**row, "county_fips": "01001", "cz_type": "Z"})
    with pytest.raises(ValueError, match="Conflicting coverage_lag_days"):
        _prepareRow("historical_coverage", {**row, "lag_days": 14, "coverage_lag_days": 1})
    with pytest.raises(ValueError, match="geography must"):
        readHistoricalCoverage(None, row["coverage_date"], row["coverage_date"], geography="city")
    with pytest.raises(ValueError, match="cannot be combined"):
        readHistoricalCoverage(
            None,
            row["coverage_date"],
            row["coverage_date"],
            countyFips="01001",
            geography="state",
        )


def testPartialBaselineIsNotReportedAsComplete() -> None:
    prepared = _prepareRow(
        "historical_coverage",
        {
            "state": "AL",
            "coverage_date": date(2030, 1, 15),
            "hazard": "tornado",
            "total_article_count": None,
            "observed_total_article_count": 30,
        },
    )
    values = dict(zip(HISTORICAL_COLUMNS, prepared, strict=True))
    assert values["baseline_article_count"] is None
    assert values["observed_baseline_article_count"] == 30
    assert values["disaster_type"] == "tornado"


def testCountyMigrationPreservesExistingRows(schemaConnection) -> None:
    day = date(2030, 1, 15)
    legacySchema = Path(__file__).parent / "fixtures/postgres_state_schema.sql"
    with schemaConnection.cursor() as cursor:
        cursor.execute(legacySchema.read_text(encoding="utf-8"), prepare=False)
        cursor.execute(
            "INSERT INTO historical_coverage "
            "(state, coverage_date, disaster_type, noaa_event_count) "
            "VALUES ('AL', %s, 'Flood', 2)",
            (day,),
        )
        cursor.execute(
            "INSERT INTO live_coverage (state, coverage_date, disaster_type, window_start, "
            "window_end, observed_article_count) VALUES ('AL', %s, 'Flood', %s, %s, 4)",
            (day, datetime(2030, 1, 15, tzinfo=UTC), datetime(2030, 1, 16, tzinfo=UTC)),
        )
        cursor.execute(
            "INSERT INTO coverage_scores (state, coverage_date, disaster_type, source, "
            "model_version, predicted_article_count) VALUES ('AL', %s, 'Flood', 'live', 'v1', 5)",
            (day,),
        )
    initializePostgres(schemaConnection)
    initializePostgres(schemaConnection)
    assert readHistoricalCoverage(schemaConnection, day, day)[0]["noaa_event_count"] == 2
    assert readLiveCoverage(schemaConnection, day, day)[0]["observed_article_count"] == 4
    assert readCoverageScores(schemaConnection, day, day)[0]["predicted_article_count"] == 5
    for writer, reader in (
        (upsertHistoricalCoverage, readHistoricalCoverage),
        (upsertLiveCoverage, readLiveCoverage),
        (upsertCoverageScores, readCoverageScores),
    ):
        existing = reader(schemaConnection, day, day)[0]
        countyRow = {**existing, "county_fips": "01001", "county_name": "Autauga"}
        writer(schemaConnection, [countyRow, countyRow])
        assert len(reader(schemaConnection, day, day, geography="all")) == 2
        assert len(reader(schemaConnection, day, day)) == 1


def testDatabaseRejectsInvalidCountyEvenWithoutPython(pgConnection) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), pgConnection.transaction():
        with pgConnection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO historical_coverage "
                "(state, coverage_date, disaster_type, county_fips) "
                "VALUES ('AL', '2030-01-15', 'Flood', '1001')"
            )
