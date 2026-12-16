"""Bundle 9: Census population estimates and per-capita coverage."""

import os
import shlex
import subprocess
import sys
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pyspark.sql import SparkSession

from news_and_bias import population
from news_and_bias.population import (
    add_population,
    parse_population,
    population_frame,
    replace_population,
)
from news_and_bias.serving.postgres import (
    connect_postgres,
    initialize_postgres,
    replace_historical_daily,
)

# A cut-down co-est<vintage>-alldata.csv: TX state and one county, DC, a Connecticut
# planning region, a Puerto Rico row (not a state) and a county with a missing estimate.
CENSUS_CSV = (
    "SUMLEV,REGION,DIVISION,STATE,COUNTY,STNAME,CTYNAME,ESTIMATESBASE2020,"
    "POPESTIMATE2024,POPESTIMATE2025,NPOPCHG2025\n"
    "040,3,7,48,000,Texas,Texas,29145505,31290831,31709821,400000\n"
    "050,3,7,48,201,Texas,Harris County,4731145,5009302,5070000,60000\n"
    "040,3,5,11,000,District of Columbia,District of Columbia,689545,702250,693645,-100\n"
    "050,3,5,11,001,District of Columbia,District of Columbia,689545,702250,693645,-100\n"
    "050,1,1,09,110,Connecticut,Capitol Planning Region,976248,983000,985000,2000\n"
    "040,0,0,72,000,Puerto Rico,Puerto Rico,3285874,3203295,3190000,-1000\n"
    "050,3,7,48,999,Texas,Do\xf1a Test County,10,,20,0\n"
).encode("latin-1")


def test_parse_keeps_states_and_counties_in_batch_keys():
    rows = parse_population(CENSUS_CSV, vintage=2025)
    by_key = {(row["state"], row["county_fips"], row["year"]): row for row in rows}
    assert by_key["TX", None, 2025]["population"] == 31709821
    assert by_key["TX", None, 2024]["population"] == 31290831
    assert by_key["TX", None, 2025]["county_name"] is None
    assert by_key["TX", "48201", 2025]["county_name"] == "Harris County"
    assert by_key["DC", "11001", 2025]["population"] == 693645
    assert by_key["CT", "09110", 2025]["population"] == 985000
    # ESTIMATESBASE2020 and NPOPCHG columns are not estimate years
    assert {row["year"] for row in rows} == {2024, 2025}
    # Puerto Rico is outside the 50 states + DC; a blank estimate is skipped, not zero
    assert not any(row["state"] == "PR" or row["county_fips"] == "72000" for row in rows)
    assert ("TX", "48999", 2024) not in by_key
    assert by_key["TX", "48999", 2025]["county_name"] == "Do\xf1a Test County"
    assert all(row["vintage"] == 2025 and row["source"] == "census_pep" for row in rows)


def test_parse_rejects_a_file_without_estimates():
    with pytest.raises(ValueError, match="POPESTIMATE"):
        parse_population("SUMLEV,STATE,COUNTY,CTYNAME\n040,48,000,Texas\n")


def test_per_capita_join_matches_geography_and_clamps_year(monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        population = population_frame(spark, parse_population(CENSUS_CSV, vintage=2025))
        coverage = spark.createDataFrame(
            [
                ("TX", None, date(2025, 7, 5), "flood", 3171, 3171),
                ("TX", "48201", date(2025, 7, 5), "flood", 507, 507),
                # incomplete archive day: article_count is null, observed stays
                ("TX", None, date(2025, 7, 6), "flood", None, 100),
                # before the first estimate year -> 2024; after the last -> 2025
                ("TX", None, date(2019, 1, 1), "heat", 3129, 3129),
                ("TX", None, date(2026, 1, 1), "heat", 3171, 3171),
                # old Connecticut county FIPS has no estimate since the planning regions
                ("CT", "09003", date(2025, 7, 5), "flood", 5, 5),
            ],
            "state string, county_fips string, coverage_date date, disaster_type string, "
            "article_count long, observed_article_count long",
        )
        rows = {
            (row.state, row.county_fips, row.coverage_date): row
            for row in add_population(coverage, population).collect()
        }
        assert len(rows) == coverage.count()
        state = rows["TX", None, date(2025, 7, 5)]
        assert (state.population, state.population_year) == (31709821, 2025)
        assert state.articles_per_100k == pytest.approx(3171 * 100_000 / 31709821)
        county = rows["TX", "48201", date(2025, 7, 5)]
        assert county.population == 5070000
        assert county.articles_per_100k == pytest.approx(10.0)
        partial = rows["TX", None, date(2025, 7, 6)]
        assert partial.articles_per_100k is None
        assert partial.observed_articles_per_100k == pytest.approx(100 * 100_000 / 31709821)
        assert rows["TX", None, date(2019, 1, 1)].population_year == 2024
        assert rows["TX", None, date(2026, 1, 1)].population_year == 2025
        missing = rows["CT", "09003", date(2025, 7, 5)]
        assert missing.population is None and missing.population_year is None
        assert missing.articles_per_100k is None
    finally:
        spark.stop()


@pytest.fixture
def schema_dsn():
    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN")
    schema_name = f"test_{uuid4().hex}"
    with connect_postgres(dsn) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
        )
        initialize_postgres(connection)
        # The views are dropped and recreated, so a second run must still succeed.
        initialize_postgres(connection)
    try:
        yield make_conninfo(dsn, options=f"-c search_path={schema_name}")
    finally:
        with connect_postgres(dsn) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )


def test_postgres_per_capita_view(schema_dsn):
    day = date(2025, 7, 5)
    with connect_postgres(schema_dsn) as connection:
        # Before any population is loaded the view still works, with null population.
        replace_historical_daily(
            connection,
            [
                {
                    "state": "TX",
                    "coverage_date": day,
                    "disaster_type": "flood",
                    "observed_article_count": 3171,
                    "article_count": 3171,
                    "gkg_day_complete": True,
                    "gkg_files_received": 96,
                },
                {
                    "state": "TX",
                    "county_fips": "48201",
                    "county_name": "Harris County",
                    "coverage_date": date(2026, 1, 2),
                    "disaster_type": "flood",
                    "observed_article_count": 507,
                    "article_count": 507,
                    "gkg_day_complete": True,
                    "gkg_files_received": 96,
                },
            ],
        )
        empty = connection.execute("SELECT population FROM historical_daily_per_capita").fetchall()
        assert [row["population"] for row in empty] == [None, None]

        assert replace_population(connection, parse_population(CENSUS_CSV, vintage=2025)) == 11
        # Reloading replaces instead of duplicating.
        assert replace_population(connection, parse_population(CENSUS_CSV, vintage=2025)) == 11
        assert (
            connection.execute("SELECT count(*) AS n FROM population_estimates").fetchone()["n"]
            == 11
        )
        rows = connection.execute(
            "SELECT county_fips, population, population_year, articles_per_100k "
            "FROM historical_daily_per_capita ORDER BY county_fips NULLS FIRST"
        ).fetchall()
    assert rows[0]["population"] == 31709821 and rows[0]["population_year"] == 2025
    assert float(rows[0]["articles_per_100k"]) == pytest.approx(3171 * 100_000 / 31709821)
    # 2026 is past the newest estimate, so the county row uses 2025
    assert rows[1]["county_fips"] == "48201" and rows[1]["population_year"] == 2025
    assert float(rows[1]["articles_per_100k"]) == pytest.approx(10.0)


def test_make_population_loads_existing_file_without_download(schema_dsn, tmp_path):
    path = tmp_path / "existing census.csv"
    path.write_bytes(CENSUS_CSV)
    # Force a spaced interpreter path on every machine, including CI.
    environment = tmp_path / "Python environment with spaces"
    environment.symlink_to(Path(sys.executable).parent.parent, target_is_directory=True)
    interpreter = environment / Path(sys.executable).parent.name / Path(sys.executable).name
    env = os.environ | {"POSTGRES_URL": schema_dsn, "DATA_ROOT": str(tmp_path / "unused")}
    result = subprocess.run(
        [
            "make",
            "population",
            f"PYTHON={shlex.quote(str(interpreter))}",
            f"ARGS=--input {shlex.quote(str(path))}",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Loaded 11 population rows" in result.stdout
    assert not (tmp_path / "unused").exists()
    with connect_postgres(schema_dsn) as connection:
        row = connection.execute(
            "SELECT county_name FROM population_estimates WHERE county_fips = '48999'"
        ).fetchone()
        assert row["county_name"] == "Doña Test County"


def test_refresh_downloads_then_loads_the_requested_vintage(monkeypatch, tmp_path):
    path = tmp_path / "census.csv"
    path.write_bytes(CENSUS_CSV)
    downloads, loaded = [], []

    def download(vintage):
        downloads.append(vintage)
        return path

    monkeypatch.setattr(population, "download_population", download)
    monkeypatch.setattr(population, "replace_population", lambda conn, rows: loaded.extend(rows))
    monkeypatch.setattr("news_and_bias.serving.postgres.connect_postgres", lambda: nullcontext())
    monkeypatch.setattr(sys, "argv", ["population", "refresh", "--vintage", "2025"])
    population.main()
    assert downloads == [2025]
    assert len(loaded) == 11
    assert all(row["vintage"] == 2025 for row in loaded)


def test_population_copy_failure_rolls_back_replacement(schema_dsn):
    from psycopg.errors import UniqueViolation

    rows = parse_population(CENSUS_CSV, vintage=2025)
    with connect_postgres(schema_dsn) as connection:
        replace_population(connection, rows)
    with pytest.raises(UniqueViolation), connect_postgres(schema_dsn) as connection:
        replace_population(connection, [rows[0], rows[0]])
    with connect_postgres(schema_dsn) as connection:
        assert (
            connection.execute("SELECT count(*) AS n FROM population_estimates").fetchone()["n"]
            == 11
        )
