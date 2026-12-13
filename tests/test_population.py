"""Census population rows must key like the coverage tables and survive the file's quirks."""

import os
from uuid import uuid4

import pytest
from psycopg import sql

from news_and_bias.batch.population import SOURCE, population_rows
from news_and_bias.serving.postgres import (
    connect_postgres,
    initialize_postgres,
    read_population,
    upsert_population,
)

HEADER = "SUMLEV,REGION,DIVISION,STATE,COUNTY,STNAME,CTYNAME,POPESTIMATE2023,POPESTIMATE2024\n"


@pytest.fixture
def pg_connection():
    if not os.getenv("POSTGRES_TEST_DSN"):
        pytest.skip("Set POSTGRES_TEST_DSN")
    with connect_postgres(os.environ["POSTGRES_TEST_DSN"]) as connection:
        schema_name = f"test_{uuid4().hex}"
        with connection.cursor() as cursor:
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            # Everything in this schema is rolled back when the test finishes.
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        initialize_postgres(connection)
        try:
            yield connection
        finally:
            connection.rollback()


def census_file(tmp_path, *lines):
    path = tmp_path / "co-est.csv"
    # The real file is Latin-1, not UTF-8.
    path.write_bytes((HEADER + "".join(f"{line}\n" for line in lines)).encode("latin-1"))
    return path


def test_state_and_county_rows_per_year(tmp_path):
    path = census_file(
        tmp_path,
        "040,4,8,35,000,New Mexico,New Mexico,2114371,2130256",
        "050,4,8,35,013,New Mexico,Doña Ana County,227008,229366",
        "040,3,5,11,000,District of Columbia,District of Columbia,678972,702250",
        # Puerto Rico and summary levels other than state and county are skipped.
        "040,0,0,72,000,Puerto Rico,Puerto Rico,3205691,3203295",
        "010,0,0,00,000,United States,United States,336806231,340110988",
    )
    rows = list(population_rows(path, years=[2023, 2024]))
    assert len(rows) == 6
    assert rows[0] == {
        "state": "NM",
        "county_fips": None,
        "county_name": None,
        "year": 2023,
        "population": 2114371,
        "source": SOURCE,
    }
    county = rows[3]
    assert county["county_fips"] == "35013"
    assert county["county_name"] == "Doña Ana County"
    assert county["population"] == 229366
    assert {row["state"] for row in rows} == {"NM", "DC"}


def test_renamed_counties_also_get_their_retired_code(tmp_path):
    # GDELT still tags Oglala Lakota County with Shannon County's old FIPS, 46113.
    path = census_file(tmp_path, "050,2,4,46,102,South Dakota,Oglala Lakota County,13900,13800")
    rows = list(population_rows(path, years=[2024]))
    assert [(row["county_fips"], row["population"]) for row in rows] == [
        ("46102", 13800),
        ("46113", 13800),
    ]


def test_a_missing_year_is_an_error(tmp_path):
    path = census_file(tmp_path, "040,3,6,01,000,Alabama,Alabama,5108468,5157699")
    with pytest.raises(ValueError, match="POPESTIMATE2019"):
        list(population_rows(path, years=[2019]))


def test_population_upserts_and_reads_the_latest_year(tmp_path, pg_connection):
    path = census_file(
        tmp_path,
        "040,4,8,35,000,New Mexico,New Mexico,2114371,2130256",
        "050,4,8,35,013,New Mexico,Doña Ana County,227008,229366",
    )
    assert upsert_population(pg_connection, population_rows(path, years=[2023, 2024])) == 4
    # Reloading replaces rows instead of duplicating them.
    assert upsert_population(pg_connection, population_rows(path, years=[2023, 2024])) == 4
    latest = read_population(pg_connection)
    assert [(row["county_fips"], row["population"]) for row in latest] == [
        (None, 2130256),
        ("35013", 229366),
    ]
    assert read_population(pg_connection, 2023)[0]["population"] == 2114371
    with pytest.raises(ValueError, match="five-digit"):
        upsert_population(pg_connection, [{**latest[1], "county_fips": "3513", "source": SOURCE}])
