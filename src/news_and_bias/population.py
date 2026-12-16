"""US Census population estimates by state and county, for per-capita coverage (Bundle 9).

Source: the Census Bureau Population Estimates Program county totals file
(co-est<vintage>-alldata.csv). It holds one row per state (SUMLEV 040) and county
(SUMLEV 050) with a July 1 estimate for every year since 2020. The loader keeps the
50 states and DC, in the same state codes and five-digit county FIPS as the batch output.

Connecticut's county rows are its nine planning regions (09110-09190) since the 2022
estimates, so Connecticut county coverage rows keyed by the old county FIPS get no
population. Connecticut's state row is unaffected.
"""

import csv
import io
import re
from argparse import ArgumentParser
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import data_root
from news_and_bias.parsing import STATE_FIPS

VINTAGE = 2025
SOURCE = "census_pep"
PER_RESIDENTS = 100_000
CENSUS_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/"
    "2020-{vintage}/counties/totals/co-est{vintage}-alldata.csv"
)
POPULATION_SCHEMA = (
    "state string, county_fips string, county_name string, year int, "
    "population long, vintage int, source string"
)
POPULATION_COLUMNS = (
    "state",
    "county_fips",
    "county_name",
    "year",
    "population",
    "vintage",
    "source",
)
STATE_BY_FIPS = {fips: state for state, fips in STATE_FIPS.items()}


def census_url(vintage: int = VINTAGE) -> str:
    return CENSUS_URL.format(vintage=vintage)


def population_path(root: str | None = None, vintage: int = VINTAGE) -> Path:
    return Path(root or data_root()) / "raw/census" / f"co-est{vintage}-alldata.csv"


def parse_population(content: bytes | str, *, vintage: int = VINTAGE) -> list[dict]:
    """One row per state or county and estimate year. State rows have county_fips None."""
    text = content.decode("latin-1") if isinstance(content, bytes) else content
    reader = csv.DictReader(io.StringIO(text))
    years = sorted(
        int(name.removeprefix("POPESTIMATE"))
        for name in reader.fieldnames or ()
        if re.fullmatch(r"POPESTIMATE\d{4}", name)
    )
    if not years:
        raise ValueError("No POPESTIMATE<year> columns in the Census file")
    rows = []
    for record in reader:
        state_fips = record["STATE"].strip().zfill(2)
        state = STATE_BY_FIPS.get(state_fips)
        level = record["SUMLEV"].strip()
        if state is None or level not in ("040", "050"):
            continue
        if level == "040":
            county_fips = county_name = None
        else:
            county_fips = state_fips + record["COUNTY"].strip().zfill(3)
            county_name = record["CTYNAME"].strip()
        for year in years:
            value = (record.get(f"POPESTIMATE{year}") or "").strip()
            if value:
                rows.append(
                    {
                        "state": state,
                        "county_fips": county_fips,
                        "county_name": county_name,
                        "year": year,
                        "population": int(value),
                        "vintage": vintage,
                        "source": SOURCE,
                    }
                )
    if not rows:
        raise ValueError("The Census file has no state or county rows for the 50 states and DC")
    return rows


def read_population(path: Path, *, vintage: int = VINTAGE) -> list[dict]:
    return parse_population(path.read_bytes(), vintage=vintage)


def population_frame(spark: SparkSession, rows: list[dict]) -> DataFrame:
    return spark.createDataFrame(
        [tuple(row[column] for column in POPULATION_COLUMNS) for row in rows], POPULATION_SCHEMA
    )


def add_population(coverage: DataFrame, population: DataFrame) -> DataFrame:
    """Join population onto daily or follow-up batch rows and add articles per 100k residents.

    State rows match the state estimate and county rows the county estimate. The estimate
    year is the coverage date's year, clamped to the years the file covers, so dates past
    the newest estimate use the newest one. ``articles_per_100k`` follows ``article_count``:
    it is null on incomplete archive days, and ``observed_articles_per_100k`` uses the
    partial-day ``observed_article_count`` instead. Each rate is added only when its count
    column is present.
    """
    bounds = population.agg(F.min("year").alias("low"), F.max("year").alias("high")).first()
    if bounds is None or bounds["low"] is None:
        raise ValueError("The population table is empty")
    year = F.least(F.greatest(F.year("coverage_date"), F.lit(bounds["low"])), F.lit(bounds["high"]))
    # State-level outputs without a county_fips column match the state estimate.
    county = (
        F.col("county_fips") if "county_fips" in coverage.columns else F.lit(None).cast("string")
    )
    estimates = population.select(
        F.col("state").alias("_population_state"),
        F.col("county_fips").alias("_population_county"),
        F.col("year").alias("_population_year"),
        "population",
    )
    joined = coverage.withColumn("_year_key", year).join(
        estimates,
        (F.col("state") == F.col("_population_state"))
        & county.eqNullSafe(F.col("_population_county"))
        & (F.col("_year_key") == F.col("_population_year")),
        "left",
    )
    per_residents = F.col("population") > 0
    result = joined.withColumn("population_year", F.col("_population_year")).drop(
        "_year_key", "_population_state", "_population_county", "_population_year"
    )
    # Live or model rows may carry only one of the two counts; add the rate for each present.
    for count, rate in (
        ("article_count", "articles_per_100k"),
        ("observed_article_count", "observed_articles_per_100k"),
    ):
        if count in coverage.columns:
            result = result.withColumn(
                rate, F.when(per_residents, F.col(count) * PER_RESIDENTS / F.col("population"))
            )
    return result


def replace_population(connection, rows: list[dict]) -> int:
    """Replace the population_estimates table in the caller's transaction."""
    if not rows:
        raise ValueError("No population rows to load")
    columns = ", ".join(POPULATION_COLUMNS)
    with connection.cursor() as cursor:
        cursor.execute("DELETE FROM population_estimates")
        with cursor.copy(f"COPY population_estimates ({columns}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(tuple(row[column] for column in POPULATION_COLUMNS))
    return len(rows)


def download_population(vintage: int = VINTAGE, root: str | None = None) -> Path:
    from news_and_bias.batch.backfill import download

    root = root or data_root()
    if "://" in root:
        raise SystemExit("Use a local DATA_ROOT for the Census download.")
    path = population_path(root, vintage)
    path.parent.mkdir(parents=True, exist_ok=True)
    error = download((census_url(vintage), path))
    if error:
        raise SystemExit(error[1])
    return path


def main() -> None:
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("download", "Download the Census county totals file into DATA_ROOT/raw/census"),
        ("load", "Load the downloaded file into the population_estimates table"),
        ("refresh", "Download and load estimates, or load --input without downloading"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--vintage", type=int, default=VINTAGE)
    for name in ("load", "refresh"):
        commands.choices[name].add_argument("--input", type=Path, help="Census CSV to load")
    args = parser.parse_args()

    if args.command == "download":
        print(f"Census population file: {download_population(args.vintage)}")
        return

    from news_and_bias.serving.postgres import connect_postgres

    path = args.input or (
        download_population(args.vintage)
        if args.command == "refresh"
        else population_path(vintage=args.vintage)
    )
    if not path.is_file():
        parser.error(f"{path} is missing; run the download command first")
    rows = read_population(path, vintage=args.vintage)
    with connect_postgres() as connection:
        count = replace_population(connection, rows)
    print(f"Loaded {count} population rows (vintage {args.vintage}) from {path}")


if __name__ == "__main__":
    main()
