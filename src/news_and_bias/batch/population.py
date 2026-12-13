"""Load Census Bureau population estimates, so coverage can be compared per resident.

``make load-population`` downloads the Vintage 2024 state and county estimates (2020-2024) into
``DATA_ROOT/raw/census/`` and upserts them into the ``population`` serving table. Rerunning it is
safe: rows are keyed by state, county and year.

GDELT still tags some places with retired county codes. Two were renamed without changing
borders, so the new county's population is stored under the old code too. Connecticut's eight
counties were replaced by planning regions in 2022, and Valdez-Cordova (02261) and Bedford city
(51515) were split or merged, so those codes have no county population; their states do.
"""

import csv
from argparse import ArgumentParser
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from news_and_bias.batch.backfill import download
from news_and_bias.config import data_root
from news_and_bias.parsing import STATE_FIPS
from news_and_bias.serving.postgres import connect_postgres, upsert_population

CENSUS_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/"
    "2020-2024/counties/totals/co-est2024-alldata.csv"
)
SOURCE = "Census Bureau Vintage 2024 population estimates"
YEARS = tuple(range(2020, 2025))
# Retired code: current code, for counties renamed without a border change.
RENAMED_COUNTIES = {
    "02270": "02158",  # Wade Hampton Census Area became Kusilvak Census Area (2015)
    "46113": "46102",  # Shannon County became Oglala Lakota County (2015)
}
STATE_CODES = {fips: code for code, fips in STATE_FIPS.items()}


def population_rows(path: Path, years: Sequence[int] = YEARS) -> Iterator[dict[str, Any]]:
    """One row per state, county and year from a Census co-est CSV.

    The file is Latin-1 ("Doña Ana County"). Rows outside the 50 states and DC are skipped.
    """
    counties: dict[str, dict[str, str]] = {}
    with path.open(encoding="latin-1", newline="") as handle:
        for record in csv.DictReader(handle):
            state = STATE_CODES.get(record["STATE"])
            if state is None or record["SUMLEV"] not in ("040", "050"):
                continue
            county_fips = None
            if record["SUMLEV"] == "050":
                county_fips = record["STATE"] + record["COUNTY"]
                counties[county_fips] = record
            yield from _yearly(record, state, county_fips, years)
    for retired, current in RENAMED_COUNTIES.items():
        if current in counties:
            yield from _yearly(counties[current], STATE_CODES[current[:2]], retired, years)


def _yearly(
    record: dict[str, str], state: str, county_fips: str | None, years: Sequence[int]
) -> Iterator[dict[str, Any]]:
    for year in years:
        column = f"POPESTIMATE{year}"
        if column not in record:
            raise ValueError(f"The Census file has no {column} column")
        yield {
            "state": state,
            "county_fips": county_fips,
            "county_name": record["CTYNAME"] if county_fips else None,
            "year": year,
            "population": int(record[column]),
            "source": SOURCE,
        }


def main() -> None:
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, help="A local co-est CSV instead of downloading")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    path = args.input
    if path is None:
        root = data_root()
        if "://" in root:
            raise SystemExit("Use a local DATA_ROOT to download the Census file, or pass --input.")
        path = Path(root) / "raw/census" / CENSUS_URL.rsplit("/", 1)[-1]
        path.parent.mkdir(parents=True, exist_ok=True)
        error = download((CENSUS_URL, path))
        if error:
            raise SystemExit(error[1])
    with connect_postgres() as connection:
        written = upsert_population(connection, population_rows(path), batch_size=args.batch_size)
    print(f"Upserted {written} population rows from {path.name}")


if __name__ == "__main__":
    main()
