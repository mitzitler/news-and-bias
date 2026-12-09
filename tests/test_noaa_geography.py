import csv
import sys

from pyspark.sql import SparkSession

from news_and_bias.batch.clean import clean_noaa
from news_and_bias.schemas import NOAA_EVENT_COLUMNS


def test_county_fields_survive_cleaning_and_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    base = dict.fromkeys(NOAA_EVENT_COLUMNS, "")
    base.update(
        EVENT_ID="1",
        STATE="ALABAMA",
        STATE_FIPS="1",
        CZ_TYPE="C",
        CZ_FIPS="3",
        CZ_NAME="BALDWIN",
        EVENT_TYPE="Flash Flood",
        BEGIN_DATE_TIME="05-JUL-25 22:40:00",
        CZ_TIMEZONE="CST-6",
    )
    source = tmp_path / "noaa.csv"
    with source.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=NOAA_EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(
            [
                base,
                {**base, "EVENT_ID": "2", "CZ_TYPE": "Z", "CZ_NAME": "ZONE NAME"},
                {**base, "EVENT_ID": "3", "CZ_TYPE": "M", "CZ_NAME": "MARINE NAME"},
                {**base, "EVENT_ID": "4", "CZ_FIPS": "unknown"},
                {**base, "EVENT_ID": "5", "BEGIN_DATE_TIME": "invalid"},
                {**base, "EVENT_ID": "6", "CZ_TYPE": "?"},
                {**base, "EVENT_ID": "7", "STATE": "UNKNOWN"},
            ]
        )
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        destination = str(tmp_path / "clean")
        clean_noaa(spark, [str(source)]).write.parquet(destination)
        rows = {row.input_event_id: row for row in spark.read.parquet(destination).collect()}
        assert len(rows) == 7
        county = rows["1"]
        assert (county.state_fips, county.cz_fips, county.county_fips) == ("01", "003", "01003")
        assert county.cz_name == "BALDWIN"
        assert county.quality_issues == []
        for event_id, name in (("2", "ZONE NAME"), ("3", "MARINE NAME")):
            assert rows[event_id].county_fips is None
            assert rows[event_id].cz_fips == "003"
            assert rows[event_id].cz_name == name
        assert rows["4"].event_id == 4
        assert rows["4"].county_fips is None
        assert rows["4"].quality_issues == ["Missing or invalid CZ_FIPS"]
        assert rows["5"].event_id is None
        assert rows["5"].quality_issues
        assert rows["6"].county_fips is None
        assert rows["6"].quality_issues == ["Missing or invalid CZ_TYPE"]
        assert rows["7"].event_id is None
        assert rows["7"].quality_issues == ["Unsupported or missing STATE: 'UNKNOWN'"]
    finally:
        spark.stop()
