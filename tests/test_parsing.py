from datetime import UTC, datetime
from io import BytesIO
from zipfile import ZipFile

import pytest

from news_and_bias.parsing import (
    damage_dollars,
    flood_themes,
    noaa_utc,
    parse_gkg_article,
    parse_gkg_line,
    parse_noaa_event,
    parse_noaa_flood,
    read_gkg_archive,
    read_gkg_articles,
    us_counties,
    us_states,
)

TX = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
TX_COUNTY = "3#Sandy # Creek, Texas#US#USTX#TX161#31.9#-96.1#1346587#2875"
INDIA = "1#India#IN#IN##20#77#IN#38"


def test_flood_rules_and_state_normalization():
    assert flood_themes("NATURAL_DISASTER_FLOODED,14;NATURAL_DISASTER_FLASH_FLOOD,17;OTHER") == {
        "NATURAL_DISASTER_FLOODED",
        "NATURAL_DISASTER_FLASH_FLOOD",
    }
    assert us_states(f"{TX};{TX_COUNTY};{INDIA};malformed") == {"TX"}


def test_gkg_archive_yields_one_row_per_state_and_strips_url_fragment():
    fields = [""] * 27
    fields[1:5] = ["20250705120000", "1", "Example.com", "https://www.example.com/story#part"]
    fields[7] = "NATURAL_DISASTER_FLOODS"
    fields[10] = f"{TX};{TX_COUNTY}"
    line = "\t".join(fields)
    content = BytesIO()
    with ZipFile(content, "w") as archive:
        archive.writestr("20250705120000.gkg.csv", f"bad row\n{line}\n")

    assert list(read_gkg_archive(content.getvalue())) == [
        (datetime(2025, 7, 5, 12, tzinfo=UTC), "TX", "https://www.example.com/story", "example.com")
    ]
    assert list(read_gkg_articles(content.getvalue()))[0][-1] == ["48161"]
    fields[7] = "NATURAL_DISASTER_WILDFIRE"
    assert list(parse_gkg_line("\t".join(fields))) == []


def test_county_codes_are_deduplicated_and_state_consistent():
    al = "3#Place, Alabama#US#USAL#AL003#31#-87#99#20"
    wrong_state = "3#Place, Texas#US#USTX#AR139#31#-97#98#21"
    invalid = "3#Place, Texas#US#USTX#TX000#31#-97#97#22"
    assert us_counties(f"{TX_COUNTY};{TX_COUNTY};{al};{wrong_state};{invalid};{TX};{INDIA}") == {
        "TX": ["48161"],
        "AL": ["01003"],
    }
    assert us_counties(TX) == {}


def test_noaa_times_and_damage():
    assert noaa_utc("05-JUL-25 22:40:00", "CST-6") == datetime(2025, 7, 6, 4, 40, tzinfo=UTC)
    assert noaa_utc("05-JUL-25 01:00:00", "GST10") == datetime(2025, 7, 4, 15, tzinfo=UTC)
    assert damage_dollars("25.00K") == 25_000
    assert damage_dollars("1.5M") == 1_500_000
    assert damage_dollars("0.00K") == 0
    assert damage_dollars("") is None
    with pytest.raises(ValueError):
        damage_dollars("unknown")


def test_noaa_flood_cleanup_keeps_recorded_impacts():
    row = {
        "EVENT_ID": "19",
        "STATE": "TEXAS",
        "CZ_TYPE": "C",
        "STATE_FIPS": "48",
        "CZ_FIPS": "1",
        "CZ_NAME": "ANDERSON",
        "EVENT_TYPE": "Flash Flood",
        "BEGIN_DATE_TIME": "05-JUL-25 22:40:00",
        "CZ_TIMEZONE": "CST-6",
        "DAMAGE_PROPERTY": "1.5M",
        "DAMAGE_CROPS": "",
        "DEATHS_DIRECT": "2",
        "DEATHS_INDIRECT": "1",
        "INJURIES_DIRECT": "4",
        "INJURIES_INDIRECT": "0",
    }
    assert parse_noaa_flood(row) == (
        19,
        "TX",
        datetime(2025, 7, 6, 4, 40, tzinfo=UTC),
        "Flash Flood",
        1_500_000,
        None,
        3,
        4,
    )
    assert parse_noaa_flood({**row, "CZ_TYPE": "M"}) is None

    tornado = parse_noaa_event({**row, "EVENT_TYPE": "Tornado", "DAMAGE_PROPERTY": "unknown"})
    assert tornado[3:6] == ("Tornado", None, None)
    assert tornado[-1] == ["Invalid DAMAGE_PROPERTY"]
    assert tornado[8:13] == ("48", "C", "001", "ANDERSON", "48001")
    for cz_type in ("Z", "M"):
        zone = parse_noaa_event({**row, "CZ_TYPE": cz_type})
        assert zone[8:13] == ("48", cz_type, "001", "ANDERSON", None)
    missing_code = parse_noaa_event({**row, "CZ_FIPS": ""})
    assert missing_code[0] == 19
    assert missing_code[12] is None
    assert missing_code[-1] == ["Missing or invalid CZ_FIPS"]


def test_gkg_parser_keeps_non_disaster_rows_and_original_theme_variants():
    fields = [""] * 27
    fields[1:5] = ["20250705120000", "1", "example.com", "https://example.com/story"]
    fields[10] = TX
    [article] = parse_gkg_article("\t".join(fields))
    assert article[-1] == []

    fields[7] = "NATURAL_DISASTER_WILDFIRES;Government"
    fields[8] = "NATURAL_DISASTER_TORNADO,30;NATURAL_DISASTER_WILDFIRES,55"
    [article] = parse_gkg_article("\t".join(fields))
    assert article[-1] == ["NATURAL_DISASTER_TORNADO", "NATURAL_DISASTER_WILDFIRES"]
    assert list(parse_gkg_line("\t".join(fields))) == []
