"""Parse shared GDELT article and NOAA Storm Events fields."""

import re
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from io import BytesIO, TextIOWrapper
from urllib.parse import urldefrag, urlsplit
from zipfile import ZipFile

GKGArticle = tuple[datetime, str, str, str, list[str]]

STATE_CODES = dict(
    item.split(":", 1)
    for item in (
        "ALABAMA:AL,ALASKA:AK,ARIZONA:AZ,ARKANSAS:AR,CALIFORNIA:CA,COLORADO:CO,"
        "CONNECTICUT:CT,DELAWARE:DE,DISTRICT OF COLUMBIA:DC,FLORIDA:FL,GEORGIA:GA,"
        "HAWAII:HI,IDAHO:ID,ILLINOIS:IL,INDIANA:IN,IOWA:IA,KANSAS:KS,KENTUCKY:KY,"
        "LOUISIANA:LA,MAINE:ME,MARYLAND:MD,MASSACHUSETTS:MA,MICHIGAN:MI,MINNESOTA:MN,"
        "MISSISSIPPI:MS,MISSOURI:MO,MONTANA:MT,NEBRASKA:NE,NEVADA:NV,NEW HAMPSHIRE:NH,"
        "NEW JERSEY:NJ,NEW MEXICO:NM,NEW YORK:NY,NORTH CAROLINA:NC,NORTH DAKOTA:ND,"
        "OHIO:OH,OKLAHOMA:OK,OREGON:OR,PENNSYLVANIA:PA,RHODE ISLAND:RI,"
        "SOUTH CAROLINA:SC,SOUTH DAKOTA:SD,TENNESSEE:TN,TEXAS:TX,UTAH:UT,VERMONT:VT,"
        "VIRGINIA:VA,WASHINGTON:WA,WEST VIRGINIA:WV,WISCONSIN:WI,WYOMING:WY"
    ).split(",")
)
US_POSTAL_CODES = frozenset(STATE_CODES.values())
STATE_FIPS = dict(
    item.split(":")
    for item in (
        "AL:01,AK:02,AZ:04,AR:05,CA:06,CO:08,CT:09,DE:10,DC:11,FL:12,GA:13,"
        "HI:15,ID:16,IL:17,IN:18,IA:19,KS:20,KY:21,LA:22,ME:23,MD:24,MA:25,"
        "MI:26,MN:27,MS:28,MO:29,MT:30,NE:31,NV:32,NH:33,NJ:34,NM:35,NY:36,"
        "NC:37,ND:38,OH:39,OK:40,OR:41,PA:42,RI:44,SC:45,SD:46,TN:47,TX:48,"
        "UT:49,VT:50,VA:51,WA:53,WV:54,WI:55,WY:56"
    ).split(",")
)
NOAA_FLOOD_TYPES = ("Flood", "Flash Flood")
FLOOD_THEME_PREFIXES = ("NATURAL_DISASTER_FLOOD", "NATURAL_DISASTER_FLASH_FLOOD")


def flood_themes(themes: str) -> set[str]:
    """Accept the legacy themes or V2 themes with appended character offsets."""
    return {tag for tag in disaster_themes(themes) if tag.startswith(FLOOD_THEME_PREFIXES)}


def disaster_themes(themes: str) -> set[str]:
    tags = {entry.split(",", 1)[0].strip() for entry in themes.split(";")}
    return {tag for tag in tags if tag.startswith("NATURAL_DISASTER_")}


def us_states(locations: str) -> set[str]:
    """Read state codes from V2Locations, including places with a # in the name."""
    states = set()
    for location in locations.split(";"):
        fields = location.rsplit("#", 7)
        if len(fields) != 8 or fields[1] != "US":
            continue
        admin = fields[2]
        if admin.startswith("US") and admin[2:] in US_POSTAL_CODES:
            states.add(admin[2:])
    return states


def parse_gkg_article(line: str) -> Iterator[GKGArticle]:
    """Yield one tuple per article-state. Articles without disaster themes have an empty list."""
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) != 27 or fields[2] != "1":  # GKG web-source collection
        return
    states = us_states(fields[10])
    if not states:
        return
    try:
        url = urldefrag(fields[4].strip()).url
        parsed_url = urlsplit(url)
        seen_at = datetime.strptime(fields[1], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        hostname = parsed_url.hostname
    except ValueError:
        return
    if parsed_url.scheme in {"http", "https"} and hostname:
        themes = sorted(disaster_themes(fields[7]) | disaster_themes(fields[8]))
        for state in sorted(states):
            yield seen_at, state, url, hostname.removeprefix("www."), themes


def us_counties(locations: str) -> dict[str, list[str]]:
    """Convert US V2Locations ADM2 codes (TX161) to five-digit county FIPS (48161)."""
    counties: dict[str, set[str]] = {}
    for location in locations.split(";"):
        fields = location.rsplit("#", 7)
        if len(fields) != 8 or fields[1] != "US":
            continue
        state = fields[2].removeprefix("US")
        code = fields[3]
        if (
            fields[0].split("#", 1)[0] == "3"
            and fields[2] == f"US{state}"
            and state in STATE_FIPS
            and re.fullmatch(rf"{state}[0-9]{{3}}", code)
            and code[-3:] != "000"
        ):
            counties.setdefault(state, set()).add(STATE_FIPS[state] + code[-3:])
    return {state: sorted(codes) for state, codes in counties.items()}


def parse_gkg_line(line: str) -> Iterator[tuple[datetime, str, str, str]]:
    """Yield the original four-field flood records for existing callers."""
    for seen_at, state, url, hostname, themes in parse_gkg_article(line):
        if any(theme.startswith(FLOOD_THEME_PREFIXES) for theme in themes):
            yield seen_at, state, url, hostname


def gkg_message(line: str) -> dict[str, str] | None:
    """Keep the GKG fields the stream needs, with no topic filter, as a Kafka message."""
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) != 27 or fields[2] != "1":  # GKG web-source collection
        return None
    try:
        seen_at = datetime.strptime(fields[1], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    return {
        "gkg_record_id": fields[0],
        "seen_at_utc": seen_at.isoformat(),
        "source_name": fields[3],
        "url": fields[4].strip(),
        "themes": fields[7] or fields[8],
        "locations": fields[10],
        "tone": fields[15],
    }


def gkg_lines(content: bytes) -> Iterator[str]:
    """Read an archive a line at a time without extracting files to disk."""
    with ZipFile(BytesIO(content)) as archive:
        members = [name for name in archive.namelist() if name.endswith(".gkg.csv")]
        if len(members) != 1:
            raise ValueError("Expected exactly one .gkg.csv member in the GDELT archive")
        with (
            archive.open(members[0]) as raw,
            TextIOWrapper(raw, encoding="utf-8", errors="replace") as source,
        ):
            yield from source


def read_gkg_articles(content: bytes) -> Iterator[tuple]:
    for line in gkg_lines(content):
        fields = line.rstrip("\r\n").split("\t")
        counties = us_counties(fields[10]) if len(fields) == 27 else {}
        for article in parse_gkg_article(line):
            yield (*article, counties.get(article[1], []))


def read_gkg_archive(content: bytes) -> Iterator[tuple[datetime, str, str, str]]:
    for line in gkg_lines(content):
        yield from parse_gkg_line(line)


def noaa_utc(value: str, zone: str) -> datetime:
    """Convert NOAA's local standard time using its recorded UTC offset."""
    match = re.fullmatch(r"[A-Z]+([+-]?\d{1,2})", zone.strip().upper())
    if not match:
        raise ValueError(f"Invalid NOAA time zone: {zone!r}")
    offset = timezone(timedelta(hours=int(match[1])))
    local = datetime.strptime(value.strip().upper(), "%d-%b-%y %H:%M:%S")
    return local.replace(tzinfo=offset).astimezone(UTC)


def damage_dollars(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([KMB]?)", value.strip().upper())
    if not match:
        raise ValueError(f"Invalid NOAA damage amount: {value!r}")
    multiplier = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    return int(Decimal(match[1]) * multiplier[match[2]])


def parse_noaa_event(row: Mapping[str, str | None], *, strict_damage: bool = False) -> tuple | None:
    state = STATE_CODES.get((row["STATE"] or "").strip().upper())
    if not state:
        return None
    issues = []
    damage = []
    for column in ("DAMAGE_PROPERTY", "DAMAGE_CROPS"):
        try:
            damage.append(damage_dollars(row[column]))
        except ValueError:
            if strict_damage:
                raise
            damage.append(None)
            issues.append(f"Invalid {column}")
    began = noaa_utc(row["BEGIN_DATE_TIME"] or "", row["CZ_TIMEZONE"] or "")
    event_type = (row["EVENT_TYPE"] or "").strip()
    if not event_type:
        raise ValueError("Missing EVENT_TYPE")
    codes = []
    for column, width in (("STATE_FIPS", 2), ("CZ_FIPS", 3)):
        value = (row.get(column) or "").strip()
        if re.fullmatch(rf"[0-9]{{1,{width}}}", value):
            codes.append(value.zfill(width))
        else:
            codes.append(None)
            issues.append(f"Missing or invalid {column}")
    state_fips, cz_fips = codes
    cz_type = (row.get("CZ_TYPE") or "").strip().upper() or None
    cz_name = (row.get("CZ_NAME") or "").strip() or None
    if cz_type not in {"C", "Z", "M"}:
        issues.append("Missing or invalid CZ_TYPE")
    if cz_name is None:
        issues.append("Missing CZ_NAME")
    # Forecast-zone and marine codes are not county FIPS identifiers.
    county_fips = state_fips + cz_fips if cz_type == "C" and state_fips and cz_fips else None
    return (
        int(row["EVENT_ID"] or ""),
        state,
        began,
        event_type,
        *damage,
        int(row["DEATHS_DIRECT"] or 0) + int(row["DEATHS_INDIRECT"] or 0),
        int(row["INJURIES_DIRECT"] or 0) + int(row["INJURIES_INDIRECT"] or 0),
        state_fips,
        cz_type,
        cz_fips,
        cz_name,
        county_fips,
        issues,
    )


def parse_noaa_flood(row: Mapping[str, str | None]) -> tuple | None:
    if row["CZ_TYPE"] == "M" or row["EVENT_TYPE"] not in NOAA_FLOOD_TYPES:
        return None
    try:
        event = parse_noaa_event(row, strict_damage=True)
    except ValueError as exc:
        raise ValueError(f"Invalid NOAA flood event {row['EVENT_ID']!r}") from exc
    return event[:8] if event else None
