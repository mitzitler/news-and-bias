import pytest

from news_and_bias.hazards import GKG_PREFIXES, HAZARDS, IGNORED_TAGS, NOAA_HAZARDS, gkg_hazards


@pytest.mark.parametrize(
    "event_type",
    ["Thunderstorm Wind", "Marine Thunderstorm Wind", "Hail", "Marine Hail", "Lightning"],
)
def test_noaa_convective_events_map_to_severe_storm(event_type):
    assert NOAA_HAZARDS[event_type.casefold()] == "severe_storm"


def test_old_convective_groups_are_gone():
    assert not {"thunderstorm_wind", "hail", "lightning"} & HAZARDS.keys()
    assert NOAA_HAZARDS["dense fog"] == "fog"


@pytest.mark.parametrize(
    ("tag", "hazard"),
    [
        # severe_storm: the generic storm tags GDELT emits instead of thunderstorm/hail/lightning
        ("SEVERE_WEATHER", "severe_storm"),
        ("STORM_SYSTEM", "severe_storm"),
        ("POWERFUL_STORM", "severe_storm"),
        ("POWERFUL_STORMS", "severe_storm"),
        ("STORM_DAMAGE", "severe_storm"),
        ("WINDSTORM", "severe_storm"),
        ("WINDSTORMS", "severe_storm"),
        ("WIND_STORM", "severe_storm"),
        ("WIND_STORMS", "severe_storm"),
        ("VIOLENT_STORM", "severe_storm"),
        ("VIOLENT_STORMS", "severe_storm"),
        ("SEVERE_WINDS", "severe_storm"),
        # spelling variants
        ("SNOW_STORM", "winter_storm"),
        ("SNOW_STORMS", "winter_storm"),
        ("COLDSNAP", "cold"),
        ("COLD_SPELL", "cold"),
        ("BITTER_COLD", "cold"),
        ("SEVERE_COLD", "cold"),
        ("DEEP_FREEZE", "cold"),
        ("DEEPFREEZE", "cold"),
        ("MUD_SLIDE", "debris_flow"),
        ("MUD_SLIDES", "debris_flow"),
        ("MUDFLOW", "debris_flow"),
        ("MUDFLOWS", "debris_flow"),
        ("MUD_FLOW", "debris_flow"),
        ("MONSOON_RAIN", "heavy_rain"),
        ("MONSOON_RAINS", "heavy_rain"),
        # prefix-order guarantees: storm/wind words stay in their specific groups
        ("STORM_SURGE", "coastal_hazard"),
        ("STORM_SURGES", "coastal_hazard"),
        ("WINTER_STORM", "winter_storm"),
        ("WINTER_STORMS", "winter_storm"),
        ("SNOWSTORM", "winter_storm"),
        ("SNOWSTORMS", "winter_storm"),
        ("ICE_STORM", "winter_storm"),
        ("TROPICAL_STORM", "tropical_storm"),
        ("TROPICAL_STORMS", "tropical_storm"),
        ("DUST_STORM", "dust"),
        ("STRONG_WINDS", "wind"),
        ("HIGH_WIND", "wind"),
        ("HIGH_WINDS", "wind"),
        ("WIND_CHILL", "cold"),
    ],
)
def test_gkg_tag_maps_to_hazard(tag, hazard):
    assert gkg_hazards([f"NATURAL_DISASTER_{tag}"]) == [hazard]


def test_no_prefix_is_nested_inside_another_groups_prefix():
    clashes = [
        (short, short_hazard, long, long_hazard)
        for short, short_hazard in GKG_PREFIXES
        for long, long_hazard in GKG_PREFIXES
        if short != long and long.startswith(short) and short_hazard != long_hazard
    ]
    assert clashes == []


def test_longest_prefix_wins():
    lengths = [len(prefix) for prefix, _ in GKG_PREFIXES]
    assert lengths == sorted(lengths, reverse=True)


@pytest.mark.parametrize("tag", sorted(IGNORED_TAGS))
def test_ignored_tags_are_skipped(tag):
    assert gkg_hazards([f"NATURAL_DISASTER_{tag}"]) == []
    assert gkg_hazards([f"NATURAL_DISASTER_{tag}", "NATURAL_DISASTER_FLOODING"]) == ["flood"]
    assert gkg_hazards([f"NATURAL_DISASTER_{tag}", "NATURAL_DISASTER_WATER_LEVEL"]) == [
        "unmapped_gdelt"
    ]


def test_ignored_tags_match_exact_names_only():
    assert "ICE" in IGNORED_TAGS
    assert gkg_hazards(["NATURAL_DISASTER_ICE_STORM"]) == ["winter_storm"]
    assert gkg_hazards(["NATURAL_DISASTER_ICY"]) == ["unmapped_gdelt"]
