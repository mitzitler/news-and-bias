"""Crosswalk NOAA event types and GKG theme variants into shared hazard groups.

GKG prefixes are checked against GDELT's archive-wide themes lookup
(https://data.gdeltproject.org/api/v2/guides/LOOKUP-GKGTHEMES.TXT, checked 2026-12-10):
it lists 186 NATURAL_DISASTER_* subtags and none contains THUNDER, HAIL, LIGHTN or FOG.
GDELT never tags thunderstorms, hail, lightning or fog by name, so NOAA's convective events
are matched to the generic storm tags it does emit (severe_storm), and fog has no GKG side.
"""

HAZARDS = {
    "flood": (
        ("Flood", "Flash Flood", "Coastal Flood", "Lakeshore Flood"),
        ("FLOOD", "FLASH_FLOOD", "COASTAL_FLOOD", "RIVER_FLOOD"),
    ),
    "tornado": (("Tornado", "Funnel Cloud", "Waterspout"), ("TORNADO", "TWISTER", "WATERSPOUT")),
    "wildfire": (
        ("Wildfire",),
        ("WILDFIRE", "FOREST_FIRE", "BRUSH_FIRE", "BUSHFIRE", "GRASS_FIRE"),
    ),
    "heat": (
        ("Heat", "Excessive Heat"),
        ("HEAT_WAVE", "HEATWAVE", "EXTREME_HEAT", "EXCESSIVE_HEAT"),
    ),
    "cold": (
        ("Cold/Wind Chill", "Extreme Cold/Wind Chill", "Frost/Freeze"),
        (
            "COLD_SNAP",
            "COLDSNAP",
            "COLD_SPELL",
            "BITTER_COLD",
            "SEVERE_COLD",
            "DEEP_FREEZE",
            "DEEPFREEZE",
            "WIND_CHILL",
            "EXTREME_COLD",
            "FROST",
            "FREEZE",
        ),
    ),
    "drought": (("Drought",), ("DROUGHT",)),
    "winter_storm": (
        (
            "Blizzard",
            "Heavy Snow",
            "Ice Storm",
            "Lake-Effect Snow",
            "Sleet",
            "Winter Storm",
            "Winter Weather",
        ),
        (
            "BLIZZARD",
            "HEAVY_SNOW",
            "ICE_STORM",
            "SLEET",
            "WINTER_STORM",
            "WINTER_WEATHER",
            "SNOWSTORM",
            "SNOW_STORM",
        ),
    ),
    "heavy_rain": (
        ("Heavy Rain",),
        ("HEAVY_RAIN", "TORRENTIAL_RAIN", "INTENSE_RAIN", "MONSOON_RAIN"),
    ),
    "tropical_storm": (
        (
            "Hurricane",
            "Hurricane (Typhoon)",
            "Tropical Storm",
            "Tropical Depression",
            "Marine Tropical Storm",
            "Marine Tropical Depression",
            "Marine Hurricane/Typhoon",
        ),
        (
            "HURRICANE",
            "TYPHOON",
            "TROPICAL_STORM",
            "TROPICAL_CYCLONE",
            "TROPICAL_DEPRESSION",
            "CYCLONE",
        ),
    ),
    "coastal_hazard": (
        (
            "Storm Surge/Tide",
            "High Surf",
            "Rip Current",
            "Sneakerwave",
            "Astronomical Low Tide",
            "Seiche",
        ),
        ("STORM_SURGE", "HIGH_SURF", "RIP_CURRENT", "SNEAKERWAVE", "LOW_TIDE", "SEICHE"),
    ),
    "wind": (
        ("High Wind", "Strong Wind", "Marine High Wind", "Marine Strong Wind"),
        ("HIGH_WIND", "STRONG_WIND", "DAMAGING_WIND", "SUSTAINED_WIND"),
    ),
    # NOAA's convective events. The GKG side is the generic storm wording GDELT does tag.
    # Longest-prefix matching (GKG_PREFIXES) keeps STORM_SURGE, WINTER_STORM, SNOWSTORM,
    # TROPICAL_STORM, DUST_STORM and HIGH_WIND/STRONG_WIND in their own groups.
    "severe_storm": (
        ("Thunderstorm Wind", "Marine Thunderstorm Wind", "Hail", "Marine Hail", "Lightning"),
        (
            "SEVERE_WEATHER",
            "STORM_SYSTEM",
            "POWERFUL_STORM",
            "STORM_DAMAGE",
            "WINDSTORM",
            "WIND_STORM",
            "VIOLENT_STORM",
            "SEVERE_WIND",
        ),
    ),
    # The GKG themes lookup has no FOG subtag, so fog events can only ever be NOAA-only.
    "fog": (("Dense Fog", "Freezing Fog", "Marine Dense Fog"), ()),
    "dust": (("Dust Storm", "Dust Devil"), ("DUST_STORM", "DUST_DEVIL")),
    "debris_flow": (
        ("Debris Flow",),
        ("DEBRIS_FLOW", "LANDSLIDE", "MUDSLIDE", "MUD_SLIDE", "MUDFLOW", "MUD_FLOW"),
    ),
    "avalanche": (("Avalanche",), ("AVALANCHE",)),
    "tsunami": (("Tsunami",), ("TSUNAMI",)),
    "earthquake": ((), ("EARTHQUAKE", "TEMBLOR", "AFTERSHOCK", "TREMOR")),
    "volcano": (("Volcanic Ash", "Volcanic Ashfall"), ("VOLCAN", "LAVA", "ERUPTION")),
}

# Subtags that are not natural hazards in practice. They are dropped before mapping, so an
# article tagged only with them is not disaster news and does not count as unmapped_gdelt.
# Source: docs/gdelt_tag_audit.md, where ICE (on_topic 0.20: ice rinks, immigration
# enforcement), FAMINE, DROWNING, DROWNED, DROWNS, SMOG and LOCUST are exclude-candidates;
# DROWN and LOCUSTS are the same words. Matched on the exact name, so ICE does not drop
# ICE_STORM or ICY.
IGNORED_TAGS = frozenset(
    {"ICE", "FAMINE", "DROWN", "DROWNED", "DROWNING", "DROWNS", "SMOG", "LOCUST", "LOCUSTS"}
)

NOAA_HAZARDS = {
    event_type.casefold(): hazard
    for hazard, (event_types, _) in HAZARDS.items()
    for event_type in event_types
}

# Longest prefix first, so a specific prefix (STORM_SURGE) always beats a shorter one from
# another group, wherever either sits in HAZARDS.
GKG_PREFIXES = sorted(
    ((prefix, hazard) for hazard, (_, prefixes) in HAZARDS.items() for prefix in prefixes),
    key=lambda pair: len(pair[0]),
    reverse=True,
)


def gkg_hazards(themes: list[str]) -> list[str]:
    groups = set()
    unmapped = False
    for theme in themes:
        name = theme.removeprefix("NATURAL_DISASTER_")
        if name in IGNORED_TAGS:
            continue
        for prefix, hazard in GKG_PREFIXES:
            if name.startswith(prefix):
                groups.add(hazard)
                break
        else:
            unmapped = True
    if not groups and unmapped:
        groups.add("unmapped_gdelt")
    return sorted(groups)
