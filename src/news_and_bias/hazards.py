"""Crosswalk NOAA event types and GKG theme variants into shared hazard groups."""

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
        ("COLD_SNAP", "WIND_CHILL", "EXTREME_COLD", "FROST", "FREEZE"),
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
        ),
    ),
    "heavy_rain": (("Heavy Rain",), ("HEAVY_RAIN", "TORRENTIAL_RAIN", "INTENSE_RAIN")),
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
    "thunderstorm_wind": (
        ("Thunderstorm Wind", "Marine Thunderstorm Wind"),
        ("THUNDERSTORM_WIND",),
    ),
    "hail": (("Hail", "Marine Hail"), ("HAIL",)),
    "lightning": (("Lightning",), ("LIGHTNING",)),
    "fog": (("Dense Fog", "Freezing Fog", "Marine Dense Fog"), ("DENSE_FOG", "FREEZING_FOG")),
    "dust": (("Dust Storm", "Dust Devil"), ("DUST_STORM", "DUST_DEVIL")),
    "debris_flow": (("Debris Flow",), ("DEBRIS_FLOW", "LANDSLIDE", "MUDSLIDE")),
    "avalanche": (("Avalanche",), ("AVALANCHE",)),
    "tsunami": (("Tsunami",), ("TSUNAMI",)),
    "earthquake": ((), ("EARTHQUAKE", "TEMBLOR", "AFTERSHOCK", "TREMOR")),
    "volcano": (("Volcanic Ash", "Volcanic Ashfall"), ("VOLCAN", "LAVA", "ERUPTION")),
}

NOAA_HAZARDS = {
    event_type.casefold(): hazard
    for hazard, (event_types, _) in HAZARDS.items()
    for event_type in event_types
}


def gkg_hazards(themes: list[str]) -> list[str]:
    groups = set()
    unmapped = False
    for theme in themes:
        name = theme.removeprefix("NATURAL_DISASTER_")
        for hazard, (_, prefixes) in HAZARDS.items():
            if name.startswith(prefixes):
                groups.add(hazard)
                break
        else:
            unmapped = True
    if not groups and unmapped:
        groups.add("unmapped_gdelt")
    return sorted(groups)
