from pyspark.sql import types as T

GKG_FLOOD_SCHEMA = T.StructType(
    [
        T.StructField("seen_at_utc", T.TimestampType(), False),
        T.StructField("state", T.StringType(), False),
        T.StructField("article_url", T.StringType(), False),
        T.StructField("source_domain", T.StringType(), False),
    ]
)

NOAA_FLOOD_COLUMNS = (
    "EVENT_ID",
    "STATE",
    "CZ_TYPE",
    "EVENT_TYPE",
    "BEGIN_DATE_TIME",
    "CZ_TIMEZONE",
    "DAMAGE_PROPERTY",
    "DAMAGE_CROPS",
    "DEATHS_DIRECT",
    "DEATHS_INDIRECT",
    "INJURIES_DIRECT",
    "INJURIES_INDIRECT",
)

NOAA_FLOOD_SCHEMA = T.StructType(
    [
        T.StructField("event_id", T.LongType(), False),
        T.StructField("state", T.StringType(), False),
        T.StructField("began_at_utc", T.TimestampType(), False),
        T.StructField("event_type", T.StringType(), False),
        T.StructField("property_damage_usd", T.LongType()),
        T.StructField("crop_damage_usd", T.LongType()),
        T.StructField("deaths", T.IntegerType(), False),
        T.StructField("injuries", T.IntegerType(), False),
    ]
)
