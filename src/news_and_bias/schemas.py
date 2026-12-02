from pyspark.sql import types as T

GKG_ARTICLE_SCHEMA = T.StructType(
    [
        T.StructField("seen_at_utc", T.TimestampType(), False),
        T.StructField("state", T.StringType(), False),
        T.StructField("article_url", T.StringType(), False),
        T.StructField("source_domain", T.StringType(), False),
        T.StructField("disaster_themes", T.ArrayType(T.StringType(), False), False),
    ]
)

NOAA_EVENT_COLUMNS = (
    "EVENT_ID",
    "STATE",
    "STATE_FIPS",
    "CZ_TYPE",
    "CZ_FIPS",
    "CZ_NAME",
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

NOAA_EVENT_SCHEMA = T.StructType(
    [
        T.StructField("event_id", T.LongType()),
        T.StructField("state", T.StringType()),
        T.StructField("began_at_utc", T.TimestampType()),
        T.StructField("event_type", T.StringType()),
        T.StructField("property_damage_usd", T.LongType()),
        T.StructField("crop_damage_usd", T.LongType()),
        T.StructField("deaths", T.IntegerType()),
        T.StructField("injuries", T.IntegerType()),
        T.StructField("state_fips", T.StringType()),
        T.StructField("cz_type", T.StringType()),
        T.StructField("cz_fips", T.StringType()),
        T.StructField("cz_name", T.StringType()),
        T.StructField("county_fips", T.StringType()),
        T.StructField("quality_issues", T.ArrayType(T.StringType(), False), False),
        T.StructField("input_event_id", T.StringType()),
    ]
)
