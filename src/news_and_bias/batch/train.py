"""Train the expected-coverage model and score state-days against it.

The model predicts how many disaster articles a state-day should get from its NOAA impact
(damage, deaths, injuries, event count), its hazard type, the state's population and the
day's baseline news volume. A Poisson GLM with a log link keeps predictions non-negative and
makes every coefficient a multiplicative effect on expected coverage, which is easy to
explain in the findings. Coverage below the prediction is the "lack of coverage" signal.

State is not a feature by default. With a log link, a per-state intercept pulls each state's
total prediction to its observed total, so the residuals could no longer show which states are
under-covered. Census population (Bundle 9) is the size control instead. ``--categorical``
can add ``state`` back, or drop ``disaster_type`` to compare hazards.

Run ``make train`` to train on every complete batch run under
``DATA_ROOT/curated/disaster_coverage/``, or pass ``--input`` one or more run directories.
Each model is saved to ``DATA_ROOT/models/<version>/``; ``metadata.json`` is written last,
so a directory without it is an interrupted run and is never loaded.
"""

import json
import math
import os
import re
import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GeneralizedLinearRegression
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import data_root

TARGETS = ("article_count", "high_confidence_article_count")
CATEGORICAL_CHOICES = ("state", "disaster_type")
DEFAULT_CATEGORICAL = ("disaster_type",)
POPULATION_FEATURE = "log_population"
NUMERIC_FEATURES = (
    "log_baseline",
    "log_damage_usd",
    "log_deaths",
    "log_injuries",
    "log_noaa_events",
    "noaa_window",
)
KEY_COLUMNS = ("state", "county_fips", "coverage_date", "disaster_type")
# Live rows have no NOAA record yet; scoring treats missing impact columns as "no confirmed
# impact", so a live score is the coverage expected from baseline volume, size and hazard.
IMPACT_DEFAULTS: dict[str, Any] = {
    "property_damage_usd": 0.0,
    "crop_damage_usd": 0.0,
    "deaths": 0,
    "injuries": 0,
    "noaa_event_count": 0,
    "within_noaa_window": False,
}
METADATA_FILE = "metadata.json"
MODEL_DIR = "model"


def models_root(root: str | None = None) -> str:
    return f"{root or data_root()}/models"


# File checks go through Hadoop's FileSystem, so DATA_ROOT can be local, hdfs:// or gs://.
def _hadoop_path(spark: SparkSession, path: str):
    return spark._jvm.org.apache.hadoop.fs.Path(path)


def _filesystem(spark: SparkSession, path: str):
    return _hadoop_path(spark, path).getFileSystem(spark._jsc.hadoopConfiguration())


def _exists(spark: SparkSession, path: str) -> bool:
    return bool(_filesystem(spark, path).exists(_hadoop_path(spark, path)))


def _directories(spark: SparkSession, path: str) -> list[tuple[str, int]]:
    """(path, modification time in ms) of each subdirectory; empty when path is missing."""
    if not _exists(spark, path):
        return []
    return [
        (status.getPath().toString(), int(status.getModificationTime()))
        for status in _filesystem(spark, path).listStatus(_hadoop_path(spark, path))
        if status.isDirectory()
    ]


def _write_text(spark: SparkSession, path: str, text: str) -> None:
    """Write via a temporary file and rename, so readers never see a half-written file."""
    filesystem = _filesystem(spark, path)
    temporary = _hadoop_path(spark, f"{path}.tmp")
    stream = filesystem.create(temporary, True)
    try:
        stream.write(bytearray(text.encode("utf-8")))
    finally:
        stream.close()
    final = _hadoop_path(spark, path)
    filesystem.delete(final, False)
    if not filesystem.rename(temporary, final):
        raise OSError(f"Could not move {path}.tmp into place")


def _read_text(spark: SparkSession, path: str) -> str:
    return "\n".join(row.value for row in spark.read.text(path, wholetext=True).collect())


def add_features(rows: DataFrame) -> DataFrame:
    """Add the model's numeric features; absent or null NOAA impact columns count as zero."""
    for column, default in IMPACT_DEFAULTS.items():
        if column not in rows.columns:
            rows = rows.withColumn(column, F.lit(default))
    damage = F.coalesce(F.col("property_damage_usd").cast("double"), F.lit(0.0)) + F.coalesce(
        F.col("crop_damage_usd").cast("double"), F.lit(0.0)
    )

    def log_count(column: str):
        return F.log1p(F.greatest(F.coalesce(F.col(column).cast("double"), F.lit(0.0)), F.lit(0.0)))

    return (
        rows.withColumn("log_baseline", log_count("baseline_article_count"))
        .withColumn("log_damage_usd", F.log1p(F.greatest(damage, F.lit(0.0))))
        .withColumn("log_deaths", log_count("deaths"))
        .withColumn("log_injuries", log_count("injuries"))
        .withColumn("log_noaa_events", log_count("noaa_event_count"))
        .withColumn(
            "noaa_window",
            F.coalesce(F.col("within_noaa_window"), F.lit(False)).cast("double"),
        )
        .transform(
            lambda frame: (
                frame.withColumn(
                    POPULATION_FEATURE, F.log(F.col("population").cast("double") / 1e6)
                )
                if "population" in frame.columns
                else frame
            )
        )
    )


def numeric_features(population: bool) -> tuple[str, ...]:
    return (*NUMERIC_FEATURES, POPULATION_FEATURE) if population else NUMERIC_FEATURES


def training_rows(daily: DataFrame, target: str = "article_count") -> DataFrame:
    """State rows with a complete-day target, a positive baseline and, if joined, population.

    ``high_confidence_article_count`` is filled on incomplete archive days too, so rows are
    also limited to ``gkg_day_complete`` days when the column is present.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    if target not in daily.columns:
        raise ValueError(f"Daily coverage has no {target} column")
    condition = (
        F.col("county_fips").isNull()
        & F.col(target).isNotNull()
        & (F.col("baseline_article_count") > 0)
    )
    if "gkg_day_complete" in daily.columns:
        condition &= F.coalesce(F.col("gkg_day_complete"), F.lit(False))
    if "population" in daily.columns:
        condition &= F.col("population") > 0
    return add_features(daily.where(condition)).withColumn("label", F.col(target).cast("double"))


def build_pipeline(
    reg_param: float = 0.01,
    max_iter: int = 50,
    *,
    categorical: Sequence[str] = DEFAULT_CATEGORICAL,
    numeric: Sequence[str] = NUMERIC_FEATURES,
) -> Pipeline:
    unknown = set(categorical) - set(CATEGORICAL_CHOICES)
    if unknown:
        raise ValueError(f"Unknown categorical features: {', '.join(sorted(unknown))}")
    categorical = [column for column in CATEGORICAL_CHOICES if column in categorical]
    indexed = [f"{column}_index" for column in categorical]
    encoded = [f"{column}_onehot" for column in categorical]
    encoding = (
        [
            # "keep" gives a state or hazard unseen in training its own all-zero bucket.
            StringIndexer(inputCols=categorical, outputCols=indexed, handleInvalid="keep"),
            OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
        ]
        if categorical
        else []
    )
    return Pipeline(
        stages=[
            *encoding,
            VectorAssembler(inputCols=[*numeric, *encoded], outputCol="features"),
            GeneralizedLinearRegression(
                family="poisson",
                link="log",
                labelCol="label",
                featuresCol="features",
                predictionCol="prediction",
                regParam=reg_param,
                maxIter=max_iter,
            ),
        ]
    )


def baseline_rate(rows: DataFrame) -> float:
    """Fit the flat share-of-baseline comparator on training rows only."""
    return float(rows.agg(F.sum("label") / F.sum("baseline_article_count")).first()[0] or 0.0)


def evaluate(scored: DataFrame, *, naive_rate: float) -> dict[str, float | int | None]:
    """RMSE, MAE and mean Poisson deviance of predictions, next to a share-of-baseline guess."""
    naive = F.col("baseline_article_count") * F.lit(naive_rate)

    def deviance(prediction):
        mu = F.greatest(prediction, F.lit(1e-9))
        y = F.col("label")
        return 2 * (F.when(y > 0, y * F.log(y / mu)).otherwise(0.0) - (y - mu))

    stats = scored.agg(
        F.count("*").alias("rows"),
        F.sqrt(F.avg((F.col("prediction") - F.col("label")) ** 2)).alias("rmse"),
        F.avg(F.abs(F.col("prediction") - F.col("label"))).alias("mae"),
        F.avg(deviance(F.col("prediction"))).alias("mean_poisson_deviance"),
        F.sqrt(F.avg((naive - F.col("label")) ** 2)).alias("naive_rmse"),
        F.avg(deviance(naive)).alias("naive_mean_poisson_deviance"),
    ).first()
    return stats.asDict()


def new_version(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def split_by_date(rows: DataFrame, holdout_days: int) -> tuple[DataFrame, DataFrame, Any]:
    """Hold out the last ``holdout_days`` coverage dates, so no day is in both sets.

    A random row split puts other days of the same disaster in training, which makes the
    holdout look better than a forecast of new days would be.
    """
    dates = [
        row[0]
        for row in rows.select("coverage_date")
        .distinct()
        .orderBy(F.desc("coverage_date"))
        .collect()
    ]
    if holdout_days < 1 or len(dates) <= holdout_days:
        return rows, rows.limit(0), None
    first_holdout = dates[holdout_days - 1]
    return (
        rows.where(F.col("coverage_date") < first_holdout),
        rows.where(F.col("coverage_date") >= first_holdout),
        first_holdout,
    )


def train_model(
    daily: DataFrame,
    output_root: str,
    *,
    target: str = "article_count",
    reg_param: float = 0.01,
    holdout_days: int = 7,
    categorical: Sequence[str] = DEFAULT_CATEGORICAL,
    min_rows: int = 30,
    version: str | None = None,
    sources: Sequence[str] = (),
) -> tuple[str, PipelineModel, dict[str, Any]]:
    """Fit on all but the last dates, refit on every row, and save the model with metadata.

    Join Census population onto ``daily`` first (``add_population``) to use it as a feature.
    """
    if holdout_days < 0:
        raise ValueError("holdout_days must not be negative")
    numeric = numeric_features("population" in daily.columns)
    rows = training_rows(daily, target).cache()
    try:
        row_count = rows.count()
        if row_count < min_rows:
            raise ValueError(
                f"Only {row_count} complete state-days with a positive baseline; "
                f"need at least {min_rows}. Run the batch over more dates."
            )
        holdout: dict[str, Any] | None = None
        holdout_naive_rate: float | None = None
        train, test, holdout_start = split_by_date(rows, holdout_days)
        if holdout_start is not None and train.limit(1).count():
            fitted = build_pipeline(reg_param, categorical=categorical, numeric=numeric).fit(train)
            holdout_naive_rate = baseline_rate(train)
            holdout = evaluate(fitted.transform(test), naive_rate=holdout_naive_rate)
        model = build_pipeline(reg_param, categorical=categorical, numeric=numeric).fit(rows)
        full_naive_rate = baseline_rate(rows)
        in_sample = evaluate(model.transform(rows), naive_rate=full_naive_rate)
        coverage = rows.agg(F.min("coverage_date"), F.max("coverage_date")).first()
        disaster_types = sorted(row[0] for row in rows.select("disaster_type").distinct().collect())
    finally:
        rows.unpersist()

    version = version or new_version()
    output = f"{output_root.rstrip('/')}/{version}"
    model.write().save(f"{output}/{MODEL_DIR}")
    glm = model.stages[-1]
    metadata: dict[str, Any] = {
        "version": version,
        "trained_at": datetime.now(UTC).isoformat(),
        "target": target,
        "family": "poisson",
        "link": "log",
        "reg_param": reg_param,
        "numeric_features": list(numeric),
        "categorical_features": [c for c in CATEGORICAL_CHOICES if c in categorical],
        # The assembler puts numeric features first, so their coefficients lead the vector.
        "numeric_coefficients": {
            name: float(value)
            for name, value in zip(numeric, glm.coefficients.toArray()[: len(numeric)], strict=True)
        },
        "intercept": glm.intercept,
        "training_rows": row_count,
        "coverage_date_min": str(coverage[0]),
        "coverage_date_max": str(coverage[1]),
        "disaster_types": disaster_types,
        "holdout_method": "last_dates",
        "holdout_days": holdout_days,
        "holdout_start_date": str(holdout_start) if holdout_start is not None else None,
        "holdout_metrics": holdout,
        "holdout_naive_rate": holdout_naive_rate,
        "in_sample_metrics": in_sample,
        "in_sample_naive_rate": full_naive_rate,
        "sources": list(sources),
    }
    _write_text(
        daily.sparkSession,
        f"{output}/{METADATA_FILE}",
        json.dumps(metadata, indent=2, default=str) + "\n",
    )
    return output, model, metadata


def latest_model_dir(spark: SparkSession, root: str | None = None) -> str | None:
    """Newest complete model directory (one with metadata.json), or None."""
    complete = [
        path
        for path, _ in _directories(spark, models_root(root))
        if _exists(spark, f"{path}/{METADATA_FILE}")
    ]
    # Versions are UTC timestamps, so the greatest name is the newest model.
    return max(complete, key=lambda path: path.rstrip("/").rsplit("/", 1)[-1]) if complete else None


def load_model(spark: SparkSession, model_dir: str) -> tuple[PipelineModel, dict[str, Any]]:
    metadata = json.loads(_read_text(spark, f"{model_dir}/{METADATA_FILE}"))
    return PipelineModel.load(f"{model_dir}/{MODEL_DIR}"), metadata


def load_latest_model(
    spark: SparkSession, root: str | None = None
) -> tuple[PipelineModel, dict[str, Any]]:
    """The newest complete batch model and its metadata; raises if none has been trained."""
    model_dir = latest_model_dir(spark, root)
    if model_dir is None:
        raise FileNotFoundError(f"No trained model under {models_root(root)}; run make train")
    return load_model(spark, model_dir)


def score_coverage(
    model: PipelineModel,
    rows: DataFrame,
    *,
    source: str,
    model_version: str,
    target: str = "article_count",
    population: DataFrame | None = None,
) -> DataFrame:
    """Return rows shaped for ``coverage_scores``; rows without a baseline are not scored.

    A model trained with population needs it at scoring time too: pass the Census table as
    ``population`` (or rows already joined with ``add_population``). Rows without an estimate
    are not scored.

    The prediction is a full-day count of ``target``. Historical rows report that same
    complete-day column as ``observed_article_count`` (null for incomplete days, so a partial
    day is never read as under-covered). Live rows report their running window count.
    """
    if source not in ("historical", "live"):
        raise ValueError("source must be 'historical' or 'live'")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    observed_column = (
        target if source == "historical" or target != "article_count" else "observed_article_count"
    )
    for column, kind in (
        ("county_fips", "string"),
        ("county_name", "string"),
        (observed_column, "long"),
    ):
        if column not in rows.columns:
            rows = rows.withColumn(column, F.lit(None).cast(kind))
    observed = F.col(observed_column)
    eligible = rows.where(F.col("baseline_article_count").isNotNull())
    if POPULATION_FEATURE in _assembler_inputs(model):
        if "population" not in eligible.columns:
            if population is None:
                raise ValueError("This model uses population; pass population= to score rows")
            from news_and_bias.population import add_population

            eligible = add_population(eligible, population)
        eligible = eligible.where(F.col("population") > 0)
    eligible = add_features(eligible)
    return model.transform(eligible).select(
        "state",
        "county_fips",
        "county_name",
        "coverage_date",
        "disaster_type",
        F.lit(source).alias("source"),
        F.lit(model_version).alias("model_version"),
        F.round(F.col("prediction"), 4).alias("predicted_article_count"),
        observed.cast("long").alias("observed_article_count"),
        F.col("baseline_article_count").cast("long").alias("baseline_article_count"),
    )


def _assembler_inputs(model: PipelineModel) -> list[str]:
    return next(
        stage.getInputCols() for stage in model.stages if isinstance(stage, VectorAssembler)
    )


def discover_runs(spark: SparkSession, root: str | None = None) -> list[str]:
    """Newest complete run directory per batch date range, oldest first, so later runs win."""
    runs = []
    for date_range, _ in _directories(spark, f"{root or data_root()}/curated/disaster_coverage"):
        complete = [
            (path, modified)
            for path, modified in _directories(spark, date_range)
            if path.rstrip("/").rsplit("/", 1)[-1].startswith("run-")
            and _exists(spark, f"{path}/daily/_SUCCESS")
            and _exists(spark, f"{path}/followup/_SUCCESS")
        ]
        if complete:
            runs.append(max(complete, key=lambda run: run[1]))
    return [path for path, _ in sorted(runs, key=lambda run: run[1])]


def read_daily(spark: SparkSession, runs: Sequence[str]) -> DataFrame:
    """Later snapshots replace their entire declared date range, including empty dates.

    Keep the batch layout <YYYY-MM-DD_YYYY-MM-DD>/run-<id>/daily when copying a run.
    Row minima/maxima cannot describe an empty snapshot or its empty boundary dates.
    """
    if not runs:
        raise ValueError("No batch runs to train on")
    daily = None
    for run in runs:
        if not _exists(spark, f"{run.rstrip('/')}/daily/_SUCCESS"):
            raise ValueError(f"Incomplete daily output (missing _SUCCESS): {run}")
        date_range = run.rstrip("/").rpartition("/")[0].rpartition("/")[2]
        match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})", date_range)
        if match is None:
            raise ValueError(f"Run must keep its YYYY-MM-DD_YYYY-MM-DD parent directory: {run}")
        start, end = (date.fromisoformat(value) for value in match.groups())
        if start > end:
            raise ValueError(f"Reversed batch date range: {date_range}")
        frame = spark.read.parquet(f"{run.rstrip('/')}/daily")
        in_range = F.col("coverage_date").between(start, end)
        if frame.where(F.col("coverage_date").isNull() | ~in_range).limit(1).count():
            raise ValueError(f"Daily rows outside the declared range {date_range}: {run}")
        daily = (
            frame
            if daily is None
            else daily.where(~in_range).unionByName(frame, allowMissingColumns=True)
        )
    return daily


def _format_metrics(name: str, metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return "Holdout: not enough dates for a holdout split"

    def fmt(value):
        return "n/a" if value is None or math.isnan(value) else f"{value:.3f}"

    return (
        f"{name} ({metrics['rows']} rows): RMSE {fmt(metrics['rmse'])} "
        f"(share-of-baseline guess {fmt(metrics['naive_rmse'])}), "
        f"mean Poisson deviance {fmt(metrics['mean_poisson_deviance'])} "
        f"(guess {fmt(metrics['naive_mean_poisson_deviance'])})"
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        help="Batch run directory containing daily/ (repeatable). Default: newest run per range",
    )
    parser.add_argument("--target", choices=TARGETS, default="article_count")
    parser.add_argument("--reg-param", type=float, default=0.01, help="L2 penalty for the GLM")
    parser.add_argument(
        "--holdout-days",
        type=int,
        default=7,
        help="Hold out the last N coverage dates for the honest test (0 disables)",
    )
    parser.add_argument(
        "--categorical",
        nargs="*",
        choices=CATEGORICAL_CHOICES,
        default=list(DEFAULT_CATEGORICAL),
        help="One-hot features. Default: disaster_type only; state would absorb state gaps",
    )
    population = parser.add_mutually_exclusive_group()
    population.add_argument(
        "--population",
        type=Path,
        help="Census county totals CSV. Default: the make population file, if present",
    )
    population.add_argument(
        "--no-population", action="store_true", help="Train without the population feature"
    )
    parser.add_argument("--min-rows", type=int, default=30)
    parser.add_argument(
        "--score-postgres",
        action="store_true",
        help="Also upsert historical state-day scores into coverage_scores",
    )
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    if args.holdout_days < 0:
        parser.error("--holdout-days must not be negative")
    root = data_root()
    census = None
    if not args.no_population:
        from news_and_bias.population import population_path

        census = args.population or population_path(root if "://" not in root else None)
        if not census.is_file():
            if args.population:
                parser.error(f"{census} does not exist")
            print(f"No Census file at {census}; training without population (make population)")
            census = None

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Train expected coverage model")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        runs = args.inputs or discover_runs(spark, root)
        if not runs:
            raise SystemExit(
                f"No complete batch runs under {root}/curated/disaster_coverage; pass --input"
            )
        daily = read_daily(spark, runs)
        if census is not None:
            from news_and_bias.population import add_population, population_frame, read_population

            daily = add_population(daily, population_frame(spark, read_population(census)))
        daily = daily.cache()
        output, model, metadata = train_model(
            daily,
            models_root(root),
            target=args.target,
            reg_param=args.reg_param,
            holdout_days=args.holdout_days,
            categorical=args.categorical,
            min_rows=args.min_rows,
            sources=[*runs, *([str(census)] if census else [])],
        )
        print(f"Model {metadata['version']} saved to {output}")
        print(f"Trained on {metadata['training_rows']} state-days from {len(runs)} run(s)")
        features = metadata["numeric_features"] + metadata["categorical_features"]
        print(f"Features: {', '.join(features)}")
        print(
            _format_metrics(
                f"Holdout from {metadata['holdout_start_date']}", metadata["holdout_metrics"]
            )
        )
        print(_format_metrics("In sample", metadata["in_sample_metrics"]))
        if args.score_postgres:
            from news_and_bias.serving.postgres import connect_postgres, upsert_coverage_scores

            scores = score_coverage(
                model,
                daily.where(F.col("county_fips").isNull()),
                source="historical",
                model_version=metadata["version"],
                target=args.target,
            )
            with connect_postgres() as connection:
                written = upsert_coverage_scores(
                    connection, scores.toLocalIterator(), batch_size=args.batch_size
                )
            print(f"Upserted {written} historical rows into coverage_scores")
        daily.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
