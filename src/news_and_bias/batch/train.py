"""Train the expected-coverage model and score state-days against it.

The model predicts how many disaster articles a state-day should get from its NOAA impact
(damage, deaths, injuries, event count), its hazard type, the state, and the day's baseline
news volume. A Poisson GLM with a log link keeps predictions non-negative and makes every
coefficient a multiplicative effect on expected coverage, which is easy to explain in the
findings. Coverage below the prediction is the "lack of coverage" signal.

Run ``make train`` to train on every complete batch run under
``DATA_ROOT/curated/disaster_coverage/``, or pass ``--input`` one or more run directories.
Each model is saved to ``DATA_ROOT/models/<version>/``; ``metadata.json`` is written last,
so a directory without it is an interrupted run and is never loaded.
"""

import json
import math
import os
import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GeneralizedLinearRegression
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from news_and_bias.config import data_root

TARGETS = ("article_count", "high_confidence_article_count")
CATEGORICAL_FEATURES = ("state", "disaster_type")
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
# impact", so a live score is the coverage expected from baseline volume, state and hazard.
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
    )


def training_rows(daily: DataFrame, target: str = "article_count") -> DataFrame:
    """State rows with a complete-day target and a positive baseline."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    if target not in daily.columns:
        raise ValueError(f"Daily coverage has no {target} column")
    rows = daily.where(
        F.col("county_fips").isNull()
        & F.col(target).isNotNull()
        & (F.col("baseline_article_count") > 0)
    )
    return add_features(rows).withColumn("label", F.col(target).cast("double"))


def build_pipeline(reg_param: float = 0.01, max_iter: int = 50) -> Pipeline:
    indexed = [f"{column}_index" for column in CATEGORICAL_FEATURES]
    encoded = [f"{column}_onehot" for column in CATEGORICAL_FEATURES]
    return Pipeline(
        stages=[
            # "keep" gives a state or hazard unseen in training its own all-zero bucket.
            StringIndexer(
                inputCols=list(CATEGORICAL_FEATURES), outputCols=indexed, handleInvalid="keep"
            ),
            OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
            VectorAssembler(inputCols=[*NUMERIC_FEATURES, *encoded], outputCol="features"),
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


def evaluate(scored: DataFrame) -> dict[str, float | int | None]:
    """RMSE, MAE and mean Poisson deviance of predictions, next to a share-of-baseline guess."""
    rate = scored.agg(F.sum("label") / F.sum("baseline_article_count")).first()[0] or 0.0
    naive = F.col("baseline_article_count") * F.lit(rate)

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


def train_model(
    daily: DataFrame,
    output_root: str,
    *,
    target: str = "article_count",
    reg_param: float = 0.01,
    test_fraction: float = 0.2,
    seed: int = 42,
    min_rows: int = 30,
    version: str | None = None,
    sources: Sequence[str] = (),
) -> tuple[str, PipelineModel, dict[str, Any]]:
    """Fit on a random split, refit on every row, and save the model with its metadata."""
    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be in [0, 1)")
    rows = training_rows(daily, target).cache()
    try:
        row_count = rows.count()
        if row_count < min_rows:
            raise ValueError(
                f"Only {row_count} complete state-days with a positive baseline; "
                f"need at least {min_rows}. Run the batch over more dates."
            )
        holdout: dict[str, Any] | None = None
        if test_fraction > 0:
            train, test = rows.randomSplit([1 - test_fraction, test_fraction], seed=seed)
            if test.limit(1).count() and train.limit(1).count():
                fitted = build_pipeline(reg_param).fit(train)
                holdout = evaluate(fitted.transform(test))
        model = build_pipeline(reg_param).fit(rows)
        in_sample = evaluate(model.transform(rows))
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
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        # The assembler puts numeric features first, so their coefficients lead the vector.
        "numeric_coefficients": {
            name: float(value)
            for name, value in zip(
                NUMERIC_FEATURES, glm.coefficients.toArray()[: len(NUMERIC_FEATURES)], strict=True
            )
        },
        "intercept": glm.intercept,
        "training_rows": row_count,
        "coverage_date_min": str(coverage[0]),
        "coverage_date_max": str(coverage[1]),
        "disaster_types": disaster_types,
        "holdout_metrics": holdout,
        "in_sample_metrics": in_sample,
        "sources": list(sources),
    }
    _write_metadata(output, metadata)
    return output, model, metadata


def _write_metadata(output: str, metadata: dict[str, Any]) -> None:
    path = Path(output.removeprefix("file:")) / METADATA_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    temporary.replace(path)


def latest_model_dir(root: str | None = None) -> str | None:
    """Newest complete model directory (one with metadata.json), or None."""
    base = Path(models_root(root).removeprefix("file:"))
    if not base.is_dir():
        return None
    complete = sorted(
        child.name
        for child in base.iterdir()
        if child.is_dir() and (child / METADATA_FILE).is_file()
    )
    return str(base / complete[-1]) if complete else None


def load_model(model_dir: str) -> tuple[PipelineModel, dict[str, Any]]:
    metadata = json.loads((Path(model_dir) / METADATA_FILE).read_text())
    return PipelineModel.load(f"{model_dir}/{MODEL_DIR}"), metadata


def load_latest_model(root: str | None = None) -> tuple[PipelineModel, dict[str, Any]]:
    """Used by the stream job to score live state-days with the newest batch model."""
    model_dir = latest_model_dir(root)
    if model_dir is None:
        raise FileNotFoundError(f"No trained model under {models_root(root)}; run make train")
    return load_model(model_dir)


def score_coverage(
    model: PipelineModel, rows: DataFrame, *, source: str, model_version: str
) -> DataFrame:
    """Return rows shaped for ``coverage_scores``; rows without a baseline are not scored.

    ``observed_article_count`` is the complete-day ``article_count`` when present, otherwise
    the row's observed (possibly partial-day) count.
    """
    if source not in ("historical", "live"):
        raise ValueError("source must be 'historical' or 'live'")
    for column in ("county_fips", "county_name"):
        if column not in rows.columns:
            rows = rows.withColumn(column, F.lit(None).cast("string"))
    observed = (
        F.coalesce(F.col("article_count"), F.col("observed_article_count"))
        if "article_count" in rows.columns
        else F.col("observed_article_count")
    )
    eligible = add_features(rows.where(F.col("baseline_article_count").isNotNull()))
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


def discover_runs(root: str | None = None) -> list[str]:
    """Newest complete run directory per batch date range, oldest first, so later runs win."""
    base = Path(f"{root or data_root()}/curated/disaster_coverage".removeprefix("file:"))
    if not base.is_dir():
        return []
    runs = []
    for date_range in sorted(child for child in base.iterdir() if child.is_dir()):
        complete = [
            run
            for run in date_range.glob("run-*")
            if (run / "daily" / "_SUCCESS").is_file() and (run / "followup" / "_SUCCESS").is_file()
        ]
        if complete:
            runs.append(max(complete, key=lambda run: run.stat().st_mtime))
    return [str(run) for run in sorted(runs, key=lambda run: run.stat().st_mtime)]


def read_daily(spark: SparkSession, runs: Sequence[str]) -> DataFrame:
    """Union the daily tables; where date ranges overlap, the later run in ``runs`` wins."""
    if not runs:
        raise ValueError("No batch runs to train on")
    frames = []
    for order, run in enumerate(runs):
        marker = Path(f"{run.rstrip('/')}/daily/_SUCCESS".removeprefix("file:"))
        if not marker.is_file():
            raise ValueError(f"Incomplete daily output (missing _SUCCESS): {run}")
        frames.append(
            spark.read.parquet(f"{run.rstrip('/')}/daily").withColumn("_run_order", F.lit(order))
        )
    daily = frames[0]
    for frame in frames[1:]:
        daily = daily.unionByName(frame, allowMissingColumns=True)
    newest = Window.partitionBy(*KEY_COLUMNS).orderBy(F.col("_run_order").desc())
    return (
        daily.withColumn("_rank", F.row_number().over(newest))
        .where(F.col("_rank") == 1)
        .drop("_rank", "_run_order")
    )


def _format_metrics(name: str, metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return f"{name}: not enough rows for a holdout split"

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
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=30)
    parser.add_argument(
        "--score-postgres",
        action="store_true",
        help="Also upsert historical state-day scores into coverage_scores",
    )
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    if not 0 <= args.test_fraction < 1:
        parser.error("--test-fraction must be in [0, 1)")
    root = data_root()
    runs = args.inputs or discover_runs(root)
    if not runs:
        parser.error(f"No complete batch runs under {root}/curated/disaster_coverage; pass --input")

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Train expected coverage model")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        daily = read_daily(spark, runs).cache()
        output, model, metadata = train_model(
            daily,
            models_root(root),
            target=args.target,
            reg_param=args.reg_param,
            test_fraction=args.test_fraction,
            seed=args.seed,
            min_rows=args.min_rows,
            sources=runs,
        )
        print(f"Model {metadata['version']} saved to {output}")
        print(f"Trained on {metadata['training_rows']} state-days from {len(runs)} run(s)")
        print(_format_metrics("Holdout", metadata["holdout_metrics"]))
        print(_format_metrics("In sample", metadata["in_sample_metrics"]))
        if args.score_postgres:
            from news_and_bias.serving.postgres import connect_postgres, upsert_coverage_scores

            scores = score_coverage(
                model,
                daily.where(F.col("county_fips").isNull()),
                source="historical",
                model_version=metadata["version"],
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
