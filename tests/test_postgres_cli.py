"""Batch reloads must name the full range, even when the output has empty days."""

import sys
from datetime import date
from unittest.mock import Mock

import pytest
from pyspark.sql import SparkSession

from news_and_bias.serving import postgres


@pytest.mark.parametrize("bounds", [[], ["--start", "2025-07-05"], ["--end", "2025-07-31"]])
def test_required_range_rejects_missing_bounds_before_spark(monkeypatch, capsys, bounds):
    def unexpected_spark(_builder):
        pytest.fail("Invalid arguments must fail before starting Spark")

    monkeypatch.setattr(SparkSession.Builder, "getOrCreate", unexpected_spark)
    monkeypatch.setattr(
        sys, "argv", ["postgres", "load-historical", "--input", "run", "--require-range", *bounds]
    )
    with pytest.raises(SystemExit) as error:
        postgres.main()
    assert error.value.code == 2
    assert "--require-range requires both --start and --end" in capsys.readouterr().err


@pytest.mark.parametrize("require_range", [False, True])
def test_range_forwarding_and_optional_ad_hoc_inference(monkeypatch, require_range):
    spark = Mock()
    loader = Mock(return_value=(0, 0))
    monkeypatch.setattr(SparkSession.Builder, "getOrCreate", lambda _builder: spark)
    monkeypatch.setattr(postgres, "load_historical_parquet", loader)
    argv = ["postgres", "load-historical", "--input", "run"]
    if require_range:
        argv += ["--require-range", "--start", "2025-07-05", "--end", "2025-07-31"]
    monkeypatch.setattr(sys, "argv", argv)
    postgres.main()
    loader.assert_called_once_with(
        spark,
        "run/daily",
        "run/followup",
        batch_size=1000,
        start_date=date(2025, 7, 5) if require_range else None,
        end_date=date(2025, 7, 31) if require_range else None,
        baseline_path="run/baseline",
    )
    spark.stop.assert_called_once()
