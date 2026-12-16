# July 2025 refresh: mapping, confidence, and serving data

Refreshed December 14, 2026 for July 1–31 NOAA onsets and news through August 14.
The executed [findings notebook](../notebooks/scale_findings.ipynb) now compares
all-tag and high-confidence coverage with the same all-news denominator. These
are candidate coverage measures, not proof of reporting bias.

## Updated handoff

[Download the refreshed ZIP from team Drive](https://drive.google.com/file/d/1bwozk8W9ZwvUH0q5BiVQHHbYCfcT5YPA/view?usp=drivesdk).
Extract it first; its README includes loading and retraining commands. The file checksum
and Drive location are recorded in `docs/analysis/july2025/handoff.json`.

- Run: `run-ac4f13c5e9f7482c8d5b5db7ac413002`.
- `daily/`: **92,158 rows**, including **71,884 county rows**.
- `followup/`: **69,285 rows**, including **49,050 county rows**; all **4,619**
  geography/hazard/onset cohorts contain exactly 15 distinct lags.
- `baseline/`: **66,495 rows**, including **64,965 county rows**. This is independent
  all-news volume, rather than baselines reconstructed from sparse hazard rows.
- `severe_storm` replaces the three old storm keys. Confidence counts are populated
  wherever news is observed and never exceed the corresponding observed count.
- All three tables retain their exact row counts after two PostgreSQL 16 loads.
  County FIPS and available NOAA county names are preserved. Census per-capita
  views retain every row, and all state rows match population estimates.

The cached input inventory is unchanged: **4,215 of 4,320** expected archives,
**20.61 GiB compressed**. The 105 gaps were not retried during this refresh:
July 1 has no files and July 2 has 87/96. No missing counts were fabricated.
Period comparisons use **29 complete dates**. Follow-up curves use **1,248 of
1,349 state onset cohorts** with complete usable windows.

Cleaning used `dev` commit `b21b98a`; the join used integration commit `a89060e`
([PR #20](https://github.com/mitzitler/news-and-bias/pull/20)), which combines the
dashboard's baseline exporter with current dev, Census, and streaming changes.
The clean and join stages took **403.110 s** and **46.139 s** locally. Other tests
ran concurrently; these timings are not controlled performance comparisons.
The notebook's input-size chart remains explicitly labelled as the **December 10**
benchmark. Exact hashes, measurements and validation are in the JSON snapshots.

## Model validation for Henry

Tested PR #15 at `49e5aa8` on this new run, using Census population and hazard
categories, with state one-hot omitted. Both targets used **19,537 complete state
rows**, with **4,639 rows on July 25–31** held out. The comparator was fitted on
training dates only.

| Target | Holdout RMSE | Comparator RMSE | Poisson deviance | Comparator deviance |
| --- | ---: | ---: | ---: | ---: |
| All tags | 141.020 | 141.563 | 71.961 | 76.483 |
| High confidence | 138.558 | 138.321 | 71.484 | 75.207 |

The gain is modest and metric-dependent: the confidence model's RMSE is slightly
worse than its comparator even though deviance improves. Coefficients, counts and
both fitted benchmark rates are saved in `model_validation.json`. Injuries and
population still have small negative coefficients; coefficients are not causal
estimates. Spark used its Quasi-Newton fallback after singular-covariance warnings;
training completed and reported finite metrics.

The holdout separates dates, **not disaster cohorts**. Features include same-day
news volume and retrospective NOAA impact, so this is a conditional expected-coverage
model, not a forecast that can run before those inputs exist. Henry owns the model;
these are reproducible validation runs, not a separate replacement implementation.

## Read the report

The notebook reads bounded JSON aggregates in `docs/analysis/july2025/` and needs
pandas and matplotlib. It runs without raw archives, Spark, Postgres, or credentials.
PNG/PDF plots are under `docs/analysis/july2025/charts/`. The added confidence chart
uses identical denominators for both counts. Neither these shares nor the new
tag-confidence score is a harm-normalized or independently validated bias score.

## Reproduce the raw-to-summary run

Use a fresh local directory; cleaning overwrites that directory's clean tables.
The scripts never overwrite the earlier team's sample. Keep Java compatible with
your Spark version and set `JAVA_HOME` if necessary. This run used Java 21,
Python 3.12, and Spark 4.3; exact measured versions and commits are in the snapshot.

```bash
export DATA_ROOT="$PWD/data/july_refresh"
uv run python scripts/run_scale_pipeline.py --stage backfill \
  --data-root "$DATA_ROOT" --start 2025-07-01 --end 2025-07-31
uv run python scripts/run_scale_pipeline.py --stage clean \
  --data-root "$DATA_ROOT" --start 2025-07-01 --end 2025-08-14
uv run python scripts/run_scale_pipeline.py --stage join \
  --data-root "$DATA_ROOT" --start 2025-07-01 --end 2025-07-31

# Set RUN to the exact run-<id> directory printed in the join log.
export RUN="$DATA_ROOT/curated/disaster_coverage/2025-07-01_2025-07-31/run-<id>"
uv run python -m news_and_bias.batch.findings \
  --input "$RUN" --clean-root "$DATA_ROOT/clean" \
  --start 2025-07-01 --end 2025-07-31 \
  --output data/scale_report_new
```

`--start/--end` on the **clean** wrapper describe the input period in its measurement
record; cleaning processes every archive in that data root. Use a fresh root or the
sample-view script below to isolate an exact period. The backfill adds 14 days after
the requested onset end. Missing 404 slots remain missing; rerunning retries them
and any interrupted connections. No raw archive is committed to Git.

Each stage writes a log and machine-readable timing record under `measurements/`.
Defaults are `local[2]`, 4 GiB driver heap, eight shuffle partitions, and a 12 GiB
free-disk reserve. The reserve is a guard, not a disk-size estimate. Allow space for
compressed raw archives, Spark's disk cache/shuffle, and Parquet outputs. Report
timings include process startup and are rounded to the two-second monitoring interval.

## Input-size measurements

Create raw-input views without copying the archives, then run their clean stages
**sequentially**, with the same resource settings:

```bash
uv run python scripts/prepare_scale_sample.py --source "$DATA_ROOT" \
  --destination "$DATA_ROOT/benchmarks/day01" --start 2025-07-05 --end 2025-07-05
uv run python scripts/run_scale_pipeline.py --stage clean \
  --data-root "$DATA_ROOT/benchmarks/day01" --start 2025-07-05 --end 2025-07-05
uv run python scripts/prepare_scale_sample.py --source "$DATA_ROOT" \
  --destination "$DATA_ROOT/benchmarks/day07" --start 2025-07-05 --end 2025-07-11
uv run python scripts/run_scale_pipeline.py --stage clean \
  --data-root "$DATA_ROOT/benchmarks/day07" --start 2025-07-05 --end 2025-07-11
```

The sample destinations must be new and every requested archive must exist. Each
clean run also parses the same annual NOAA file. The comparison therefore includes
fixed NOAA work and startup overhead. These are single observations on one machine;
OS file caches and other system activity are uncontrolled. Input contents vary by
date. Do not infer distributed speedup or extrapolate a full-year runtime from them.

## Analysis rules

- A period's numerator is distinct article URLs per state, hazard, and UTC day,
  summed over **complete archive dates only**. A URL seen on multiple days counts
  once on each day; these are article-days, not globally unique articles.
- The denominator comes from the independent all-news state/day baseline, including
  dates with no hazard row. Never reconstruct it by summing sparse hazard rows.
- NOAA onset counts and impact in the period comparison use those same complete
  dates. Missing damage is not converted to zero. NOAA records are administrative
  records, not necessarily distinct disasters.
- State totals already include county-tagged articles and events. County rows are
  preserved in Parquet but never added to state rows in these charts.
- Follow-up curves use only state/hazard/onset cohorts with all 15 distinct lags,
  complete archive days, and a positive news baseline on each day. The same set of
  cohorts contributes at every lag for a hazard. Overlapping cohorts are not
  independent disasters; these curves cannot establish causal media response.
- Tag, place, and date agreement produces candidate coverage. It does not establish
  that an article is about a particular NOAA event. False positives, syndication,
  multiple place mentions, and source mix remain limitations.

The exporter verifies both `_SUCCESS` markers, unique output keys, date scope, and
null counts on incomplete dates. Its driver collects only bounded aggregate tables
(at most 5,000 records per table); raw and article-level processing stays in Spark.
Tests cover sparse denominators, missing days, geography overlap, confidence nulls,
complete follow-up cohorts, and bounded exports.

To serve this run, use the baseline-aware loader from PR #20 (or dev after that
integration merges). Extract the ZIP and preserve the date-range parent directory
so the model loader can identify whole-snapshot replacement bounds:

```bash
make load-batch ARGS="--input $RUN --start 2025-07-01 --end 2025-07-31"
```

This replaces the selected historical range. It is separate from producing the
notebook and does not alter live stream tables.

## Attribution

Siva's Bundle 6 work was developed with OpenAI Codex assistance for implementation,
validation, and report preparation. GDELT and NOAA are the underlying data sources;
the existing team parser, clean pipeline, and join define the exported metrics.
