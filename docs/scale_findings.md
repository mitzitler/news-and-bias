# July 2025 scale run and coverage findings

Bundle 6 extends the historical sample to all July 2025 NOAA onsets, with GDELT
archives requested through August 14 for days 0–14 of follow-up. It is a measured
local run, not a full-year or multi-node benchmark. The executed notebook is
[`notebooks/scale_findings.ipynb`](../notebooks/scale_findings.ipynb).

## Measured result, December 10

- 4,215 of 4,320 requested GKG archives: **20.61 GiB compressed**, with **63.74 GiB**
  of GKG member content reported by ZIP metadata. July 1 has no files and July 2 has
  87 of 96; the missing 105 slots returned HTTP 404 after retry.
- The full clean stage took **327.019 seconds**; the July join took **26.162 seconds**.
  One-day and seven-day clean stages took 28.143 and 66.198 seconds, respectively.
- Output: **96,531 daily rows** (19,578 state / 76,953 county) and **75,165 follow-up
  rows** (23,295 state / 51,870 county). All 5,011 onset/geography/hazard cohorts have
  exactly 15 distinct lags. Both full Postgres loads preserved these counts after replay.
- Period comparisons use **29 complete July dates**. Follow-up curves use **1,443 of
  1,553 state onset cohorts** with complete usable windows.
- Among 47 flood states meeting the notebook's baseline-volume screen, all-tag
  coverage share ranges from **1.81% (Nevada)** to **26.86% (Texas)**. Across 294
  complete flood cohorts, mean share is **9.14% on day 0** and **4.62% on day 14**.
  These are candidate-coverage differences, not proof of bias or a causal decay rate.

The exact run, source checksums, date inventory, timing records, and database checks
are saved alongside the aggregate snapshots. The notebook's 16 cells were executed
successfully, and all five PNG charts were visually inspected. The full local test
suite passed **52 tests**, including the PostgreSQL integration tests; Ruff lint
and format checks also passed.

## Read or rerun the report

The notebook reads the small aggregate JSON snapshots in `docs/analysis/july2025/`.
It needs pandas and matplotlib, but not Spark, Postgres, credentials, or raw archives.
Run it from the repository root or `notebooks/` after `uv sync`. Its saved outputs
and PNG/PDF charts under `docs/analysis/july2025/charts/` can be used in slides.

The snapshots are descriptive all-tag coverage measures. They are **not confirmed
bias scores**. Bundle 8's confidence counts are not populated on the measured dev
revision; rerun the join and summary after that work merges before using a
high-confidence headline. No model predictions or population normalization are
invented here.

## Reproduce the raw-to-summary run

Use a fresh local directory; cleaning overwrites that directory's clean tables.
The scripts never overwrite the earlier team's sample. Keep Java compatible with
your Spark version and set `JAVA_HOME` if necessary. This run used Java 21,
Python 3.12, and Spark 4.3; exact measured versions and commits are in the snapshot.

```bash
export DATA_ROOT="$PWD/data/scale_july2025"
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

To serve a newly generated run, use the existing shared loader:

```bash
make load-batch ARGS="--input $RUN --start 2025-07-01 --end 2025-07-31"
```

This replaces the selected historical range. It is separate from producing the
notebook and does not alter live stream tables.

## Attribution

Siva's Bundle 6 work was developed with OpenAI Codex assistance for implementation,
validation, and report preparation. GDELT and NOAA are the underlying data sources;
the existing team parser, clean pipeline, and join define the exported metrics.
