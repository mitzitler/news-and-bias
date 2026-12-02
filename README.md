# news-and-bias

How does news coverage of US natural disasters relate to what actually happened?
This project combines **GDELT 2.0** (global news, updated every 15 minutes) with the
**NOAA Storm Events** database (official US storm records) in a Lambda architecture.

![Architecture](docs/architecture.png)

| Layer | Flow | Code |
|---|---|---|
| Speed | GDELT 15-min files → Poller → Kafka → Spark Structured Streaming → streaming storage | `ingest/`, `stream/` |
| Batch | Historical GDELT + NOAA → raw storage → clean → join → train → model | `batch/` |
| Serving | Live + historical aggregates → Postgres → dashboard | `serving/`, `dashboard/` |

## Repo layout

```
src/news_and_bias/  pipeline code (to be written; see docs/STRUCTURE.md)
notebooks/          data exploration (start here)
docs/               architecture diagram + planned code structure
data/               local data, never committed
```

**[docs/STRUCTURE.md](docs/STRUCTURE.md)** lays out the planned files (poller, streaming handler,
batch jobs, serving, dashboard, SQL, tests): what each one does, which `make` command runs it,
and the data quirks to handle.

## Setup

Requirements:
- Python 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- **Java 17** for Spark. Spark does not support newer Java versions such as 25. With SDKMAN: `sdk install java 17.0.13-tem`, then `sdk use java 17.0.13-tem` in this folder.
- Docker, for Kafka and Postgres

```bash
cp .env.example .env      # then fill in values
uv sync                   # creates .venv and installs everything
make up                   # start Kafka + Postgres
make test
```

Run `make help` to see every command.

## Historical disaster coverage sample

With Python and Spark set up, run these commands from the repository root. This selects July 5
for NOAA event starts and downloads GDELT archives from July 5 through July 19, plus NOAA's annual
Storm Events Details file. The 15 days of zipped GDELT input were about 7 GiB in the example run.

```bash
make backfill ARGS="--start 2025-07-05 --end 2025-07-05"
make clean-data
make join ARGS="--start 2025-07-05 --end 2025-07-05"
```

`DATA_ROOT` defaults to `./data`. The clean tables keep original GDELT disaster tags and NOAA event
types for the 50 states and D.C. `clean/gdelt_baseline` counts distinct article URLs per state and
UTC day from all GDELT web articles with a U.S. state mention. `clean/noaa_quality` records rejected
events and flags malformed damage amounts, which stay null in accepted events.

`clean/noaa_events` retains `state_fips` (two digits), `cz_fips` (three digits), `cz_name`,
and `cz_type` (C = county/parish, Z = forecast zone, M = marine). `county_fips` is the five-digit
state-plus-county identifier only for C records with valid codes; it stays null for zones and
marine areas. Missing or malformed geography is flagged in `quality_issues` without dropping
an otherwise valid event. County detail remains in this event-level table even though the current
curated coverage summaries aggregate by state. The original CSV archives are retained unchanged.

The join writes two Parquet tables under `curated/disaster_coverage/2025-07-05_2025-07-05/`.

- `daily` has a row per state, UTC date, and hazard when either a NOAA event begins or GDELT
  records disaster coverage. `within_noaa_window` indicates whether a NOAA event of the same
  hazard began in the state on that date or in the previous 14 days.
- `followup` has 15 points per state, NOAA onset date, and hazard. `lag_days` runs from 0 to 14.
  The same article can appear in overlapping onset groups, so counts across those groups cannot
  be added to measure unique coverage. NOAA impact totals describe the onset group and repeat
  across its lag rows.
- `coverage_share` is the fraction of all articles mentioning the state that day tagged with the
  hazard. A URL can count in multiple hazards. State and hazard matches indicate candidate coverage.
  The crosswalk in `hazards.py` groups tag variants and keeps unmatched NOAA and GDELT categories
  separate. Original labels remain in the clean tables.
- `article_count` and `coverage_share` require all 96 GDELT archive slots. A partial day's counts
  are available as `observed_article_count` and `observed_total_article_count`. Missing days remain
  null, and `coverage_share` is also null when the total article count is zero.

Field references are the [GDELT GKG codebook](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.pdf)
and [NOAA bulk CSV guide](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf).

## Where to start

1. Read `notebooks/gdelt_noaa_exploration.ipynb` for what the data looks like.
2. Work through the TODOs in `notebooks/gdelt_noaa_starter.ipynb`.
3. Create the files in `docs/STRUCTURE.md` as you reach each step of the build order below.

**Build order:** parsing + tests → batch layer (NOAA + one year of GDELT) → Postgres → dashboard (first demo) → poller + Kafka + streaming → model.

## Conventions

- Never commit data or credentials. `data/` and `.env` are git-ignored.
- Work on a branch and open a pull request into `dev`. CI runs ruff and pytest.
- Run `make fmt` before committing.
- Notebook outputs are stripped on commit (`uv run nbstripout --install` once per clone).
