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

## Historical flood sample

With Python and Spark set up, run these commands from the repository root. The example downloads
two UTC days of public GDELT archives plus NOAA's corresponding annual Storm Events Details file.

```bash
make backfill ARGS="--start 2025-07-05 --end 2025-07-06"
make clean-data
make join ARGS="--start 2025-07-05 --end 2025-07-06"
```

The date bounds are inclusive. `DATA_ROOT` defaults to `./data`. Clean Parquet tables under
`clean/gdelt/` and `clean/noaa/` keep article URLs and NOAA event IDs for drill-down. The joined
table is under `curated/flood_coverage/2025-07-05_2025-07-06/` relative to `DATA_ROOT`.

- The join uses U.S. state and UTC day. It assigns NOAA Flood and Flash Flood records to their
  start day and GDELT articles to their GKG timestamp day. It retains every NOAA state-day.
- GDELT flood tags and state mentions produce candidate coverage. A tag and state can be mentioned
  in different parts of an article. An article can contribute once per mentioned state and day.
- `article_count` is the distinct URL count for days with all 96 GDELT files. `observed_article_count`
  is a partial count when only some files are available. Missing days remain null. A complete day
  with zero matches means this search found no articles in the monitored feed.

Field references are the [GDELT GKG codebook](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.pdf)
and [NOAA bulk CSV guide](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf).

## Postgres serving store

After `make join`, load both `daily/` and `followup/` Parquet directories atomically into Postgres:

```bash
docker compose up -d --wait postgres
make postgres-init
make load-historical ARGS="--input data/curated/disaster_coverage/2025-07-05_2025-07-06"
```

Set `POSTGRES_URL` in `.env` for another database. Loading replaces `historical_daily` by `coverage_date` and `historical_followup` by `event_start_date` in one transaction (preserving overlapping earlier event cohorts; pass `--start`/`--end` for explicit range replacement including empty datasets). The writer preserves missing counts as null and streams rows in batches. Batch, streaming, and dashboard callers share the snake_case functions documented in [the serving contract](docs/postgres_contract.md). All four tables support optional five-digit county FIPS codes. Reads default to state rows and do not silently truncate; a county filter selects county rows.

To run database integration tests, use an isolated test database:

```bash
make test-serving
```

This starts a temporary copy of the Compose Postgres service on a free local port, runs the full test suite, and removes only that test database. To use a test database you already started:

```bash
POSTGRES_TEST_DSN=postgresql://gdelt:gdelt@localhost:5432/gdelt uv run pytest tests/test_postgres.py -q
```

Each database test creates its own schema and rolls back its changes. CI runs these tests
against Postgres 16; without `POSTGRES_TEST_DSN`, only the database tests are skipped.

## Where to start

1. Read `notebooks/gdelt_noaa_exploration.ipynb` for what the data looks like.
2. Work through the TODOs in `notebooks/gdelt_noaa_starter.ipynb`.
3. Create the files in `docs/STRUCTURE.md` as you reach each step of the build order below.

**Build order:** parsing + tests → batch layer (NOAA + one year of GDELT) → Postgres → dashboard (first demo) → poller + Kafka + streaming → model.

## Conventions

- Never commit data or credentials. `data/` and `.env` are git-ignored.
- Work on a branch and open a pull request into `main`. CI runs ruff and pytest.
- Run `make fmt` before committing.
- Notebook outputs are stripped on commit (`uv run nbstripout --install` once per clone).
