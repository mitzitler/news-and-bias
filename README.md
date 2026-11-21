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
