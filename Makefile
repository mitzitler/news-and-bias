.PHONY: help up down poll stream backfill clean-data join train dashboard postgres-init load-historical seed-dashboard audit-tags test test-serving lint fmt population

PYTHON ?= $(if $(shell command -v uv 2>/dev/null),uv run python,.venv/bin/python)

help:  ## List commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

up:  ## Start Kafka + Postgres
	docker compose up -d

down:  ## Stop Kafka + Postgres
	docker compose down

poll:  ## Speed layer: run the GDELT poller
	uv run python -m news_and_bias.ingest.poller

stream:  ## Speed layer: run the Spark streaming job locally (use spark-submit on clusters)
	SPARK_MASTER=$${SPARK_MASTER:-local[*]} uv run python -m news_and_bias.stream.handler $(ARGS)

backfill:  ## Batch layer: pull historical GDELT + NOAA into raw storage
	uv run python -m news_and_bias.batch.backfill $(ARGS)

clean-data:  ## Batch layer: raw -> cleaned Parquet
	uv run python -m news_and_bias.batch.clean

join:  ## Batch layer: GDELT x NOAA join + historical aggregates
	uv run python -m news_and_bias.batch.join $(ARGS)

.PHONY: load-batch
load-batch:  ## Load a complete batch range into the Bundle 1 serving tables
	uv run python -m news_and_bias.serving.postgres load-historical --require-range $(ARGS)

train:  ## Batch layer: train and save the model
	uv run python -m news_and_bias.batch.train $(ARGS)

# The batch DAG. Each step waits for the ones it reads from and make stops at the first failure;
# `make -j2 batch` runs load and train side by side. The single-step targets above are unchanged.
.PHONY: batch batch-range batch-backfill batch-clean batch-join batch-load batch-train
RANGE = --start $(START) --end $(END)
# One id per make call, made on first use, so join writes run-$(RUN_ID) and load reads that run.
RUN_ID = $(eval RUN_ID := $(shell python3 -c 'import uuid; print(uuid.uuid4().hex)'))$(RUN_ID)
RUN_DIR = "$$(uv run python -c 'from news_and_bias.config import data_root; print(data_root())')/curated/disaster_coverage/$(START)_$(END)/run-$(RUN_ID)"

batch: batch-load batch-train  ## Batch layer: backfill, clean, join, then load + train (START=… END=…)

batch-range:
	@test -n "$(START)" && test -n "$(END)" || { echo "Set both, e.g. make batch START=2025-07-01 END=2025-07-31"; exit 2; }

batch-backfill: batch-range
	uv run python -m news_and_bias.batch.backfill $(RANGE)

batch-clean: batch-backfill
	uv run python -m news_and_bias.batch.clean

batch-join: batch-clean
	uv run python -m news_and_bias.batch.join $(RANGE) --run-id $(RUN_ID)

batch-load: batch-join
	uv run python -m news_and_bias.serving.postgres load-historical --require-range $(RANGE) \
		--input $(RUN_DIR)

batch-train: batch-join population
	uv run python -m news_and_bias.batch.train

dashboard:  ## Serving layer: run the Streamlit dashboard
	uv run streamlit run dashboard/app.py --server.headless true

seed-dashboard:  ## Fill local Postgres with synthetic rows for the dashboard (ARGS="--with-scores")
	uv run python scripts/seed_dashboard.py $(ARGS)

postgres-init:  ## Create serving tables in the configured Postgres database
	uv run python -m news_and_bias.serving.postgres init $(ARGS)

load-historical:  ## Serving layer: load joined Parquet (ARGS="--input path")
	uv run python -m news_and_bias.serving.postgres load-historical $(ARGS)

population:  ## Download and load Census estimates, or load an existing CSV with ARGS="--input path"
	$(PYTHON) -m news_and_bias.population refresh $(ARGS)

audit-tags:  ## Analysis: audit GDELT NATURAL_DISASTER_* tags -> docs/gdelt_tag_audit.md
	uv run python scripts/gdelt_tag_audit.py $(ARGS)

test:  ## Run tests
	uv run pytest || [ $$? -eq 5 ]

test-serving:  ## Test with an isolated Compose Postgres; requires uv (or .venv) and Docker
	$(PYTHON) scripts/check_postgres.py $(ARGS)

lint:  ## Check style
	uv run ruff check . && uv run ruff format --check .

fmt:  ## Auto-fix style
	uv run ruff check --fix . && uv run ruff format .
