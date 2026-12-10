"""Fill a local Postgres with synthetic serving rows so the dashboard has something to draw.

The numbers are made up. Load a real batch run with `make load-batch` to replace the
historical tables; the live and score tables stay synthetic until the stream and model exist.
"""

import os
import random
from argparse import ArgumentParser
from datetime import UTC, date, datetime, timedelta

from dotenv import load_dotenv
from psycopg.conninfo import conninfo_to_dict

from news_and_bias.config import FOLLOWUP_DAYS
from news_and_bias.serving.postgres import (
    connect_postgres,
    initialize_postgres,
    replace_historical_baseline,
    replace_historical_coverage,
    upsert_coverage_scores,
    upsert_live_coverage,
    write_metadata,
)

FIRST_DAY = date(2025, 7, 5)
ONSET_DAYS = 6  # onsets fall on July 5-10, so follow-ups end by July 24
LAST_DAY = FIRST_DAY + timedelta(days=ONSET_DAYS - 1 + FOLLOWUP_DAYS)
PARTIAL_DAY = date(2025, 7, 12)  # pretend some GKG files never arrived this day

# Typical disaster-free daily article volume per state.
BASELINE = {
    "TX": 6000,
    "CA": 9000,
    "NY": 8500,
    "FL": 5500,
    "LA": 1800,
    "OK": 1300,
    "MO": 1600,
    "AZ": 2200,
    "NC": 2600,
    "PA": 3400,
}
# Background share of a state's articles that mention each hazard on a quiet day.
QUIET_SHARE = {"flood": 0.004, "tornado": 0.002, "heat": 0.006, "tropical_storm": 0.001}

# (state, hazard, onset offset, NOAA events, deaths, property damage USD, coverage boost)
# The boost is how loudly the news reacts; AZ heat and LA tornado are deliberately quiet
# for their toll, NY flood is loud for a small one.
EVENTS = [
    ("TX", "flood", 0, 14, 135, 1_200_000_000, 0.55),
    ("NC", "tropical_storm", 1, 6, 6, 180_000_000, 0.20),
    ("AZ", "heat", 2, 9, 41, 0, 0.03),
    ("OK", "tornado", 2, 4, 2, 35_000_000, 0.10),
    ("LA", "tornado", 3, 5, 9, 60_000_000, 0.02),
    ("NY", "flood", 4, 2, 0, 3_000_000, 0.18),
    ("MO", "flood", 4, 3, 1, 22_000_000, 0.05),
    ("FL", "heat", 5, 3, 4, 0, 0.04),
    ("CA", "heat", 5, 4, 3, 0, 0.06),
    ("PA", "flood", 5, 2, 0, 8_000_000, 0.04),
]
# County detail for the Texas flood; the dashboard must never add these to TX's total.
TX_COUNTIES = {"48265": ("Kerr", 0.6), "48201": ("Harris", 0.15)}


def _days() -> list[date]:
    return [FIRST_DAY + timedelta(days=offset) for offset in range((LAST_DAY - FIRST_DAY).days + 1)]


def _boost(lag: int, strength: float) -> float:
    # Coverage peaks a day after onset and fades over the follow-up window.
    return strength * (0.6 if lag == 0 else 0.75 ** (lag - 1))


def _counts(rng: random.Random, day: date, baseline: int, share: float) -> dict:
    complete = day != PARTIAL_DAY
    files = 96 if complete else 81
    scale = 1 if complete else files / 96
    day_baseline = round(baseline * rng.uniform(0.9, 1.1) * scale)
    articles = round(day_baseline * min(share * rng.uniform(0.8, 1.2), 0.9))
    return {
        "observed_article_count": articles,
        "article_count": articles if complete else None,
        "observed_source_count": max(1, articles // 4),
        "baseline_article_count": day_baseline if complete else None,
        "observed_baseline_article_count": day_baseline,
        "gkg_files_received": files,
        "gkg_day_complete": complete,
    }


def historical_rows(rng: random.Random) -> tuple[list[dict], list[dict]]:
    events = {(state, hazard): event for state, hazard, *event in EVENTS}
    daily, followup = [], []
    for state, baseline in BASELINE.items():
        for hazard, quiet in QUIET_SHARE.items():
            event = events.get((state, hazard))
            onset = FIRST_DAY + timedelta(days=event[0]) if event else None
            for day in _days():
                lag = (day - onset).days if onset else -1
                in_window = 0 <= lag <= FOLLOWUP_DAYS
                share = quiet + (_boost(lag, event[4]) if in_window else 0)
                noaa = {}
                if lag == 0:
                    _, events_count, deaths, damage, _ = event
                    noaa = {
                        "noaa_event_count": events_count,
                        "noaa_event_types": [hazard.replace("_", " ").title()],
                        "property_damage_usd": damage,
                        "crop_damage_usd": damage // 20,
                        "deaths": deaths,
                        "injuries": deaths * 3,
                    }
                key = {"state": state, "coverage_date": day, "disaster_type": hazard}
                counts = _counts(rng, day, baseline, share)
                daily.append({**key, **counts, **noaa, "within_noaa_window": in_window})
                if in_window:
                    _, events_count, deaths, damage, _ = event
                    followup.append(
                        {
                            **key,
                            **counts,
                            "event_start_date": onset,
                            "coverage_lag_days": lag,
                            "noaa_event_count": events_count,
                            "noaa_event_types": [hazard.replace("_", " ").title()],
                            "property_damage_usd": damage,
                            "crop_damage_usd": damage // 20,
                            "deaths": deaths,
                            "injuries": deaths * 3,
                        }
                    )
                    if (state, hazard) == ("TX", "flood"):
                        for fips, (name, part) in TX_COUNTIES.items():
                            county = dict(counts)
                            for column in ("observed_article_count", "article_count"):
                                if county[column] is not None:
                                    county[column] = round(county[column] * part)
                            daily.append(
                                {
                                    **key,
                                    **county,
                                    "county_fips": fips,
                                    "county_name": name,
                                    "within_noaa_window": True,
                                }
                            )
    return daily, followup


def baseline_rows(rng: random.Random) -> list[dict]:
    """Every article in each state and day, about anything, as the batch baseline output has."""
    rows = []
    for state, baseline in BASELINE.items():
        for day in _days():
            counts = _counts(rng, day, baseline, 0)
            rows.append(
                {
                    "state": state,
                    "coverage_date": day,
                    **{
                        column: counts[column]
                        for column in (
                            "baseline_article_count",
                            "observed_baseline_article_count",
                            "gkg_files_received",
                            "gkg_day_complete",
                        )
                    },
                }
            )
    return rows


def live_rows(rng: random.Random, now: datetime, hours: int = 6) -> list[dict]:
    end = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    rows = []
    for step in range(hours * 4):
        window_end = end - timedelta(minutes=15 * step)
        window_start = window_end - timedelta(minutes=15)
        for state, baseline in BASELINE.items():
            per_window = baseline / 96
            for hazard, quiet in QUIET_SHARE.items():
                # Busier than the quiet July days so most windows have articles, plus a
                # running Texas flood story so the panel has a clear leader.
                share = quiet * 10 + (0.25 if (state, hazard) == ("TX", "flood") else 0)
                articles = round(per_window * share * rng.uniform(0.5, 1.5))
                if articles == 0:
                    continue
                rows.append(
                    {
                        "state": state,
                        "coverage_date": window_start.date(),
                        "disaster_type": hazard,
                        "window_start": window_start,
                        "window_end": window_end,
                        "observed_article_count": articles,
                        "baseline_article_count": round(per_window * rng.uniform(0.9, 1.1)),
                        "observed_source_count": max(1, articles // 3),
                    }
                )
    return rows


def score_rows(rng: random.Random, live: list[dict]) -> list[dict]:
    today = max(row["coverage_date"] for row in live)
    totals: dict[tuple[str, str], int] = {}
    for row in live:
        if row["coverage_date"] == today:
            key = (row["state"], row["disaster_type"])
            totals[key] = totals.get(key, 0) + row["observed_article_count"]
    return [
        {
            "state": state,
            "coverage_date": today,
            "disaster_type": hazard,
            "source": "live",
            "model_version": "seed-v0",
            "predicted_article_count": round(observed * rng.uniform(0.6, 1.6), 2),
            "observed_article_count": observed,
        }
        for (state, hazard), observed in totals.items()
    ]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", help="Postgres URL (default: POSTGRES_URL from .env)")
    parser.add_argument("--with-scores", action="store_true", help="Also add fake model scores")
    args = parser.parse_args()

    load_dotenv()
    dsn = args.dsn or os.environ["POSTGRES_URL"]
    host = conninfo_to_dict(dsn).get("host") or "localhost"
    if host not in {"localhost", "127.0.0.1", "::1"} and not host.startswith("/"):
        parser.error(f"Refusing to seed fake data into non-local Postgres host {host!r}")

    rng = random.Random(42)
    daily, followup = historical_rows(rng)
    live = live_rows(random.Random(7), datetime.now(UTC))
    with connect_postgres(dsn) as connection:
        initialize_postgres(connection)
        replace_historical_coverage(
            connection,
            daily,
            followup,
            daily_range=(FIRST_DAY, LAST_DAY),
            followup_range=(FIRST_DAY, LAST_DAY),
        )
        replace_historical_baseline(
            connection,
            baseline_rows(random.Random(3)),
            start_date=FIRST_DAY,
            end_date=LAST_DAY,
        )
        write_metadata(connection, "historical_source", "synthetic")
        upsert_live_coverage(connection, live)
        scores = (
            upsert_coverage_scores(connection, score_rows(rng, live)) if args.with_scores else 0
        )
    print(
        f"Seeded {len(daily)} daily, {len(followup)} follow-up, {len(live)} live "
        f"and {scores} score rows ({FIRST_DAY} to {LAST_DAY} historical)."
    )


if __name__ == "__main__":
    main()
