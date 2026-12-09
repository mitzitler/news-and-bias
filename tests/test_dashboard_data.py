"""The dashboard's shaping must not double-count counties or invent zeros for missing days."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pandas as pd

from news_and_bias.serving import dashboard_data as dd

DAY = date(2025, 7, 5)


def daily(state="TX", day=DAY, hazard="flood", **values):
    row = {
        "state": state,
        "county_fips": None,
        "coverage_date": day,
        "disaster_type": hazard,
        "noaa_event_count": 0,
        "property_damage_usd": None,
        "crop_damage_usd": None,
        "deaths": None,
        "injuries": None,
        "observed_article_count": 10,
        "article_count": 10,
        "baseline_article_count": 1000,
        "observed_baseline_article_count": 1000,
        "high_confidence_article_count": None,
    }
    return {**row, **values}


def test_state_gap_table_sums_state_rows_and_ignores_counties():
    rows = [
        daily(noaa_event_count=2, deaths=3, property_damage_usd=Decimal("20000000.00")),
        daily(day=DAY + timedelta(days=1)),
        daily(county_fips="48265", county_name="Kerr", article_count=500),
        daily(state="NY", hazard="heat", article_count=99),
    ]
    table = dd.state_gap_table(rows, "flood")
    assert table["state"].tolist() == ["TX"]
    tx = table.iloc[0]
    assert tx["articles"] == 20
    assert tx["baseline"] == 2000
    assert tx["share"] == 0.01
    assert tx["deaths"] == 3
    # Three deaths plus $20M of damage is five units of impact.
    assert tx["impact"] == 5
    assert tx["articles_per_impact"] == 4


def test_partial_days_fall_back_to_observed_counts():
    rows = [
        daily(),
        daily(
            day=DAY + timedelta(days=1),
            article_count=None,
            observed_article_count=7,
            baseline_article_count=None,
            observed_baseline_article_count=800,
        ),
    ]
    tx = dd.state_gap_table(rows, "flood").iloc[0]
    assert tx["articles"] == 17
    assert tx["baseline"] == 1800
    assert tx["partial_days"] == 1


def test_no_impact_or_baseline_leaves_ratios_blank():
    tx = dd.state_gap_table(
        [daily(baseline_article_count=None, observed_baseline_article_count=None)], "flood"
    ).iloc[0]
    assert pd.isna(tx["articles_per_impact"])
    assert pd.isna(tx["share"])


def test_high_confidence_counts_replace_all_tag_counts():
    rows = [daily(high_confidence_article_count=4)]
    assert dd.has_high_confidence(rows)
    assert not dd.has_high_confidence([daily()])
    assert dd.state_gap_table(rows, "flood", high_confidence=True).iloc[0]["articles"] == 4


def test_coverage_gaps_compare_each_disaster_with_the_median():
    rows = [
        # 10, 100 and 1000 articles per unit of harm: the median is 100.
        daily(state="AZ", hazard="heat", article_count=40, deaths=4),
        daily(state="TX", article_count=500, deaths=5),
        daily(state="NY", article_count=1000, property_damage_usd=Decimal("10000000.00")),
        daily(state="CA", hazard="heat", article_count=900),  # no harm, so no gap
    ]
    gaps = dd.coverage_gaps(rows)
    assert gaps["state"].tolist() == ["AZ", "TX", "NY"]
    assert gaps["state_name"].tolist() == ["Arizona", "Texas", "New York"]
    assert gaps["typical"].iloc[0] == 100
    assert gaps["coverage_index"].tolist() == [0.1, 1.0, 10.0]
    assert dd.coverage_gaps([daily()]).empty


def test_empty_inputs_give_empty_frames():
    assert dd.state_gap_table([], "flood").empty
    assert dd.state_gap_table([daily()], "heat").empty
    assert dd.onsets([]).empty
    latest, series = dd.latest_live([])
    assert latest.empty and series.empty
    assert dd.live_scores([]).empty


def test_followup_curve_keeps_missing_days_as_gaps():
    rows = [
        {
            **daily(day=DAY + timedelta(days=lag), article_count=100 - lag),
            "event_start_date": DAY,
            "coverage_lag_days": lag,
        }
        for lag in (0, 1, 3)
    ]
    other_onset = {**rows[0], "event_start_date": DAY - timedelta(days=1), "coverage_lag_days": 1}
    curve = dd.followup_curve([*rows, other_onset], "TX", "flood", DAY)
    assert curve["coverage_lag_days"].tolist() == list(range(15))
    assert curve["articles"].iloc[[0, 1, 3]].tolist() == [100, 99, 97]
    assert curve["articles"].iloc[[2, 4, 14]].isna().all()
    assert dd.onsets([*rows, other_onset])["event_start_date"].tolist() == [
        DAY,
        DAY - timedelta(days=1),
    ]


def test_latest_live_picks_newest_window():
    start = datetime(2026, 12, 9, 12, tzinfo=UTC)

    def window(offset, state, articles):
        window_start = start + timedelta(minutes=15 * offset)
        return {
            "state": state,
            "county_fips": None,
            "coverage_date": window_start.date(),
            "disaster_type": "flood",
            "window_start": window_start,
            "window_end": window_start + timedelta(minutes=15),
            "observed_article_count": articles,
        }

    latest, series = dd.latest_live([window(0, "TX", 50), window(1, "TX", 5), window(1, "NY", 8)])
    assert latest["state"].tolist() == ["NY", "TX"]
    assert series["articles"].tolist() == [50, 13]


def test_live_scores_use_newest_model_and_live_source():
    def score(version, source, predicted, observed, state="TX"):
        return {
            "state": state,
            "county_fips": None,
            "coverage_date": DAY,
            "disaster_type": "flood",
            "source": source,
            "model_version": version,
            "predicted_article_count": Decimal(predicted),
            "observed_article_count": observed,
        }

    scores = dd.live_scores(
        [
            score("v1", "live", "10", 50),
            score("v2", "live", "20", 10),
            score("v2", "live", "10", 30, state="NY"),
            score("v2", "historical", "10", 1),
        ]
    )
    assert scores["state"].tolist() == ["TX", "NY"]
    assert scores["ratio"].tolist() == [0.5, 3.0]
