"""The dashboard's shaping must not double-count counties or invent zeros for missing days."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from news_and_bias.config import FOLLOWUP_DAYS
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
    assert pd.isna(tx["baseline"])
    assert tx["partial_days"] == 1
    assert pd.isna(tx["share"])
    assert pd.isna(tx["articles_per_impact"])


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


def test_unscored_confidence_days_blank_the_state_share():
    rows = [
        daily(high_confidence_article_count=10, deaths=1),
        daily(
            day=DAY + timedelta(days=1),
            high_confidence_article_count=None,
            article_count=20,
            observed_article_count=20,
            deaths=100,
        ),
        daily(state="NY", high_confidence_article_count=50, deaths=1),
        daily(state="CA", high_confidence_article_count=0, deaths=1),
    ]
    table = dd.state_gap_table(rows, "flood", high_confidence=True).set_index("state")
    assert table.loc["TX", "articles"] == 10
    assert table.loc["TX", "unscored_days"] == 1
    assert table.loc["TX", "missing_days"] == 0
    assert pd.isna(table.loc["TX", "share"])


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
    def score(version, source, predicted, observed, state="TX", hour=12):
        return {
            "state": state,
            "county_fips": None,
            "coverage_date": DAY,
            "disaster_type": "flood",
            "source": source,
            "model_version": version,
            "predicted_article_count": Decimal(predicted),
            "observed_article_count": observed,
            "scored_at": datetime(2025, 7, 5, hour, tzinfo=UTC),
        }

    # v10 was scored last; comparing the names would pick v9 ("v9" > "v10").
    scores = dd.live_scores(
        [
            score("v9", "live", "10", 50, hour=9),
            score("v10", "live", "20", 10),
            score("v10", "live", "10", 30, state="NY"),
            score("v10", "historical", "10", 1),
            score("seed-v0", "live", "1", 1, hour=1),
        ]
    )
    assert scores["state"].tolist() == ["TX", "NY"]
    assert scores["ratio"].tolist() == [0.5, 3.0]


def test_share_divides_by_every_day_of_the_states_news():
    # A flood row on day 1 and only a heat row on day 2: both days are the state's news.
    rows = [
        daily(article_count=10, baseline_article_count=100, observed_baseline_article_count=100),
        daily(
            day=DAY + timedelta(days=1),
            hazard="heat",
            article_count=3,
            baseline_article_count=100,
            observed_baseline_article_count=100,
        ),
    ]
    tx = dd.state_gap_table(rows, "flood").iloc[0]
    assert tx["baseline"] == 200
    assert tx["share"] == 10 / 200


def test_baseline_table_covers_days_with_no_hazard_rows():
    baseline = [
        {"state": "TX", "county_fips": None, "coverage_date": DAY + timedelta(days=d),
         "baseline_article_count": 100, "observed_baseline_article_count": 100}
        for d in range(3)
    ] + [
        {"state": "TX", "county_fips": "48265", "coverage_date": DAY,
         "baseline_article_count": 999, "observed_baseline_article_count": 999},
    ]  # fmt: skip
    tx = dd.state_gap_table([daily(article_count=10)], "flood", baseline_rows=baseline).iloc[0]
    assert tx["baseline"] == 300
    assert tx["share"] == 10 / 300


def test_days_without_gkg_files_are_flagged():
    # Day 2 has no GKG counts at all but 100 deaths: comparing would invent a huge gap.
    no_files = {
        "article_count": None,
        "observed_article_count": None,
        "baseline_article_count": None,
        "observed_baseline_article_count": None,
        "gkg_files_received": 0,
    }
    rows = [
        daily(article_count=10, deaths=1),
        daily(day=DAY + timedelta(days=1), deaths=100, **no_files),
        daily(state="NY", article_count=50, deaths=1),
        # All of AZ's harm is on the missing day, so there is nothing to compare.
        daily(state="AZ", day=DAY + timedelta(days=1), deaths=5, **no_files),
    ]
    tx = dd.state_gap_table(rows, "flood").set_index("state").loc["TX"]
    assert tx["articles"] == 10
    assert tx["deaths"] == 101
    assert tx["partial_days"] == 0
    assert tx["missing_days"] == 1


def test_high_confidence_counts_flag_partial_days():
    rows = [
        daily(high_confidence_article_count=4),
        daily(
            day=DAY + timedelta(days=1),
            article_count=None,
            observed_article_count=7,
            high_confidence_article_count=3,
        ),
    ]
    tx = dd.state_gap_table(rows, "flood", high_confidence=True).iloc[0]
    assert tx["articles"] == 7
    assert tx["partial_days"] == 1


def test_untagged_hazards_have_no_articles_anywhere():
    # No hail articles anywhere: hail's zeros measure tagging, not coverage.
    rows = [
        daily(state="TX", hazard="hail", article_count=0, observed_article_count=0, deaths=1),
        daily(state="OK", hazard="hail", article_count=0, observed_article_count=0, deaths=2),
        daily(state="TX", article_count=40, deaths=1),
        daily(state="NY", article_count=10, deaths=1),
        daily(state="AZ", hazard="heat", article_count=None, observed_article_count=None),
    ]
    assert dd.untagged_hazards(rows) == ["hail"]


def test_day_status_counts_complete_partial_and_missing_days():
    rows = [
        daily(gkg_files_received=96),
        daily(hazard="heat", gkg_files_received=96),
        daily(day=DAY + timedelta(days=1), gkg_files_received=80),
        daily(day=DAY + timedelta(days=2), gkg_files_received=0),
    ]
    assert dd.day_status(rows) == {"complete": 1, "partial": 1, "missing": 1}
    assert dd.day_status([]) == {"complete": 0, "partial": 0, "missing": 0}


def window(
    state="TX", hazard="flood", onset=DAY, *, articles=10, lags=FOLLOWUP_DAYS + 1, days=None, **harm
):
    """One onset's follow-up rows. NOAA harm repeats on every lag, as the join writes it;
    days maps a lag to the values that differ on that day."""
    rows = []
    for lag in range(lags):
        row = daily(
            state,
            onset + timedelta(days=lag),
            hazard,
            article_count=articles,
            observed_article_count=articles,
            **harm,
        )
        rows.append(
            row | {"event_start_date": onset, "coverage_lag_days": lag} | (days or {}).get(lag, {})
        )
    return rows  # fmt: skip


def gaps_for(*windows, start=DAY, end=DAY + timedelta(days=5), **options):
    rows = [row for rows in windows for row in rows]
    return dd.coverage_gaps(rows, start, end, **options).set_index("state")


WINDOW_DAYS = FOLLOWUP_DAYS + 1


def test_coverage_gaps_compare_each_disaster_with_the_median():
    gaps = gaps_for(
        # 10, 100 and 1000 articles per unit of harm over each window: the median is 100.
        window("AZ", "heat", articles=2, deaths=3),
        window("TX", articles=20, deaths=3),
        window("NY", articles=100, property_damage_usd=Decimal("15000000.00")),
        window("CA", "heat", articles=60),  # no harm, so no gap
        # unmapped_noaa can never match an article, so it isn't compared.
        window("FL", "unmapped_noaa", articles=1, deaths=9),
        # An onset after the picked dates belongs to a later range.
        window("OK", onset=DAY + timedelta(days=9), deaths=1),
    )
    assert gaps.index.tolist() == ["AZ", "TX", "NY"]
    assert gaps["state_name"].tolist() == ["Arizona", "Texas", "New York"]
    assert gaps["typical"].iloc[0] == 100
    assert gaps["coverage_index"].tolist() == [0.1, 1.0, 10.0]
    assert gaps_for(window()).empty


def test_late_onsets_are_scored_over_their_own_window():
    # TX's onset is on the last picked day, but its 15 days of coverage still count.
    gaps = gaps_for(
        window("NY", deaths=1),
        window("TX", onset=DAY + timedelta(days=5), deaths=1),
        # AZ's window runs past the loaded data, so its coverage isn't known yet.
        window("AZ", onset=DAY + timedelta(days=5), lags=3, deaths=1),
    )
    assert gaps.loc["TX", "articles"] == 10 * WINDOW_DAYS
    assert gaps.loc["TX", "coverage_index"] == 1
    assert gaps.loc["AZ", "incomplete_onsets"] == 1
    assert pd.isna(gaps.loc["AZ", "coverage_index"])


def test_overlapping_onsets_count_each_article_day_once():
    gaps = gaps_for(window("TX", deaths=1), window("TX", onset=DAY + timedelta(days=1), deaths=1))
    tx = gaps.loc["TX"]
    assert tx["onsets"] == 2
    assert tx["deaths"] == 2
    assert tx["articles"] == 10 * (WINDOW_DAYS + 1)


def test_onsets_with_a_missing_day_drop_out_of_the_gap():
    no_files = {"article_count": None, "observed_article_count": None, "gkg_files_received": 0}
    gaps = gaps_for(
        # TX's first onset has a day with no GKG files and 100 deaths; its second is complete.
        window("TX", deaths=100, days={1: no_files}),
        window("TX", onset=DAY + timedelta(days=3), articles=1, deaths=1),
        window("NY", articles=4, deaths=1),
        # All of AZ's harm is in a window with a missing day, so there is nothing to compare.
        window("AZ", deaths=5, days={0: no_files}),
    )
    assert gaps.loc["TX", "deaths"] == 1
    assert gaps.loc["TX", "articles"] == WINDOW_DAYS
    assert gaps.loc["TX", "incomplete_onsets"] == 1
    assert gaps.loc["TX", "missing_days"] == 1
    assert gaps.loc["NY", "typical"] == 2.5 * WINDOW_DAYS
    assert gaps.loc["AZ", "missing_days"] == 1
    assert pd.isna(gaps.loc["AZ", "coverage_index"])


def test_unscored_confidence_days_drop_their_onset_in_confidence_mode():
    unscored = {"high_confidence_article_count": None}
    gaps = gaps_for(
        window("TX", deaths=1, high_confidence_article_count=1, days={4: unscored}),
        window("NY", deaths=1, high_confidence_article_count=4),
        window("CA", deaths=1, high_confidence_article_count=0),
        high_confidence=True,
    )
    assert gaps.loc["TX", "unscored_days"] == 1
    assert gaps.loc["TX", "missing_days"] == 0
    assert pd.isna(gaps.loc["TX", "coverage_index"])
    # TX is excluded; CA's real zero is included.
    assert gaps.loc["NY", "typical"] == 2 * WINDOW_DAYS
    assert gaps.loc["CA", "coverage_index"] == 0
    ordinary = gaps_for(window("TX", deaths=1, days={4: unscored}), window("NY", deaths=1))
    assert ordinary.loc["TX", "unscored_days"] == 0
    assert ordinary.loc["TX", "coverage_index"] == 1


def test_entirely_unscored_confidence_has_no_comparative_score():
    gaps = gaps_for(window(deaths=1), high_confidence=True)
    assert len(gaps) == 1
    assert gaps.iloc[0]["unscored_days"] == WINDOW_DAYS
    assert pd.isna(gaps.iloc[0]["coverage_index"])


def test_zero_median_leaves_every_index_blank():
    gaps = gaps_for(
        window("TX", articles=0, deaths=1),
        window("NY", articles=0, deaths=1),
        window("AZ", articles=10, deaths=1),
    )
    assert gaps["typical"].iloc[0] == 0
    assert gaps["coverage_index"].isna().all()
    assert sorted(gaps["articles"].tolist()) == [0, 0, 10 * WINDOW_DAYS]


def test_hazards_gdelt_never_tagged_stay_out_of_the_comparison():
    # No fog articles anywhere: fog's zeros measure tagging, not coverage.
    gaps = gaps_for(
        window("TX", "fog", articles=0, deaths=1),
        window("TX", articles=4, deaths=1),
        window("NY", articles=1, deaths=1),
    )
    assert set(gaps["disaster_type"]) == {"flood"}
    assert gaps["typical"].iloc[0] == 2.5 * WINDOW_DAYS


@pytest.mark.parametrize("confidence", [False, True])
def test_partial_archive_day_excludes_onset_from_ranking(confidence):
    partial = {
        "article_count": None,
        "observed_article_count": 1,
        "high_confidence_article_count": 1,
        "gkg_files_received": 1,
        "gkg_day_complete": False,
    }
    gaps = gaps_for(
        window("TX", articles=1, deaths=1, high_confidence_article_count=1, days={0: partial}),
        window("NY", articles=1, deaths=1, high_confidence_article_count=1),
        high_confidence=confidence,
    )
    assert gaps.loc["TX", "incomplete_onsets"] == 1
    assert gaps.loc["TX", "partial_days"] == 1
    assert gaps.loc["TX", "missing_days"] == 0
    assert pd.isna(gaps.loc["TX", "coverage_index"])
    assert gaps.loc["NY", "coverage_index"] == 1


@pytest.mark.parametrize("confidence", [False, True])
def test_partial_state_period_keeps_raw_counts_but_not_comparisons(confidence):
    rows = [
        daily(deaths=1, high_confidence_article_count=5),
        daily(
            day=DAY + timedelta(days=1),
            deaths=10,
            article_count=None,
            observed_article_count=4,
            high_confidence_article_count=2,
        ),
    ]
    table = dd.state_gap_table(rows, "flood", high_confidence=confidence).iloc[0]
    assert table["articles"] == (7 if confidence else 14)
    assert table["deaths"] == 11
    assert table["partial_days"] == 1
    assert pd.isna(table["share"])
    assert pd.isna(table["articles_per_impact"])


@pytest.mark.parametrize("confidence", [False, True])
def test_untagged_hazard_uses_only_complete_onset_windows(confidence):
    partial = {
        "article_count": None,
        "observed_article_count": 9,
        "high_confidence_article_count": 9,
    }
    rows = [
        *window("TX", "fog", articles=0, deaths=1, high_confidence_article_count=0),
        *window(
            "NY", "fog", articles=0, deaths=1, high_confidence_article_count=0, days={0: partial}
        ),
        *window("CA", articles=4, deaths=1, high_confidence_article_count=4),
    ]
    gaps = dd.coverage_gaps(rows, DAY, DAY, high_confidence=confidence)
    assert gaps["disaster_type"].tolist() == ["flood"]
    assert gaps["coverage_index"].tolist() == [1]
    assert gaps.attrs["untagged_hazards"] == ["fog"]


def test_mixed_onsets_flag_excluded_window_without_changing_valid_index():
    partial = {"article_count": None, "observed_article_count": 9}
    gaps = gaps_for(
        window("TX", deaths=100, days={0: partial}),
        window("TX", onset=DAY + timedelta(days=1), articles=1, deaths=1),
        window("NY", articles=1, deaths=1),
    )
    tx = gaps.loc["TX"]
    assert tx["onsets"] == 1
    assert tx["incomplete_onsets"] == 1
    assert tx["partial_days"] == 1  # Diagnostic of the excluded onset, not indexed articles.
    assert tx["articles"] == WINDOW_DAYS
    assert tx["deaths"] == 1
    assert tx["coverage_index"] == 1
    assert gaps.loc["NY", ["partial_days", "missing_days", "unscored_days"]].tolist() == [0, 0, 0]


def test_partial_baseline_on_quiet_day_does_not_inflate_news_share():
    baseline = [
        {
            "state": "TX",
            "coverage_date": DAY,
            "baseline_article_count": 1000,
            "observed_baseline_article_count": 1000,
        },
        {
            "state": "TX",
            "coverage_date": DAY + timedelta(days=1),
            "baseline_article_count": None,
            "observed_baseline_article_count": 10,
        },
    ]
    tx = dd.state_gap_table([daily(deaths=1)], "flood", baseline_rows=baseline).iloc[0]
    assert tx["articles"] == 10
    assert pd.isna(tx["baseline"])
    assert pd.isna(tx["share"])
