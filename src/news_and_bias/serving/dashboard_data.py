"""Shape serving-table rows into the frames the dashboard draws. No Streamlit here."""

from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from news_and_bias.config import FOLLOWUP_DAYS
from news_and_bias.hazards import HAZARDS

# One unit of NOAA impact is one death or $10M of property + crop damage, roughly what US
# agencies value a statistical life at, so neither deaths nor dollars swamp the other.
DAMAGE_PER_IMPACT_USD = 10_000_000

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin",
    "WY": "Wyoming",
}  # fmt: skip

GAP_COLUMNS = [
    "state",
    "articles",
    "baseline",
    "share",
    "partial_days",
    "missing_days",
    "unscored_days",
    "noaa_events",
    "deaths",
    "injuries",
    "damage_usd",
    "impact",
    "articles_per_impact",
]


def _frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    for column in frame.columns:
        # NUMERIC columns arrive as Decimal; make them plain floats for pandas and Plotly.
        if frame[column].map(lambda value: isinstance(value, Decimal)).any():
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _state_only(frame: pd.DataFrame) -> pd.DataFrame:
    # County rows overlap their state totals, so they must never be summed with them.
    if "county_fips" in frame.columns:
        frame = frame[frame["county_fips"].isna()]
    return frame


def _articles(frame: pd.DataFrame, high_confidence: bool) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Article count per row, and whether its GKG day was partial or had no files at all."""
    observed = frame["observed_article_count"].astype("Float64")
    missing = observed.isna()
    complete = frame["article_count"].astype("Float64")
    partial = complete.isna() & ~missing
    if high_confidence:
        return frame["high_confidence_article_count"].astype("Float64"), partial, missing
    return complete.fillna(observed), partial, missing


def _baseline(frame: pd.DataFrame) -> pd.Series:
    baseline = frame["baseline_article_count"].astype("Float64")
    if "observed_baseline_article_count" in frame.columns:
        baseline = baseline.fillna(frame["observed_baseline_article_count"].astype("Float64"))
    return baseline


def _comparable_news(articles: pd.Series, partial: pd.Series, missing: pd.Series) -> pd.Series:
    """A comparison needs a complete archive day and an available selected count."""
    return articles.notna() & ~partial & ~missing


def _state_baselines(
    daily: pd.DataFrame, baseline_rows: Iterable[Mapping[str, Any]] | None
) -> pd.Series:
    """All of each state's articles over the selected days, about anything.

    historical_daily only has a row when some hazard is active, so filtering to one hazard first
    would drop the quiet days from the denominator. The baseline table has every day; without it,
    take one baseline per state and day from rows of any hazard. An incomplete baseline
    day invalidates the period's denominator, including quiet days with no hazard rows.
    """
    baseline = _state_only(_frame(baseline_rows or []))
    if baseline.empty:
        baseline = daily.drop_duplicates(["state", "coverage_date"])
    if baseline.empty:
        return pd.Series(dtype="Float64")
    totals = (
        baseline.assign(baseline=_baseline(baseline)).groupby("state")["baseline"].sum(min_count=1)
    )
    complete = baseline["baseline_article_count"].notna().groupby(baseline["state"]).all()
    return totals.where(complete)


def has_high_confidence(rows: Iterable[Mapping[str, Any]]) -> bool:
    return any(row.get("high_confidence_article_count") is not None for row in rows)


def hazards(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted({row["disaster_type"] for row in rows})


def untagged_hazards(
    daily_rows: Iterable[Mapping[str, Any]], *, high_confidence: bool = False
) -> list[str]:
    """Hazards with no tagged articles anywhere in the rows.

    GDELT rarely or never emits some themes (THUNDERSTORM_WIND, hail, lightning in July 2025),
    so their zero counts measure the tagging, not the news. Comparing them would drag the
    typical ratio to 0.
    """
    frame = _state_only(_frame(daily_rows))
    if frame.empty:
        return []
    articles, _, _ = _articles(frame, high_confidence)
    totals = articles.groupby(frame["disaster_type"]).sum(min_count=1)
    return sorted(totals[totals == 0].index)


def day_status(daily_rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How many of the loaded days had all, some or none of GDELT's 96 GKG files."""
    frame = _frame(daily_rows)
    if frame.empty:
        return {"complete": 0, "partial": 0, "missing": 0}
    files = frame.groupby("coverage_date")["gkg_files_received"].max().fillna(0)
    return {
        "complete": int((files >= 96).sum()),
        "partial": int(((files > 0) & (files < 96)).sum()),
        "missing": int((files == 0).sum()),
    }


def state_gap_table(
    daily_rows: Iterable[Mapping[str, Any]],
    hazard: str,
    *,
    high_confidence: bool = False,
    baseline_rows: Iterable[Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """One row per state: coverage for a hazard next to what NOAA recorded.

    baseline_rows are the historical_baseline rows for the same dates; see _state_baselines.
    Raw counts and harm remain visible. Ratios are unavailable when selected hazard days
    are partial, missing, or unscored; a partial baseline also invalidates the share.
    """
    frame = _state_only(_frame(daily_rows))
    if frame.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    baselines = _state_baselines(frame, baseline_rows)
    frame = frame[frame["disaster_type"] == hazard]
    if frame.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)

    articles, partial, missing = _articles(frame, high_confidence)
    # A legacy row can have GKG observations but no confidence scoring yet.
    unscored = (
        articles.isna() & ~missing if high_confidence else pd.Series(False, index=frame.index)
    )
    damage = frame["property_damage_usd"].astype("Float64").fillna(0) + frame[
        "crop_damage_usd"
    ].astype("Float64").fillna(0)
    frame = frame.assign(
        articles=articles,
        partial=partial,
        missing=missing,
        unscored=unscored,
        damage_usd=damage,
        comparable=_comparable_news(articles, partial, missing),
    )
    table = (
        frame.groupby("state")
        .agg(
            articles=("articles", lambda s: s.sum(min_count=1)),
            partial_days=("partial", "sum"),
            missing_days=("missing", "sum"),
            unscored_days=("unscored", "sum"),
            noaa_events=("noaa_event_count", "sum"),
            deaths=("deaths", lambda s: s.sum(min_count=1)),
            injuries=("injuries", lambda s: s.sum(min_count=1)),
            damage_usd=("damage_usd", "sum"),
            comparable=("comparable", "all"),
        )
        .reset_index()
    )
    table["baseline"] = table["state"].map(baselines).astype("Float64")
    table["share"] = table["articles"] / table["baseline"].where(table["baseline"] > 0)
    table["impact"] = table["deaths"].astype("Float64").fillna(0) + (
        table["damage_usd"] / DAMAGE_PER_IMPACT_USD
    )
    table["articles_per_impact"] = table["articles"] / table["impact"].where(table["impact"] > 0)
    # Keep available raw counts visible, but do not compare an incomplete period
    # against the full period's baseline or harm.
    table.loc[~table["comparable"], ["share", "articles_per_impact"]] = float("nan")
    return table[GAP_COLUMNS].sort_values("state", ignore_index=True)


ONSET_GAP_COLUMNS = [
    "state",
    "disaster_type",
    "state_name",
    "onsets",
    "incomplete_onsets",
    "articles",
    "partial_days",
    "missing_days",
    "unscored_days",
    "noaa_events",
    "deaths",
    "injuries",
    "damage_usd",
    "impact",
    "articles_per_impact",
    "typical",
    "coverage_index",
]


def coverage_gaps(
    followup_rows: Iterable[Mapping[str, Any]],
    start: date,
    end: date,
    *,
    high_confidence: bool = False,
) -> pd.DataFrame:
    """Every state and hazard with a harmful onset in [start, end], scored on its own windows.

    NOAA puts an event's whole harm on its onset day, so comparing it with the articles of the
    picked dates would rank a late onset as under-covered. Each onset is scored over its own
    follow-up window instead (days 0 to FOLLOWUP_DAYS), and onsets of the same state and hazard
    share their articles: a day inside two windows counts once.

    An onset counts only when its window is fully loaded, every day has all GKG files and, in
    confidence mode, every day is scored; otherwise its articles would be compared with its
    full harm. Pairs whose harmful onsets are all incomplete stay listed without an index.
    partial_days, missing_days and unscored_days describe excluded windows only; a pair
    can still have a valid index from its other, complete onsets.

    coverage_index is articles per unit of impact divided by the median of that ratio across
    pairs: 1 is typical, 0.1 is ten times less coverage than typical. When the median is 0 no
    pair gets an index. Only hazards.py hazards are scored: unmapped_noaa can never match an
    article, and hazards GDELT never tagged in these windows are left out (see
    untagged_hazards).
    """
    frame = _state_only(_frame(followup_rows))
    if frame.empty:
        return pd.DataFrame(columns=ONSET_GAP_COLUMNS)
    frame = frame[
        frame["disaster_type"].isin(HAZARDS) & frame["event_start_date"].between(start, end)
    ]
    if frame.empty:
        return pd.DataFrame(columns=ONSET_GAP_COLUMNS)

    articles, partial, missing = _articles(frame, high_confidence)
    unscored = articles.isna() & ~missing if high_confidence else pd.Series(False, frame.index)
    frame = frame.assign(
        articles=articles,
        partial=partial,
        missing=missing,
        unscored=unscored,
        comparable=_comparable_news(articles, partial, missing),
    )
    pair = ["state", "disaster_type"]
    onset = [*pair, "event_start_date"]
    onsets = (
        frame.groupby(onset)
        .agg(
            lags=("coverage_lag_days", "nunique"),
            partial=("partial", "any"),
            missing=("missing", "any"),
            unscored=("unscored", "any"),
            comparable=("comparable", "all"),
            # The onset's NOAA totals repeat on every row of its window.
            noaa_events=("noaa_event_count", "first"),
            deaths=("deaths", "first"),
            injuries=("injuries", "first"),
            property_damage=("property_damage_usd", "first"),
            crop_damage=("crop_damage_usd", "first"),
        )
        .reset_index()
    )
    onsets["damage_usd"] = onsets["property_damage"].fillna(0) + onsets["crop_damage"].fillna(0)
    onsets["impact"] = onsets["deaths"].fillna(0) + onsets["damage_usd"] / DAMAGE_PER_IMPACT_USD
    onsets = onsets[onsets["impact"] > 0]
    if onsets.empty:
        return pd.DataFrame(columns=ONSET_GAP_COLUMNS)
    onsets["complete"] = (onsets["lags"] == FOLLOWUP_DAYS + 1) & onsets["comparable"]

    def per_pair(subset: pd.DataFrame, columns: list[str], **aggregations) -> pd.DataFrame:
        if subset.empty:
            return pd.DataFrame(columns=[*pair, *columns])
        return subset.groupby(pair).agg(**aggregations).reset_index()

    def harm(subset: pd.DataFrame) -> pd.DataFrame:
        return per_pair(
            subset,
            ["onsets", "noaa_events", "deaths", "injuries", "damage_usd", "impact"],
            onsets=("lags", "size"),
            noaa_events=("noaa_events", "sum"),
            deaths=("deaths", lambda s: s.sum(min_count=1)),
            injuries=("injuries", lambda s: s.sum(min_count=1)),
            damage_usd=("damage_usd", "sum"),
            impact=("impact", "sum"),
        )

    def window_days(subset: pd.DataFrame) -> pd.DataFrame:
        windows = frame.merge(subset[onset], on=onset)
        return windows.drop_duplicates([*pair, "coverage_date"])

    # Only complete, harmful onset windows can establish that a hazard was tagged.
    # Articles on excluded windows must not make a zero-only hazard rankable.
    eligible = window_days(onsets[onsets["complete"]])
    totals = eligible.groupby("disaster_type")["articles"].sum(min_count=1)
    untagged = sorted(totals[totals == 0].index)
    onsets = onsets[~onsets["disaster_type"].isin(untagged)]
    if onsets.empty:
        result = pd.DataFrame(columns=ONSET_GAP_COLUMNS)
        result.attrs["untagged_hazards"] = untagged
        return result
    scored = onsets[onsets["complete"]]
    scored_pairs = set(zip(scored["state"], scored["disaster_type"], strict=True))
    unindexed = onsets[
        [
            key not in scored_pairs
            for key in zip(onsets["state"], onsets["disaster_type"], strict=True)
        ]
    ]
    # Pairs with no complete onset keep the harm of their incomplete ones, without an index.
    gaps = pd.concat(
        [table for table in (harm(scored), harm(unindexed)) if not table.empty], ignore_index=True
    )
    articles = per_pair(
        window_days(scored),
        ["articles"],
        articles=("articles", lambda s: s.sum(min_count=1)),
    )
    flags = per_pair(
        # Diagnostics describe excluded windows, never days used in the index.
        window_days(onsets[~onsets["complete"]]),
        ["partial_days", "missing_days", "unscored_days"],
        partial_days=("partial", "sum"),
        missing_days=("missing", "sum"),
        unscored_days=("unscored", "sum"),
    )
    incomplete = (~onsets["complete"]).groupby([onsets["state"], onsets["disaster_type"]]).sum()
    gaps = gaps.merge(articles, on=pair, how="left").merge(flags, on=pair, how="left")
    gaps["incomplete_onsets"] = [
        int(incomplete.get(key, 0))
        for key in zip(gaps["state"], gaps["disaster_type"], strict=True)
    ]
    for column in ("partial_days", "missing_days", "unscored_days"):
        gaps[column] = gaps[column].fillna(0).astype(int)
    gaps["state_name"] = gaps["state"].map(STATE_NAMES).fillna(gaps["state"])
    gaps["articles"] = gaps["articles"].astype("Float64")
    gaps["articles_per_impact"] = gaps["articles"] / gaps["impact"].astype(float)
    observed = gaps["articles"].notna()
    median = gaps.loc[observed, "articles_per_impact"].median()
    typical = float(median) if pd.notna(median) else float("nan")
    gaps["typical"] = typical
    gaps["coverage_index"] = (
        gaps["articles_per_impact"].astype(float) / typical if typical > 0 else float("nan")
    )
    gaps.loc[~observed, "coverage_index"] = float("nan")
    result = gaps[ONSET_GAP_COLUMNS].sort_values("coverage_index", ignore_index=True)
    result.attrs["untagged_hazards"] = untagged
    return result


def onsets(followup_rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Available (state, hazard, onset) choices, most recent first."""
    frame = _state_only(_frame(followup_rows))
    columns = ["state", "disaster_type", "event_start_date"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    return (
        frame[columns]
        .drop_duplicates()
        .sort_values(["event_start_date", "state", "disaster_type"], ascending=[False, True, True])
        .reset_index(drop=True)
    )


def followup_curve(
    followup_rows: Iterable[Mapping[str, Any]],
    state: str,
    hazard: str,
    event_start_date: date,
    *,
    high_confidence: bool = False,
) -> pd.DataFrame:
    """Articles on each day 0..FOLLOWUP_DAYS after one onset; missing days stay NaN."""
    lags = pd.DataFrame({"coverage_lag_days": range(FOLLOWUP_DAYS + 1)})
    frame = _state_only(_frame(followup_rows))
    if not frame.empty:
        frame = frame[
            (frame["state"] == state)
            & (frame["disaster_type"] == hazard)
            & (frame["event_start_date"] == event_start_date)
        ]
    if frame.empty:
        return lags.assign(articles=float("nan"), baseline=float("nan"), share=float("nan"))

    articles, _, _ = _articles(frame, high_confidence)
    frame = frame.assign(articles=articles, baseline=_baseline(frame))
    curve = lags.merge(
        frame[["coverage_lag_days", "coverage_date", "articles", "baseline"]],
        on="coverage_lag_days",
        how="left",
    )
    curve["share"] = curve["articles"] / curve["baseline"].where(curve["baseline"] > 0)
    return curve


def onset_impact(
    followup_rows: Iterable[Mapping[str, Any]], state: str, hazard: str, event_start_date: date
) -> dict[str, float]:
    """NOAA deaths and damage for one onset, read off its day-0 row."""
    frame = _state_only(_frame(followup_rows))
    if frame.empty:
        return {}
    frame = frame[
        (frame["state"] == state)
        & (frame["disaster_type"] == hazard)
        & (frame["event_start_date"] == event_start_date)
        & (frame["coverage_lag_days"] == 0)
    ]
    if frame.empty:
        return {}
    row = frame.iloc[0]
    return {
        "noaa_events": float(row["noaa_event_count"]),
        "deaths": float(row["deaths"]) if pd.notna(row["deaths"]) else float("nan"),
        "damage_usd": float(
            (row["property_damage_usd"] if pd.notna(row["property_damage_usd"]) else 0)
            + (row["crop_damage_usd"] if pd.notna(row["crop_damage_usd"]) else 0)
        ),
    }


def latest_live(live_rows: Iterable[Mapping[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows from the newest stream window, and total articles per window over time."""
    frame = _state_only(_frame(live_rows))
    if frame.empty:
        latest = pd.DataFrame(
            columns=["state", "disaster_type", "window_start", "window_end", "articles"]
        )
        return latest, pd.DataFrame(columns=["window_start", "articles"])
    frame = frame.assign(articles=frame["observed_article_count"].astype("Float64"))
    newest = frame["window_end"].max()
    latest = (
        frame[frame["window_end"] == newest][
            ["state", "disaster_type", "window_start", "window_end", "articles"]
        ]
        .sort_values("articles", ascending=False)
        .reset_index(drop=True)
    )
    series = (
        frame.groupby("window_start", as_index=False)["articles"]
        .sum()
        .sort_values("window_start", ignore_index=True)
    )
    return latest, series


def live_scores(score_rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Latest live predictions next to observed counts, from the most recently scored model.

    Versions are names, not numbers ("v9" sorts after "v10", "seed-v0" after "lr-v1"), so the
    newest model is the one with the latest scored_at.
    """
    frame = _state_only(_frame(score_rows))
    columns = ["state", "disaster_type", "coverage_date", "predicted", "observed", "ratio"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame[frame["source"] == "live"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    newest = frame.groupby("model_version")["scored_at"].max().idxmax()
    frame = frame[frame["model_version"] == newest]
    frame = frame[frame["coverage_date"] == frame["coverage_date"].max()]
    frame = frame.assign(
        predicted=frame["predicted_article_count"].astype("Float64"),
        observed=frame["observed_article_count"].astype("Float64"),
    )
    frame["ratio"] = frame["observed"] / frame["predicted"].where(frame["predicted"] > 0)
    return frame[columns].sort_values("ratio", ignore_index=True)
