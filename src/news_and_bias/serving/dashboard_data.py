"""Shape serving-table rows into the frames the dashboard draws. No Streamlit here."""

from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from news_and_bias.config import FOLLOWUP_DAYS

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


def _state_baselines(
    daily: pd.DataFrame, baseline_rows: Iterable[Mapping[str, Any]] | None
) -> pd.Series:
    """All of each state's articles over the selected days, about anything.

    historical_daily only has a row when some hazard is active, so filtering to one hazard first
    would drop the quiet days from the denominator. The baseline table has every day; without it,
    take one baseline per state and day from rows of any hazard.
    """
    baseline = _state_only(_frame(baseline_rows or []))
    if baseline.empty:
        baseline = daily.drop_duplicates(["state", "coverage_date"])
    if baseline.empty:
        return pd.Series(dtype="Float64")
    return (
        baseline.assign(baseline=_baseline(baseline)).groupby("state")["baseline"].sum(min_count=1)
    )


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
        )
        .reset_index()
    )
    table["baseline"] = table["state"].map(baselines).astype("Float64")
    table["share"] = table["articles"] / table["baseline"].where(table["baseline"] > 0)
    table["impact"] = table["deaths"].astype("Float64").fillna(0) + (
        table["damage_usd"] / DAMAGE_PER_IMPACT_USD
    )
    table["articles_per_impact"] = table["articles"] / table["impact"].where(table["impact"] > 0)
    # Keep available raw counts visible, but do not compare a partly scored period
    # against the full period's baseline or harm.
    table.loc[table["unscored_days"] > 0, ["share", "articles_per_impact"]] = float("nan")
    return table[GAP_COLUMNS].sort_values("state", ignore_index=True)


def coverage_gaps(
    daily_rows: Iterable[Mapping[str, Any]], *, high_confidence: bool = False
) -> pd.DataFrame:
    """Every state and hazard with NOAA impact, scored against the typical disaster in range.

    coverage_index is articles per unit of impact divided by the median of that ratio across
    all state-hazard pairs: 1 is typical, 0.1 is ten times less coverage than typical. Days with
    no GKG files have no article count, so their harm is left out too; otherwise an unknown
    count would be compared with the full harm. missing_days still counts them. When the median
    is 0 no pair gets an index. Hazards GDELT never tagged in the rows are left out (see
    untagged_hazards). In confidence mode, an unscored day suppresses that pair's index;
    unscored_days distinguishes this from a missing GKG archive.
    """
    columns = [*GAP_COLUMNS, "disaster_type", "state_name", "typical", "coverage_index"]
    rows = list(daily_rows)
    states = _state_only(_frame(rows))
    if states.empty:
        return pd.DataFrame(columns=columns)
    untagged = set(untagged_hazards(rows, high_confidence=high_confidence))
    _, _, missing = _articles(states, high_confidence)
    missing_days = missing.groupby([states["state"], states["disaster_type"]]).sum()

    def tables(subset: pd.DataFrame) -> pd.DataFrame:
        subset_rows = subset.to_dict("records")
        frames = [
            state_gap_table(subset_rows, hazard, high_confidence=high_confidence).assign(
                disaster_type=hazard
            )
            for hazard in hazards(subset_rows)
            if hazard not in untagged
        ]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=[*GAP_COLUMNS, "disaster_type"])
        joined = pd.concat(frames, ignore_index=True)
        return joined[joined["impact"] > 0]

    gaps = tables(states[~missing])
    # Disasters whose harm all fell on missing days stay listed, without an index.
    unobserved = tables(states[missing])
    known = set(zip(gaps["state"], gaps["disaster_type"], strict=True))
    unobserved = unobserved[
        [
            pair not in known
            for pair in zip(unobserved["state"], unobserved["disaster_type"], strict=True)
        ]
    ]
    frames = [frame for frame in (gaps, unobserved) if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)
    gaps = pd.concat(frames, ignore_index=True)
    gaps["state_name"] = gaps["state"].map(STATE_NAMES).fillna(gaps["state"])
    gaps["missing_days"] = [
        int(missing_days.get((state, hazard), 0))
        for state, hazard in zip(gaps["state"], gaps["disaster_type"], strict=True)
    ]
    observed = gaps["articles"].notna()
    median = gaps.loc[observed, "articles_per_impact"].median()
    typical = float(median) if pd.notna(median) else float("nan")
    gaps["typical"] = typical
    gaps["coverage_index"] = (
        gaps["articles_per_impact"].astype(float) / typical if typical > 0 else float("nan")
    )
    gaps.loc[~observed, "coverage_index"] = float("nan")
    return gaps[columns].sort_values("coverage_index", ignore_index=True)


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
    """Latest live predictions next to observed counts, newest model version only."""
    frame = _state_only(_frame(score_rows))
    columns = ["state", "disaster_type", "coverage_date", "predicted", "observed", "ratio"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame[frame["source"] == "live"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame[frame["model_version"] == frame["model_version"].max()]
    frame = frame[frame["coverage_date"] == frame["coverage_date"].max()]
    frame = frame.assign(
        predicted=frame["predicted_article_count"].astype("Float64"),
        observed=frame["observed_article_count"].astype("Float64"),
    )
    frame["ratio"] = frame["observed"] / frame["predicted"].where(frame["predicted"] > 0)
    return frame[columns].sort_values("ratio", ignore_index=True)
