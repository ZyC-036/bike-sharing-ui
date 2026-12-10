"""Streamlit prototype for comparing hourly bike rental demand forecasts."""

from contextlib import nullcontext
from datetime import date
from functools import partial
from math import ceil
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.prediction import (
    DECISION_TREE,
    IMPROVED_KNN,
    MAX_DATE,
    MIN_DATE,
    MODEL_FILES,
    SEASONS,
    TEMP_MAX_C,
    TEMP_MIN_C,
    WIND_MAX_KMH,
    is_working_day,
    load_model,
    predict_daily,
    predict_period,
    season_for_date,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
HOURLY_REFERENCE = APP_DIR / "data" / "hourly_demand_reference.csv"
WEATHER_OPTIONS = {
    "Clear": (1, "☀️"),
    "Few Clouds": (1, "🌤️"),
    "Mist": (2, "🌫️"),
    "Cloudy": (2, "☁️"),
    "Light Rain": (3, "🌧️"),
    "Light Snow": (3, "🌨️"),
    "Heavy Rain": (4, "🌧️"),
    "Heavy Snow": (4, "🌨️"),
}
MODEL_COLORS = {DECISION_TREE: "#73D4FF", IMPROVED_KNN: "#FFC56D"}
HISTORICAL_AVERAGE = "Historical average"
HISTORICAL_COLOR = "#B9C4D2"
SERIES_DASHES = {DECISION_TREE: [1, 0], IMPROVED_KNN: [8, 4], HISTORICAL_AVERAGE: [2, 4]}
SCENARIO_COLORS = {"Warm & dry": "#E0A458", "Cool & wet": "#6FA8DC"}
# Rounded 75th percentiles of (max − min) / 2 of daily weather means,
# using consecutive 7-day windows entirely within each season in hour.csv.
SENSITIVITY_SEASON_DEFAULTS = {
    "Winter": {"temp": 5, "humidity": 21, "wind": 9},
    "Spring": {"temp": 6, "humidity": 22, "wind": 8},
    "Summer": {"temp": 3, "humidity": 15, "wind": 6},
    "Autumn": {"temp": 4, "humidity": 17, "wind": 9},
}
SENSITIVITY_MAX_DAYS = 31
WEATHER_PALETTES = {
    1: {
        "sky-top": "#20394F", "sky-bottom": "#101D2B", "sky-glow": "#619DDD48",
        "tile": "#1C3043", "weather-highlight": "#365D7E", "accent": "#91D0FA",
    },
    2: {
        "sky-top": "#2A3B4E", "sky-bottom": "#131F2D", "sky-glow": "#8DA5B740",
        "tile": "#223446", "weather-highlight": "#435E73", "accent": "#B9D3E4",
    },
    3: {
        "sky-top": "#22354E", "sky-bottom": "#111D2D", "sky-glow": "#708DBF45",
        "tile": "#203148", "weather-highlight": "#3C567A", "accent": "#A4BFF0",
    },
    4: {
        "sky-top": "#292F45", "sky-bottom": "#151B2C", "sky-glow": "#817BA341",
        "tile": "#252D42", "weather-highlight": "#454F6D", "accent": "#BBB6E8",
    },
}

# Register the gradient colors. CSS escapes keep the "<color>" type out of the HTML markup.
WEATHER_COLOR_PROPERTIES = "\n".join(
    f'@property --{name} {{ syntax: "\\3c color\\3e "; inherits: true; initial-value: {value}; }}'
    for name, value in WEATHER_PALETTES[1].items()
)
PAGE_STYLE = """
<style>
[data-testid="stAppViewContainer"] {
    --sky-top: #20394f;
    --sky-bottom: #101d2b;
    --sky-glow: #619ddd48;
    --tile: #1c3043;
    --weather-highlight: #365d7e;
    --accent: #91d0fa;
    background-color: var(--sky-bottom);
    background-image:
        radial-gradient(ellipse at 77% 0%, var(--sky-glow), transparent 55rem),
        linear-gradient(150deg, var(--sky-top), var(--sky-bottom) 78%);
    transition-property: --sky-top, --sky-bottom, --sky-glow, --tile, --weather-highlight, --accent;
    transition-duration: 300ms;
    transition-timing-function: ease-in-out;
}
[data-testid="stHeader"] { background: color-mix(in srgb, var(--tile) 93%, transparent); }
.stMainBlockContainer {
    max-width: 1480px;
    padding-top: 2.75rem;
}
.bike-header, .weather-card {
    box-sizing: border-box;
    border-radius: 15px;
}
.bike-header {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    padding: 17px 20px;
    color: #f0f6fc;
    background: var(--tile);
    border: 1px solid #88aec632;
}
.app-icon {
    display: grid;
    place-items: center;
    width: 2.65rem;
    height: 2.65rem;
    border-radius: 10px;
    background: var(--weather-highlight);
    font-size: 1.35rem;
}
.bike-header h1 {
    color: inherit;
    font-size: clamp(1.15rem, 3.3vw, 1.6rem);
    margin: 0;
    padding: 0;
}
.bike-header p { margin: .25rem 0 0; color: #b4cadb; font-size: .86rem; }
.app-badge {
    margin-left: auto;
    padding: .4rem .65rem;
    border-radius: 8px;
    background: var(--weather-highlight);
    color: #edf6ff;
    font-size: .73rem;
    font-weight: 700;
    letter-spacing: .05em;
}
.st-key-scenario-panel, .st-key-outlook-panel,
.st-key-summary-panel, .st-key-history-panel {
    background: var(--tile);
    border-color: #7698b144;
}
.weather-card {
    background: linear-gradient(145deg, var(--weather-highlight), var(--tile) 80%);
    border: 1px solid #8daac759;
    padding: 17px;
    color: #edf6ff;
}
.weather-card h3 {
    color: inherit;
    font-size: 1rem;
    margin: 0;
    padding: 0;
}
.weather-temperature {
    font-size: clamp(1.65rem, 3.7vw, 2.45rem);
    font-weight: 750;
    line-height: 1.2;
    margin: .75rem 0 .2rem;
}
.weather-card p { margin: 0 0 .65rem; }
.weather-card dl { margin: .6rem 0 0; }
.weather-card dl > div {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 2px 9px;
    border-top: 1px solid #a2c1d938;
    padding: .5rem 0;
}
.weather-card dt { color: #b9ccdc; }
.weather-card dd { margin: 0; font-weight: 650; }
.st-key-summary-panel [data-testid="stMetricValue"] { font-size: 1.25rem; }
[data-testid="stMetricLabel"] { color: #bfd0df; }
[data-testid="stMetricValue"] { color: #f0f6fc; }
[data-testid="stTabs"] [role="tab"] { color: #b9ccdc; }
[data-testid="stTabs"] [role="tab"]:hover { color: #edf4fb; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: var(--accent); }
.outlook-placeholder {
    background: var(--sky-bottom);
    border: 1px dashed #698397;
    border-radius: 10px;
    display: grid;
    place-items: center;
    min-height: 12rem;
    padding: 20px;
    color: #bfd0df;
    text-align: center;
}
[data-testid="stBaseButton-primary"] {
    background-color: #2E7D32;
    border-color: #2E7D32;
    color: white;
}
[data-testid="stBaseButton-primary"]:hover {
    background-color: #1B5E20;
    border-color: #1B5E20;
    color: white;
}
.prediction-overview h3 {
    color: #dce9f4;
    font-size: .96rem;
    margin: 0 0 .55rem;
    padding: 0;
}
.prediction-overview dl {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 0;
}
.prediction-overview dl > div {
    padding: .65rem .9rem;
    border: 1px solid #adc8df45;
    border-left: 3px solid var(--model-color);
    border-radius: 10px;
    background: var(--tile);
}
.prediction-overview dt { color: var(--model-color); font-weight: 700; }
.prediction-overview dd { color: #f0f6fc; margin: .2rem 0 0; }
.prediction-overview strong { font-size: clamp(1.3rem, 3.6vw, 2rem); }
.prediction-overview .prediction-unit { color: #c9dbea; font-size: .8rem; }
/* The app keeps its dark blue surfaces even when Streamlit's light theme is selected. */
html[data-theme="light"] .stApp h1,
html[data-theme="light"] .stApp h2,
html[data-theme="light"] .stApp h3,
html[data-theme="light"] .stApp h4,
html[data-theme="light"] .stApp h5,
html[data-theme="light"] .stApp h6,
html[data-theme="light"] .stApp label,
html[data-theme="light"] .stApp [data-testid="stMarkdownContainer"],
html[data-theme="light"] .stApp [data-testid="stCaptionContainer"],
html[data-theme="light"] .stApp [data-testid="stWidgetLabel"] {
    color: #edf4fb;
}
html[data-theme="light"] .stApp [data-testid="stCaptionContainer"] {
    color: #bfd0df;
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stAppViewContainer"] { transition: none; }
}
@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"]:has(.st-key-outlook-panel) {
        display: grid;
        grid-template-columns: minmax(9rem, 1fr) minmax(0, 2.45fr);
    }
    [data-testid="stHorizontalBlock"]:has(.st-key-outlook-panel) > [data-testid="stColumn"] {
        width: auto;
        min-width: 0;
    }
    [data-testid="stHorizontalBlock"]:has(.st-key-outlook-panel) > [data-testid="stColumn"]:last-child {
        grid-column: 1 / -1;
    }
}
@media (max-width: 620px) {
    [data-testid="stHorizontalBlock"]:has(.st-key-outlook-panel) {
        grid-template-columns: minmax(0, 1fr);
    }
}
@media (max-width: 520px) {
    .stMainBlockContainer { padding-top: 2.1rem; }
    .app-badge { margin-left: 0; }
}
</style>
"""


def apply_weather_palette(weather):
    palette = " ".join(f"--{name}: {value};" for name, value in WEATHER_PALETTES[weather].items())
    st.html(f'<style>[data-testid="stAppViewContainer"] {{ {palette} }}</style>')


def includes_june_to_august(start, end):
    """Check whether an inclusive date range overlaps June through August."""
    return any(
        start <= date(year, 8, 31) and end >= date(year, 6, 1)
        for year in range(start.year, end.year + 1)
    )


def prediction_overview(forecasts, day, hour):
    rows = []
    for model in MODEL_FILES:
        value = (
            f'<strong>{forecasts[model][hour]:,.0f}</strong> <span class="prediction-unit">bikes/hour</span>'
            if model in forecasts else "Unavailable"
        )
        rows.append(
            f'<div style="--model-color:{MODEL_COLORS[model]}"><dt>{model}</dt><dd>{value}</dd></div>'
        )
    st.html(
        f'<section class="prediction-overview" aria-labelledby="forecast-overview-title">'
        f'<h3 id="forecast-overview-title">Forecasts for {day:%d %b %Y} · {hour:02d}:00</h3>'
        f'<dl>{"".join(rows)}</dl></section>'
    )


def model_day_stats(values, hour):
    """Summarise one model's 24 hourly predictions."""
    if len(values) != 24:
        raise ValueError("Expected 24 hourly predictions.")
    peak_hour = max(range(len(values)), key=values.__getitem__)
    return {
        "selected": values[hour],
        "peak_hour": peak_hour,
        "peak": values[peak_hour],
        "total": sum(values),
    }


def comparison_table(forecasts, hour):
    """Show the selected hour, forecast peak and daily total for each model."""
    rows = []
    for model_name, values in forecasts.items():
        stats = model_day_stats(values, hour)
        rows.append(
            f"| {model_name} | {stats['selected']:,.0f} | {stats['peak_hour']:02d}:00 | "
            f"{stats['peak']:,.0f} | {stats['total']:,.0f} |"
        )
    st.markdown("\n".join([
        "| Model | Selected hour (bikes/hour) | Forecast peak time | "
        "Forecast peak (bikes/hour) | 24-hour total (rentals) |",
        "|---|---:|---:|---:|---:|",
        *rows,
    ]))


def pretty_feature_name(name):
    """Turn a ColumnTransformer output name into a short readable label."""
    prefix, _, rest = name.partition("__")
    if prefix == "num":
        return {
            "hr": "Hour",
            "temp": "Temperature",
            "hum": "Humidity",
            "windspeed": "Wind speed",
            "mnth": "Month",
        }.get(rest, rest.replace("_", " ").title())
    if prefix == "bin":
        return {
            "yr": "Year",
            "holiday": "Holiday",
            "workingday": "Working day",
        }.get(rest, rest.replace("_", " ").title())
    if prefix == "cat":
        base, _, code = rest.rpartition("_")
        label = {
            "season": "Season",
            "weekday": "Weekday",
            "weathersit": "Weather",
        }.get(base, base.replace("_", " ").title())
        return f"{label} {code}"
    return name


def decision_tree_notes():
    """Show the top encoded predictors from the frozen Decision Tree bundle."""
    st.subheader("What drives the Decision Tree")
    try:
        artifact = load_model(DECISION_TREE, MODEL_DIR)
        names = list(artifact["pipeline"].get_feature_names_out())
        importances = list(artifact["model"].feature_importances_)
    except (OSError, ValueError, AttributeError, ModuleNotFoundError) as exc:
        st.caption(f"Feature importance is unavailable: {exc}")
        return

    pairs = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)[:8]
    importance = pd.DataFrame([
        {"Feature": pretty_feature_name(name), "Importance": float(value)}
        for name, value in pairs
    ])
    chart = (
        alt.Chart(importance)
        .mark_bar(color=MODEL_COLORS[DECISION_TREE])
        .encode(
            x=alt.X(
                "Importance:Q",
                title="Share of tree importance",
                axis=alt.Axis(format=".0%"),
            ),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("Importance:Q", format=".2%", title="Importance"),
            ],
        )
    )
    st.altair_chart(
        chart.properties(height=300, background="transparent").configure_view(stroke=None),
        width="stretch",
    )
    st.caption(
        "Tree split importance: how much each encoded feature is used when the tree splits. "
        "It is not a causal effect, and one-hot categories are shown separately. "
        "Top 8 of 20 encoded features from the frozen Decision Tree bundle."
    )


def knn_notes():
    """Describe the fitted Improved KNN pipeline without changing it."""
    st.subheader("Improved KNN configuration")
    st.markdown(
        """
        | Setting | Value |
        |---|---|
        | Neighbours | 7 |
        | Weighting | Distance |
        | Distance metric | Manhattan |
        | Predictors | Hour, weather situation, temperature, wind speed, humidity, working-day status, year |
        | Training window | Most recent 6 months (4,356 training rows) |
        """
    )
    st.caption(
        "KNN has no native feature importance. This table describes how similarity is defined, "
        "not which features drive demand. A permutation importance would measure a different "
        "quantity and is not directly comparable to the tree's split importance."
    )
    st.caption(
        "Configuration read from the frozen Improved KNN pipeline. "
        "Test performance is exploratory: RMSE 82.91, MAE 56.32, R² 0.8585."
    )


def weather_sensitivity_controls(day, *, days, mode):
    unavailable = day is None or not 1 <= days <= SENSITIVITY_MAX_DAYS
    enabled = st.toggle("Show weather sensitivity range", disabled=unavailable, key="weather_sensitivity")
    if days > SENSITIVITY_MAX_DAYS:
        st.caption(f"Weather sensitivity is available for up to {SENSITIVITY_MAX_DAYS} days.")
    with st.expander("Where do the weather defaults come from?"):
        st.write(
            "The defaults come from observed 2011–2012 Capital Bikeshare weather in "
            "`hour.csv`, the same source dataset used to train Decision Tree and Improved KNN. "
            "For each date, we averaged the available hourly weather readings. Then, for "
            "each consecutive 7-day window within a season, we calculated half the spread "
            "of the daily averages: (highest − lowest) ÷ 2. The defaults are the rounded "
            "75th percentile of those half-spreads for each variable and season. In other words, "
            "about three quarters of historical weeks in that season had a half-spread at or "
            "below the unrounded value for that variable."
        )
        st.caption(
            "These historical values set the starting sliders for a what-if comparison. "
            "They do not supply the weather for the selected dates or define a probability interval."
        )
    if not enabled or unavailable:
        return None

    season = ("Winter", "Spring", "Summer", "Autumn")[(day.month % 12) // 3]
    defaults = SENSITIVITY_SEASON_DEFAULTS[season]
    date_label = "start date" if mode == "Date range" else "selected date"
    st.caption(
        f"Starting values use the {date_label}’s season ({season}). "
        "Temperature, humidity and wind vary together; the selected weather situation stays fixed."
    )
    cols = st.columns(3)
    return (
        cols[0].slider("Temperature ± (°C)", 0, 10, defaults["temp"], key=f"sensitivity_temp_{mode}_{season}"),
        cols[1].slider("Humidity ± (percentage points)", 0, 40, defaults["humidity"], key=f"sensitivity_hum_{mode}_{season}"),
        cols[2].slider("Wind speed ± (km/h)", 0, 15, defaults["wind"], key=f"sensitivity_wind_{mode}_{season}"),
    )


def weather_scenarios(temp, humidity, wind, spreads):
    """Build a base weather setting plus warmer/drier and cooler/wetter corners."""
    if spreads is None:
        return {"Base": (temp, humidity, wind)}
    temp_spread, humidity_spread, wind_spread = spreads
    return {
        "Base": (temp, humidity, wind),
        "Warm & dry": (
            min(TEMP_MAX_C, temp + temp_spread),
            max(0, humidity - humidity_spread),
            max(0, wind - wind_spread),
        ),
        "Cool & wet": (
            max(TEMP_MIN_C, temp - temp_spread),
            min(100, humidity + humidity_spread),
            min(WIND_MAX_KMH, wind + wind_spread),
        ),
    }


def score_weather_scenarios(predict, settings, weather):
    """Return base predictions, errors and a complete scenario set per available model."""
    outputs = {}
    errors = {}
    for scenario_name, (temp, humidity, wind) in settings.items():
        forecasts, failures = predict(
            weathersit=weather, temp_c=temp, humidity_pct=humidity, wind_kmh=wind,
        )
        outputs[scenario_name] = forecasts
        for model_name, error in failures.items():
            label = model_name if scenario_name == "Base" else f"{model_name} · {scenario_name}"
            errors[label] = error

    base = outputs["Base"]
    scenarios = {}
    if len(settings) > 1:
        for model_name in base:
            if all(model_name in result for result in outputs.values()):
                scenarios[model_name] = {
                    name: result[model_name] for name, result in outputs.items()
                }
    return base, errors, scenarios


def submitted_forecasts(submitted, key, inputs, ready, button, predict, settings, weather):
    if not ready:
        return {}, {}, {}
    if submitted:
        progress = st.spinner("Estimating demand for three weather scenarios…") if len(settings) > 1 else nullcontext()
        with progress:
            forecasts, errors, scenarios = score_weather_scenarios(predict, settings, weather)
        st.session_state[key] = (inputs, forecasts, errors, scenarios)
        return forecasts, errors, scenarios

    last = st.session_state.get(key)
    if last is not None:
        last_inputs, forecasts, errors, *scenario_results = last
        if inputs == last_inputs:
            return forecasts, errors, scenario_results[0] if scenario_results else {}
        st.caption(f"Inputs changed. Click {button} to update.")
    return {}, {}, {}


def hourly_forecasts(day, *, holiday, weathersit, temp_c, humidity_pct, wind_kmh):
    """Score all 24 hours with the shared predict_daily() backend."""
    forecasts, errors = {}, {}
    for model_name in MODEL_FILES:
        try:
            artifact = load_model(model_name, MODEL_DIR)
            daily = predict_daily(
                artifact,
                day,
                holiday=holiday,
                weathersit=weathersit,
                temp_c=temp_c,
                humidity_pct=humidity_pct,
                wind_kmh=wind_kmh,
            )
            forecasts[model_name] = daily.sort_values("Hour")["Predicted Demand"].tolist()
        except ModuleNotFoundError as exc:
            errors[model_name] = (
                "Improved KNN requires src/knn_features.py from Task 4.2 Part B."
                if exc.name == "src.knn_features"
                else f"Missing model dependency: {exc.name}."
            )
        except (OSError, ValueError, AttributeError) as exc:
            errors[model_name] = str(exc)
    return forecasts, errors


def period_forecasts(start_date, end_date, *, weathersit, temp_c, humidity_pct, wind_kmh):
    """Score every hour in the range with the shared predict_period() backend."""
    period_hourly, errors = {}, {}
    for model_name in MODEL_FILES:
        try:
            artifact = load_model(model_name, MODEL_DIR)
            period_hourly[model_name] = predict_period(
                artifact,
                start_date,
                end_date,
                weathersit=weathersit,
                temp_c=temp_c,
                humidity_pct=humidity_pct,
                wind_kmh=wind_kmh,
            )
        except ModuleNotFoundError as exc:
            errors[model_name] = (
                "Improved KNN requires src/knn_features.py from Task 4.2 Part B."
                if exc.name == "src.knn_features"
                else f"Missing model dependency: {exc.name}."
            )
        except (OSError, ValueError, AttributeError) as exc:
            errors[model_name] = str(exc)
    return period_hourly, errors


def daily_totals_from_hourly(period_hourly):
    """Aggregate 24 hourly predictions into one total per day for each model."""
    return {
        model_name: (
            hourly.groupby("Date", as_index=False)["Predicted Demand"]
            .sum()
            .rename(columns={"Predicted Demand": "Daily total"})
        )
        for model_name, hourly in period_hourly.items()
    }


def period_outlook(period_hourly, *, scenarios=None):
    """Show daily totals and the total for the whole selected range."""
    daily_totals = daily_totals_from_hourly(period_hourly)
    st.subheader("Daily demand outlook")
    st.caption(
        "Each day is 24 system-wide hourly predictions with the same weather inputs, "
        "summed to a daily total. The weather is a fixed assumption, not a daily forecast."
    )
    columns = [
        daily.rename(columns={"Daily total": model_name}).set_index("Date")
        for model_name, daily in daily_totals.items()
    ]
    table = pd.concat(columns, axis=1).sort_index()
    st.dataframe(table.style.format("{:,.0f}"), width="stretch")
    metric_cols = st.columns(len(daily_totals))
    for metric_col, (model_name, daily) in zip(metric_cols, daily_totals.items()):
        metric_col.metric(
            f"{model_name} · period total",
            f"{daily['Daily total'].sum():,.0f} rentals",
        )
    if scenarios:
        range_parts = []
        for model_name, results in scenarios.items():
            totals = [hourly["Predicted Demand"].sum() for hourly in results.values()]
            range_parts.append(
                f"**{model_name}:** {min(totals):,.0f}–{max(totals):,.0f} rentals"
            )
        st.caption(
            "Weather sensitivity across the three scenarios: " + " · ".join(range_parts)
            + ". These are illustrative ranges, not probability intervals."
        )
    st.caption(
        "Period totals are the sum of every hourly prediction in the selected range. "
        "Public holidays are not applied in date-range mode; working-day status follows "
        "each date's weekday."
    )


def fleet_daily_summary(hourly, *, method, rides_per_bike, ride_minutes, utilization, buffer_pct):
    """Aggregate hourly predictions to one illustrative fleet estimate per day."""
    daily = (
        hourly.groupby("Date", as_index=False)["Predicted Demand"]
        .sum()
        .rename(columns={"Predicted Demand": "Daily total"})
    )
    peak_rows = (
        hourly.sort_values("Predicted Demand", ascending=False, kind="stable")
        .drop_duplicates("Date", keep="first")[["Date", "Hour", "Predicted Demand"]]
        .rename(columns={"Hour": "Peak hour", "Predicted Demand": "Peak demand"})
    )
    daily = daily.merge(peak_rows, on="Date", how="left")
    if method == "Daily turnover":
        raw_bikes = daily["Daily total"] / rides_per_bike
    else:
        raw_bikes = daily["Peak demand"] * (ride_minutes / 60.0) / (utilization / 100.0)
    daily["Bikes needed"] = (raw_bikes * (1 + buffer_pct / 100.0)).map(ceil)
    return daily.sort_values("Date").reset_index(drop=True)


def fleet_preparation(period_hourly, *, scenarios=None):
    """Turn the period demand forecasts into a rough daily bicycle estimate."""
    st.subheader("Fleet preparation (illustrative estimate)")
    st.caption(
        "Translate the DT and KNN demand forecasts into a rough number of bicycles "
        "to prepare for each day. This is a planning illustration, not a model output. "
        "Each weather scenario is fixed across the selected dates."
    )
    if not period_hourly:
        st.info("Run the period estimate first to see a fleet estimate.")
        return

    method = st.radio(
        "Estimation method",
        ("Daily turnover", "Peak-hour"),
        horizontal=True,
        key="fleet_method",
        help=(
            "Daily turnover spreads each day's rentals across bikes. "
            "Peak-hour sizes the fleet for the busiest hour."
        ),
    )
    control_cols = st.columns(3)
    rides_per_bike = ride_minutes = utilization = None
    if method == "Daily turnover":
        rides_per_bike = control_cols[0].slider(
            "Rentals per bike per day",
            1.0,
            12.0,
            5.0,
            0.5,
            help="How many times one bike is rented on an average day.",
        )
        buffer_pct = control_cols[1].slider("Safety buffer (%)", 0, 50, 15, 5)
    else:
        ride_minutes = control_cols[0].slider(
            "Average ride duration (minutes)", 10, 120, 30, 5,
        )
        utilization = control_cols[1].slider(
            "Target bike utilization (%)", 40, 100, 70, 5,
        )
        buffer_pct = control_cols[2].slider("Safety buffer (%)", 0, 50, 15, 5)

    summarize = partial(
        fleet_daily_summary, method=method, rides_per_bike=rides_per_bike,
        ride_minutes=ride_minutes, utilization=utilization, buffer_pct=buffer_pct,
    )
    daily_by_model = {
        model_name: summarize(hourly).set_index("Date")
        for model_name, hourly in period_hourly.items()
    }
    fleet_ranges = {}
    for model_name, results in (scenarios or {}).items():
        estimates = pd.DataFrame({
            name: (
                daily_by_model[model_name]["Bikes needed"] if name == "Base"
                else summarize(hourly).set_index("Date")["Bikes needed"]
            )
            for name, hourly in results.items()
        })
        fleet_ranges[model_name] = pd.DataFrame({
            "Low": estimates.min(axis=1), "High": estimates.max(axis=1),
        })

    dates = sorted({day for daily in daily_by_model.values() for day in daily.index})
    rows = []
    for day in dates:
        row = {"Date": day.strftime("%d %b %Y")}
        for model_name, daily in daily_by_model.items():
            match = daily.loc[day]
            row[f"{model_name} daily rentals"] = f"{match['Daily total']:,.0f}"
            row[f"{model_name} peak"] = (
                f"{int(match['Peak hour']):02d}:00 · {match['Peak demand']:,.0f}"
            )
            needed = f"{match['Bikes needed']:,.0f}"
            if model_name in fleet_ranges:
                bounds = fleet_ranges[model_name].loc[day]
                needed += f" ({bounds['Low']:,.0f}–{bounds['High']:,.0f})"
            row[f"{model_name} bikes needed"] = needed
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    fleet_series = pd.concat(
        [
            daily.reset_index().assign(Model=model_name)[["Date", "Model", "Bikes needed"]]
            for model_name, daily in daily_by_model.items()
        ],
        ignore_index=True,
    )
    fleet_series["Date"] = pd.to_datetime(fleet_series["Date"])
    x = alt.X("Date:T", title="Date", axis=alt.Axis(format="%d %b"))
    color = alt.Color(
        "Model:N",
        scale=alt.Scale(
            domain=list(daily_by_model),
            range=[MODEL_COLORS[name] for name in daily_by_model],
        ),
        legend=alt.Legend(title=None, orient="top", symbolOpacity=1, symbolSize=100),
    )
    chart = (
        alt.Chart(fleet_series)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=x,
            y=alt.Y(
                "Bikes needed:Q",
                title="Bikes needed",
                scale=alt.Scale(zero=True),
            ),
            color=color,
            tooltip=[
                alt.Tooltip("Date:T", format="%d %b %Y", title="Date"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Bikes needed:Q", format=",.0f", title="Bikes needed"),
            ],
        )
    )
    if fleet_ranges:
        band_frame = pd.concat(
            [bounds.reset_index().assign(Model=name) for name, bounds in fleet_ranges.items()],
            ignore_index=True,
        )
        band_frame["Date"] = pd.to_datetime(band_frame["Date"])
        band = alt.Chart(band_frame)
        band = band.mark_rule(strokeWidth=5, opacity=0.4) if len(dates) == 1 else band.mark_area(opacity=0.16)
        chart = band.encode(
            x=x, y=alt.Y("Low:Q", title="Bikes needed"), y2="High:Q", color=color,
        ) + chart
        st.caption("Base bikes needed is shown first. Parentheses and chart bands show the min–max across the three weather scenarios.")
    st.altair_chart(
        chart.properties(height=320, background="transparent").configure_view(stroke=None),
        width="stretch",
    )

    metric_cols = st.columns(len(daily_by_model))
    for metric_col, (model_name, daily) in zip(metric_cols, daily_by_model.items()):
        peak_date = daily["Bikes needed"].idxmax()
        metric_col.metric(
            f"{model_name} · highest day ({peak_date:%d %b})",
            f"{daily.at[peak_date, 'Bikes needed']:,.0f} bikes",
        )
        if model_name in fleet_ranges:
            bounds = fleet_ranges[model_name].loc[peak_date]
            metric_col.caption(f"Range on this date: {bounds['Low']:,.0f}–{bounds['High']:,.0f} bikes")

    if method == "Daily turnover":
        st.caption(
            f"Formula: daily rentals ÷ {rides_per_bike:g} rentals per bike per day × "
            f"(1 + {buffer_pct}% buffer), rounded up. Assumes every bike is available all day."
        )
    else:
        st.caption(
            f"Formula: daily peak bikes/hour × {ride_minutes} min ÷ 60 ÷ "
            f"{utilization}% target utilization × (1 + {buffer_pct}% buffer), rounded up. "
            "Uses each day's highest hourly prediction."
        )
    st.caption(
        "The estimate ignores station-level distribution, maintenance, rebalancing, and "
        "bike availability. K-Means is historical context only and is not used in this calculation."
    )


def historical_day_profile(workingday):
    """Read the 24 observed averages for the selected day type."""
    try:
        reference = pd.read_csv(HOURLY_REFERENCE).set_index(["workingday", "hr"])
        return reference.loc[int(workingday), ["mean_rentals", "observations"]]
    except (OSError, ValueError, KeyError):
        return None


def hourly_outlook(
    forecasts,
    selected_hour,
    history,
    *,
    height=275,
    title="Hourly demand outlook",
    show_peak_summary=True,
    scenario_series=None,
):
    if title:
        st.subheader(title)
    show_scenarios = bool(scenario_series)
    if show_scenarios:
        st.caption(
            "The solid line is the base forecast. The dashed scenario lines change temperature, "
            "humidity and wind, with the same weather situation for all 24 hours."
        )
    else:
        st.caption(
            "All 24 hours use the same temperature, humidity, wind and weather situation you entered."
        )
    forecast_series = (
        pd.DataFrame(forecasts)
        .rename_axis("Hour")
        .reset_index()
        .melt(id_vars="Hour", var_name="Series", value_name="Rentals")
    )
    forecast_series["Time"] = forecast_series["Hour"].map("{:02d}:00".format)
    peaks = forecast_series.loc[forecast_series.groupby("Series", sort=False)["Rentals"].idxmax()]
    line_series = forecast_series
    colors = {name: MODEL_COLORS[name] for name in forecasts}
    dashes = dict(SERIES_DASHES)
    if history is not None:
        historical_series = (
            history["mean_rentals"].rename("Rentals").rename_axis("Hour")
            .reset_index().assign(Series=HISTORICAL_AVERAGE)
        )
        historical_series["Time"] = historical_series["Hour"].map("{:02d}:00".format)
        line_series = pd.concat([forecast_series, historical_series], ignore_index=True)
        colors[HISTORICAL_AVERAGE] = HISTORICAL_COLOR

    band = None
    if show_scenarios:
        scenarios = pd.DataFrame(scenario_series).rename_axis("Hour")
        scenario_frame = (
            scenarios.drop(columns="Base").reset_index()
            .melt(id_vars="Hour", var_name="Series", value_name="Rentals")
        )
        scenario_frame["Time"] = scenario_frame["Hour"].map("{:02d}:00".format)
        line_series = pd.concat([line_series, scenario_frame], ignore_index=True)
        colors.update(SCENARIO_COLORS)
        dashes.update({name: [1, 0] for name in forecasts})
        dashes.update({"Warm & dry": [6, 4], "Cool & wet": [3, 3]})
        band = pd.DataFrame({"Low": scenarios.min(axis=1), "High": scenarios.max(axis=1)}).reset_index()

    axis = alt.X(
        "Hour:Q", title="Hour of day",
        scale=alt.Scale(domain=[0, 23]),
        axis=alt.Axis(
            values=[0, 4, 8, 12, 16, 20, 23],
            labelExpr="(datum.value < 10 ? '0' : '') + datum.value + ':00'",
        ),
    )
    base = alt.Chart(line_series).encode(
        x=axis,
        y=alt.Y("Rentals:Q", title="Bikes/hour", scale=alt.Scale(zero=True)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=list(colors), range=list(colors.values())),
            legend=alt.Legend(title=None, orient="top", symbolOpacity=1, symbolSize=100),
        ),
        tooltip=["Series:N", "Time:N", alt.Tooltip("Rentals:Q", format=",.1f", title="Bikes/hour")],
    )
    selected = (
        alt.Chart(pd.DataFrame({"Hour": [selected_hour]}))
        .mark_rule(color="#8595a7", strokeDash=[5, 4])
        .encode(x=axis)
    )
    peak_points = base.mark_point(shape="diamond", filled=True, size=105).properties(data=peaks)
    areas = (
        base.mark_area(opacity=0.14)
        .properties(data=forecast_series)
        .encode(y=alt.Y("Rentals:Q", stack=None))
    )
    lines = base.mark_line(strokeWidth=2.75).encode(
        strokeDash=alt.StrokeDash(
            "Series:N", legend=None,
            scale=alt.Scale(domain=list(colors), range=[dashes[name] for name in colors]),
        )
    )
    background = areas
    if band is not None:
        background = (
            alt.Chart(band)
            .mark_area(opacity=0.16, color="#8FA9C4")
            .encode(x=axis, y=alt.Y("Low:Q", title="Bikes/hour"), y2="High:Q")
        )
    chart = background + selected + lines + peak_points
    st.altair_chart(
        chart.properties(height=height, background="transparent").configure_view(stroke=None),
        width="stretch",
    )
    st.caption(
        f"Vertical guide: selected hour ({selected_hour:02d}:00). "
        "Diamonds: base forecast peak (earliest hour if tied)."
    )
    if show_scenarios:
        st.caption(
            f"Shaded band = min–max across {len(scenario_series)} weather scenarios. "
            "Illustrative, not a probability interval."
        )
    if show_peak_summary:
        st.write(
            " · ".join(
                f"**{row.Series} forecast peak:** {row.Time} ({row.Rentals:,.0f} bikes/hour)"
                for row in peaks.itertuples(index=False)
            )
        )


def historical_comparison(estimates, hour, workingday, history):
    st.subheader("Forecasts vs. historical rentals")
    if history is None:
        st.warning("Historical comparison is unavailable. Check data/hourly_demand_reference.csv.")
        return
    if hour not in history.index:
        st.warning("There is no historical comparison for this hour.")
        return
    match = history.loc[hour]
    mean_rentals = float(match["mean_rentals"])
    observations = int(match["observations"])
    if mean_rentals <= 0 or observations <= 0:
        st.warning("There is no usable historical comparison for this hour.")
        return

    day_type = "working day" if workingday else "non-working day"
    st.metric(f"Historical average · {hour:02d}:00 on {day_type}s", f"{mean_rentals:,.1f} bikes/hour")
    st.caption(
        f"Observed rentals across {observations:,} matching hours in the training period. "
        "Matches the hour and day type across all recorded weather conditions."
    )
    comparison = [
        f"| {model} | {estimate:,.1f} | {100 * (estimate / mean_rentals - 1):+.1f}% |"
        for model, estimate in estimates.items()
    ]
    st.markdown("\n".join([
        "| Series | Bikes/hour | Vs. historical average |",
        "|---|---:|---:|",
        f"| **{HISTORICAL_AVERAGE} (observed)** | **{mean_rentals:,.1f}** | Reference |",
        *comparison,
    ]))


def selected_weather(day, hour, *, weather_option, temp, humidity, wind):
    selected_time = f"{day:%d %b %Y} · {hour:02d}:00" if day else "Date not selected"
    _, icon = WEATHER_OPTIONS[weather_option]
    st.html(
        f"""
        <section class="weather-card">
          <h3>Selected weather</h3>
          <div class="weather-temperature">
            <span aria-hidden="true">{icon}</span> {temp:g} °C
          </div>
          <p>{weather_option}</p>
          <dl>
            <div><dt>Scenario</dt><dd>{selected_time}</dd></div>
            <div><dt>Humidity</dt><dd>{humidity}%</dd></div>
            <div><dt>Wind speed</dt><dd>{wind} km/h</dd></div>
          </dl>
        </section>
        """
    )


def forecast_gap(estimates, hour):
    st.subheader("Difference between models")
    st.caption(f"Selected hour · {hour:02d}:00")
    if not estimates:
        st.write("Run a prediction to see how far apart the two models are.")
        return
    if len(estimates) < len(MODEL_FILES):
        st.caption("Both models need to run to calculate a forecast gap.")
    else:
        gap = max(estimates.values()) - min(estimates.values())
        st.metric("Model gap", f"{gap:,.1f} bikes/hour")
        st.caption("Difference between the two estimates. It is not a prediction interval.")


def demand_insights(
    forecasts,
    day,
    hour,
    workingday,
    *,
    weather_option,
    temp,
    humidity,
    wind,
    chart_height=430,
):
    estimates = {model_name: values[hour] for model_name, values in forecasts.items()}
    history = historical_day_profile(workingday) if forecasts else None
    weather_col, outlook_col, summary_col = st.columns([1.05, 2.45, 1.2])
    with weather_col:
        selected_weather(
            day, hour, weather_option=weather_option, temp=temp, humidity=humidity, wind=wind,
        )
    with outlook_col, st.container(border=True, key="outlook-panel"):
        if forecasts:
            hourly_outlook(forecasts, hour, history, height=chart_height)
        else:
            st.subheader("Hourly demand outlook")
            st.html(
                '<div class="outlook-placeholder">Click Predict Rental Demand to compare '
                'the two models across the selected day.</div>'
            )
    with summary_col, st.container(border=True, key="summary-panel"):
        forecast_gap(estimates, hour)
    if forecasts:
        with st.container(border=True, key="history-panel"):
            historical_comparison(estimates, hour, workingday, history)


def overall_summary(
    forecasts, day, hour, workingday, *, weather_option, temp, humidity, wind, scenarios=None,
):
    """Overall tab: both models, combined chart, model gap, history and sensitivity."""
    prediction_overview(forecasts, day, hour)
    comparison_table(forecasts, hour)
    if scenarios:
        sensitivity_rows = []
        for model_name, results in scenarios.items():
            totals = [sum(values) for values in results.values()]
            sensitivity_rows.append({
                "Model": model_name,
                "24-hour total (Base)": f"{sum(results['Base']):,.0f}",
                "Scenario range": f"{min(totals):,.0f} – {max(totals):,.0f}",
            })
        st.subheader("Weather sensitivity")
        st.dataframe(pd.DataFrame(sensitivity_rows), hide_index=True, width="stretch")
        st.caption(
            "Range = min–max across Base, Warm & dry and Cool & wet. "
            "These are illustrative weather scenarios, not a probability interval."
        )
    demand_insights(
        forecasts,
        day,
        hour,
        workingday,
        weather_option=weather_option,
        temp=temp,
        humidity=humidity,
        wind=wind,
        chart_height=430,
    )


def model_summary(model_name, values, day, hour, workingday, *, scenario_series=None):
    """One model tab: selected hour, peak, daily total and a large 24-hour chart."""
    stats = model_day_stats(values, hour)
    st.subheader(f"{model_name} · {day:%d %b %Y}")
    metric_cols = st.columns(4)
    metric_cols[0].metric(
        f"Selected hour · {hour:02d}:00",
        f"{stats['selected']:,.0f} bikes/hour",
    )
    metric_cols[1].metric("Forecast peak time", f"{stats['peak_hour']:02d}:00")
    metric_cols[2].metric("Forecast peak", f"{stats['peak']:,.0f} bikes/hour")
    metric_cols[3].metric("24-hour total", f"{stats['total']:,.0f} rentals")
    if model_name == DECISION_TREE:
        st.caption("Test performance: RMSE 87.02 · MAE 57.54 · R² 0.844.")
    else:
        st.caption(
            "Test performance (exploratory): RMSE 82.91 · MAE 56.32 · R² 0.8585."
        )
    if scenario_series:
        totals = [sum(scenario_values) for scenario_values in scenario_series.values()]
        selected = [scenario_values[hour] for scenario_values in scenario_series.values()]
        st.caption(
            f"Weather sensitivity across {len(scenario_series)} scenarios: "
            f"selected hour {min(selected):,.0f}–{max(selected):,.0f} bikes/hour · "
            f"24-hour total {min(totals):,.0f}–{max(totals):,.0f} rentals. "
            "Illustrative, not a probability interval."
        )
    history = historical_day_profile(workingday)
    hourly_outlook(
        {model_name: values},
        hour,
        history,
        height=500,
        title="24-hour demand outlook",
        show_peak_summary=False,
        scenario_series=scenario_series,
    )
    st.divider()
    if model_name == DECISION_TREE:
        decision_tree_notes()
    else:
        knn_notes()


def kmeans_profiles():
    """Show the historical K-Means profiles in either prediction mode."""
    st.subheader("K-Means · historical demand profiles")
    st.caption("Ooi Ern Kee · Task 4.3 · 12,165 historical training hours")
    st.write(
        "K-means grouped past hours with similar calendar and weather conditions. "
        "Rental counts were used only after fitting to describe the groups, so these are "
        "historical observations, not future predictions."
    )
    st.markdown(
        """
        | Group | Historical hours | Median rentals/hour | Mean rentals/hour | Most common hour | Working-day share |
        |---|---:|---:|---:|---:|---:|
        | 1 | 4,715 | 62 | 106.7 | 06:00 | 69.4% |
        | 2 | 3,880 | 118 | 153.7 | 16:00 | 66.4% |
        | 3 | 3,570 | 206 | 237.0 | 15:00 | 69.4% |
        """
    )
    st.markdown(
        "- **Group 1** — highest humidity and lowest wind; median 62 rentals/hour.\n"
        "- **Group 2** — lowest humidity and highest wind; median 118 rentals/hour.\n"
        "- **Group 3** — highest temperature; median 206 rentals/hour."
    )

    group_data = pd.DataFrame({
        "Group": ["1", "2", "3"],
        "Median rentals/hour": [62, 118, 206],
        "Mean rentals/hour": [106.7, 153.7, 237.0],
        "Historical hours": [4715, 3880, 3570],
    })
    bars = (
        alt.Chart(group_data)
        .mark_bar()
        .encode(
            x=alt.X("Group:N", title="K-means group"),
            y=alt.Y(
                "Median rentals/hour:Q",
                title="Median rentals/hour",
                scale=alt.Scale(domain=[0, 230], zero=True),
            ),
            color=alt.Color(
                "Group:N",
                legend=None,
                scale=alt.Scale(
                    domain=["1", "2", "3"],
                    range=["#73D4FF", "#FFC56D", "#9BE59B"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("Median rentals/hour:Q", format=",.0f", title="Median"),
                alt.Tooltip("Mean rentals/hour:Q", format=",.1f", title="Mean"),
                alt.Tooltip("Historical hours:Q", format=",", title="Hours"),
            ],
        )
    )
    labels = bars.mark_text(dy=-8, color="#edf4fb", fontWeight="bold").encode(
        text=alt.Text("Median rentals/hour:Q", format=",.0f")
    )
    st.altair_chart(
        (bars + labels).properties(height=280, background="transparent").configure_view(stroke=None),
        width="stretch",
    )
    st.caption(
        "Median observed rentals per hour after fitting. "
        "Rental counts were not used to form the groups."
    )

    silhouette_col, weather_col = st.columns(2)
    with silhouette_col:
        st.markdown("**Silhouette by group**")
        st.markdown(
            """
            | Group | Mean silhouette | Median silhouette | Negative hours |
            |---|---:|---:|---:|
            | 1 | 0.1110 | 0.1069 | 93 (1.97%) |
            | 2 | 0.1312 | 0.1306 | 13 (0.34%) |
            | 3 | 0.1260 | 0.1233 | 4 (0.11%) |
            """
        )
    with weather_col:
        st.markdown("**Weather composition (% of hours)**")
        st.markdown(
            """
            | Group | Clear / few clouds | Mist / cloudy | Light rain / snow | Heavy rain / snow |
            |---|---:|---:|---:|---:|
            | 1 | 46.11% | 36.69% | 17.14% | 0.06% |
            | 2 | 78.76% | 17.94% | 3.30% | 0.00% |
            | 3 | 75.83% | 20.14% | 4.03% | 0.00% |
            """
        )
    st.caption(
        "Average silhouette score: **0.1219** (weak separation). The groups overlap, "
        "so treat them as broad exploratory profiles rather than sharply distinct categories. "
        "Across five random seeds, cluster agreement (ARI) was 0.99897–0.99923."
    )

    st.markdown("**Summer, clear or few-cloud conditions (historical)**")
    st.markdown(
        """
        | Day type | Observed days | Observed hours | Average peak hour |
        |---|---:|---:|---:|
        | Workday | 63 | 1,136 | 17:00 · 531.2 bikes/hour |
        | Regular weekend | 26 | 474 | 13:00 · 369.4 bikes/hour |
        | Public holiday | 2 | 15 | 16:00 · 452.0 bikes/hour |
        """
    )
    st.caption(
        "Only 2 public-holiday dates met this filter, so that row is highly uncertain. "
        "No cluster model is loaded in this app, so the current scenario is not matched to a group."
    )


def render_prototype():
    st.html(
        """
        <header class="bike-header">
          <span class="app-icon" aria-hidden="true">🚲</span>
          <div>
            <h1>Bike Rental Demand Prediction</h1>
            <p>Capital Bikeshare Decision Support Prototype</p>
          </div>
          <span class="app-badge">SYSTEM-WIDE DEMAND</span>
        </header>
        """
    )
    st.caption("Explore system-wide rental demand for a 2011–2012 scenario.")

    with st.container(border=True, key="scenario-panel"):
        mode = st.radio(
            "Prediction mode",
            ("Single day", "Date range"),
            horizontal=True,
            help="Date range sums 24 hourly predictions per day across the selected period.",
        )
        calendar_col, weather_col = st.columns(2, gap="large")
        days = 0
        with calendar_col:
            st.subheader("1. Calendar Information")
            if mode == "Single day":
                start_date = end_date = None
                calendar_left, calendar_right = st.columns(2)
                day = calendar_left.date_input("📅 Date", date(2012, 6, 15), MIN_DATE, MAX_DATE)
                hour = calendar_right.selectbox(
                    "🕗 Hour", range(24), index=8, format_func=lambda h: f"{h:02d}:00",
                )
                holiday = st.checkbox(
                    "🎉 Treat this date as a public holiday",
                    help="Set the holiday status for this scenario. The app does not look up historical holidays.",
                )
                workingday = day is not None and is_working_day(day, holiday)
                if day is not None:
                    days = 1
                    season = season_for_date(day)
                    st.caption(f"🍂 Season: **{SEASONS[season]}** · set from date")
                    st.caption(
                        f"💼 Working Day: **{'Yes' if workingday else 'No'}**. "
                        "Weekdays count as working days unless the holiday box is checked."
                    )
            else:
                day = hour = None
                holiday = False
                workingday = None
                start_date = st.date_input("📅 Start date", date(2012, 6, 1), MIN_DATE, MAX_DATE)
                end_date = st.date_input("📅 End date", date(2012, 6, 7), MIN_DATE, MAX_DATE)
                if start_date is not None and end_date is not None:
                    if start_date > end_date:
                        st.error("End date must be on or after the start date.")
                    else:
                        days = (end_date - start_date).days + 1
                        st.caption(
                            f"📅 **{days} days** selected · {days * 24:,} hourly predictions"
                        )
                    st.caption(
                        "💼 Working Day: set from each date's weekday. "
                        "Public holidays are not applied in date-range mode."
                    )

        with weather_col:
            st.subheader("2. Weather Information")
            weather_option = st.selectbox("🌤️ Weather Situation", list(WEATHER_OPTIONS))
            weather, _ = WEATHER_OPTIONS[weather_option]
            st.caption("Weather options are mapped to the four categories in the training data.")
            first_date, last_date = (day, day) if mode == "Single day" else (start_date, end_date)
            snow_blocked = (
                days > 0
                and weather_option.endswith("Snow")
                and includes_june_to_august(first_date, last_date)
            )
            if snow_blocked:
                st.error(
                    "Snow scenarios are not supported for June–August in this prototype. "
                    "Choose a different weather condition or date."
                )
            elif weather == 4:
                st.warning("Only 3 training hours were in this weather category. Interpret this estimate with caution.")
            temp = st.slider("🌡️ Temperature (°C)", TEMP_MIN_C, TEMP_MAX_C, 25.0, 1.0)
            humidity_col, wind_col = st.columns(2)
            humidity = humidity_col.slider("💧 Humidity (%)", 0, 100, 60)
            wind = wind_col.slider("🌬️ Wind Speed (km/h)", 0, int(WIND_MAX_KMH), 15)
            sensitivity_date = day if mode == "Single day" else start_date
            spreads = weather_sensitivity_controls(sensitivity_date, days=days, mode=mode)
            settings = weather_scenarios(temp, humidity, wind, spreads)
            if spreads is not None:
                st.caption(" · ".join(
                    f"**{name}:** {t:g} °C, {h:g}% humidity, {w:g} km/h wind"
                    for name, (t, h, w) in settings.items()
                ))

    apply_weather_palette(weather)
    st.subheader("3. Prediction Result")
    ready = days > 0 and not snow_blocked
    sensitivity_inputs = (spreads,) if spreads is not None else ()

    if mode == "Single day":
        if day is None:
            st.info("Select a date to continue.")
        button = "Predict Rental Demand"
        submitted = st.button(button, type="primary", disabled=not ready)
        inputs = (day, hour, holiday, weather, temp, humidity, wind) + sensitivity_inputs
        forecasts, errors, scenarios = submitted_forecasts(
            submitted, "last_prediction", inputs, ready, button,
            partial(hourly_forecasts, day, holiday=holiday), settings, weather,
        )

        if forecasts:
            st.caption("Use these system-wide hourly estimates as a planning reference for bike availability.")
        elif day is not None and "last_prediction" not in st.session_state:
            st.caption("Predicted hourly rentals: -- bikes/hour")
        for model_name, error in errors.items():
            st.error(f"{model_name}: {error}")

        overall_panel, dt_panel, knn_panel, kmeans_panel = st.tabs(
            ["Overall", "Decision Tree", "Improved KNN", "K-Means"]
        )
        with overall_panel:
            if forecasts:
                overall_summary(
                    forecasts,
                    day,
                    hour,
                    workingday,
                    weather_option=weather_option,
                    temp=temp,
                    humidity=humidity,
                    wind=wind,
                    scenarios=scenarios,
                )
            else:
                st.html(
                    '<div class="outlook-placeholder">Click Predict Rental Demand to compare '
                    'the two models across the selected day.</div>'
                )
        with dt_panel:
            if forecasts and DECISION_TREE in forecasts:
                model_summary(
                    DECISION_TREE, forecasts[DECISION_TREE], day, hour, workingday,
                    scenario_series=scenarios.get(DECISION_TREE),
                )
            else:
                st.html(
                    '<div class="outlook-placeholder">Click Predict Rental Demand to see '
                    'the Decision Tree 24-hour outlook.</div>'
                )
        with knn_panel:
            if forecasts and IMPROVED_KNN in forecasts:
                model_summary(
                    IMPROVED_KNN, forecasts[IMPROVED_KNN], day, hour, workingday,
                    scenario_series=scenarios.get(IMPROVED_KNN),
                )
            else:
                st.html(
                    '<div class="outlook-placeholder">Click Predict Rental Demand to see '
                    'the Improved KNN 24-hour outlook.</div>'
                )
        with kmeans_panel:
            kmeans_profiles()
    else:
        button = "Estimate Period Demand"
        submitted = st.button(button, type="primary", disabled=not ready)
        inputs = (start_date, end_date, weather, temp, humidity, wind) + sensitivity_inputs
        period_hourly, errors, scenarios = submitted_forecasts(
            submitted, "last_range_prediction_v2", inputs, ready, button,
            partial(period_forecasts, start_date, end_date), settings, weather,
        )

        if period_hourly:
            period_outlook(period_hourly, scenarios=scenarios)
            st.divider()
            fleet_preparation(period_hourly, scenarios=scenarios)
        for model_name, error in errors.items():
            st.error(f"{model_name}: {error}")
        st.divider()
        kmeans_profiles()


def main():
    st.set_page_config(
        page_title="Bike Rental Demand Prediction", page_icon="🚲", layout="wide",
    )
    st.html(f"<style>{WEATHER_COLOR_PROPERTIES}</style>")
    st.html(PAGE_STYLE)
    render_prototype()

    with st.expander("Model Performance"):
        st.caption("Reference scores from Task 4.4 on the same 5,214 historical test hours.")
        st.markdown(
            """
            | Model | RMSE (bikes/hour) | MAE (bikes/hour) | R² |
            |---|---:|---:|---:|
            | Baseline (hour × working-day status) | 158.91 | 114.97 | 0.480 |
            | Decision Tree | 87.02 | 57.54 | 0.844 |
            | Improved KNN (exploratory) | 82.91 | 56.32 | 0.8585 |
            """
        )
        st.caption("Lower RMSE and MAE are better; higher R² is better.")


if __name__ == "__main__":
    main()
