"""Streamlit prototype for comparing hourly bike rental demand forecasts."""

from datetime import date, timedelta
from functools import partial
from html import escape
import json
from math import ceil
from pathlib import Path
from pickle import UnpicklingError

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans

from src.prediction import (
    DECISION_TREE,
    FEATURES,
    IMPROVED_KNN,
    MAX_DATE,
    MIN_DATE,
    MODEL_FILES,
    SEASONS,
    TEMP_MAX_C,
    TEMP_MIN_C,
    WEATHER,
    WIND_MAX_KMH,
    is_working_day,
    load_model,
    predict_daily,
    predict_one,
    predict_period,
    season_for_date,
    to_features,
)
from src.future_prediction import (
    load_future_dt,
    load_future_knn,
    predict_future_dt_daily,
    predict_future_dt_period,
    predict_future_knn_daily,
    predict_future_knn_period,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
FUTURE_METRICS_FILE = APP_DIR / "reports" / "future_models_metrics.json"
HOURLY_REFERENCE = APP_DIR / "data" / "hourly_demand_reference.csv"
KMEANS_HOURLY_REFERENCE = APP_DIR / "data" / "kmeans_hourly_reference.csv"
KMEANS_TITLE = "K-Means · historical demand profiles"
KMEANS_PREPROCESSOR_FILE = "preprocessor.joblib"
KMEANS_MODEL_FILE = "kmeans_model.joblib"
KMEANS_MATCH_STATE = "last_historical_cluster_distances"
# Task 4.3 displays sklearn's 0-based labels as Groups 1–3.
KMEANS_MEDIANS = {1: 62, 2: 118, 3: 206}
DATE_FORMAT = "%d %b %Y"
# Historical dates are legacy-model scenarios; later dates use Future models.
ALLOWED_MIN_DATE = MIN_DATE
ALLOWED_MAX_DATE = date(2027, 12, 31)
DEFAULT_RANGE_DAYS = 7
MONTH_NUMBERS = {
    name: number
    for number, month in enumerate(
        "january february march april may june july august september october november december".split(),
        start=1,
    )
    for name in (month, month[:3])
}
# Distinct dteday values where holiday == 1 in the 2011–2012 UCI hour.csv.
RECORDED_HOLIDAYS = tuple(date.fromisoformat(day) for day in (
    "2011-01-17", "2011-02-21", "2011-04-15", "2011-05-30", "2011-07-04",
    "2011-09-05", "2011-10-10", "2011-11-11", "2011-11-24", "2011-12-26",
    "2012-01-02", "2012-01-16", "2012-02-20", "2012-04-16", "2012-05-28",
    "2012-07-04", "2012-09-03", "2012-10-08", "2012-11-12", "2012-11-22",
    "2012-12-25",
))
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
KNN_LABEL = "K-Nearest Neighbour Regression"
MODEL_LABELS = {DECISION_TREE: DECISION_TREE, IMPROVED_KNN: KNN_LABEL}
TEST_HOURS = 5_214
TEST_MAE = {DECISION_TREE: 57.54, IMPROVED_KNN: 56.32}
MODEL_COLORS = {DECISION_TREE: "#FFD66B", IMPROVED_KNN: "#D6ABFF"}
HISTORICAL_AVERAGE = "Historical average"
HISTORICAL_COLOR = "#B9C4D2"
SERIES_DASHES = {DECISION_TREE: [1, 0], IMPROVED_KNN: [8, 4], HISTORICAL_AVERAGE: [2, 4]}
SCENARIO_COLORS = {"Warm & dry": "#E0A458", "Cool & wet": "#6FA8DC"}


def future_holdout_metrics(model_name, experiment="experiment_b"):
    """Read Future-model holdout metrics from the shared report JSON."""
    if not FUTURE_METRICS_FILE.is_file():
        raise FileNotFoundError(f"Missing {FUTURE_METRICS_FILE.name}.")
    report = json.loads(FUTURE_METRICS_FILE.read_text(encoding="utf-8"))
    section = "future_dt" if model_name == DECISION_TREE else "future_knn"
    model_report = report.get(section)
    if model_report is None:
        raise KeyError(f"Future metrics for {model_name} are not available.")
    experiment_report = model_report[experiment]
    return experiment_report["holdout_metrics"]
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
    --interaction-duration: 160ms;
    --interaction-ring: color-mix(in srgb, var(--accent) 32%, transparent);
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
    gap: 18px;
    padding: 22px 26px;
    color: #f0f6fc;
    background: var(--tile);
    border: 1px solid #88aec632;
}
.bike-header > div { min-width: 0; }
.app-icon {
    display: grid;
    place-items: center;
    flex: 0 0 3.25rem;
    height: 3.25rem;
    border-radius: 10px;
    background: var(--weather-highlight);
    font-size: 1.65rem;
}
.bike-header h1 {
    color: inherit;
    font-size: clamp(1.5rem, 3.4vw, 2.1rem);
    margin: 0;
    padding: 0;
}
.bike-header p { margin: .3rem 0 0; color: #b4cadb; font-size: 1rem; }
.section-title {
    margin: 0;
    padding-block: 0;
}
.section-title::after {
    content: "";
    display: block;
    width: 3rem;
    height: 2px;
    margin-top: .5rem;
    background: var(--section-accent, var(--accent));
    border-radius: 2px;
}
.section-title--historical { --section-accent: var(--kmeans-color); }
.section-title--decision-tree { --section-accent: var(--decision-tree-color); }
.section-title--knn { --section-accent: var(--knn-color); }
.st-key-forecast-mode [data-testid="stWidgetLabel"] p {
    font-size: 1.125rem;
    font-weight: 700;
}
.st-key-forecast-mode [role="radiogroup"] {
    gap: .5rem;
    flex-wrap: wrap;
}
.st-key-forecast-mode [role="radiogroup"] > div {
    flex: 0 0 min(10.5rem, calc((100% - .5rem) / 2));
    min-width: 0;
}
.st-key-forecast-mode [role="radiogroup"] label {
    box-sizing: border-box;
    width: 100%;
    min-height: 2.4rem;
    justify-content: center;
    margin: 0;
    padding: .25rem .6rem;
    border: 1px solid #8daac759;
    border-radius: 8px;
    cursor: pointer;
    transition: background-color var(--interaction-duration), border-color var(--interaction-duration),
        transform var(--interaction-duration);
}
.st-key-forecast-mode [role="radiogroup"] label p { font-size: 1rem; white-space: nowrap; }
.st-key-forecast-mode [role="radiogroup"] label:has(input:checked) {
    background: var(--weather-highlight);
    border-color: var(--accent);
}
.st-key-forecast-mode [role="radiogroup"] label:has(input:checked) p {
    font-weight: 700;
}
.st-key-forecast-mode [role="radiogroup"] input[type="radio"] {
    accent-color: #5da9e9;
}
.st-key-scenario-panel :is(
    [data-testid="stTextInputRootElement"],
    [data-testid="stDateInputField"],
    [data-testid="stSelectbox"] [role="group"]
) {
    transition: background-color var(--interaction-duration), border-color var(--interaction-duration),
        box-shadow var(--interaction-duration);
}
.st-key-scenario-panel :is(
    [data-testid="stTextInputRootElement"],
    [data-testid="stDateInputField"],
    [data-testid="stSelectbox"] [role="group"]
):focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--interaction-ring);
}
.st-key-scenario-panel [data-testid="stSlider"] [data-rac]:has(> [data-testid="stSliderThumbValue"]) {
    transition: box-shadow var(--interaction-duration);
}
.st-key-scenario-panel [data-testid="stSlider"] {
    --primary-color: #5da9e9;
    accent-color: #5da9e9;
}
.st-key-scenario-panel [data-testid="stSlider"] [data-rac]:has(> [data-testid="stSliderThumbValue"]):has(input:focus-visible) {
    box-shadow: 0 0 0 4px var(--interaction-ring);
}
.st-key-weather_sensitivity label {
    border-radius: 4px;
    transition: color var(--interaction-duration);
}
.st-key-forecast-mode [role="radiogroup"] label:has(input:focus-visible),
.st-key-weather_sensitivity label:has(input:focus-visible),
[data-testid="stBaseButton-primary"]:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 3px;
}
@media (hover: hover) {
    .st-key-forecast-mode [role="radiogroup"] label:not(:has(input:checked)):hover {
        background-color: color-mix(in srgb, var(--weather-highlight) 35%, var(--tile));
        border-color: var(--accent);
        transform: translateY(-1px);
    }
    .st-key-scenario-panel :is(
        [data-testid="stTextInputRootElement"],
        [data-testid="stDateInputField"],
        [data-testid="stSelectbox"] [role="group"]
    ):hover:not(:focus-within):not(:has(:disabled)) {
        background-color: color-mix(in srgb, var(--weather-highlight) 75%, var(--tile));
        border-color: color-mix(in srgb, var(--accent) 65%, #516b83);
    }
    .st-key-scenario-panel [data-testid="stSlider"] [data-rac]:has(> [data-testid="stSliderThumbValue"]):hover {
        box-shadow: 0 0 0 4px var(--interaction-ring);
    }
    .st-key-weather_sensitivity label:has(input:not(:disabled)):hover { color: var(--accent); }
}
.st-key-forecast-mode [role="radiogroup"] label:active { transform: scale(.98); }
.st-key-scenario-panel, .st-key-outlook-panel,
.st-key-history-panel {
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
[data-testid="stMetricLabel"] { color: #bfd0df; }
[data-testid="stMetricValue"] { color: #f0f6fc; }
[data-testid="stTabs"] [role="tab"] {
    color: #b9ccdc;
    flex: 0 0 auto;
    min-height: 2.8rem;
    padding-inline: .6rem;
}
[data-testid="stTabs"] [role="tab"] p { font-size: 1.125rem; }
[data-testid="stTabs"] [role="tab"]:hover { color: #edf4fb; }
[data-testid="stTabs"] [role="tab"]:nth-of-type(1) { --tab-accent: var(--overall-color); }
[data-testid="stTabs"] [role="tab"]:nth-of-type(2) { --tab-accent: var(--decision-tree-color); }
[data-testid="stTabs"] [role="tab"]:nth-of-type(3) { --tab-accent: var(--knn-color); }
[data-testid="stTabs"] [role="tab"]:nth-of-type(4) { --tab-accent: var(--kmeans-color); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--tab-accent);
    box-shadow: inset 0 -2px var(--tab-accent);
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { font-weight: 700; }
[data-testid="stTabs"] [role="tab"] .react-aria-SelectionIndicator {
    background-color: var(--tab-accent);
}
.st-key-model-comparison [data-testid="stMarkdownContainer"] { overflow-x: auto; }
.st-key-model-comparison table {
    width: max-content;
    max-width: none;
    margin-inline: auto;
}
.cluster-ranking {
    margin: 0;
    padding-inline-start: 1.6rem;
}
.cluster-ranking li { padding: .3rem .55rem; }
.cluster-ranking li:first-child {
    color: var(--kmeans-color);
    background: color-mix(in srgb, var(--kmeans-color) 10%, transparent);
    border-radius: 6px;
    font-weight: 700;
}
.cluster-ranking-badge {
    margin-inline-start: .55rem;
    font-size: .9em;
}
.cluster-ranking-entry, .cluster-ranking-stats {
    display: flex;
    flex-wrap: wrap;
    column-gap: .85rem;
}
.cluster-ranking-entry { justify-content: space-between; }
.cluster-ranking-stats { font-variant-numeric: tabular-nums; }
.st-key-kmeans-detail-tables { container-type: inline-size; }
.st-key-kmeans-detail-tables [data-testid="stHorizontalBlock"] {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
}
.st-key-kmeans-detail-tables [data-testid="stColumn"] {
    width: 100%;
    min-width: 0;
}
.st-key-kmeans-detail-tables [data-testid="stMarkdownContainer"] { overflow-x: auto; }
.st-key-kmeans-detail-tables table {
    width: 100%;
    min-width: 29rem;
}
.st-key-kmeans-detail-tables td { white-space: nowrap; }
@container (944px <= width < 1265px) {
    .st-key-kmeans-detail-tables th { height: 5.25rem; }
}
@container (width < 944px) {
    .st-key-kmeans-detail-tables [data-testid="stHorizontalBlock"] {
        grid-template-columns: minmax(0, 1fr);
    }
}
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
[data-testid="stBaseButton-primary"]:not(:disabled) {
    background-color: #2E7D32;
    border-color: #2E7D32;
    color: white;
    transition: background-color var(--interaction-duration), border-color var(--interaction-duration),
        box-shadow var(--interaction-duration), transform var(--interaction-duration);
}
@media (hover: hover) {
    [data-testid="stBaseButton-primary"]:not(:disabled):hover {
        background-color: #337F3B;
        border-color: #5CA963;
        box-shadow: 0 3px 8px #0b171f66;
        transform: translateY(-1px);
    }
}
[data-testid="stBaseButton-primary"]:not(:disabled):active {
    background-color: #25682b;
    border-color: #25682b;
    box-shadow: none;
    transform: translateY(1px);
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
@keyframes forecast-reveal {
    from { opacity: 0; transform: translateY(7px); }
    to { opacity: 1; transform: translateY(0); }
}
.prediction-overview dl > div,
[data-testid="stTabs"] [data-testid="stMetric"],
.st-key-period-totals [data-testid="stMetric"] {
    animation: var(--forecast-entrance, none);
}
.prediction-overview dl > div + div { animation-delay: 65ms; }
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
    [data-testid="stAppViewContainer"] {
        --interaction-duration: 0ms;
        transition: none;
    }
    [data-testid="stBaseButton-primary"]:not(:disabled):is(:hover, :active) { transform: none; }
    .st-key-forecast-mode [role="radiogroup"] label:is(:hover, :active) { transform: none; }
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
}
@media (max-width: 620px) {
    [data-testid="stHorizontalBlock"]:has(.st-key-outlook-panel) {
        grid-template-columns: minmax(0, 1fr);
    }
}
@media (max-width: 520px) {
    .stMainBlockContainer { padding-top: 2.1rem; }
    .bike-header { gap: 12px; padding: 16px; }
    .app-icon { flex-basis: 2.75rem; height: 2.75rem; font-size: 1.45rem; }
    .st-key-forecast-mode [role="radiogroup"] label { padding-inline: .28rem; }
    .st-key-forecast-mode [role="radiogroup"] label > div { column-gap: .35rem; }
}
</style>
"""


def apply_weather_palette(weather):
    palette = " ".join(f"--{name}: {value};" for name, value in WEATHER_PALETTES[weather].items())
    st.html(f'<style>[data-testid="stAppViewContainer"] {{ {palette} }}</style>')


def section_title(title, *, level=2, accent=None):
    modifier = f" section-title--{accent}" if accent else ""
    st.html(f'<h{level} class="section-title{modifier}">{escape(title)}</h{level}>')


def includes_june_to_august(start, end):
    """Check whether an inclusive date range overlaps June through August."""
    return any(
        start <= date(year, 8, 31) and end >= date(year, 6, 1)
        for year in range(start.year, end.year + 1)
    )


def parse_calendar_date(text):
    parts = (text or "").replace("/", " ").replace("-", " ").lower().split()
    if len(parts) != 3:
        return None
    first, month, last = parts
    year, day = (first, last) if len(first) == 4 else (last, first)
    month = str(MONTH_NUMBERS.get(month, month))
    if len(year) != 4 or not all(part.isdecimal() for part in (year, month, day)):
        return None
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def default_forecast_date():
    """Return tomorrow, clamped to the allowed forecast range."""
    tomorrow = date.today() + timedelta(days=1)
    return min(max(tomorrow, ALLOWED_MIN_DATE), ALLOWED_MAX_DATE)


def calendar_date(label, default, *, key):
    """Let users submit a full date by keyboard or select it from the calendar."""
    text_key = f"{key}_text"
    calendar_key = f"{key}_calendar"

    def sync_typed_date():
        selected = parse_calendar_date(st.session_state[text_key])
        valid = selected is not None and ALLOWED_MIN_DATE <= selected <= ALLOWED_MAX_DATE
        st.session_state[calendar_key] = selected if valid else None
        if valid:
            st.session_state[text_key] = selected.strftime(DATE_FORMAT)

    def sync_calendar_date():
        selected = st.session_state[calendar_key]
        st.session_state[text_key] = selected.strftime(DATE_FORMAT) if selected is not None else ""

    input_col, calendar_col = st.columns([4, 2], vertical_alignment="bottom")
    text = input_col.text_input(
        label,
        value=None if text_key in st.session_state else default.strftime(DATE_FORMAT),
        key=text_key,
        placeholder=default.strftime(DATE_FORMAT),
        help="Enter any date from 2011 to 2027. Dates through 2012 use the legacy model "
        "as a historical scenario; later dates use Future models. Examples: 12 Dec 2026, "
        "12/12/2026, 12 12 2026, or 2026-12-12. Press Enter to apply it, or use the calendar icon.",
        on_change=sync_typed_date,
    )
    # With an existing key, "today" tells Streamlit to use the stored date as its default.
    calendar_col.date_input(
        f"Calendar for {label.lower()}",
        "today" if calendar_key in st.session_state else default,
        ALLOWED_MIN_DATE,
        ALLOWED_MAX_DATE,
        key=calendar_key,
        format="DD/MM/YYYY",
        label_visibility="collapsed",
        on_change=sync_calendar_date,
    )
    selected = parse_calendar_date(text)
    if text and selected is None:
        st.error(f"{label}: enter a valid date using day–month–year or YYYY-MM-DD.")
    elif selected is not None and not ALLOWED_MIN_DATE <= selected <= ALLOWED_MAX_DATE:
        st.error(
            f"{label}: date must be between {ALLOWED_MIN_DATE:{DATE_FORMAT}} "
            f"and {ALLOWED_MAX_DATE:{DATE_FORMAT}}."
        )
        return None
    return selected


def prediction_overview(forecasts, day, hour):
    rows = []
    for model in MODEL_FILES:
        value = (
            f'<strong>{forecasts[model][hour]:,.0f}</strong> <span class="prediction-unit">rentals/hour</span>'
            if model in forecasts else "Unavailable"
        )
        rows.append(
            f'<div style="--model-color:{MODEL_COLORS[model]}">'
            f'<dt>{MODEL_LABELS[model]}</dt><dd>{value}</dd></div>'
        )
    st.html(
        f'<section class="prediction-overview" aria-labelledby="forecast-overview-title">'
        f'<h3 id="forecast-overview-title">Forecasts for {day:{DATE_FORMAT}} · {hour:02d}:00</h3>'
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
            f"| {MODEL_LABELS[model_name]} | {stats['selected']:,.0f} | {stats['peak_hour']:02d}:00 | "
            f"{stats['peak']:,.0f} | {stats['total']:,.0f} |"
        )
    with st.container(key="model-comparison"):
        st.markdown("\n".join([
            "| Model | Selected hour (rentals/hour) | Forecast peak time | "
            "Forecast peak (rentals/hour) | 24-hour total (rentals) |",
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


def decision_tree_notes(*, future_model=False):
    """Show top encoded predictors for the active Decision Tree artifact."""
    section_title(
        "What drives the Future Decision Tree" if future_model
        else "What drives the Decision Tree",
        level=3,
        accent="decision-tree",
    )
    try:
        if future_model:
            artifact = load_future_dt(MODEL_DIR)
            pipeline = artifact["pipeline"]
            names = list(pipeline[:-1].get_feature_names_out())
            importances = list(pipeline.named_steps["model"].feature_importances_)
        else:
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
    model_description = (
        "Future DT feature pipeline" if future_model
        else "frozen Decision Tree bundle"
    )
    st.caption(
        "Tree split importance: how much each encoded feature is used when the tree splits. "
        "It is not a causal effect, and one-hot categories are shown separately. "
        f"Top 8 of {len(names)} encoded features from the {model_description}."
    )


def knn_notes(*, future_model=False):
    """Describe the fitted nearest neighbour pipeline."""
    if future_model:
        section_title("Future KNN configuration", level=3, accent="knn")
        try:
            metadata = load_future_knn(MODEL_DIR)["metadata"]["deployment"]
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            st.caption(f"Future KNN configuration is unavailable: {exc}")
            return
        params = metadata["hyperparameters"]
        settings = {
            "Feature set": metadata["feature_set"],
            "Features": ", ".join(metadata["features"]),
            "Week encoding": metadata["week_encoding"],
            "Neighbours": params["n_neighbors"],
            "Weighting": params["weights"],
            "Distance metric": params["metric"],
            "Training rows": metadata["training_rows"],
        }
        st.dataframe(
            pd.DataFrame(
                [{"Setting": key, "Value": value} for key, value in settings.items()]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "KNN has no native feature importance. The year-holdout metrics are historical "
            "evaluation results, not a measured accuracy for this future scenario."
        )
        return

    section_title(f"{KNN_LABEL} configuration", level=3, accent="knn")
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
        "This is the tuned configuration used for the forecasts."
    )


def weather_sensitivity_controls(day, *, days, mode):
    unavailable = day is None or not 1 <= days <= SENSITIVITY_MAX_DAYS
    enabled = st.toggle("Show weather sensitivity range", disabled=unavailable, key="weather_sensitivity")
    if days > SENSITIVITY_MAX_DAYS:
        st.caption(f"Weather sensitivity is available for up to {SENSITIVITY_MAX_DAYS} days.")
    with st.expander("Where do the weather defaults come from?"):
        st.write(
            "The defaults come from observed 2011–2012 Capital Bikeshare weather in "
            f"`hour.csv`, the same source dataset used to train Decision Tree and {KNN_LABEL}. "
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

    season, months = (
        ("Winter", "December–February"),
        ("Spring", "March–May"),
        ("Summer", "June–August"),
        ("Autumn", "September–November"),
    )[(day.month % 12) // 3]
    defaults = SENSITIVITY_SEASON_DEFAULTS[season]
    date_label = "start date" if mode == "Date range" else "selected date"
    st.caption(
        f"Defaults come from historical {months} weather variation, based on the {date_label}. "
        "The selected weather situation stays fixed."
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
            label = MODEL_LABELS[model_name]
            if scenario_name != "Base":
                label = f"{label} · {scenario_name}"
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
        with st.spinner(
            "Estimating demand across weather scenarios…"
            if len(settings) > 1
            else "Estimating demand for the selected date range…"
        ):
            forecasts, errors, scenarios = score_weather_scenarios(predict, settings, weather)
        st.session_state[key] = (inputs, forecasts, errors, scenarios)
        if forecasts:
            st.html(
                """
                <style>
                @media (prefers-reduced-motion: no-preference) {
                    [data-testid="stAppViewContainer"] {
                        --forecast-entrance: forecast-reveal 300ms ease-out backwards;
                    }
                }
                </style>
                """
            )
        return forecasts, errors, scenarios

    last = st.session_state.get(key)
    if last is not None:
        last_inputs, forecasts, errors, *scenario_results = last
        if inputs == last_inputs:
            return forecasts, errors, scenario_results[0] if scenario_results else {}
        st.caption(f"Inputs changed. Click {button} to update.")
    return {}, {}, {}


def scenario_features(day, *, hour, season, holiday, workingday, weathersit,
                      temp_c, humidity_pct, wind_kmh):
    """Convert a future scenario date into the legacy model's predictors.

    Future dates reuse the last training year so the models apply the learned
    seasonal and hourly patterns instead of treating 2026+ as an unseen year.
    """
    if not ALLOWED_MIN_DATE <= day <= ALLOWED_MAX_DATE:
        raise ValueError(
            f"Date must be between {ALLOWED_MIN_DATE} and {ALLOWED_MAX_DATE}."
        )
    if hour not in range(24) or weathersit not in WEATHER:
        raise ValueError("Select a valid hour and weather situation.")
    if season != season_for_date(day):
        raise ValueError("Season does not match the selected date.")
    if holiday not in (0, 1) or workingday != is_working_day(day, holiday):
        raise ValueError("Working day must match the selected date and holiday flag.")
    if not TEMP_MIN_C <= temp_c <= TEMP_MAX_C:
        raise ValueError(f"Temperature must be between {TEMP_MIN_C:g} and {TEMP_MAX_C:g} °C.")
    if not 0 <= humidity_pct <= 100:
        raise ValueError("Humidity must be between 0 and 100%.")
    if not 0 <= wind_kmh <= WIND_MAX_KMH:
        raise ValueError(f"Wind speed must be between 0 and {WIND_MAX_KMH:g} km/h.")

    return {
        "season": int(season),
        "mnth": day.month,
        "hr": int(hour),
        "weekday": (day.weekday() + 1) % 7,
        "weathersit": int(weathersit),
        # 2011 is 0, 2012 is 1; future dates reuse 2012 (the last training year).
        "yr": min(day.year - MIN_DATE.year, 1),
        "holiday": int(holiday),
        "workingday": int(workingday),
        "temp": (temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C),
        "hum": humidity_pct / 100.0,
        "windspeed": wind_kmh / WIND_MAX_KMH,
    }


def scenario_daily(artifact, day, *, holiday, weathersit, temp_c, humidity_pct, wind_kmh):
    """Predict all 24 hours for a historical or future scenario date."""
    season = season_for_date(day)
    workingday = is_working_day(day, holiday)
    results = []
    for hour in range(24):
        features = scenario_features(
            day,
            hour=hour,
            season=season,
            holiday=holiday,
            workingday=workingday,
            weathersit=weathersit,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            wind_kmh=wind_kmh,
        )
        results.append({
            "Date": day,
            "Hour": hour,
            "Predicted Demand": predict_one(artifact, features),
        })
    return pd.DataFrame(results)


def scenario_period(artifact, start_date, end_date, *, weathersit, temp_c,
                    humidity_pct, wind_kmh, holidays=None):
    """Predict every hour in a range that may include future dates."""
    if start_date > end_date:
        raise ValueError("Invalid date range.")
    if not ALLOWED_MIN_DATE <= start_date <= end_date <= ALLOWED_MAX_DATE:
        raise ValueError(
            f"Dates must be between {ALLOWED_MIN_DATE} and {ALLOWED_MAX_DATE}."
        )

    holidays = set(holidays or [])
    results = []
    for current_date in pd.date_range(start_date, end_date):
        day = current_date.date()
        results.append(
            scenario_daily(
                artifact,
                day,
                holiday=day in holidays,
                weathersit=weathersit,
                temp_c=temp_c,
                humidity_pct=humidity_pct,
                wind_kmh=wind_kmh,
            )
        )
    return pd.concat(results, ignore_index=True)


def hourly_forecasts(day, *, holiday, weathersit, temp_c, humidity_pct, wind_kmh):
    """Use legacy models through 2012 and Future models for later dates."""
    forecasts, errors = {}, {}
    for model_name in MODEL_FILES:
        try:
            if day > MAX_DATE:
                if model_name == DECISION_TREE:
                    artifact = load_future_dt(MODEL_DIR)
                    predict_future_daily = predict_future_dt_daily
                else:
                    artifact = load_future_knn(MODEL_DIR)
                    predict_future_daily = predict_future_knn_daily
                daily = predict_future_daily(
                    artifact,
                    day,
                    holiday=holiday,
                    weathersit=weathersit,
                    temp_c=temp_c,
                    humidity_pct=humidity_pct,
                    wind_kmh=wind_kmh,
                )
            else:
                artifact = load_model(model_name, MODEL_DIR)
                if day <= MAX_DATE:
                    daily = predict_daily(
                        artifact,
                        day,
                        holiday=holiday,
                        weathersit=weathersit,
                        temp_c=temp_c,
                        humidity_pct=humidity_pct,
                        wind_kmh=wind_kmh,
                    )
                else:
                    daily = scenario_daily(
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
                f"{KNN_LABEL} requires src/knn_features.py from Task 4.2 Part B."
                if exc.name == "src.knn_features"
                else f"Missing model dependency: {exc.name}."
            )
        except (OSError, ValueError, AttributeError) as exc:
            errors[model_name] = str(exc)
    return forecasts, errors


def period_forecasts(start_date, end_date, *, holidays, weathersit, temp_c, humidity_pct, wind_kmh):
    """Route historical, future, and mixed ranges to the matching model versions."""
    period_hourly, errors = {}, {}
    for model_name in MODEL_FILES:
        try:
            if end_date > MAX_DATE:
                if model_name == DECISION_TREE:
                    artifact = load_future_dt(MODEL_DIR)
                    predict_future_period = predict_future_dt_period
                else:
                    artifact = load_future_knn(MODEL_DIR)
                    predict_future_period = predict_future_knn_period
                if start_date > MAX_DATE:
                    period_hourly[model_name] = predict_future_period(
                        artifact,
                        start_date,
                        end_date,
                        weathersit=weathersit,
                        temp_c=temp_c,
                        humidity_pct=humidity_pct,
                        wind_kmh=wind_kmh,
                        holidays=holidays,
                    )
                else:
                    historical_days = pd.date_range(
                        start_date, min(end_date, MAX_DATE)
                    )
                    future_start = MAX_DATE + timedelta(days=1)
                    frames = []
                    legacy_artifact = load_model(model_name, MODEL_DIR)
                    for current in historical_days:
                        historical_day = current.date()
                        frames.append(
                            predict_daily(
                                legacy_artifact,
                                historical_day,
                                holiday=historical_day in set(holidays or ()),
                                weathersit=weathersit,
                                temp_c=temp_c,
                                humidity_pct=humidity_pct,
                                wind_kmh=wind_kmh,
                            )
                        )
                    if future_start <= end_date:
                        frames.append(
                            predict_future_period(
                                artifact,
                                future_start,
                                end_date,
                                weathersit=weathersit,
                                temp_c=temp_c,
                                humidity_pct=humidity_pct,
                                wind_kmh=wind_kmh,
                                holidays=holidays,
                            )
                        )
                    period_hourly[model_name] = pd.concat(frames, ignore_index=True)
            else:
                artifact = load_model(model_name, MODEL_DIR)
                if end_date <= MAX_DATE:
                    period_hourly[model_name] = predict_period(
                        artifact,
                        start_date,
                        end_date,
                        weathersit=weathersit,
                        temp_c=temp_c,
                        humidity_pct=humidity_pct,
                        wind_kmh=wind_kmh,
                        holidays=holidays,
                    )
                else:
                    period_hourly[model_name] = scenario_period(
                        artifact,
                        start_date,
                        end_date,
                        weathersit=weathersit,
                        temp_c=temp_c,
                        humidity_pct=humidity_pct,
                        wind_kmh=wind_kmh,
                        holidays=holidays,
                    )
        except ModuleNotFoundError as exc:
            errors[model_name] = (
                f"{KNN_LABEL} requires src/knn_features.py from Task 4.2 Part B."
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
    section_title("Daily demand forecast", level=3)
    st.caption(
        "Each day is 24 system-wide hourly predictions with the same weather inputs, "
        "summed to a daily total. The weather is a fixed assumption, not a daily forecast."
    )
    columns = [
        daily.rename(columns={"Daily total": MODEL_LABELS[model_name]}).set_index("Date")
        for model_name, daily in daily_totals.items()
    ]
    table = pd.concat(columns, axis=1).sort_index()
    st.dataframe(
        table.round().astype("int64").reset_index(),
        column_config={
            "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
            **{model: st.column_config.NumberColumn(format="localized") for model in table},
        },
        hide_index=True,
        width="stretch",
    )
    with st.container(key="period-totals"):
        metric_cols = st.columns(len(daily_totals))
        for metric_col, (model_name, daily) in zip(metric_cols, daily_totals.items()):
            metric_col.metric(
                f"{MODEL_LABELS[model_name]} · period total",
                f"{daily['Daily total'].sum():,.0f} rentals",
            )
    if scenarios:
        range_parts = []
        for model_name, results in scenarios.items():
            totals = [hourly["Predicted Demand"].sum() for hourly in results.values()]
            range_parts.append(
                f"**{MODEL_LABELS[model_name]}:** {min(totals):,.0f}–{max(totals):,.0f} rentals"
            )
        st.caption(
            "Weather sensitivity across the three scenarios: " + " · ".join(range_parts)
            + ". These are illustrative ranges, not probability intervals."
        )
    st.caption(
        "Period totals are the sum of every hourly prediction in the selected range. "
        "Working-day status uses each date's weekday; recorded public holidays are applied "
        "for 2011–2012 dates, while future public holidays are unknown."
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


def fleet_availability_check(fleet_series, *, needed_label="Bikes needed"):
    with st.container(border=True):
        section_title("Fleet availability check (optional)", level=4)
        if not st.toggle("Compare with available bikes", key="compare_fleet_availability"):
            return
        available = st.number_input(
            "Available bikes across the system",
            min_value=0,
            step=1,
            value=None,
            placeholder="Enter a bike count",
            key="available_bikes",
        )
        st.caption(
            "This is a user-entered availability assumption, not recorded inventory. The same number "
            "is used for every selected date. The comparison follows the selected estimation method: "
            "whole-day fleet for Daily turnover, peak-hour fleet for Peak-hour."
        )
        if available is None:
            return

        comparison = (
            fleet_series.rename(columns={"Bikes needed": needed_label})
            .sort_values("Date", kind="stable")
            .assign(**{"Available bikes": available})
        )
        gap = comparison[needed_label] - available
        comparison["Estimated shortfall"] = gap.clip(lower=0)
        comparison["Estimated surplus"] = (-gap).clip(lower=0)
        st.dataframe(
            comparison.reset_index(drop=True),
            column_config={
                "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                **{
                    name: st.column_config.NumberColumn(format="localized")
                    for name in (needed_label, "Available bikes", "Estimated shortfall", "Estimated surplus")
                },
            },
            hide_index=True,
            width="stretch",
        )


def fleet_preparation(period_hourly, *, scenarios=None):
    """Turn the period demand forecasts into a rough daily bicycle estimate."""
    section_title("Fleet preparation (illustrative estimate)", level=3)
    st.caption(
        "Translate the demand forecasts into a rough number of bicycles to prepare for each day. "
        "This is a planning illustration, not a model output. **Daily turnover** estimates the fleet "
        "needed across the whole day (bikes are reused); **Peak-hour** estimates the fleet needed at "
        "the busiest hour. Each weather scenario is fixed across the selected dates."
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
        st.caption(
            f"Uses the entire day's forecast. Each bike is assumed to handle {rides_per_bike:g} rentals "
            f"that day: daily rentals ÷ {rides_per_bike:g} × (1 + {buffer_pct}% buffer), rounded up. "
            "This is a whole-day fleet estimate, not the number of bikes needed at the same moment."
        )
        st.markdown(
            "**Example with default settings:** 7,000 rentals ÷ 5 rentals per bike "
            "× 1.15 (15% buffer) = **1,610 bikes**."
        )
    else:
        ride_minutes = control_cols[0].slider(
            "Average ride duration (minutes)", 10, 120, 30, 5,
        )
        utilization = control_cols[1].slider(
            "Target bike utilization (%)", 40, 100, 70, 5,
            help="The share of the prepared fleet that can be in use at once during the peak hour.",
        )
        buffer_pct = control_cols[2].slider("Safety buffer (%)", 0, 50, 15, 5)
        st.caption(
            f"Uses each day's highest hourly forecast. With {ride_minutes}-minute rides and "
            f"{utilization}% of bikes in use at once: peak rentals/hour × {ride_minutes} ÷ 60 ÷ "
            f"{utilization}% × (1 + {buffer_pct}% buffer), rounded up. "
            "This is the fleet needed at the busiest hour, not the whole-day fleet."
        )
        st.markdown(
            "**Example with default settings:** 700 rentals/hour × 30/60 hours ≈ 350 bikes in use. "
            "350 ÷ 0.70 (target utilization) × 1.15 (15% buffer) = **575 bikes**."
        )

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
        row = {"Date": day.strftime(DATE_FORMAT)}
        for model_name, daily in daily_by_model.items():
            label = MODEL_LABELS[model_name]
            match = daily.loc[day]
            row[f"{label} daily rentals"] = f"{match['Daily total']:,.0f}"
            row[f"{label} peak"] = (
                f"{int(match['Peak hour']):02d}:00 · {match['Peak demand']:,.0f}"
            )
            needed = f"{match['Bikes needed']:,.0f}"
            if model_name in fleet_ranges:
                bounds = fleet_ranges[model_name].loc[day]
                needed += f" ({bounds['Low']:,.0f}–{bounds['High']:,.0f})"
            row[f"{label} bikes needed"] = needed
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    fleet_series = pd.concat(
        [
            daily.reset_index().assign(Model=MODEL_LABELS[model_name])[["Date", "Model", "Bikes needed"]]
            for model_name, daily in daily_by_model.items()
        ],
        ignore_index=True,
    )
    fleet_series["Date"] = pd.to_datetime(fleet_series["Date"])
    zoom = st.checkbox("Zoom in on day-to-day differences", key="fleet_axis_zoom")
    if zoom:
        st.caption("Zoomed view: the vertical axis may start above zero. Fleet estimates are unchanged.")
    y_scale = alt.Scale(zero=not zoom)
    x = alt.X(
        "Date:T",
        title="Date",
        axis=alt.Axis(
            format=DATE_FORMAT,
            tickCount=alt.TimeIntervalStep(interval="day", step=ceil(len(dates) / 8)),
            labelOverlap="greedy",
        ),
    )
    color = alt.Color(
        "Model:N",
        scale=alt.Scale(
            domain=[MODEL_LABELS[name] for name in daily_by_model],
            range=[MODEL_COLORS[name] for name in daily_by_model],
        ),
        legend=alt.Legend(title=None, orient="top", labelFontSize=15, labelLimit=280, symbolOpacity=1, symbolSize=100),
    )
    chart = (
        alt.Chart(fleet_series)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=x,
            y=alt.Y(
                "Bikes needed:Q",
                title="Bikes needed",
                scale=y_scale,
            ),
            color=color,
            tooltip=[
                alt.Tooltip("Date:T", format=DATE_FORMAT, title="Date"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Bikes needed:Q", format=",.0f", title="Bikes needed"),
            ],
        )
    )
    if fleet_ranges:
        band_frame = pd.concat(
            [bounds.reset_index().assign(Model=MODEL_LABELS[name]) for name, bounds in fleet_ranges.items()],
            ignore_index=True,
        )
        band_frame["Date"] = pd.to_datetime(band_frame["Date"])
        band = alt.Chart(band_frame)
        band = band.mark_rule(strokeWidth=5, opacity=0.4) if len(dates) == 1 else band.mark_area(opacity=0.16)
        chart = band.encode(
            x=x, y=alt.Y("Low:Q", title="Bikes needed", scale=y_scale), y2="High:Q", color=color,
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
            f"{MODEL_LABELS[model_name]} · highest day ({peak_date:{DATE_FORMAT}})",
            f"{daily.at[peak_date, 'Bikes needed']:,.0f} bikes",
        )
        if model_name in fleet_ranges:
            bounds = fleet_ranges[model_name].loc[peak_date]
            metric_col.caption(f"Range on this date: {bounds['Low']:,.0f}–{bounds['High']:,.0f} bikes")

    st.caption(
        "The estimate ignores station-level distribution, maintenance and rebalancing. "
        "Real bike inventory is not in hour.csv; the optional check below compares the estimate "
        "with a bike count you enter. K-Means is historical context only and is not used in this calculation."
    )
    needed_label = (
        "Bikes needed (whole day)" if method == "Daily turnover"
        else "Bikes needed (peak hour)"
    )
    fleet_availability_check(fleet_series, needed_label=needed_label)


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
    title_accent=None,
    show_peak_summary=True,
    scenario_series=None,
):
    if title:
        section_title(title, level=3, accent=title_accent)
    show_scenarios = bool(scenario_series)
    if show_scenarios:
        st.markdown(
            "**Solid line:** base forecast. **Dashed weather scenarios:** vary temperature, "
            "humidity and wind while keeping the selected weather situation fixed."
        )
    else:
        st.markdown(
            "All 24 hours use the same temperature, humidity, wind and weather situation you entered."
        )
    forecast_series = (
        pd.DataFrame(forecasts)
        .rename(columns=MODEL_LABELS)
        .rename_axis("Hour")
        .reset_index()
        .melt(id_vars="Hour", var_name="Series", value_name="Rentals")
    )
    forecast_series["Time"] = forecast_series["Hour"].map("{:02d}:00".format)
    peaks = forecast_series.loc[forecast_series.groupby("Series", sort=False)["Rentals"].idxmax()]
    line_series = forecast_series
    colors = {MODEL_LABELS[name]: MODEL_COLORS[name] for name in forecasts}
    dashes = {MODEL_LABELS.get(name, name): dash for name, dash in SERIES_DASHES.items()}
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
        dashes.update({MODEL_LABELS[name]: [1, 0] for name in forecasts})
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
        y=alt.Y("Rentals:Q", title="Rentals/hour", scale=alt.Scale(zero=True)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=list(colors), range=list(colors.values())),
            legend=alt.Legend(title=None, orient="top", labelFontSize=15, labelLimit=280, symbolOpacity=1, symbolSize=100),
        ),
        tooltip=["Series:N", "Time:N", alt.Tooltip("Rentals:Q", format=",.0f", title="Rentals/hour")],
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
            .encode(x=axis, y=alt.Y("Low:Q", title="Rentals/hour"), y2="High:Q")
        )
    chart = background + selected + lines + peak_points
    st.altair_chart(
        chart.properties(height=height, background="transparent").configure_view(stroke=None),
        width="stretch",
    )
    st.markdown(
        f"Vertical guide: selected hour ({selected_hour:02d}:00). "
        "Diamonds: base forecast peak (earliest hour if tied)."
    )
    if show_scenarios:
        st.markdown(
            f"Shaded band = min–max across {len(scenario_series)} weather scenarios. "
            "Illustrative, not a probability interval."
        )
    if show_peak_summary:
        st.write(
            " · ".join(
                f"**{row.Series} forecast peak:** {row.Time} ({row.Rentals:,.0f} rentals/hour)"
                for row in peaks.itertuples(index=False)
            )
        )


def historical_comparison(estimates, hour, workingday, history):
    st.subheader("Forecast vs. 2011–2012 observed average")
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
    st.metric(f"Historical average · {hour:02d}:00 on {day_type}s", f"{mean_rentals:,.0f} rentals/hour")
    st.caption(
        f"Average of {observations:,} matching hours in the 2011–2012 training period. Each individual hour is "
        f"a whole number of rentals; the average is {mean_rentals:,.1f} rentals/hour before rounding. "
        "Percentages below use the unrounded average. Matches the hour and day type across all "
        "recorded weather conditions."
    )
    comparison = [
        f"| {MODEL_LABELS[model]} | {estimate:,.0f} | {100 * (estimate / mean_rentals - 1):+.1f}% |"
        for model, estimate in estimates.items()
    ]
    st.markdown("\n".join([
        "| Series | Rentals/hour (average) | Vs. historical average |",
        "|---|---:|---:|",
        f"| **{HISTORICAL_AVERAGE} (observed)** | **{mean_rentals:,.0f}** | Reference |",
        *comparison,
    ]))
    st.caption(
        "Vs. historical average = (model estimate ÷ historical average − 1) × 100%. "
        "Positive means the model is above the observed average; it is not an accuracy score."
    )


def selected_weather(day, hour, *, weather_option, temp, humidity, wind):
    selected_time = f"{day:{DATE_FORMAT}} · {hour:02d}:00" if day else "Date not selected"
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
        st.metric("Model gap", f"{gap:,.0f} rentals/hour")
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
    outlook_col, weather_col = st.columns([3.65, 1.05])
    with outlook_col, st.container(border=True, key="outlook-panel"):
        if forecasts:
            hourly_outlook(forecasts, hour, history, height=chart_height)
        else:
            st.subheader("Hourly demand outlook")
            st.html(
                '<div class="outlook-placeholder">Click Predict Rental Demand to compare '
                'the two models across the selected day.</div>'
            )
    with weather_col:
        selected_weather(
            day, hour, weather_option=weather_option, temp=temp, humidity=humidity, wind=wind,
        )
    if forecasts:
        with st.container(border=True, key="history-panel"):
            historical_comparison(estimates, hour, workingday, history)


def overall_summary(
    forecasts, day, hour, workingday, *, weather_option, temp, humidity, wind,
    scenarios=None, cluster_hour_reference=None, future_dt=False,
):
    """Overall tab: both models, combined chart, model gap, history and sensitivity."""
    prediction_overview(forecasts, day, hour)
    forecast_gap({name: values[hour] for name, values in forecasts.items()}, hour)
    if future_dt:
        dt_metrics = future_holdout_metrics(DECISION_TREE)
        knn_metrics = future_holdout_metrics(IMPROVED_KNN)
        st.caption(
            "**2011→2012 year holdout (historical evaluation):** "
            f"Future DT RMSE {dt_metrics['RMSE']:.2f} · MAE {dt_metrics['MAE']:.2f} "
            f"· R² {dt_metrics['R2']:.4f}; Future KNN RMSE {knn_metrics['RMSE']:.2f} "
            f"· MAE {knn_metrics['MAE']:.2f} · R² {knn_metrics['R2']:.4f}. "
            "These results do not measure accuracy on future dates."
        )
    else:
        st.caption(
            f"**Test-set MAE (same {TEST_HOURS:,} historical hours):** "
            f"Decision Tree {TEST_MAE[DECISION_TREE]:.2f} · "
            f"{KNN_LABEL} {TEST_MAE[IMPROVED_KNN]:.2f} (exploratory), in rentals/hour. "
            "This summarizes average error on the 2012 holdout, not expected error for this "
            "scenario or a guarantee of future accuracy."
        )
    if cluster_hour_reference:
        st.markdown(f"**K-Means historical reference:** {cluster_hour_reference}")
        st.caption("Observed across dates and weather conditions in the matched group; not a forecast.")
    comparison_table(forecasts, hour)
    if scenarios:
        sensitivity_rows = []
        for model_name, results in scenarios.items():
            totals = [sum(values) for values in results.values()]
            sensitivity_rows.append({
                "Model": MODEL_LABELS[model_name],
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
    accent = "decision-tree" if model_name == DECISION_TREE else "knn"
    future_model = day > MAX_DATE
    future_dt = future_model and model_name == DECISION_TREE
    future_knn = future_model and model_name == IMPROVED_KNN
    title = (
        "Future Decision Tree" if future_dt
        else "Future KNN" if future_knn
        else MODEL_LABELS[model_name]
    )
    section_title(f"{title} · {day:{DATE_FORMAT}}", level=3, accent=accent)
    metric_cols = st.columns(4)
    metric_cols[0].metric(
        f"Selected hour · {hour:02d}:00",
        f"{stats['selected']:,.0f} rentals/hour",
    )
    metric_cols[1].metric("Forecast peak time", f"{stats['peak_hour']:02d}:00")
    metric_cols[2].metric("Forecast peak", f"{stats['peak']:,.0f} rentals/hour")
    metric_cols[3].metric("24-hour total", f"{stats['total']:,.0f} rentals")
    if future_model:
        metrics = future_holdout_metrics(model_name)
        st.markdown(
            "**Historical year-holdout performance (2011 → 2012):** "
            f"RMSE {metrics['RMSE']:.2f} · MAE {metrics['MAE']:.2f} "
            f"· R² {metrics['R2']:.4f}. "
            "This is not a measured accuracy for the selected future date."
        )
    elif model_name == DECISION_TREE:
        st.markdown(f"**Test performance:** RMSE 87.02 · MAE {TEST_MAE[DECISION_TREE]:.2f} · R² 0.844.")
    else:
        st.markdown(
            f"**Test performance (exploratory):** RMSE 82.91 · MAE {TEST_MAE[IMPROVED_KNN]:.2f} · R² 0.8585."
        )
    if scenario_series:
        totals = [sum(scenario_values) for scenario_values in scenario_series.values()]
        selected = [scenario_values[hour] for scenario_values in scenario_series.values()]
        st.markdown(
            f"**Weather sensitivity across {len(scenario_series)} scenarios:** "
            f"selected hour {min(selected):,.0f}–{max(selected):,.0f} rentals/hour · "
            f"24-hour total {min(totals):,.0f}–{max(totals):,.0f} rentals.  \n"
            "Illustrative, not a probability interval."
        )
    history = historical_day_profile(workingday)
    hourly_outlook(
        {model_name: values},
        hour,
        history,
        height=500,
        title="24-hour demand forecast",
        title_accent=accent,
        show_peak_summary=False,
        scenario_series=scenario_series,
    )
    st.divider()
    if model_name == DECISION_TREE:
        decision_tree_notes(future_model=future_dt)
    else:
        knn_notes(future_model=future_knn)


def rank_historical_groups(features):
    """Return group numbers and distances in nearest-first order."""
    preprocessor = joblib.load(MODEL_DIR / KMEANS_PREPROCESSOR_FILE)
    model = joblib.load(MODEL_DIR / KMEANS_MODEL_FILE)

    raw_names = list(preprocessor.feature_names_in_)
    transformed_names = list(preprocessor.get_feature_names_out())
    if (
        len(raw_names) != len(FEATURES)
        or set(raw_names) != set(FEATURES)
        or len(transformed_names) != 52
        or not isinstance(model, KMeans)
        or model.n_clusters != len(KMEANS_MEDIANS)
        or model.n_features_in_ != len(transformed_names)
        or list(getattr(model, "feature_names_in_", ())) != transformed_names
    ):
        raise ValueError("Use the matching Task 2 preprocessor and three-cluster Task 4.3 model.")

    raw = pd.DataFrame([features], columns=raw_names)
    prepared = pd.DataFrame(preprocessor.transform(raw), columns=transformed_names)
    distances = model.transform(prepared)[0]
    # In a tie, keep the lower group number first, as in KMeans.predict().
    return sorted(enumerate(distances.tolist(), start=1), key=lambda pair: pair[1])


def kmeans_hourly_stat(group, hour):
    """Return the group's historical median and observation count at one hour."""
    try:
        reference = pd.read_csv(KMEANS_HOURLY_REFERENCE)
        row = reference.loc[
            reference["group"].eq(group) & reference["hr"].eq(hour),
            ["median_rentals", "observations"],
        ].iloc[0]
        return float(row["median_rentals"]), int(row["observations"])
    except (OSError, ValueError, KeyError, IndexError):
        return None


def kmeans_hour_reference_text(day, hour, *, holiday, weather_option, temp, humidity, wind):
    """Describe the current match's same-hour history for the Overall tab."""
    stored = st.session_state.get(KMEANS_MATCH_STATE)
    if not stored:
        return None
    inputs, ranking = stored
    current = (day, hour, holiday, weather_option, temp, humidity, wind)
    if not ranking or inputs != current:
        return None
    group = ranking[0][0]
    stat = kmeans_hourly_stat(group, hour)
    if stat is None:
        return None
    median, observations = stat
    median_text = f"{median:,.1f}".removesuffix(".0")
    return (
        f"Group {group} · {hour:02d}:00 median **{median_text} rentals/hour** "
        f"across {observations:,} historical observations."
    )


def kmeans_scenario_match(day, hour, *, holiday, weather_option, temp, humidity, wind, ready):
    with st.container(border=True):
        section_title("Closest historical cluster", level=4, accent="historical")
        if day is not None:
            st.write(
                f"**{day:{DATE_FORMAT}} · {hour:02d}:00 · {weather_option}**  \n"
                f"{temp:g} °C · Humidity {humidity}% · Wind {wind} km/h · "
                f"Public holiday: {'Yes' if holiday else 'No'}"
            )
        st.caption(
            "Uses the base weather settings. The historical median describes past rentals "
            "in the matched group; it is not a rental forecast."
        )

        missing = [
            filename for filename in (KMEANS_PREPROCESSOR_FILE, KMEANS_MODEL_FILE)
            if not (MODEL_DIR / filename).is_file()
        ]
        inputs = (day, hour, holiday, weather_option, temp, humidity, wind)
        last_inputs, ranking = st.session_state.get(KMEANS_MATCH_STATE, (None, None))
        if not ready or missing or inputs != last_inputs:
            st.session_state.pop(KMEANS_MATCH_STATE, None)
            ranking = None

        submitted = st.button("Find closest cluster", disabled=not ready or bool(missing))
        if missing:
            files = ", ".join(f"`models/{filename}`" for filename in missing)
            st.info(f"Cluster matching is unavailable. Missing {files}.")
        elif not ready:
            st.info("Select a valid date and weather scenario to find a match.")
        elif submitted:
            st.session_state.pop(KMEANS_MATCH_STATE, None)
            ranking = None
            try:
                feature_builder = to_features if day <= MAX_DATE else scenario_features
                features = feature_builder(
                    day,
                    hour=hour,
                    season=season_for_date(day),
                    holiday=holiday,
                    workingday=is_working_day(day, holiday),
                    weathersit=WEATHER_OPTIONS[weather_option][0],
                    temp_c=temp,
                    humidity_pct=humidity,
                    wind_kmh=wind,
                )
                ranking = rank_historical_groups(features)
                st.session_state[KMEANS_MATCH_STATE] = (inputs, ranking)
                st.rerun()
            except (OSError, ValueError, AttributeError, ImportError, EOFError, UnpicklingError, TypeError) as exc:
                st.error(f"Cluster matching is unavailable: {exc}")
        if ranking:
            winner, closest_distance = ranking[0]
            st.markdown("**Historical group ranking**")
            rows = []
            for group, distance in ranking:
                closeness = closest_distance / distance if distance else 1.0
                percentage = f"{closeness * 100:.1f}".removesuffix(".0")
                badge = ' <span class="cluster-ranking-badge">Closest</span>' if group == winner else ""
                rows.append(
                    '<li><div class="cluster-ranking-entry">'
                    f"<span>Group {group}{badge}</span>"
                    '<span class="cluster-ranking-stats">'
                    f"<span>Relative closeness: <strong>{percentage}%</strong></span>"
                    f"<span>Distance: {distance:.3f}</span>"
                    "</span></div></li>"
                )
            st.html(f'<ol class="cluster-ranking">{"".join(rows)}</ol>')
            st.markdown(
                f"Group {winner} historical median: **{KMEANS_MEDIANS[winner]:,} rentals/hour**"
            )
            hourly_stat = kmeans_hourly_stat(winner, hour)
            if hourly_stat:
                median, observations = hourly_stat
                median_text = f"{median:,.1f}".removesuffix(".0")
                st.markdown(
                    f"At {hour:02d}:00: **{median_text} rentals/hour** "
                    f"across {observations:,} historical observations."
                )
                st.caption(
                    "The same-hour median is a historical summary for this group; "
                    "it is not a forecast."
                )
            st.caption(
                "Relative closeness = nearest distance ÷ group distance × 100%. "
                "The closest group is the 100% reference. This is not a probability or a confidence score."
            )


def kmeans_profiles():
    """Show the historical K-Means profiles in either prediction mode."""
    st.caption("Based on 12,165 historical training hours.")
    st.write(
        "K-means grouped past hours with similar calendar and weather conditions. "
        "Rental counts were used only after fitting to describe the groups, so these are "
        "historical observations, not future predictions."
    )
    st.markdown(
        f"""
        | Group | Historical hours | Median rentals/hour | Mean rentals/hour | Most common hour | Working-day share |
        |---|---:|---:|---:|---:|---:|
        | 1 | 4,715 | {KMEANS_MEDIANS[1]} | 106.7 | 06:00 | 69.4% |
        | 2 | 3,880 | {KMEANS_MEDIANS[2]} | 153.7 | 16:00 | 66.4% |
        | 3 | 3,570 | {KMEANS_MEDIANS[3]} | 237.0 | 15:00 | 69.4% |
        """
    )
    st.markdown(
        "- **Group 1** — highest humidity and lowest wind.\n"
        "- **Group 2** — lowest humidity and highest wind.\n"
        "- **Group 3** — highest temperature."
    )

    group_data = pd.DataFrame({
        "Group": ["1", "2", "3"],
        "Median rentals/hour": list(KMEANS_MEDIANS.values()),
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

    with st.container(key="kmeans-detail-tables"):
        silhouette_col, weather_col = st.columns(2)
        with silhouette_col:
            section_title("Silhouette by group", level=4, accent="historical")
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
            section_title("Weather composition (% of hours)", level=4, accent="historical")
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

    section_title("Summer, clear or few-cloud conditions (historical)", level=4, accent="historical")
    st.markdown(
        """
        | Day type | Observed days | Observed hours | Average peak hour |
        |---|---:|---:|---:|
        | Workday | 63 | 1,136 | 17:00 · 531.2 rentals/hour |
        | Regular weekend | 26 | 474 | 13:00 · 369.4 rentals/hour |
        | Public holiday | 2 | 15 | 16:00 · 452.0 rentals/hour |
        """
    )
    st.caption(
        "Only 2 public-holiday dates met this filter, so that row is highly uncertain."
    )


def render_prototype():
    st.html(
        """
        <header class="bike-header">
          <span class="app-icon" aria-hidden="true">🚲</span>
          <div>
            <h1>Bike Sharing Demand Forecasting</h1>
            <p>Capital Bikeshare · Decision Support Prototype</p>
          </div>
        </header>
        """
    )
    st.markdown(
        "Estimate rental demand using patterns learned from 2011–2012. "
        "Historical dates are labeled Historical scenario; dates after 2012 use Future models."
    )
    st.caption(
        "Scenario forecast: the raw calendar date is not a model input. The selected "
        "date is converted into hour, calendar, working-day and weather features; "
        "future dates reuse patterns learned from 2011–2012, and weather is assumed "
        "rather than forecasted. Data: "
        "[UCI Machine Learning Repository — Bike Sharing Dataset]"
        "(https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) "
        "(Capital Bikeshare, Washington, D.C., 2011–2012)."
    )

    with st.container(border=True, key="scenario-panel"):
        mode = st.radio(
            "Choose a forecast mode",
            ("Single day", "Date range"),
            horizontal=True,
            key="forecast-mode",
            help="Date range sums 24 hourly predictions per day across the selected period.",
        )
        st.markdown("**Choose a forecast date → Set assumed weather → Run forecast**")
        calendar_col, weather_col = st.columns(2, gap="large")
        days = 0
        holidays = ()
        holiday_dates = ""
        with calendar_col:
            section_title("Forecast date & time" if mode == "Single day" else "Forecast period")
            if mode == "Single day":
                start_date = end_date = None
                day = calendar_date("Forecast date", default_forecast_date(), key="single_day")
                hour = st.selectbox(
                    "🕗 Hour", range(24), index=8, format_func=lambda h: f"{h:02d}:00",
                )
                is_future = day is not None and day > MAX_DATE
                if is_future:
                    holiday_setting = st.selectbox(
                        "Public holiday assumption",
                        ("Treat as non-holiday", "Treat as public holiday"),
                        help="Future public holidays are not known from the 2011–2012 dataset. "
                        "Choose an assumption for this scenario.",
                    )
                    recorded_holiday = None
                    holiday = holiday_setting == "Treat as public holiday"
                else:
                    holiday_setting = st.selectbox(
                        "Public holiday setting",
                        ("Use recorded status", "Treat as public holiday", "Treat as non-holiday"),
                        help="Recorded status comes from the 2011–2012 hour.csv dataset. "
                        "Override it to compare what-if scenarios on the same date.",
                    )
                    recorded_holiday = day in RECORDED_HOLIDAYS
                    holiday = {
                        "Use recorded status": recorded_holiday,
                        "Treat as public holiday": True,
                        "Treat as non-holiday": False,
                    }[holiday_setting]
                workingday = day is not None and is_working_day(day, holiday)
                if day is not None:
                    days = 1
                    season = season_for_date(day)
                    day_details = [
                        f"Weekday: **{day:%A}**",
                        f"Dataset season: **{SEASONS[season]}**",
                        f"Working day: **{'Yes' if workingday else 'No'}**",
                    ]
                    if is_future:
                        day_details.extend([
                            f"Public holiday assumption: **{'Yes' if holiday else 'No'}**",
                            "Historical holiday record: **Not available for future dates**",
                        ])
                    else:
                        day_details.append(
                            f"Recorded public holiday: **{'Yes' if recorded_holiday else 'No'}**"
                        )
                        if holiday_setting != "Use recorded status":
                            day_details.append(
                                f"Applied to forecast: **{'Yes' if holiday else 'No'}**"
                            )
                    st.markdown("  \n".join(day_details))
            else:
                day = hour = None
                holiday = False
                workingday = None
                default_start = default_forecast_date()
                default_end = min(
                    default_start + timedelta(days=DEFAULT_RANGE_DAYS - 1),
                    ALLOWED_MAX_DATE,
                )
                start_date = calendar_date("Forecast start", default_start, key="range_start")
                end_date = calendar_date("Forecast end", default_end, key="range_end")
                if start_date is not None and end_date is not None:
                    if start_date > end_date:
                        st.error("Forecast end must be on or after the forecast start.")
                    else:
                        days = (end_date - start_date).days + 1
                        st.caption(
                            f"📅 **{days} days** selected · {days * 24:,} hourly predictions"
                        )
                        holidays = tuple(day for day in RECORDED_HOLIDAYS if start_date <= day <= end_date)
                        holiday_dates = ", ".join(day.strftime(DATE_FORMAT) for day in holidays)
                        if end_date <= MAX_DATE:
                            st.caption(
                                f"Recorded public holidays applied: **{holiday_dates}**"
                                if holidays else "No recorded public holidays in this range."
                            )
                        elif holidays:
                            st.caption(
                                f"Recorded public holidays applied for 2011–2012 dates: "
                                f"**{holiday_dates}**. Future public holidays are unknown and "
                                "treated as non-holidays."
                            )
                        else:
                            st.caption(
                                "Future public holidays are unknown; weekdays are treated as "
                                "working days and weekends as non-working days."
                            )

        with weather_col:
            section_title("Weather assumptions")
            weather_option = st.selectbox("🌤️ Weather Situation", list(WEATHER_OPTIONS))
            weather, _ = WEATHER_OPTIONS[weather_option]
            st.caption(
                "Weather options are mapped to the four categories in the training data. "
                "Weather is an assumption for the scenario, not a forecast."
            )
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
                st.warning(
                    "The combined Heavy Rain / Snow category appeared in only 3 training hours "
                    "and no test hours. That gives the models little evidence for this scenario."
                )
            temp = st.slider("🌡️ Temperature (°C)", TEMP_MIN_C, TEMP_MAX_C, 25.0, 1.0)
            humidity_col, wind_col = st.columns(2)
            humidity = humidity_col.slider("💧 Humidity (%)", 0, 100, 60)
            wind = wind_col.slider("🌬️ Wind Speed (km/h)", 0, int(WIND_MAX_KMH), 15)
            st.caption(
                "The initial temperature, humidity and wind values are illustrative; "
                "adjust them to the conditions you want to test."
            )
            sensitivity_date = day if mode == "Single day" else start_date
            spreads = weather_sensitivity_controls(sensitivity_date, days=days, mode=mode)
            settings = weather_scenarios(temp, humidity, wind, spreads)
            if spreads is not None:
                st.caption(" · ".join(
                    f"**{name}:** {t:g} °C, {h:g}% humidity, {w:g} km/h wind"
                    for name, (t, h, w) in settings.items()
                ))

    apply_weather_palette(weather)
    ready = days > 0 and not snow_blocked
    sensitivity_inputs = (spreads,) if spreads is not None else ()
    base_weather = f"{weather_option} · {temp:g} °C · {humidity}% humidity · {wind} km/h wind"

    if mode == "Single day":
        section_title("Demand forecast")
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
            st.caption(
                f"**Base forecast:** {base_weather} · Public holiday applied: {'Yes' if holiday else 'No'}"
            )
            if day > MAX_DATE and DECISION_TREE in forecasts:
                st.info(
                    "Future Decision Tree uses the year-agnostic model trained on 2011–2012 "
                    "without year, month or raw-date inputs. Future KNN uses its selected "
                    "week-of-year pipeline. Neither model has observed future-date accuracy."
                )
            elif day <= MAX_DATE:
                st.info("Historical scenario using the legacy models.")
        elif day is not None and "last_prediction" not in st.session_state:
            st.caption("Predicted hourly rentals: -- rentals/hour")
        for model_name, error in errors.items():
            st.error(f"{model_name}: {error}")

        overall_panel, dt_panel, knn_panel, kmeans_panel = st.tabs(
            ["Overall", DECISION_TREE, KNN_LABEL, "K-Means"]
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
                    future_dt=day > MAX_DATE,
                    cluster_hour_reference=kmeans_hour_reference_text(
                        day, hour, holiday=holiday, weather_option=weather_option,
                        temp=temp, humidity=humidity, wind=wind,
                    ),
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
                    f'the {KNN_LABEL} 24-hour outlook.</div>'
                )
        with kmeans_panel:
            section_title(KMEANS_TITLE, level=3, accent="historical")
            kmeans_scenario_match(
                day, hour, holiday=holiday, weather_option=weather_option,
                temp=temp, humidity=humidity, wind=wind, ready=ready,
            )
            kmeans_profiles()
    else:
        st.session_state.pop(KMEANS_MATCH_STATE, None)
        section_title("Forecast results")
        button = "Estimate Period Demand"
        submitted = st.button(button, type="primary", disabled=not ready)
        inputs = (start_date, end_date, weather, temp, humidity, wind, holidays) + sensitivity_inputs
        period_hourly, errors, scenarios = submitted_forecasts(
            submitted, "last_range_prediction_v2", inputs, ready, button,
            partial(period_forecasts, start_date, end_date, holidays=holidays), settings, weather,
        )

        if period_hourly:
            st.caption(
                f"**Base forecast:** {base_weather} · Public holidays applied: {holiday_dates or 'None'}"
            )
            if end_date > MAX_DATE:
                st.info(
                    "For Decision Tree results, dates through 31 Dec 2012 use the legacy "
                    "historical model; later dates use Future DT. KNN follows the same "
                    "historical/Future routing. No future-date accuracy is available."
                )
            else:
                st.info("Historical scenario using the legacy models.")
            period_outlook(period_hourly, scenarios=scenarios)
            st.divider()
            fleet_preparation(period_hourly, scenarios=scenarios)
        for model_name, error in errors.items():
            st.error(f"{model_name}: {error}")
        st.divider()
        section_title("Historical analysis", accent="historical")
        section_title(KMEANS_TITLE, level=3, accent="historical")
        kmeans_profiles()


def main():
    st.set_page_config(
        page_title="Bike Sharing Demand Forecasting", page_icon="🚲", layout="wide",
    )
    st.html(
        f"""
        <style>
        {WEATHER_COLOR_PROPERTIES}
        [data-testid="stAppViewContainer"] {{
            --overall-color: #91D0FA;
            --decision-tree-color: {MODEL_COLORS[DECISION_TREE]};
            --knn-color: {MODEL_COLORS[IMPROVED_KNN]};
            --kmeans-color: #9BE59B;
        }}
        </style>
        """
    )
    st.html(PAGE_STYLE)
    render_prototype()

    with st.expander("Model Performance"):
        st.caption("Reference scores from Task 4.4 on the same 5,214 historical test hours.")
        st.markdown(
            f"""
            | Model | RMSE (rentals/hour) | MAE (rentals/hour) | R² |
            |---|---:|---:|---:|
            | Baseline (hour × working-day status) | 158.91 | 114.97 | 0.480 |
            | Decision Tree | 87.02 | 57.54 | 0.844 |
            | {KNN_LABEL} (exploratory) | 82.91 | 56.32 | 0.8585 |
            """
        )
        st.caption("Lower RMSE and MAE are better; higher R² is better.")


if __name__ == "__main__":
    main()
