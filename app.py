"""Streamlit prototype for comparing hourly bike rental demand forecasts."""

from datetime import date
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
    WEATHER,
    WIND_MAX_KMH,
    is_working_day,
    load_model,
    predict_one,
    season_for_date,
    to_features,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
HOURLY_REFERENCE = APP_DIR / "data" / "hourly_demand_reference.csv"
WEATHER_ICONS = {1: "🌤️", 2: "☁️", 3: "🌧️", 4: "🌨️"}
MODEL_COLORS = {DECISION_TREE: "#73D4FF", IMPROVED_KNN: "#FFC56D"}
HISTORICAL_AVERAGE = "Historical average"
HISTORICAL_COLOR = "#B9C4D2"
SERIES_DASHES = {DECISION_TREE: [1, 0], IMPROVED_KNN: [8, 4], HISTORICAL_AVERAGE: [2, 4]}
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


def hourly_forecasts(features):
    """Score every hour using the selected date, day type and weather."""
    forecasts, errors = {}, {}
    for model_name in MODEL_FILES:
        try:
            artifact = load_model(model_name, MODEL_DIR)
            forecasts[model_name] = [
                predict_one(artifact, {**features, "hr": hour}) for hour in range(24)
            ]
        except ModuleNotFoundError as exc:
            errors[model_name] = (
                "Improved KNN requires src/knn_features.py from Task 4.2 Part B."
                if exc.name == "src.knn_features"
                else f"Missing model dependency: {exc.name}."
            )
        except (OSError, ValueError, AttributeError) as exc:
            errors[model_name] = str(exc)
    return forecasts, errors


def historical_day_profile(workingday):
    """Read the 24 observed averages for the selected day type."""
    try:
        reference = pd.read_csv(HOURLY_REFERENCE).set_index(["workingday", "hr"])
        return reference.loc[int(workingday), ["mean_rentals", "observations"]]
    except (OSError, ValueError, KeyError):
        return None


def hourly_outlook(forecasts, selected_hour, history):
    st.subheader("Hourly demand outlook")
    st.caption("All 24 hours use the same temperature, humidity, wind and weather situation you entered.")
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
    if history is not None:
        historical_series = (
            history["mean_rentals"].rename("Rentals").rename_axis("Hour")
            .reset_index().assign(Series=HISTORICAL_AVERAGE)
        )
        historical_series["Time"] = historical_series["Hour"].map("{:02d}:00".format)
        line_series = pd.concat([forecast_series, historical_series], ignore_index=True)
        colors[HISTORICAL_AVERAGE] = HISTORICAL_COLOR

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
            scale=alt.Scale(domain=list(colors), range=[SERIES_DASHES[name] for name in colors]),
        )
    )
    chart = areas + selected + lines + peak_points
    st.altair_chart(
        chart.properties(height=275, background="transparent").configure_view(stroke=None),
        width="stretch",
    )
    st.caption(
        f"Vertical guide: selected hour ({selected_hour:02d}:00). "
        "Diamonds: peak forecast for each model (earliest hour if tied)."
    )
    st.write(
        " · ".join(
            f"**{row.Series}:** {row.Time} ({row.Rentals:,.0f} bikes/hour)"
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


def selected_weather(day, hour, *, weather, temp, humidity, wind):
    selected_time = f"{day:%d %b %Y} · {hour:02d}:00" if day else "Date not selected"
    st.html(
        f"""
        <section class="weather-card">
          <h3>Selected weather</h3>
          <div class="weather-temperature">
            <span aria-hidden="true">{WEATHER_ICONS[weather]}</span> {temp:g} °C
          </div>
          <p>{WEATHER[weather]}</p>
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


def demand_insights(forecasts, day, hour, workingday, *, weather, temp, humidity, wind):
    estimates = {model_name: values[hour] for model_name, values in forecasts.items()}
    history = historical_day_profile(workingday) if forecasts else None
    weather_col, outlook_col, summary_col = st.columns([1.05, 2.45, 1.2])
    with weather_col:
        selected_weather(day, hour, weather=weather, temp=temp, humidity=humidity, wind=wind)
    with outlook_col, st.container(border=True, key="outlook-panel"):
        if forecasts:
            hourly_outlook(forecasts, hour, history)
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
        calendar_col, weather_col = st.columns(2, gap="large")
        with calendar_col:
            st.subheader("1. Calendar Information")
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
                season = season_for_date(day)
                st.caption(f"🍂 Season: **{SEASONS[season]}** · set from date")
                st.caption(
                    f"💼 Working Day: **{'Yes' if workingday else 'No'}**. "
                    "Weekdays count as working days unless the holiday box is checked."
                )

        with weather_col:
            st.subheader("2. Weather Information")
            weather = st.selectbox("🌤️ Weather Situation", list(WEATHER), format_func=WEATHER.__getitem__)
            temp = st.slider("🌡️ Temperature (°C)", TEMP_MIN_C, TEMP_MAX_C, 25.0, 1.0)
            humidity_col, wind_col = st.columns(2)
            humidity = humidity_col.slider("💧 Humidity (%)", 0, 100, 60)
            wind = wind_col.slider("🌬️ Wind Speed (km/h)", 0, int(WIND_MAX_KMH), 15)

    apply_weather_palette(weather)
    st.subheader("3. Prediction Result")
    if day is None:
        st.info("Select a date to continue.")
    submitted = st.button("Predict Rental Demand", type="primary", disabled=day is None)
    forecasts, errors = {}, {}
    inputs = (day, hour, holiday, weather, temp, humidity, wind)
    last_prediction = st.session_state.get("last_prediction")
    if submitted:
        try:
            features = to_features(
                day, hour=hour, season=season, holiday=holiday, workingday=workingday,
                weathersit=weather, temp_c=temp, humidity_pct=humidity, wind_kmh=wind,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            forecasts, errors = hourly_forecasts(features)
            if forecasts:
                st.session_state["last_prediction"] = (inputs, forecasts, errors)
    elif last_prediction is not None:
        last_inputs, last_forecasts, last_errors = last_prediction
        if inputs == last_inputs:
            forecasts, errors = last_forecasts, last_errors
        elif day is not None:
            st.caption("Inputs changed. Click Predict Rental Demand to update.")

    if forecasts:
        prediction_overview(forecasts, day, hour)
        st.caption("Use these system-wide hourly estimates as a planning reference for bike availability.")
    elif day is not None and last_prediction is None and not errors:
        st.caption("Predicted hourly rentals: -- bikes/hour")
    for model_name, error in errors.items():
        st.error(f"{model_name}: {error}")
    if weather == 4:
        st.warning("Only 3 training hours had this weather condition. Interpret this estimate with caution.")

    st.subheader("Demand Insights")
    demand_insights(
        forecasts, day, hour, workingday,
        weather=weather, temp=temp, humidity=humidity, wind=wind,
    )


def historical_profiles():
    """Present the two historical clusters interpreted in notebook section 4.3."""
    with st.expander("Historical weather patterns (K-means)"):
        st.caption("Ooi Ern Kee · Task 4.3 · 12,165 historical training hours")
        st.write(
            "K-means grouped past hours with similar weather and calendar conditions. "
            "The group numbers are labels."
        )
        st.markdown(
            "- **Group 1:** More humid, calmer hours. **06:00** appeared most often in this group.\n"
            "- **Group 2:** Less humid, windier hours. **16:00** appeared most often in this group."
        )
        st.caption(
            "The groups overlap. These are the most common times in each group of records; "
            "rental counts were only examined after grouping."
        )


def main():
    st.set_page_config(
        page_title="Bike Rental Demand Prediction", page_icon="🚲", layout="wide",
    )
    st.html(f"<style>{WEATHER_COLOR_PROPERTIES}</style>")
    st.html(PAGE_STYLE)
    render_prototype()
    historical_profiles()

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
