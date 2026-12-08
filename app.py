"""Streamlit prototype for comparing hourly bike rental demand forecasts."""

from datetime import date
from pathlib import Path

import streamlit as st

from src.prediction import (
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

MODEL_DIR = Path(__file__).resolve().parent / "models"


def result_card(value=None, subtitle="Waiting for user input"):
    estimate = "--" if value is None else f"{value:,.0f}"
    st.markdown(
        f'<div class="result-card"><div>Predicted Hourly Bike Rentals</div>'
        f'<div class="estimate">{estimate} <span>bikes/hour</span></div>'
        f'<div class="subtitle">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )
    if value is not None:
        st.caption("Use this system-wide hourly estimate as a planning reference for bike availability.")


def render_prototype():
    st.markdown(
        """
        <style>
        .bike-header {
            background: #81D4FA; border-radius: 12px; padding: 26px 20px;
            text-align: center; color: #0B1220; margin-bottom: 18px;
        }
        .bike-header h1 { color: #0B1220; font-size: 28px; margin: 0; }
        .bike-header p { margin: 8px 0 0; }
        [data-testid="stBaseButton-primary"] {
            background-color: #2E7D32; border-color: #2E7D32; color: white;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background-color: #1B5E20; border-color: #1B5E20; color: white;
        }
        .result-card {
            background: #0B1220; border: 1px solid #334155; border-radius: 12px;
            padding: 24px 16px; margin-top: 8px; text-align: center; color: #CBD5E1;
        }
        .estimate { font-size: 38px; font-weight: 800; color: #F8FAFC; }
        .estimate span, .subtitle { font-size: 15px; color: #94A3B8; }
        </style>
        <div class="bike-header">
          <h1>🚲 Bike Rental Demand Prediction</h1>
          <p>Capital Bikeshare Decision Support Prototype</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("Enter the calendar and weather conditions to estimate system-wide hourly demand.")
    model_name = st.radio("🧮 Model", list(MODEL_FILES), horizontal=True)

    st.subheader("1. Calendar Information")
    calendar_left, calendar_right = st.columns(2)
    day = calendar_left.date_input("📅 Date", date(2012, 6, 15), MIN_DATE, MAX_DATE)
    hour = calendar_right.selectbox("🕗 Hour", range(24), index=8, format_func=lambda h: f"{h:02d}:00")
    if day is None:
        st.info("Select a date to continue.")
        result_card()
        return
    season = season_for_date(day)
    holiday = calendar_left.checkbox("🎉 Public Holiday")
    workingday = is_working_day(day, holiday)
    calendar_right.caption(f"🍂 Season: **{SEASONS[season]}** · set from date")
    calendar_right.caption(f"💼 Working Day: **{'Yes' if workingday else 'No'}** · automatic")

    st.subheader("2. Weather Information")
    weather = st.selectbox("🌤️ Weather Situation", list(WEATHER), format_func=WEATHER.__getitem__)
    temp = st.slider("🌡️ Temperature (°C)", TEMP_MIN_C, TEMP_MAX_C, 25.0, 1.0)
    humidity = st.slider("💧 Humidity (%)", 0, 100, 60)
    wind = st.slider("🌬️ Wind Speed (km/h)", 0, int(WIND_MAX_KMH), 15)

    st.subheader("3. Prediction Result")
    if not st.button("Predict Rental Demand", type="primary"):
        result_card()
        return

    try:
        features = to_features(
            day, hour=hour, season=season, holiday=holiday, workingday=workingday,
            weathersit=weather, temp_c=temp, humidity_pct=humidity, wind_kmh=wind,
        )
        value = predict_one(load_model(model_name, MODEL_DIR), features)
    except ModuleNotFoundError as exc:
        if exc.name == "src.knn_features":
            st.error("Improved KNN also requires src/knn_features.py from Task 4.2 Part B.")
        else:
            st.error(f"Missing model dependency: {exc.name}.")
        result_card()
        return
    except (OSError, ValueError, AttributeError) as exc:
        st.error(str(exc))
        result_card()
        return

    result_card(
        value,
        f"{model_name} · {day:%d/%m/%Y} {hour:02d}:00 · {SEASONS[season]} · {WEATHER[weather]}",
    )


def main():
    st.set_page_config(
        page_title="Bike Rental Demand Prediction", page_icon="🚲", layout="centered",
    )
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
