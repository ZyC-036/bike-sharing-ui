from datetime import date
from math import exp, expm1, isfinite
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_DIR = Path(__file__).resolve().parent / "models"

SEASONS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER = {
    1: "Clear / few clouds",
    2: "Mist / cloudy",
    3: "Light rain / snow",
    4: "Heavy rain / snow",
}


@st.cache_resource
def load_bundle(path, modified_ns):
    # The modification time refreshes the cache when the model is replaced.
    return joblib.load(path)


def demo_estimate(features):
    hour = features["hr"]
    if features["holiday"]:
        base = 90 + 210 * exp(-((hour - 13) / 3.2) ** 2)
    elif features["workingday"]:
        morning = 300 * exp(-((hour - 8) / 2.2) ** 2)
        evening = 330 * exp(-((hour - 17) / 2.4) ** 2)
        base = 90 + morning + evening
    else:
        base = 95 + 250 * exp(-((hour - 13) / 3.5) ** 2)

    weather = {1: 1.00, 2: 0.92, 3: 0.75, 4: 0.55}[features["weathersit"]]
    season = {1: 0.92, 2: 1.00, 3: 1.05, 4: 0.95}[features["season"]]
    return (
        base * weather * season
        * (0.75 + 0.45 * features["temp"])
        * (1.00 - 0.18 * features["hum"])
        * (1.00 - 0.12 * features["windspeed"])
        * (1.00 + 0.08 * features["yr"])
    )


def predict(features, bundle):
    if bundle is None:
        return demo_estimate(features)

    frame = pd.DataFrame([features])
    pipeline = bundle.get("pipeline")
    inputs = pipeline.transform(frame) if pipeline is not None else frame
    value = float(bundle["model"].predict(inputs)[0])

    if bundle.get("target_transform") == "log1p":
        value = expm1(value)
    if not isfinite(value):
        raise ValueError("Prediction must be finite.")
    return max(0, value)


st.set_page_config(page_title="Bike Rental Demand", page_icon="🚲", layout="wide")

st.html("""
<div style="background:#104a43;color:white;border-radius:18px;padding:28px 36px;margin-bottom:20px">
    <p style="color:#b7ead7;margin:0">CAPITAL BIKESHARE · DECISION SUPPORT PROTOTYPE</p>
    <h1 style="color:white;margin:8px 0">Hourly bike rental demand</h1>
    <p style="margin:0">Estimate system-wide rentals for a selected hour in Washington, D.C.</p>
</div>
""")

bundle = None
model_name = "Demo mode"

for filename in ("prototype_bundle.joblib", "decision_tree_prototype.joblib"):
    path = MODEL_DIR / filename
    if path.is_file():
        try:
            bundle = load_bundle(path, path.stat().st_mtime_ns)
            model_name = bundle.get("name", path.stem)
        except Exception:
            st.error("The saved model could not be loaded. Check the bundle and library versions.")
            st.stop()
        break

form_col, result_col = st.columns([3, 2], gap="large")

with form_col:
    with st.form("demand_form"):
        st.subheader("1. Calendar")
        left, right = st.columns(2)
        day = left.date_input(
            "Date", value=date(2012, 6, 15),
            min_value=date(2011, 1, 1), max_value=date(2012, 12, 31),
        )
        hour = right.selectbox("Hour", range(24), index=8, format_func=lambda h: f"{h:02d}:00")
        season = left.selectbox("Season", list(SEASONS), index=1, format_func=SEASONS.get)
        holiday = right.checkbox("Public holiday")
        st.caption("Weekdays are treated as working days unless marked as holidays.")

        st.subheader("2. Weather")
        weather = st.selectbox("Weather condition", list(WEATHER), format_func=WEATHER.get)
        temp = st.slider("Temperature (°C)", -8, 39, 25)
        humidity = st.slider("Humidity (%)", 0, 100, 60)
        wind = st.slider("Wind speed (km/h)", 0, 67, 15)
        submitted = st.form_submit_button("Estimate rental demand", type="primary")

with result_col:
    with st.container(border=True):
        st.subheader("3. Demand estimate")
        if bundle is None:
            st.info("Demo mode: uses an illustrative formula. No trained model is loaded.")
        else:
            st.caption(f"Model: {model_name}")

        if submitted and day is not None:
            workingday = day.weekday() < 5 and not holiday
            features = {
                "season": season, "mnth": day.month, "hr": hour,
                "weekday": (day.weekday() + 1) % 7, "weathersit": weather,
                "yr": day.year - 2011, "holiday": int(holiday),
                "workingday": int(workingday), "temp": (temp + 8) / 47,
                "hum": humidity / 100, "windspeed": wind / 67,
            }

            try:
                value = predict(features, bundle)
            except Exception:
                st.error("Prediction failed. Check that the model includes its matching preprocessing.")
            else:
                st.metric("Estimated rentals per hour", f"{value:,.0f}")
                st.caption(f"{day:%d %b %Y} at {hour:02d}:00 · {WEATHER[weather]}")
        else:
            st.write("Choose the calendar and weather inputs, then submit the form.")

    st.caption("2011–2012 historical data · System-wide counts · No live weather feed")
