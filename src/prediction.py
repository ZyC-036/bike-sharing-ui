"""Convert prototype inputs and run the frozen Task 4 models."""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURES = [
    "season", "mnth", "hr", "weekday", "weathersit", "yr", "holiday",
    "workingday", "temp", "hum", "windspeed",
]
MIN_DATE, MAX_DATE = date(2011, 1, 1), date(2012, 12, 31)
TEMP_MIN_C, TEMP_MAX_C = -8.0, 39.0
WIND_MAX_KMH = 67.0

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
WEATHER = {
    1: "Clear / Few Clouds",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Snow",
}

DECISION_TREE = "Decision Tree"
IMPROVED_KNN = "Improved KNN"
MODEL_FILES = {
    DECISION_TREE: "prototype_bundle.joblib",
    IMPROVED_KNN: "knn_improved_model.joblib",
}


def season_for_date(day):
    """Return the season code from the historical UCI records."""
    month_day = (day.month, day.day)
    if (3, 21) <= month_day < (6, 21):
        return 2
    if (6, 21) <= month_day < (9, 23):
        return 3
    if (9, 23) <= month_day < (12, 21):
        return 4
    return 1


def is_working_day(day, holiday):
    return day.weekday() < 5 and not holiday


def to_features(day, *, hour, season, holiday, workingday, weathersit,
                temp_c, humidity_pct, wind_kmh):
    """Convert one UI scenario into the 11 named model predictors."""
    if not MIN_DATE <= day <= MAX_DATE:
        raise ValueError(f"Date must be between {MIN_DATE} and {MAX_DATE}.")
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
        "yr": day.year - MIN_DATE.year,
        "holiday": int(holiday),
        "workingday": int(workingday),
        "temp": (temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C),
        "hum": humidity_pct / 100.0,
        "windspeed": wind_kmh / WIND_MAX_KMH,
    }


def load_model(model_name, model_dir):
    """Load a named Task 4 artifact without fitting transformers or models."""
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_name}")
    model_path = Path(model_dir) / MODEL_FILES[model_name]
    if not model_path.is_file():
        task = "4.1 (Decision Tree)" if model_name == DECISION_TREE else "4.2 Part B (Improved KNN)"
        raise FileNotFoundError(f"Missing {model_path.name}. Run Task {task} to generate it.")

    artifact = joblib.load(model_path)
    if model_name == DECISION_TREE:
        if (
            not isinstance(artifact, dict)
            or artifact.get("bundle_version") != 1
            or artifact.get("n_features_out") != 20
            or getattr(artifact.get("model"), "n_features_in_", None) != 20
            or list(artifact.get("feature_names", [])) != FEATURES
            or artifact.get("pipeline") is None
        ):
            raise ValueError("Decision Tree requires the 20-column bundle from Task 4.1.")
        return artifact

    if not callable(getattr(artifact, "predict", None)) or not hasattr(artifact, "feature_names_in_"):
        raise ValueError("Improved KNN requires the fitted pipeline from Task 4.2 Part B.")
    return {"model": artifact, "pipeline": None, "target_transform": None}


def predict_one(artifact, features):
    """Apply the model's preprocessing and return one estimate in bikes/hour."""
    model = artifact["model"]
    pipeline = artifact["pipeline"]
    estimator_input = pipeline if pipeline is not None else model
    required = list(estimator_input.feature_names_in_)
    missing = set(required) - features.keys()
    if missing:
        raise ValueError(f"Missing predictors: {', '.join(sorted(missing))}.")
    frame = pd.DataFrame([features], columns=required)
    if pipeline is not None:
        # The 20-column tree imputes sensor-zero humidity before fitting.
        # Older bundles from the same split did not store its training median.
        if frame.at[0, "hum"] == 0:
            frame.at[0, "hum"] = artifact.get("humidity_median", 0.62)
        model_input = pipeline.transform(frame)
    else:
        # The Improved KNN pipeline includes its own preprocessing.
        model_input = frame

    prediction = float(model.predict(model_input)[0])
    target_transform = artifact["target_transform"]
    if target_transform == "log1p":
        prediction = float(np.expm1(prediction))
    elif target_transform is not None:
        raise ValueError(f"Unsupported target transformation: {target_transform}.")
    if not np.isfinite(prediction):
        raise ValueError("Model returned a non-finite prediction.")
    return max(0.0, prediction)

def predict_daily(
    artifact, day, *, holiday, weathersit,
    temp_c, humidity_pct, wind_kmh
):
    """Predict hourly rental demand for all 24 hours."""
    results = []

    for hour in range(24):
        features = to_features(
            day,
            hour=hour,
            season=season_for_date(day),
            holiday=holiday,
            workingday=is_working_day(day, holiday),
            weathersit=weathersit,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            wind_kmh=wind_kmh
        )

        results.append({
            "Date": day,
            "Hour": hour,
            "Predicted Demand": predict_one(artifact, features)
        })

    return pd.DataFrame(results)


def predict_period(
    artifact, start_date, end_date, *,
    weathersit, temp_c, humidity_pct,
    wind_kmh, holidays=None
):
    """Predict hourly rental demand over a date range."""

    if start_date > end_date:
        raise ValueError("Invalid date range.")

    if not MIN_DATE <= start_date <= end_date <= MAX_DATE:
        raise ValueError(
            f"Dates must be between {MIN_DATE} and {MAX_DATE}."
        )

    holidays = set(holidays or [])
    results = []

    for current_date in pd.date_range(start_date, end_date):
        day = current_date.date()

        daily_results = predict_daily(
            artifact,
            day,
            holiday=day in holidays,
            weathersit=weathersit,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            wind_kmh=wind_kmh
        )

        results.append(daily_results)

    return pd.concat(results, ignore_index=True)
