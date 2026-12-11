"""Inference helpers for the year-agnostic Future Decision Tree."""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.future_features import (
    FUTURE_FEATURES,
    FUTURE_KNN_FEATURES,
    to_future_features,
)

FUTURE_DT_FILE = "future_dt_bundle.joblib"
FUTURE_KNN_FILE = "future_knn_model.joblib"
FUTURE_MIN_DATE = date(2011, 1, 1)
FUTURE_MAX_DATE = date(2027, 12, 31)


def load_future_dt(model_dir):
    """Load and validate the separately-versioned Future DT bundle."""
    path = Path(model_dir) / FUTURE_DT_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run scripts/train_future_dt.py to create it."
        )

    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("bundle_version") != 1
        or artifact.get("model_name") != "Future Decision Tree"
        or artifact.get("feature_names") != FUTURE_FEATURES
        or not callable(getattr(artifact.get("pipeline"), "predict", None))
    ):
        raise ValueError("Future DT requires the version 1 future_dt_bundle.joblib.")
    return artifact


def load_future_knn(model_dir):
    """Load the Future KNN pipeline and its separate training metadata."""
    model_dir = Path(model_dir)
    path = model_dir / FUTURE_KNN_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run scripts/train_future_knn.py to create it."
        )

    model = joblib.load(path)
    metadata_path = model_dir.parent / "reports" / "future_knn_metrics.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing {metadata_path.name}, the Future KNN pipeline metadata."
        )
    import json

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    deployment = metadata.get("deployment", {})
    features = deployment.get("features", [])
    if (
        not isinstance(model, Pipeline)
        or not callable(getattr(model, "predict", None))
        or list(getattr(model, "feature_names_in_", ())) != features
        or len(features) == 0
        or not set(features).issubset(FUTURE_KNN_FEATURES)
        or "week_of_year" not in features
        or set(features).intersection({"yr", "mnth", "dteday"})
        or deployment.get("training_rows") != 17_379
    ):
        raise ValueError("Future KNN artifact or metadata does not match its feature contract.")
    return {"model": model, "metadata": metadata}


def predict_future_dt_one(artifact, features):
    """Predict from exactly the Future DT feature contract."""
    missing = set(FUTURE_FEATURES) - features.keys()
    if missing:
        raise ValueError(f"Missing Future DT predictors: {', '.join(sorted(missing))}.")
    frame = pd.DataFrame(
        [{name: features[name] for name in FUTURE_FEATURES}],
        columns=FUTURE_FEATURES,
    )
    prediction = float(artifact["pipeline"].predict(frame)[0])
    if not np.isfinite(prediction):
        raise ValueError("Future DT returned a non-finite prediction.")
    return max(0.0, prediction)


def predict_future_knn_one(artifact, features):
    """Predict from the feature order recorded by the fitted KNN pipeline."""
    model = artifact["model"]
    required = list(model.feature_names_in_)
    missing = set(required) - features.keys()
    if missing:
        raise ValueError(f"Missing Future KNN predictors: {', '.join(sorted(missing))}.")
    frame = pd.DataFrame(
        [{name: features[name] for name in required}],
        columns=required,
    )
    prediction = float(model.predict(frame)[0])
    if not np.isfinite(prediction):
        raise ValueError("Future KNN returned a non-finite prediction.")
    return max(0.0, prediction)


def _validate_future_range(start_date, end_date):
    if start_date > end_date:
        raise ValueError("Invalid date range.")
    if not FUTURE_MIN_DATE <= start_date <= end_date <= FUTURE_MAX_DATE:
        raise ValueError(
            f"Dates must be between {FUTURE_MIN_DATE} and {FUTURE_MAX_DATE}."
        )


def _build_future_inputs(
    start_date,
    end_date,
    *,
    holidays,
    weathersit,
    temp_c,
    humidity_pct,
    wind_kmh,
):
    """Build all hourly Future features in one ordered frame."""
    days, hours, rows = [], [], []
    for timestamp in pd.date_range(start_date, end_date):
        day = timestamp.date()
        for hour in range(24):
            days.append(day)
            hours.append(hour)
            rows.append(
                to_future_features(
                    day,
                    hour=hour,
                    holiday=int(day in holidays),
                    weathersit=weathersit,
                    temp_c=temp_c,
                    humidity_pct=humidity_pct,
                    wind_kmh=wind_kmh,
                )
            )
    return pd.DataFrame(rows, columns=FUTURE_FEATURES), days, hours


def _prediction_results(days, hours, predictions, model_name):
    predictions = np.asarray(predictions, dtype=float)
    if len(predictions) != len(days) or not np.isfinite(predictions).all():
        raise ValueError(f"{model_name} returned invalid predictions.")
    return pd.DataFrame(
        {
            "Date": days,
            "Hour": hours,
            "Predicted Demand": np.maximum(predictions, 0.0),
        }
    )


def predict_future_dt_daily(
    artifact,
    day,
    *,
    holiday,
    weathersit,
    temp_c,
    humidity_pct,
    wind_kmh,
):
    """Predict all 24 hours with the year-agnostic Future DT."""
    _validate_future_range(day, day)
    frame, days, hours = _build_future_inputs(
        day,
        day,
        holidays={day} if holiday else set(),
        weathersit=weathersit,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        wind_kmh=wind_kmh,
    )
    predictions = artifact["pipeline"].predict(frame[FUTURE_FEATURES])
    return _prediction_results(days, hours, predictions, "Future DT")


def predict_future_knn_daily(
    artifact,
    day,
    *,
    holiday,
    weathersit,
    temp_c,
    humidity_pct,
    wind_kmh,
):
    """Predict all 24 hours with the year-agnostic Future KNN."""
    _validate_future_range(day, day)
    frame, days, hours = _build_future_inputs(
        day,
        day,
        holidays={day} if holiday else set(),
        weathersit=weathersit,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        wind_kmh=wind_kmh,
    )
    features = list(artifact["model"].feature_names_in_)
    predictions = artifact["model"].predict(frame[features])
    return _prediction_results(days, hours, predictions, "Future KNN")


def predict_future_dt_period(
    artifact,
    start_date,
    end_date,
    *,
    weathersit,
    temp_c,
    humidity_pct,
    wind_kmh,
    holidays=None,
):
    """Predict every hour in an inclusive date range through 2027-12-31."""
    _validate_future_range(start_date, end_date)
    frame, days, hours = _build_future_inputs(
        start_date,
        end_date,
        holidays=set(holidays or []),
        weathersit=weathersit,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        wind_kmh=wind_kmh,
    )
    predictions = artifact["pipeline"].predict(frame[FUTURE_FEATURES])
    return _prediction_results(days, hours, predictions, "Future DT")


def predict_future_knn_period(
    artifact,
    start_date,
    end_date,
    *,
    weathersit,
    temp_c,
    humidity_pct,
    wind_kmh,
    holidays=None,
):
    """Predict every hour in an inclusive date range through 2027-12-31."""
    _validate_future_range(start_date, end_date)
    frame, days, hours = _build_future_inputs(
        start_date,
        end_date,
        holidays=set(holidays or []),
        weathersit=weathersit,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        wind_kmh=wind_kmh,
    )
    features = list(artifact["model"].feature_names_in_)
    predictions = artifact["model"].predict(frame[features])
    return _prediction_results(days, hours, predictions, "Future KNN")
