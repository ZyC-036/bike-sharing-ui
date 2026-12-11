# Bike Sharing Demand Forecasting

This project analyses the Capital Bikeshare hourly and daily datasets for Washington, D.C. It includes exploratory analysis, historical demand models, a Streamlit scenario app, K-Means historical profiles, and statistical inference.

## Run the Streamlit app

From the project root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app accepts dates from 2011-01-01 through 2027-12-31. Dates through 2012-12-31 are **Historical scenarios** using the legacy DT/KNN models. Later dates use the Future DT and Future KNN models. Weather inputs are scenario assumptions, not weather forecasts.

The Future models were trained only on 2011-2012 observations. Future estimates have not been validated against observed 2027 demand.

## Run the analysis notebook in Google Colab

1. Extract the submission archive and upload the project folder to Google Drive.
2. Open `BikeSharing.ipynb` in Colab.
3. Check the Drive mount/setup cell and update its project path if your folder is not at `/content/drive/MyDrive/DS:BikeSharing`. Confirm that `data/raw/hour.csv` and `data/raw/day.csv` are present.
4. Use **Runtime > Run all** and grant Drive access when prompted.

## Future-year feature contract

The Future DT uses `season`, `week_of_year`, `hr`, `weekday`, `weathersit`, `holiday`, `workingday`, `temp`, `hum`, and `windspeed`.

The selected Future KNN uses `hr`, `workingday`, `temp`, `hum`, `windspeed`, `weathersit`, and `week_of_year`.

Neither Future model uses `yr`, `mnth`, or the raw date. Week number is defined as:

```text
min((day_of_year - 1) // 7 + 1, 52)
```

This uses seven-day blocks starting on January 1; it is not ISO week numbering.

## Future model evaluation

| Evaluation protocol | Model | Train/test rows | RMSE | MAE | R2 |
|---|---|---:|---:|---:|---:|
| Experiment A: frozen chronological 70/30 holdout | Future DT | 12,165 / 5,214 | 131.1832 | 93.4095 | 0.6457 |
| Experiment A: frozen chronological 70/30 holdout | Future KNN | 12,165 / 5,214 | 140.4432 | 96.1283 | 0.5939 |
| Experiment B: 2011 train, 2012 test | Future DT | 8,645 / 8,734 | 132.2706 | 92.8136 | 0.5991 |
| Experiment B: 2011 train, 2012 test | Future KNN | 8,645 / 8,734 | 138.7737 | 94.2533 | 0.5587 |

The two experiments answer different evaluation questions; interpret their metrics separately. The deployment models were refit on all 17,379 hourly records after model selection and have no independent test score. The app reads holdout metrics from `reports/future_models_metrics.json`; these historical metrics are not accuracy estimates for a future date.

The selected Future DT settings are `max_depth=12`, `min_samples_leaf=5`, and `ccp_alpha=0.10`. Future KNN selected feature set F1 with standard week scaling, distance weighting, and Manhattan distance; it selected K=5 for Experiment A and K=7 for Experiment B and deployment.

## Historical K-Means

The existing K-Means model remains at k=3 with its original preprocessing and feature space. It provides historical profiles for context; it is not a future-demand forecasting model.

## Notebook and reproducible training

- `BikeSharing.ipynb` contains Tasks 1-5 and the Future-year model revision in section 4.5.
- `scripts/train_future_dt.py` trains/evaluates Future DT and exports `models/future_dt_bundle.joblib`.
- `scripts/train_future_knn.py` trains/evaluates Future KNN and exports `models/future_knn_model.joblib`.
- `reports/future_models_metrics.json` contains both models' holdout results and deployment metadata.
- Training scripts use `data/raw/hour.csv` and `data/processed/split_indices.json` by default. They also accept explicit `--data` and `--split` paths when running from a source-only copy.

For example, from the project root:

```bash
python scripts/train_future_dt.py
python scripts/train_future_knn.py
```

## Main project files

| Path | Purpose |
|---|---|
| `BikeSharing.ipynb` | Main analysis notebook and Colab prototype |
| `app.py` | Streamlit scenario forecasting app |
| `data/raw/hour.csv`, `data/raw/day.csv` | Source hourly and daily datasets |
| `data/processed/split_indices.json` | Frozen chronological split contract |
| `src/future_features.py` | Shared Future DT/KNN features and date conversion |
| `src/future_prediction.py` | Future model loading and inference |
| `src/prediction.py` | Preserved legacy DT/KNN inference |
| `models/future_dt_bundle.joblib` | Future DT deployment pipeline and metadata |
| `models/future_knn_model.joblib` | Future KNN fitted pipeline |
| `models/kmeans_model.joblib` | Preserved three-cluster K-Means model |
| `reports/future_models_metrics.json` | Future DT/KNN evaluation and deployment metadata |
| `reports/future_dt/` | Future DT holdout predictions and error diagnostics |
| `reports/future_knn_metrics.json` | Future KNN evaluation details and error analysis |
