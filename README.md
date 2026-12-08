# Bike Sharing Demand Prediction

A Streamlit prototype that estimates system-wide hourly bike rentals from calendar and weather inputs. Select **Decision Tree** or **Improved KNN**, enter a scenario, and click **Predict Rental Demand**. Results are shown in bikes/hour. Expand **Model Performance** to view the historical test scores.

## Run locally on Windows

Install Python 3.12, then open PowerShell in the folder containing `app.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`. The app uses saved models, so you do not need to run the notebook or download the raw dataset.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface and model selector |
| `src/prediction.py` | Shared input conversion and prediction logic |
| `src/knn_features.py` | Feature transformations used by the saved Improved KNN |
| `models/prototype_bundle.joblib` | Fitted Decision Tree and its preprocessing pipeline |
| `models/knn_improved_model.joblib` | Fitted Improved KNN pipeline |
| `requirements.txt` | Python dependencies |

## Deploy on Streamlit Community Cloud

Select this repository and the `main` branch. Set the main file path to `app.py` and choose **Python 3.12** in **Advanced settings** before deploying.
