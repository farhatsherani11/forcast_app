# Advanced Forecast Application

A local time-series forecasting app built with Streamlit (Python) and an R Plumber API.

Upload a CSV, validate the time series, train a model, generate a forecast, check holdout metrics, compare models, and export CSV results.

## Features

- Supports Prophet, ARIMA, and ETS forecasting models.
- Detects date and numeric value columns automatically.
- Cleans data, averages duplicate dates, and supports transaction aggregation by daily count, sum, or average.
- Shows historical data, anomalies, forecast intervals, train/test validation, and optional seasonality decomposition.
- Calculates RMSE, MAE, and MAPE.
- Compares all supported models and exports forecasts or metrics as CSV.

## Requirements

- Python 3.10+
- R 4.x with `Rscript` available on `PATH`

Install Python packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt requests
```

Install R packages:

```powershell
Rscript install_r_packages.R
```

## Run

Start the R API:

```powershell
Rscript -e "api <- plumber::plumb('plumber_api.R'); api$run(host = '127.0.0.1', port = 8000)"
```

Start the Streamlit app in another terminal:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open `http://localhost:8501`.

## Input Format

Use a CSV with a date column and a continuous numeric value column:

```csv
date,value
2024-01-01,120.5
2024-01-02,123.1
2024-01-03,119.8
```

At least 10 valid observations are required. The included `data/Electric_Production.csv` is an example dataset.

## Notes

- Lower RMSE, MAE, and MAPE indicate better holdout performance.
- The R API stores trained models only in memory; restarting it clears the current models.
- The app auto-selects the first detected numeric value column.
- ARIMA and ETS forecasts currently generate daily future dates.
