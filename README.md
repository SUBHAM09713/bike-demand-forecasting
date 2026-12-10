# 🚲 Bike Demand Forecasting

[![tests](https://github.com/SUBHAM09713/bike-demand-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/bike-demand-forecasting/actions/workflows/tests.yml)

> **Highlights**
> - Forecasts daily bike rentals **14 days ahead** with **5 models**, from simple baselines to gradient boosting with weather data
> - Honest evaluation: an **expanding-window backtest** (many "go back in time" forecasts, never using the future) instead of a single lucky split
> - **90% prediction intervals**, checked for calibration ("does the interval really contain the actual value 90% of the time?")
> - Built with **sktime**, the time-series library I [contributed to](https://github.com/sktime/sktime/pull/12019)
>
> **Tech:** Python · sktime · statsmodels · scikit-learn · Plotly · Streamlit · pytest

## The question

How many bikes will be rented each day over the next two weeks? A bike-sharing company uses this to plan how many bikes and staff to put out. Data: [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (Fanaee-T & Gama, 2013): 731 days of Capital Bikeshare, Washington D.C., with weather and holidays.

## Models

| Model | Idea |
|---|---|
| Naive | Tomorrow = today. The baseline every model must beat |
| Seasonal naive | Next Monday = last Monday (weekly pattern) |
| Theta | Trend + weekly seasonality; a strong classic method |
| ETS | Exponential smoothing with additive trend and weekly season |
| Gradient boosting + weather | Last 28 days + temperature, humidity, wind, weather, holiday flags |

## Evaluation: backtesting

```
train ███████████████████ | forecast 14 days
train ███████████████████████████ | forecast 14 days      (cut-off moves 4 weeks)
train ███████████████████████████████████ | forecast 14 days
...
```

Starting with one year of history, each model forecasts the next 14 days; the cut-off then moves forward 4 weeks and everything is refitted. Metrics are averaged over all windows.

13 expanding windows, each forecasting 14 days ahead (`results/metrics.json`, per-window numbers in `results/folds.csv`):

| Model | MAE (bikes/day) | MAPE | 90% interval coverage |
|---|---|---|---|
| Naive (yesterday) | 1,222 | 25.7% | 95.1% (very wide: ±4,100) |
| Seasonal naive (same weekday last week) | 1,150 | 25.7% | 86.8% |
| **Theta (weekly seasonality)** | **792** | **18.1%** | 86.3% |
| ETS (additive trend + weekly season) | 826 | 19.0% | 83.5% |
| Gradient boosting + weather | 1,032 | 22.6% | n/a |

Theta cuts the error by about a third compared with the best naive baseline, and its 90% intervals are roughly 3,200 bikes wide against 8,300 for the naive model, which gets its coverage only by being very wide. Both statistical models slightly under-cover (about 84-86% instead of 90%), so their intervals are a little too confident. The gradient-boosting model does worse than Theta even though it is given the true weather, so the extra complexity did not pay off on this data.

![Forecast](results/forecast.png)

The chart shows the last window: the final two weeks of December 2012 fall far below the forecast, a holiday period that a model trained on one earlier winter cannot anticipate. That is the kind of miss the Limitations section below describes.

**Important caveat (data leakage):** in the backtest the weather model is given the *actual* weather of the forecast days, which you would not know in advance. In practice it would get a weather *forecast*, so its real accuracy will be somewhat worse. The app therefore only offers the models that don't need future weather.

## Run it

```bash
git clone https://github.com/SUBHAM09713/bike-demand-forecasting.git
cd bike-demand-forecasting
python -m pip install -r requirements.txt
python -m src.backtest      # downloads the data (~300 KB), runs the backtest, writes results/
streamlit run app.py        # pick a model and a horizon, see the forecast with its interval
pytest
```

## Project structure

```
├── app.py              # Streamlit app: interactive forecast with 90% interval
├── src/
│   ├── data.py         # download + load (rentals y, weather/calendar X)
│   └── backtest.py     # 5 forecasters, expanding-window backtest, interval coverage, plot
├── results/            # metrics.json, folds.csv, forecast.png
└── tests/              # synthetic weekly series: models run, no look-ahead, sensible coverage
```

## Limitations

- Two years of data from one city; holidays and special events are rare in the training data.
- The weather model's backtest is optimistic (see caveat above).
- Daily totals only; an operator would also want hourly and per-station forecasts.

## Author

**Subham Tirkey** · [GitHub](https://github.com/SUBHAM09713) · [LinkedIn](https://www.linkedin.com/in/subham-tirkey-0bba392a6/)
