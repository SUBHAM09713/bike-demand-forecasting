"""Tests on a synthetic daily series with trend + weekly pattern (no download)."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import HORIZON, backtest, forecasters, main
from src.data import EXOG, load


def synthetic(n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2011-01-01", periods=n, freq="D")
    week = np.array([0.7, 1.0, 1.05, 1.05, 1.0, 1.1, 0.8])[np.arange(n) % 7]
    temp = 0.5 + 0.3 * np.sin(2 * np.pi * np.arange(n) / 365)
    y = (2000 + 4 * np.arange(n)) * week * (0.8 + 0.4 * temp) + rng.normal(0, 60, n)
    X = pd.DataFrame({c: rng.random(n) for c in EXOG}, index=idx)
    X["temp"] = temp
    return pd.Series(y, index=idx, name="rentals"), X


def test_backtest_runs_all_models():
    y, X = synthetic()
    res, folds = backtest(y, X, initial_window=365, step=28)
    assert set(res["models"]) == set(forecasters())
    assert res["settings"]["folds"] == folds["fold"].nunique() >= 4
    assert (folds["MAE"] >= 0).all()


def test_seasonal_naive_beats_naive_on_weekly_data():
    y, X = synthetic()
    m = backtest(y, X)[0]["models"]
    assert m["Seasonal naive (same weekday last week)"]["MAE"] < m["Naive (yesterday)"]["MAE"]


def test_intervals_have_sensible_coverage():
    y, X = synthetic()
    m = backtest(y, X)[0]["models"]["Theta (weekly seasonality)"]
    assert 0.5 <= m["coverage_90"] <= 1.0 and m["interval_width"] > 0


def test_forecasts_never_see_the_future():
    # The splitter must only ever train on dates before the test window.
    from sktime.split import ExpandingWindowSplitter
    y, _ = synthetic()
    for tr, te in ExpandingWindowSplitter(fh=HORIZON, initial_window=365, step_length=28).split(y):
        assert tr.max() < te.min()


def test_main_writes_results(tmp_path, monkeypatch):
    import src.backtest as B
    monkeypatch.setattr(B, "RESULTS", tmp_path)
    y, X = synthetic()
    main(y, X)
    assert (tmp_path / "metrics.json").exists() and (tmp_path / "forecast.png").exists()


def test_load_csv(tmp_path):
    y, X = synthetic(30)
    df = X.copy()
    df["cnt"] = y.round().astype(int)
    df.index.name = "dteday"
    df.reset_index().to_csv(tmp_path / "day.csv", index=False)
    y2, X2 = load(tmp_path / "day.csv")
    assert len(y2) == 30 and list(X2.columns) == EXOG and y2.index.freqstr == "D"
