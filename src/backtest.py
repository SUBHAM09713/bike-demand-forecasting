"""Compare forecasters with an expanding-window backtest.

A single train/test split can be lucky or unlucky. Instead we "go back in time"
several times: train on everything up to a cut-off date, forecast the next 14 days,
move the cut-off 4 weeks forward, repeat. Every forecast only uses the past.

Usage:  python -m src.backtest
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.split import ExpandingWindowSplitter

RESULTS = Path(__file__).resolve().parent.parent / "results"
HORIZON = list(range(1, 15))     # forecast 1..14 days ahead
COVERAGE = 0.9                   # 90% prediction intervals


def forecasters() -> dict:
    """name -> (forecaster, uses weather X?)"""
    return {
        "Naive (yesterday)": (NaiveForecaster(strategy="last"), False),
        "Seasonal naive (same weekday last week)": (NaiveForecaster(strategy="last", sp=7), False),
        "Theta (weekly seasonality)": (ThetaForecaster(sp=7), False),
        "ETS (additive trend + weekly season)": (AutoETS(error="add", trend="add", seasonal="add", sp=7), False),
        "Gradient boosting + weather": (
            make_reduction(HistGradientBoostingRegressor(random_state=0), window_length=28,
                           strategy="recursive"), True),
    }


def backtest(y: pd.Series, X: pd.DataFrame, initial_window: int = 365, step: int = 28) -> tuple[dict, pd.DataFrame]:
    splitter = ExpandingWindowSplitter(fh=HORIZON, initial_window=initial_window, step_length=step)
    rows = []
    for name, (proto, uses_x) in forecasters().items():
        for fold, (tr, te) in enumerate(splitter.split(y)):
            f = clone(proto)
            y_tr, y_te = y.iloc[tr], y.iloc[te]
            kw_fit = {"X": X.iloc[tr]} if uses_x else {}
            kw_pred = {"X": X.iloc[te]} if uses_x else {}
            f.fit(y_tr, **kw_fit)
            pred = f.predict(fh=HORIZON, **kw_pred)
            err = (y_te.values - pred.values)
            row = {"model": name, "fold": fold, "cutoff": str(y_tr.index[-1].date()),
                   "MAE": float(np.mean(np.abs(err))),
                   "MAPE_%": float(np.mean(np.abs(err) / np.maximum(y_te.values, 1)) * 100)}
            if f.get_tag("capability:pred_int"):
                pi = f.predict_interval(fh=HORIZON, coverage=COVERAGE, **kw_pred)
                lo, hi = pi.iloc[:, 0].values, pi.iloc[:, 1].values
                row["coverage_90"] = float(np.mean((y_te.values >= lo) & (y_te.values <= hi)))
                row["interval_width"] = float(np.mean(hi - lo))
            rows.append(row)
    folds = pd.DataFrame(rows)
    summary = (folds.groupby("model", sort=False)
               .agg({c: "mean" for c in ["MAE", "MAPE_%", "coverage_90", "interval_width"] if c in folds})
               .round(3).sort_values("MAE"))
    out = {m: {k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for m, r in summary.iterrows()}
    out_meta = {"folds": int(folds["fold"].nunique()), "horizon_days": len(HORIZON),
                "initial_window_days": initial_window, "step_days": step}
    return {"settings": out_meta, "models": out}, folds


def plot_last_fold(y: pd.Series, X: pd.DataFrame, path: Path, days_shown: int = 90) -> None:
    """Show the last 14 days forecast by the best univariate model with its 90% interval."""
    tr, te = y.iloc[:-len(HORIZON)], y.iloc[-len(HORIZON):]
    f = ThetaForecaster(sp=7).fit(tr)
    pred = f.predict(fh=HORIZON)
    pi = f.predict_interval(fh=HORIZON, coverage=COVERAGE)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(tr.index[-days_shown:], tr.values[-days_shown:], color="#555", label="history")
    ax.plot(te.index, te.values, color="black", marker="o", ms=3, label="actual")
    ax.plot(pred.index, pred.values, color="#1f77b4", label="Theta forecast")
    ax.fill_between(pred.index, pi.iloc[:, 0], pi.iloc[:, 1], color="#1f77b4", alpha=0.2, label="90% interval")
    ax.set_ylabel("bikes rented per day"); ax.legend(loc="upper left"); ax.set_title("Last 14 days: forecast vs actual")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(y=None, X=None):
    if y is None:
        from src.data import load
        y, X = load()
    results, folds = backtest(y, X)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2))
    folds.to_csv(RESULTS / "folds.csv", index=False)
    plot_last_fold(y, X, RESULTS / "forecast.png")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
