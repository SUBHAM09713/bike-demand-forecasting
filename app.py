"""Streamlit app: forecast daily bike rentals for the next 1-28 days, with 90% intervals.

Run:  streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone

from src.backtest import COVERAGE, forecasters
from src.data import load

st.set_page_config(page_title="Bike Demand Forecasting", page_icon="🚲", layout="wide")
st.title("🚲 Bike Demand Forecasting")
st.caption("Daily rentals of Capital Bikeshare (Washington D.C., 2011-2012). Models from sktime.")

# Only models that don't need future weather: in a real deployment you would feed a weather forecast.
MODELS = {k: v[0] for k, v in forecasters().items() if not v[1]}


@st.cache_data
def data():
    return load()


y, X = data()
c1, c2 = st.columns([2, 1])
name = c1.selectbox("Model", list(MODELS), index=2)
horizon = c2.slider("Days ahead", 1, 28, 14)
fh = list(range(1, horizon + 1))

f = clone(MODELS[name]).fit(y)
pred = f.predict(fh=fh)

fig = go.Figure()
hist = y.iloc[-120:]
fig.add_scatter(x=hist.index, y=hist.values, name="history", line=dict(color="#666"))
if f.get_tag("capability:pred_int"):
    pi = f.predict_interval(fh=fh, coverage=COVERAGE)
    fig.add_scatter(x=list(pi.index) + list(pi.index[::-1]),
                    y=list(pi.iloc[:, 1]) + list(pi.iloc[:, 0][::-1]),
                    fill="toself", fillcolor="rgba(31,119,180,0.2)", line=dict(width=0),
                    name="90% interval", hoverinfo="skip")
fig.add_scatter(x=pred.index, y=pred.values, name="forecast", line=dict(color="#1f77b4", width=3))
fig.update_layout(height=420, yaxis_title="bikes rented per day", margin=dict(t=10))
st.plotly_chart(fig, width="stretch")

st.dataframe(pd.DataFrame({"date": pred.index.date, "forecast": pred.round().astype(int).values}),
             hide_index=True)

metrics = Path(__file__).parent / "results" / "metrics.json"
if metrics.exists():
    st.subheader("Backtest results (14-day forecasts, rolling)")
    res = json.loads(metrics.read_text())
    st.dataframe(pd.DataFrame(res["models"]).T, width="stretch")
    st.caption(f"{res['settings']['folds']} forecast windows. Lower MAE/MAPE is better; "
               "coverage_90 should be close to 0.90.")
