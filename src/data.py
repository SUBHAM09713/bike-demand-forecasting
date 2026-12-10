"""Download and load the UCI Bike Sharing dataset (Fanaee-T & Gama, 2013).

Daily rentals of Capital Bikeshare (Washington D.C.), 2011-2012: 731 days, with
weather (temperature, humidity, wind, weather situation) and calendar columns.
"""

import io
import ssl
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXOG = ["temp", "hum", "windspeed", "weathersit", "holiday", "workingday"]


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download() -> None:
    if (DATA_DIR / "day.csv").exists():
        return
    DATA_DIR.mkdir(exist_ok=True)
    manual = DATA_DIR / "bike_sharing_dataset.zip"
    try:
        if manual.exists():
            raw = manual.read_bytes()
        else:
            print(f"Downloading {URL} ...")
            with urlopen(URL, timeout=60, context=_ssl_context()) as r:
                raw = r.read()
    except URLError as e:
        raise SystemExit(f"Download failed ({e.reason}). Download {URL} in your browser, "
                         f"save it as {manual}, and run again.") from e
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                (DATA_DIR / Path(name).name).write_bytes(zf.read(name))


def load(path: Path | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Return y (daily rentals, daily frequency) and X (weather + calendar)."""
    if path is None:
        download()
        path = DATA_DIR / "day.csv"
    df = pd.read_csv(path, parse_dates=["dteday"]).set_index("dteday").asfreq("D")
    y = df["cnt"].astype(float).rename("rentals")
    X = df[EXOG].astype(float)
    return y, X
