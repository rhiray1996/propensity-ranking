"""Download, check and load the UCI Bank Marketing data."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
PATH = Path(__file__).parents[1] / "data" / "bank-marketing.zip"
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def download(path: Path = PATH) -> Path:
    """Fetch the file once. Stop if it is not the exact file the results came from."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected file contents: {digest}")
    return path


def add_period(df: pd.DataFrame, first_year: int = 2008) -> pd.DataFrame:
    """Rebuild year and month. Rows are in date order, but the file only names the month."""
    number = df["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    year = first_year + (number.diff() < 0).cumsum()
    return df.assign(period=year.astype(str) + "-" + number.astype(str).str.zfill(2))


def check(df: pd.DataFrame) -> None:
    """Fail early if the data is not what the rest of the code assumes."""
    if len(df) != 41188:
        raise ValueError(f"Expected 41188 rows, found {len(df)}")
    if df.isna().any().any():
        raise ValueError("Missing values found")
    if set(df["y"].unique()) != {"yes", "no"}:
        raise ValueError("Unexpected target values")
    if not df["period"].is_monotonic_increasing:
        raise ValueError("Rows are not in date order")
    if (df["period"].iloc[0], df["period"].iloc[-1]) != ("2008-05", "2010-11"):
        raise ValueError("Unexpected date range")


def load(path: Path = PATH) -> pd.DataFrame:
    with zipfile.ZipFile(download(path)) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
        raw = inner.read("bank-additional/bank-additional-full.csv")
    df = add_period(pd.read_csv(io.BytesIO(raw), sep=";"))
    check(df)
    return df.assign(target=(df["y"] == "yes").astype(int))
