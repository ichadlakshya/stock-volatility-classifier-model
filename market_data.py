import numpy as np
import pandas as pd
import yfinance as yf


def download_market_data(ticker):
    """Download the latest available NIFTY 50 daily data."""
    data = yf.download(
        ticker,
        start="2015-01-01",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No NIFTY 50 data was downloaded.")

    # Yahoo Finance may return two-level column headings.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    return data


def create_features(data):
    """Create the exact feature columns used by the saved model."""
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    data["Daily_Return"] = data["Close"].pct_change()

    data["Volatility_20"] = (
        data["Daily_Return"].rolling(20).std() * np.sqrt(252)
    )

    data["Return_5"] = data["Close"].pct_change(5)
    data["Return_20"] = data["Close"].pct_change(20)

    data["Range_Ratio"] = (
        (data["High"] - data["Low"]) / data["Close"]
    )

    moving_average = data["Close"].rolling(20).mean()
    data["MA20_Distance"] = data["Close"] / moving_average - 1

    required_columns = [
        "Daily_Return",
        "Volatility_20",
        "Return_5",
        "Return_20",
        "Range_Ratio",
        "MA20_Distance"
    ]

    return data.dropna(subset=required_columns)

def download_nifty_data():
    return download_market_data("^NSEI")
