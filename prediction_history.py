from datetime import datetime
from pathlib import Path

import pandas as pd



HISTORY_FILE = Path("data") / "prediction_history.csv"


def save_prediction(
    instrument_name,
    ticker,
    data_date,
    prediction,
    high_score,
    volatility_20,
    threshold
):
    Path("data").mkdir(exist_ok=True)

    record = pd.DataFrame([{
        "Saved At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Instrument": instrument_name,
        "Ticker": ticker,
        "Market Data Date": str(data_date),
        "Prediction": prediction,
        "High Risk Score": round(float(high_score), 4),
        "20-Day Volatility": round(float(volatility_20), 4),
        "High Volatility Threshold": round(float(threshold), 4)
    }])

    if HISTORY_FILE.exists():
        history = pd.read_csv(HISTORY_FILE)

        duplicate = (
            (history["Ticker"] == ticker)
            & (history["Market Data Date"] == str(data_date))
            & (history["Prediction"] == prediction)
        ).any()

        if duplicate:
            return False

        history = pd.concat([history, record], ignore_index=True)
    else:
        history = record

    history.to_csv(HISTORY_FILE, index=False)
    return True


def load_prediction_history():
    if HISTORY_FILE.exists():
        return pd.read_csv(HISTORY_FILE)

    return pd.DataFrame()
