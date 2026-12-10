from datetime import datetime

import numpy as np
import pandas as pd

from asset_config import INSTRUMENTS
from market_data import create_features, download_market_data
from prediction_history import HISTORY_FILE, load_prediction_history


FORECAST_DAYS = 5

history = load_prediction_history()

if history.empty:
    raise SystemExit("No saved predictions found. Save predictions in the dashboard first.")

history["Actual Volatility"] = np.nan
history["Actual Outcome"] = ""
history["Prediction Correct"] = ""
history["Evaluated At"] = ""

for instrument_name, settings in INSTRUMENTS.items():
    instrument_rows = history["Instrument"] == instrument_name

    if not instrument_rows.any():
        continue

    print(f"Checking outcomes for {instrument_name}...")

    data = create_features(download_market_data(settings["ticker"]))
    data = data.reset_index(drop=True)

    for index, record in history[instrument_rows].iterrows():
        prediction_date = pd.to_datetime(record["Market Data Date"])

        matching_rows = data.index[data["Date"] == prediction_date].tolist()

        if not matching_rows:
            continue

        position = matching_rows[0]

        # The next five trading days must be available before evaluation.
        if position + FORECAST_DAYS >= len(data):
            continue

        future_returns = data.iloc[
            position + 1: position + 1 + FORECAST_DAYS
        ]["Daily_Return"]

        actual_volatility = future_returns.std() * np.sqrt(252)

        threshold = float(record["High Volatility Threshold"])

        actual_outcome = (
            "High"
            if actual_volatility >= threshold
            else "Low"
        )

        history.loc[index, "Actual Volatility"] = actual_volatility
        history.loc[index, "Actual Outcome"] = actual_outcome
        history.loc[index, "Prediction Correct"] = (
            record["Prediction"] == actual_outcome
        )
        history.loc[index, "Evaluated At"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

history.to_csv(HISTORY_FILE, index=False)

evaluated = history[
    history["Actual Outcome"].isin(["High", "Low"])
].copy()

print("\nPrediction monitoring completed.")

if evaluated.empty:
    print(
        "No saved predictions are old enough to evaluate yet. "
        "Each prediction needs five later trading days."
    )
else:
    accuracy = evaluated["Prediction Correct"].mean()

    print(f"Evaluated predictions: {len(evaluated)}")
    print(f"Prediction accuracy: {accuracy:.1%}")

    print("\nOutcome counts:")
    print(evaluated["Actual Outcome"].value_counts())
    