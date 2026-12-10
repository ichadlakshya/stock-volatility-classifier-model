import re
import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_curve

from market_data import create_features, download_market_data


FEATURES = [
    "Daily_Return",
    "Volatility_20",
    "Return_5",
    "Return_20",
    "Range_Ratio",
    "MA20_Distance"
]

FORECAST_DAYS = 5


def safe_filename(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


if len(sys.argv) != 3:
    raise SystemExit(
        'Usage: python train_instrument.py "TICKER" "Instrument Name"'
    )

ticker = sys.argv[1]
instrument_name = sys.argv[2]

print(f"Downloading data for {instrument_name} ({ticker})...")

raw_data = download_market_data(ticker)
data = create_features(raw_data)

# Calculate volatility over the next five trading days.
data["Future_Volatility"] = (
    data["Daily_Return"].rolling(FORECAST_DAYS).std().shift(-FORECAST_DAYS)
    * np.sqrt(252)
)

data["Target_End_Date"] = data["Date"].shift(-FORECAST_DAYS)

# The newest five rows cannot be labelled because their future is unknown.
labelled_data = data.dropna(
    subset=["Future_Volatility", "Target_End_Date"]
).copy()

# Use an earlier period to choose the High-volatility threshold.
split_index = int(len(labelled_data) * 0.8)

validation = labelled_data.iloc[split_index:].copy()
training = labelled_data.iloc[:split_index].copy()

# Remove training rows whose five-day future overlaps validation.
validation_start = validation["Date"].min()
training = training[
    training["Target_End_Date"] < validation_start
].copy()

threshold = training["Future_Volatility"].quantile(0.75)

for frame in [training, validation, labelled_data]:
    frame["Target"] = np.where(
        frame["Future_Volatility"] >= threshold,
        "High",
        "Low"
    )

# Evaluate on a later, unseen time period.
validation_model = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=15,
    l2_regularization=1.0,
    random_state=42
)

validation_weights = compute_sample_weight(
    class_weight="balanced",
      y=training["Target"]
)

validation_model.fit(
    training[FEATURES],
    training["Target"],
    sample_weight=validation_weights
)

# Get High-volatility probability scores.
high_index = list(validation_model.classes_).index("High")

validation_probabilities = validation_model.predict_proba(
    validation[FEATURES]
)[:, high_index]

actual_high = (validation["Target"] == "High").astype(int)

# Find a stricter probability threshold that improves precision,
# while preserving at least 30% recall for High-volatility periods.
precision, recall, probability_thresholds = precision_recall_curve(
    actual_high,
    validation_probabilities
)

threshold_options = pd.DataFrame({
    "Decision Threshold": probability_thresholds,
    "Precision": precision[:-1],
    "Recall": recall[:-1]
})

usable_options = threshold_options[
    threshold_options["Recall"] >= 0.30
]

if usable_options.empty:
    decision_threshold = 0.50
else:
    best_option = usable_options.sort_values(
        ["Precision", "Recall"],
        ascending=False
    ).iloc[0]

    decision_threshold = best_option["Decision Threshold"]

validation_prediction = np.where(
    validation_probabilities >= decision_threshold,
    "High",
    "Low"
)

print(f"\nHigh-volatility threshold: {threshold:.2%}")
print(f"Selected prediction threshold: {decision_threshold:.2%}")

print("\nPrecision-focused validation results:")
print(classification_report(
    validation["Target"],
    validation_prediction,
    labels=["High", "Low"],
    zero_division=0
))

# Train the deployable model using every row with a known five-day outcome.
final_model = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=15,
    l2_regularization=1.0,
    random_state=42
)

final_weights = compute_sample_weight(
    class_weight="balanced",
    y=labelled_data["Target"]
)

final_model.fit(
    labelled_data[FEATURES],
    labelled_data["Target"],
    sample_weight=final_weights
)

Path("models").mkdir(exist_ok=True)

output_file = Path("models") / f"{safe_filename(instrument_name)}_model.joblib"

joblib.dump(
    {
        "model": final_model,
        "model_type": "HistGradientBoostingClassifier",
        "features": FEATURES,
        "threshold": threshold,
        "decision_threshold": float(decision_threshold),
        "forecast_days": FORECAST_DAYS,
        "ticker": ticker,
        "instrument_name": instrument_name,
        "training_end_date": labelled_data["Date"].max()
    },
    output_file
)

print(f"\nSaved model: {output_file}")
print(f"Latest available data date: {data['Date'].max().date()}")

