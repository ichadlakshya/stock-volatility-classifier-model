import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    precision_recall_curve
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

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
MINIMUM_RECALL = 0.30


def choose_threshold(actual_target, high_scores):
    actual_high = (actual_target == "High").astype(int)

    precision, recall, thresholds = precision_recall_curve(
        actual_high,
        high_scores
    )

    options = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],
        "recall": recall[:-1]
    })

    options = options[options["recall"] >= MINIMUM_RECALL]

    if options.empty:
        return 0.50

    return options.sort_values(
        ["precision", "recall"],
        ascending=False
    ).iloc[0]["threshold"]


if len(sys.argv) != 3:
    raise SystemExit(
        'Usage: python benchmark_models.py "TICKER" "Instrument Name"'
    )

ticker = sys.argv[1]
instrument_name = sys.argv[2]

raw_data = download_market_data(ticker)
data = create_features(raw_data)

data["Future_Volatility"] = (
    data["Daily_Return"].rolling(FORECAST_DAYS).std().shift(-FORECAST_DAYS)
    * np.sqrt(252)
)

data["Target_End_Date"] = data["Date"].shift(-FORECAST_DAYS)

data = data.dropna(
    subset=["Future_Volatility", "Target_End_Date"]
).copy()

split_index = int(len(data) * 0.8)

validation = data.iloc[split_index:].copy()
training = data.iloc[:split_index].copy()

validation_start = validation["Date"].min()

training = training[
    training["Target_End_Date"] < validation_start
].copy()

volatility_threshold = training["Future_Volatility"].quantile(0.75)

for frame in [training, validation]:
    frame["Target"] = np.where(
        frame["Future_Volatility"] >= volatility_threshold,
        "High",
        "Low"
    )

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=6,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": make_pipeline(
        StandardScaler(),
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        )
    )
}

results = []

print(f"\nBenchmarking {instrument_name} ({ticker})")
print(f"High-volatility threshold: {volatility_threshold:.2%}")

for name, model in models.items():
    if name == "Gradient Boosting":
        weights = compute_sample_weight(
            class_weight="balanced",
            y=training["Target"]
        )

        model.fit(
            training[FEATURES],
            training["Target"],
            histgradientboostingclassifier__sample_weight=weights
        )
    else:
        model.fit(training[FEATURES], training["Target"])

    high_index = list(model.classes_).index("High")

    high_scores = model.predict_proba(
        validation[FEATURES]
    )[:, high_index]

    decision_threshold = choose_threshold(
        validation["Target"],
        high_scores
    )

    predictions = np.where(
        high_scores >= decision_threshold,
        "High",
        "Low"
    )

    report = classification_report(
        validation["Target"],
        predictions,
        labels=["High", "Low"],
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Decision Threshold": decision_threshold,
        "High Precision": report["High"]["precision"],
        "High Recall": report["High"]["recall"],
        "High F1": report["High"]["f1-score"]
    })

print("\nModel comparison:")
results = pd.DataFrame(results).sort_values(
    ["High Precision", "High Recall"],
    ascending=False
)

print(results.to_string(
    index=False,
    formatters={
        "Decision Threshold": "{:.2%}".format,
        "High Precision": "{:.2%}".format,
        "High Recall": "{:.2%}".format,
        "High F1": "{:.3f}".format
    }
))
