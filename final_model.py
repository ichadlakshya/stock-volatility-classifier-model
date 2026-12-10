import pandas as pd
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

train = pd.read_csv("model_train.csv")
test = pd.read_csv("test_data.csv")

features = [
    "Daily_Return",
    "Volatility_20",
    "Return_5",
    "Return_20",
    "Range_Ratio",
    "MA20_Distance"
]

# Use the exact threshold from training, without rounding.
threshold = train["Future_Volatility"].quantile(0.75)

# Apply the same definition of High to both datasets.
for frame in [train, test]:
    frame["Target"] = "Low"
    frame.loc[
        frame["Future_Volatility"] >= threshold, "Target"
    ] = "High"

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
)

model.fit(train[features], train["Target"])
predictions = model.predict(test[features])

print(f"Threshold: {threshold:.6f}")
print("\nExploratory test results:")
print(classification_report(
    test["Target"],
    predictions,
    labels=["High", "Low"],
    zero_division=0
))

print("Confusion matrix: order High, Low")
print(confusion_matrix(
    test["Target"],
    predictions,
    labels=["High", "Low"]
))

# Save everything needed to reproduce predictions.
joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": threshold,
        "forecast_days": 5
    },
    "volatility_model.joblib"
)

print("\nSaved: volatility_model.joblib")
