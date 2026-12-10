import pandas as pd
import joblib

# Load the saved model and its settings
saved = joblib.load("volatility_model.joblib")

model = saved["model"]
features = saved["features"]

# Load features and select the latest available trading day
data = pd.read_csv("nifty50_features.csv", parse_dates=["Date"])
data = data.sort_values("Date")

latest = data.tail(1)
prediction = model.predict(latest[features])[0]

# Locate High in the model's class order
probabilities = model.predict_proba(latest[features])[0]
high_index = list(model.classes_).index("High")
high_probability = probabilities[high_index]

print("Data date:", latest["Date"].iloc[0].date())
print("Forecast: next 5 trading days")
print("Predicted volatility:", prediction)
print(f"Model score for High: {high_probability:.1%}")
print(f"High threshold: {saved['threshold']:.2%} annualized")
