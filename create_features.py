import pandas as pd

data = pd.read_csv(
    "nifty50_volatility_data.csv",
    parse_dates=["Date"]
)

# Keep trading days in chronological order
data = data.sort_values("Date").reset_index(drop=True)

# Today's return and volatility are already available.
# Add returns over longer periods.
data["Return_5"] = data["Close"].pct_change(5)
data["Return_20"] = data["Close"].pct_change(20)

# Measure today's price range relative to its closing price
data["Range_Ratio"] = (
    (data["High"] - data["Low"]) / data["Close"]
)

# Measure how far the closing price is from its 20-day average
moving_average = data["Close"].rolling(20).mean()
data["MA20_Distance"] = data["Close"] / moving_average - 1

# Remove only rows missing the features we need
features = [
    "Daily_Return",
    "Volatility_20",
    "Return_5",
    "Return_20",
    "Range_Ratio",
    "MA20_Distance"
]

data = data.dropna(subset=features)

data.to_csv("nifty50_features.csv", index=False)

print("Features created!")
print("Rows:", len(data))
print(data[["Date"] + features].tail())
