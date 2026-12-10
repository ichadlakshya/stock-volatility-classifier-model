import pandas as pd
import numpy as np

# Load the NIFTY 50 CSV file
data = pd.read_csv("nifty50_data.csv")

# Convert Date into a proper date format
data["Date"] = pd.to_datetime(data["Date"])

# Calculate percentage change in closing price each day
data["Daily_Return"] = data["Close"].pct_change()

# Calculate 20-day rolling volatility
data["Volatility_20"] = (
    data["Daily_Return"].rolling(window=20).std() * np.sqrt(252)
)

# The top 25% most volatile periods become "High Volatility"
threshold = data["Volatility_20"].quantile(0.75)

data["Volatility_Class"] = np.where(
    data["Volatility_20"] >= threshold,
    "High",
    "Low"
)

# Remove first rows that have no 20-day volatility value
data = data.dropna()

# Save the prepared data as a new CSV
data.to_csv("nifty50_volatility_data.csv", index=False)

print("Data preparation completed!")
print(f"High-volatility threshold: {threshold:.4f}")
print("\nClass counts:")
print(data["Volatility_Class"].value_counts())

print("\nFirst five prepared rows:")
print(data.head())

print("\nDate range:")
print(data["Date"].min(), "to", data["Date"].max())

print("\nMissing values:")
print(data.isna().sum())

print("\nClass counts:")
print(data["Volatility_Class"].value_counts())