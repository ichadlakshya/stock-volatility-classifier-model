import pandas as pd
import numpy as np

data = pd.read_csv("nifty50_features.csv", parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# At row t, measure returns from t+1 through t+5.
data["Future_Volatility"] = (
    data["Daily_Return"].rolling(5).std().shift(-5)
    * np.sqrt(252)
)

# Record when each target becomes fully observable.
data["Target_End_Date"] = data["Date"].shift(-5)

# The final five days have no complete future target yet.
data = data.dropna(
    subset=["Future_Volatility", "Target_End_Date"]
).copy()

# Reserve the latest 20% for testing.
split_index = int(len(data) * 0.8)

test = data.iloc[split_index:].copy()
train = data.iloc[:split_index].copy()

# Remove training rows whose future window reaches the test period.
test_start = test["Date"].min()
train = train[train["Target_End_Date"] < test_start].copy()

# Learn the threshold from training targets only.
threshold = train["Future_Volatility"].quantile(0.75)

for frame in [train, test]:
    frame["Target"] = np.where(
        frame["Future_Volatility"] >= threshold, "High", "Low"
    )

# Remove the earlier historical label to avoid confusion.
train = train.drop(columns=["Volatility_Class"])
test = test.drop(columns=["Volatility_Class"])

train.to_csv("train_data.csv", index=False)
test.to_csv("test_data.csv", index=False)

print(f"Training threshold: {threshold:.4f}")

print("\nTraining rows:", len(train))
print(train["Target"].value_counts())

print("\nTesting rows:", len(test))
print(test["Target"].value_counts())

print("\nTraining dates:", train["Date"].min(), "to", train["Date"].max())
print("Testing dates:", test["Date"].min(), "to", test["Date"].max())
