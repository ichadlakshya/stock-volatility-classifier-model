import pandas as pd

data = pd.read_csv(
    "train_data.csv",
    parse_dates=["Date", "Target_End_Date"]
).sort_values("Date").reset_index(drop=True)

# Reserve the latest 20% of the original training period.
split = int(len(data) * 0.8)

validation = data.iloc[split:].copy()
training = data.iloc[:split].copy()

# Keep training target windows outside the validation period.
validation_start = validation["Date"].min()
training = training[
    training["Target_End_Date"] < validation_start
].copy()

# Recalculate the threshold using only this smaller training set.
threshold = training["Future_Volatility"].quantile(0.75)

for frame in [training, validation]:
    frame["Target"] = "Low"
    frame.loc[
        frame["Future_Volatility"] >= threshold, "Target"
    ] = "High"

training.to_csv("model_train.csv", index=False)
validation.to_csv("model_validation.csv", index=False)

print(f"Training-only threshold: {threshold:.4f}")

for name, frame in [
    ("Training", training),
    ("Validation", validation)
]:
    print(f"\n{name}: {len(frame)} rows")
    print(frame["Date"].min(), "to", frame["Date"].max())
    print(frame["Target"].value_counts())
    