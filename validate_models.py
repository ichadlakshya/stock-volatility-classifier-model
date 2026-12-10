import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

train = pd.read_csv("model_train.csv")
test = pd.read_csv("model_validation.csv")

# Use only information available at today's close.
features = [
    "Daily_Return",
    "Volatility_20",
    "Return_5",
    "Return_20",
    "Range_Ratio",
    "MA20_Distance"
]

X_train = train[features]
y_train = train["Target"]

X_test = test[features]
y_test = test["Target"]

models = {
    "Always Low baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n--- {name} ---")
    print(classification_report(
        y_test,
        predictions,
        labels=["High", "Low"],
        zero_division=0
    ))

    print("Confusion matrix (rows = actual, columns = predicted)")
    print("Order: High, Low")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["High", "Low"]
    ))
