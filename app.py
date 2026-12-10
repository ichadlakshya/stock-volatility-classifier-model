from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

from asset_config import INSTRUMENTS
from market_data import create_features, download_market_data
from prediction_history import load_prediction_history, save_prediction


st.set_page_config(
    page_title="Market Volatility Intelligence",
    page_icon="📈",
    layout="wide"
)

st.title("Market Volatility Intelligence")
st.caption("Team Code Breakers | Market Risk Intelligence Platform")


@st.cache_data(ttl=900)
def load_market_data(ticker):
    raw_data = download_market_data(ticker)
    return create_features(raw_data)


@st.cache_resource
def load_model(model_file):
    return joblib.load(model_file)


st.sidebar.header("Market controls")

selected_instrument = st.sidebar.selectbox(
    "Select instrument",
    list(INSTRUMENTS.keys())
)

instrument = INSTRUMENTS[selected_instrument]
ticker = instrument["ticker"]

refresh_clicked = st.sidebar.button("Refresh latest market data")

if refresh_clicked:
    load_market_data.clear()

try:
    data = load_market_data(ticker)
    saved = load_model(instrument["model_file"])
except Exception as error:
    st.error(f"Unable to load {selected_instrument}: {error}")
    st.stop()

model = saved["model"]
features = saved["features"]

latest = data.tail(1)


probabilities = model.predict_proba(latest[features])[0]
high_index = list(model.classes_).index("High")
high_score = probabilities[high_index]

decision_threshold = saved.get("decision_threshold", 0.50)

prediction = (
    "High"
    if high_score >= decision_threshold
    else "Low"
)

if refresh_clicked:
    st.sidebar.success("Latest available market data loaded.")

    st.sidebar.header("Data and model status")

st.sidebar.write(f"**Data source:** Yahoo Finance")
st.sidebar.write(f"**Ticker:** {ticker}")
st.sidebar.write(
    f"**Latest market date:** "
    f"{latest['Date'].iloc[0].date()}"
)
st.sidebar.write(f"**Historical records:** {len(data):,}")
st.sidebar.write(
    f"**Model training end:** "
    f"{saved['training_end_date'].date()}"
)
st.sidebar.write(
    f"**High-risk threshold:** "
    f"{saved['threshold']:.2%}"
)

st.sidebar.caption(
    f"Last dashboard update: {datetime.now().strftime('%d %b %Y, %I:%M %p')}"
)

st.write(
    f"**Instrument:** {selected_instrument} (`{ticker}`)  \n"
    f"**Latest market data:** {latest['Date'].iloc[0].date()}  \n"
    f"**Forecast horizon:** {saved['forecast_days']} trading days"
)

col1, col2, col3 = st.columns(3)

col1.metric("Predicted volatility", prediction)
col2.metric("High-risk model score", f"{high_score:.1%}")
col3.metric(
    "Current 20-day volatility",
    f"{latest['Volatility_20'].iloc[0]:.2%}"
)

if prediction == "High": 
    st.warning(
        f"Elevated volatility alert for {selected_instrument}. "
        "The model classifies the next five trading days as High volatility."
    )
else:
    st.success(
        f"No elevated volatility alert for {selected_instrument}. "
        "The model classifies the next five trading days as Low volatility."
    )

st.subheader("Prediction history")

st.subheader("Prediction performance monitoring")

history = load_prediction_history()

if history.empty:
    st.info("No saved predictions are available yet.")
else:
    evaluated = history[
        history["Actual Outcome"].isin(["High", "Low"])
    ].copy()

    pending_count = len(history) - len(evaluated)

    col1, col2, col3 = st.columns(3)
    col1.metric("Saved predictions", len(history))
    col2.metric("Evaluated predictions", len(evaluated))
    col3.metric("Pending evaluation", pending_count)

    if not evaluated.empty:
        correct_predictions = (
            evaluated["Prediction Correct"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        accuracy = correct_predictions.mean()

        st.metric("Measured prediction accuracy", f"{accuracy:.1%}")

        st.dataframe(
            evaluated.sort_values("Market Data Date", ascending=False),
            hide_index=True
        )
    else:
        st.caption(
            "Saved predictions will become evaluable after five later "
            "trading days are available."
        )

if st.button("Save current prediction"):
    saved_prediction = save_prediction(
        instrument_name=selected_instrument,
        ticker=ticker,
        data_date=latest["Date"].iloc[0].date(),
        prediction=prediction,
        high_score=high_score,
        volatility_20=latest["Volatility_20"].iloc[0],
        threshold=saved["threshold"]
    )

    if saved_prediction:
        st.success("Prediction saved to history.")
    else:
        st.info("This prediction is already recorded.")

history = load_prediction_history()

if not history.empty:
    selected_history = history[
        history["Instrument"] == selected_instrument
    ]

    st.dataframe(
        selected_history.sort_values("Saved At", ascending=False),
        hide_index=True
    )

    st.download_button(
        label="Download prediction history as CSV",
        data=selected_history.to_csv(index=False),
        file_name=f"{ticker}_prediction_history.csv",
        mime="text/csv"
    )
else:
    st.info("No predictions have been saved yet.")

st.sidebar.header("Chart filters")

minimum_date = data["Date"].min().date()
maximum_date = data["Date"].max().date()

start_date = st.sidebar.date_input(
    "Start date",
    value=minimum_date,
    min_value=minimum_date,
    max_value=maximum_date
)

end_date = st.sidebar.date_input(
    "End date",
    value=maximum_date,
    min_value=minimum_date,
    max_value=maximum_date
)

if start_date > end_date:
    st.error("Start date must be before or equal to end date.")
    st.stop()

chart_data = data[
    (data["Date"].dt.date >= start_date)
    & (data["Date"].dt.date <= end_date)
]

st.caption(
    "Date filters change the charts. The prediction always uses "
    "the latest available completed market-data record."
)

st.subheader(f"{selected_instrument} closing price")
st.line_chart(chart_data.set_index("Date")[["Close"]])

st.subheader("Historical 20-day volatility")
st.caption("Annualized volatility shown as a percentage.")
volatility_chart = chart_data.set_index("Date")[["Volatility_20"]] * 100
st.line_chart(volatility_chart)

st.subheader("Current risk interpretation")

st.write(
    f"A High classification means the model expects realized volatility "
    f"over the next {saved['forecast_days']} trading days to be at least "
    f"{saved['threshold']:.2%} annualized."
)

st.write(
    f"This {selected_instrument} model was trained using historical data "
    f"through {saved['training_end_date'].date()}."
)

st.subheader("Current model signals")

scaler = model.named_steps["standardscaler"]
classifier = model.named_steps["logisticregression"]

latest_scaled = scaler.transform(latest[features])[0]

# Logistic Regression stores its coefficient for the second class.
# Convert it into a contribution toward the High-volatility class.
if classifier.classes_[1] == "High":
    high_coefficients = classifier.coef_[0]
else:
    high_coefficients = -classifier.coef_[0]

signal_data = pd.DataFrame({
    "Feature": features,
    "Current Value": latest[features].iloc[0].values,
    "Influence on High Risk": latest_scaled * high_coefficients
})

signal_data["Signal"] = signal_data["Influence on High Risk"].apply(
    lambda value: "Pushes toward High" if value > 0 else "Pushes toward Low"
)

signal_data = signal_data.sort_values(
    "Influence on High Risk",
    key=lambda column: column.abs(),
    ascending=False
)

st.caption(
    "Positive values push the model toward High volatility. "
    "Negative values push it toward Low volatility."
)

st.dataframe(
    signal_data.style.format({
        "Current Value": "{:.4f}",
        "Influence on High Risk": "{:.3f}"
    }),
    hide_index=True
)

with st.expander("View recent market data"):
    display_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "Volatility_20"
    ]
    st.dataframe(
        data[display_columns].tail(20),
        hide_index=True
    )

st.caption(
    "Market volatility forecasting is probabilistic. Predictions support "
    "risk monitoring and should be combined with professional judgment."
)