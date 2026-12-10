import yfinance as yf

ticker = "^NSEI"

data = yf.download(
    ticker,
    start="2015-01-01",
    auto_adjust=True,
    progress=False
)

# Remove Yahoo Finance's extra ticker header level
data.columns = data.columns.get_level_values(0)

# Save a clean CSV with Date as the first column
data.to_csv("nifty50_data.csv", index_label="Date")

print("Clean CSV created successfully!")
print(data.head())





