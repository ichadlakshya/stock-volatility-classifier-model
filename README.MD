# Market Volatility Intelligence Platform

A machine-learning platform that monitors Indian market volatility and classifies expected risk for the next five trading days.

## Supported Instruments

- NIFTY 50
- NIFTY Bank
- SENSEX
- Reliance Industries
- TCS
- Infosys

## Core Capabilities

- Downloads latest available daily market data from Yahoo Finance
- Creates return, price-range, moving-average, and volatility features
- Uses an individual Logistic Regression model for each instrument
- Classifies five-day volatility risk as High or Low
- Provides interactive historical charts and date filters
- Shows current model signals and risk alerts
- Saves predictions and evaluates them after five later trading days
- Retrains all instrument models with one command

## Run Locally

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py