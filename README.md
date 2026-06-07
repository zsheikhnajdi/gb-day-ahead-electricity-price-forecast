# GB Day-Ahead Electricity Price Forecast  
**Time-Series Forecasting Project**

---

## Overview

This project implements an end-to-end pipeline to forecast Great Britain (GB) half-hourly day-ahead electricity prices (48 settlement periods) using public market data and a lightweight machine learning model.

The goal is to simulate how a Battery Energy Storage System (BESS) optimiser could estimate future prices in order to decide when to charge and discharge.

The solution prioritises:

- Realistic information availability (auction gate closure constraint)
- Clear reasoning and assumptions
- Reproducibility and modular design
- A strong interpretable baseline model

---

## Pipeline Architecture

The workflow is organised into modular steps:

1. **Data ingestion**
   - Elexon Market Index Prices (wholesale signal)
   - Elexon Demand Forecast (retrieved but not used in baseline)
   - NESO Wind Forecast (retrieved but not used in baseline)

2. **Data preparation**
   - Filtering to APXMIDP day-ahead price index
   - Cleaning timestamps and numeric values

3. **Feature engineering**
   - Lag features
   - Rolling statistics
   - Calendar features

4. **Model training**
   - Ridge regression baseline
   - TimeSeriesSplit validation

5. **Forecast generation**
   - Recursive 48-step day-ahead forecast

6. **Pipeline execution**
   - Single command reproducible workflow

---

## Data Sources

Public datasets used:

- Elexon Market Index Prices  
  https://bmrs.elexon.co.uk/market-index-prices

- Elexon Demand Forecast  
  https://bmrs.elexon.co.uk/demand-forecast

- NESO Day-Ahead Wind Forecast  
  https://www.neso.energy/data-portal/day-ahead-wind-forecast

Additional datasets could be integrated in future iterations (solar, LOLP, interconnectors).
Additional external drivers such as demand and renewable forecasts were explored, but not included in the baseline due to limited historical coverage and to prioritise a robust price-driven model within the time constraints.

---

## Feature Engineering

The model uses historical price behaviour as the primary predictive signal:

- `price_lag_1` — previous settlement period
- `price_lag_2` — short-term momentum
- `price_lag_48` — same period previous day (daily seasonality)
- `price_roll_mean_48` — 1-day rolling average
- Calendar features: hour, day of week, month

These features capture strong autocorrelation patterns typical in electricity markets.

All features are computed strictly from past information to avoid leakage.

---

## Day-Ahead Market Constraint (Gate Closure)

In the GB market, the day-ahead auction closes at:

> **10:00 (D-1) local time**

To simulate realistic trading conditions:

- Training data is restricted to information available before this cutoff
- The cutoff is computed in **Europe/London time** and converted to UTC
- Only historical prices and calendar features are used in the baseline

When integrating external forecasts (demand, wind), the latest forecast published before the cutoff should be selected. This gate closure constraint is explicitly implemented in the code to ensure no future information is used during training. The cutoff is applied using GB local time (Europe/London) and converted to UTC for consistent processing.

---

## Model Choice

A **Ridge Regression** model was selected as a strong and interpretable baseline.

Reasons:

- Handles correlated lag features well
- Fast and stable training
- Transparent behaviour
- Easy to extend with additional predictors


The objective is not maximum accuracy, but a reliable baseline with clear reasoning.

---

## Validation Strategy

TimeSeriesSplit cross-validation was used to preserve temporal ordering and avoid data leakage.

Average validation performance:

> **MAE ≈ 3.9 £/MWh**

This is a reasonable baseline error for half-hourly wholesale electricity prices.

---

## Forecasting Method

A recursive multi-step strategy is used:

1. Predict the next settlement period
2. Feed the prediction back into lag features
3. Repeat for 48 half-hour periods

Lag-48 and rolling features are updated dynamically during recursion.

---

## How a BESS Optimiser Could Use This Model

A BESS operator earns revenue through price arbitrage:

- Charge when prices are low
- Discharge when prices are high

The forecast enables:

- Identification of expected price peaks and troughs
- Optimisation of charge/discharge schedules
- Estimation of daily trading opportunities
- Risk-aware operational planning

Even a simple baseline forecast can significantly improve decision-making compared to naive strategies.

---

## Assumptions

Key assumptions in this implementation:

- Market index price is a reasonable proxy for wholesale price
- Historical price behaviour contains strong predictive signal
- Negative prices were filtered for baseline stability
- External drivers (demand, wind) were not required for initial model
- Auction gate closure occurs at 10:00 D-1 local time

---

## Limitations

This is a baseline implementation with several limitations:

- Limited historical window (~120 days)
- External drivers not integrated due to incomplete data coverage
- No probabilistic uncertainty estimates
- Recursive forecasting may accumulate error
- No hyperparameter optimisation
- No regime detection (e.g. extreme events)

---

## Possible Improvements

With additional time, improvements could include:

- Integration of demand and renewable forecasts
- Gradient boosting models (LightGBM / XGBoost)
- Quantile regression for uncertainty intervals
- Holiday and calendar effects
- Weather features (temperature, wind speed)
- Hyperparameter tuning
- Direct multi-output forecasting
- Battery optimisation layer (linear programming)

---


## Setup, Run, and Output

The project is fully reproducible. Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the full end-to-end pipeline:

```bash
python run_pipeline.py
```

The day-ahead forecast output will be saved to:

```
outputs/day_ahead_forecast.csv
```

---

## Project Structure

```
data/
  raw/
  processed/
src/
  step1_fetch.py
  step2_prepare_prices.py
  step3_fetch_demand.py
  step4_fetch_wind.py
  step5_merge.py
  step6_features.py
  step7_train_and_forecast.py
outputs/
run_pipeline.py
requirements.txt
README.md
```

---

## Conclusion

This project delivers:

- A realistic and leakage-free forecasting pipeline
- A strong interpretable baseline model
- A clear foundation for future BESS optimisation systems

The architecture is intentionally simple, modular, and extensible, making it suitable for rapid iteration in a production environment.