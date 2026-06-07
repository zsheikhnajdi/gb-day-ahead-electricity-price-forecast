import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

DATA_PATH = Path("data/processed/model_dataset.csv")
OUT_PATH = Path("outputs/day_ahead_forecast.csv")

FEATURES = [
    "price_lag_1",
    "price_lag_2",
    "price_lag_48",
    "price_roll_mean_48",
    "hour",
    "day_of_week",
    "month",
]
TARGET = "price"


# Step 7 — Train and Forecast (Day-ahead)
# Purpose: Train a baseline GB day-ahead price model and generate a 48 half-hour forecast.
# Approach: Ridge regression with price lag/rolling features and recursive multi-step forecasting.
# Output: outputs/day_ahead_forecast.csv
# Notes:  Training data is limited to information available by 10:00 (D-1) to avoid leakage.
def train_validate(df: pd.DataFrame) -> Ridge:
    """
    Train a simple Ridge model and report a time-series CV MAE.

    Returns:
        Trained model fitted on all provided (cutoff-limited) data.
    """
    df = df.sort_values("startTime").reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET]

    tscv = TimeSeriesSplit(n_splits=5)
    maes = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        m = Ridge(alpha=1.0)
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        maes.append(mean_absolute_error(y_test, preds))

    print("CV MAE (avg):", sum(maes) / len(maes))

    model = Ridge(alpha=1.0)
    model.fit(X, y)
    return model


def day_ahead_forecast(train_df: pd.DataFrame, model: Ridge) -> pd.DataFrame:
    """
    Generate a 48-step forecast (next day) using recursive prediction.

    Implementation detail:
    We keep the last 48 observed/predicted prices to update lag_48 and rolling_mean_48 correctly.
    """
    train_df = train_df.sort_values("startTime").reset_index(drop=True)

    # Start recursion from the last available timestamp in training data.
    last_time = pd.to_datetime(train_df.iloc[-1]["startTime"])

    # Keep a rolling window of the last 48 prices (observed).
    price_window = list(train_df["price"].tail(48).astype(float).values)

    # Also keep last 2 prices for lag_1 and lag_2.
    lag_1 = float(train_df.iloc[-1]["price"])
    lag_2 = float(train_df.iloc[-2]["price"]) if len(train_df) >= 2 else lag_1

    forecasts = []

    for _ in range(48):
        next_time = last_time + pd.Timedelta(minutes=30)

        x_next = pd.DataFrame([{
            "price_lag_1": lag_1,
            "price_lag_2": lag_2,
            "price_lag_48": float(price_window[0]),                # value 48 steps ago
            "price_roll_mean_48": float(sum(price_window) / 48),   # mean of last 48
            "hour": next_time.hour,
            "day_of_week": next_time.dayofweek,
            "month": next_time.month,
        }])[FEATURES]

        y_pred = float(model.predict(x_next)[0])

        forecasts.append({"startTime": next_time, "forecast_price": y_pred})

        # Update recursion state:
        lag_2 = lag_1
        lag_1 = y_pred
        price_window = price_window[1:] + [y_pred]
        last_time = next_time

    return pd.DataFrame(forecasts)


def compute_gate_closure_cutoff(forecast_day_utc: pd.Timestamp) -> pd.Timestamp:
    """
    Compute auction gate closure cutoff: 10:00 (D-1) in GB local time.
    Returns cutoff converted to UTC.
    """
    london = "Europe/London"

    forecast_day_local = forecast_day_utc.tz_convert(london).normalize()  # 00:00 local
    cutoff_local = (forecast_day_local - pd.Timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
    return cutoff_local.tz_convert("UTC")


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1) Load data
    df = pd.read_csv(DATA_PATH)
    df["startTime"] = pd.to_datetime(df["startTime"], errors="coerce", utc=True)
    df = df.dropna(subset=["startTime"]).sort_values("startTime").reset_index(drop=True)

    # 2) Choose delivery day to forecast (tomorrow, in UTC)
    forecast_day = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)

    # 3) Apply 10:00 D-1 gate closure in GB local time, then convert to UTC
    cutoff = compute_gate_closure_cutoff(forecast_day)

    # Train only on data available up to cutoff time
    train_df = df[df["startTime"] <= cutoff].copy()

    print("Forecast day (UTC):", forecast_day.date())
    print("Cutoff (10:00 D-1 London -> UTC):", cutoff)
    print("Train rows:", len(train_df))

    # 4) Train model on cutoff-limited data
    model = train_validate(train_df)
    print("Max train startTime:", train_df["startTime"].max())
    print("Cutoff:", cutoff)
    # 5) Forecast next 48 half-hours from the last available training timestamp
    fc = day_ahead_forecast(train_df, model)

    print(fc.head())
    fc.to_csv(OUT_PATH, index=False)
    print(f"Saved → {OUT_PATH}")