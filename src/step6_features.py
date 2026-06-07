import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/model_dataset.csv")
OUT_PATH = Path("data/processed/model_dataset.csv")


# Step 6 — Feature Engineering
# Purpose: Create time-series features for price forecasting.
# Approach: Use lag and rolling statistics from historical prices.
# Output: data/processed/model_dataset.csv (updated with features)
# Notes:  Only past information is used → no data leakage.
def create_features(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Create lag and rolling features for modeling.

    Features:
        price_lag_1      → previous settlement period
        price_lag_2      → two periods back
        price_lag_48     → same period previous day
        price_roll_mean_48 → 1-day rolling mean

    Returns:
        DataFrame with features ready for model training.
    """
    df = pd.read_csv(data_path)

    # Parse and sort time.
    df["startTime"] = pd.to_datetime(df["startTime"], errors="coerce", utc=True)
    df = df.sort_values("startTime").reset_index(drop=True)

    # Lag features (only past values).
    df["price_lag_1"] = df["price"].shift(1)
    df["price_lag_2"] = df["price"].shift(2)
    df["price_lag_48"] = df["price"].shift(48)

    # Rolling statistics (past window only).
    df["price_roll_mean_48"] = df["price"].rolling(window=48, min_periods=48).mean()

    # Drop rows where features are not available.
    df = df.dropna().reset_index(drop=True)

    print("Rows after feature creation:", len(df))

    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = create_features()
    df.to_csv(OUT_PATH, index=False)

    print(f"Saved → {OUT_PATH}")