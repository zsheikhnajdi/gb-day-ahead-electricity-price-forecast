import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/market_index_prices.csv")
OUT_PATH = Path("data/processed/prices_prepared.csv")


# Step 2 — Prepare Prices
# Purpose: Clean and standardise Elexon market index prices for modeling.
# Input:  data/raw/market_index_prices.csv
# Output: data/processed/prices_prepared.csv
# Notes:  Filters to APXMIDP (day-ahead), removes invalid rows, and adds basic time features.
def prepare_price_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """
    Prepare price data for downstream feature engineering.

    - Keep only APXMIDP (day-ahead) provider.
    - Parse timestamps, sort chronologically.
    - Add simple calendar/time features.

    Returns:
        Cleaned DataFrame ready for Step 6 feature creation.
    """
    df = pd.read_csv(path)

    # Keep only APX day-ahead index (consistent baseline signal for GB DA price).
    df = df[df["dataProvider"] == "APXMIDP"].copy()

    # Parse startTime and ensure consistent timezone handling.
    df["startTime"] = pd.to_datetime(df["startTime"], errors="coerce", utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Remove invalid rows (note: negative prices can exist; excluded here for a simple baseline).
    df = df.dropna(subset=["startTime", "price"])
    df = df[df["price"] > 0]

    # Sort by time for stable lag/rolling features later.
    df = df.sort_values("startTime").reset_index(drop=True)

    # Time features (simple baseline)
    df["hour"] = df["startTime"].dt.hour
    df["day_of_week"] = df["startTime"].dt.dayofweek
    df["month"] = df["startTime"].dt.month

    # Keep only the columns we need downstream (reduces noise).
    keep_cols = [c for c in ["startTime", "settlementDate", "settlementPeriod", "price", "hour", "day_of_week", "month"] if c in df.columns]
    return df[keep_cols]


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = prepare_price_data()

    print("Rows:", len(df))
    print(df.head())

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved → {OUT_PATH}")