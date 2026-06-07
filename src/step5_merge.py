import pandas as pd
from pathlib import Path

PRICE_PATH = Path("data/processed/prices_prepared.csv")
OUT_PATH = Path("data/processed/model_dataset.csv")


# Step 5 — Build Modeling Dataset
# Purpose: Create the final dataset used for feature engineering and training.
# Approach: Use price data as the backbone (reliable historical coverage).
# Output: data/processed/model_dataset.csv
# Notes:  Demand/wind are not merged in this baseline due to incomplete historical data.
def build_model_dataset(price_path: Path = PRICE_PATH) -> pd.DataFrame:
    """
    Build the model dataset using prepared price data.

    - Ensure consistent types for keys
    - Sort chronologically for time-series features
    - Keep price as the core signal (baseline approach)

    Returns:
        Clean DataFrame ready for feature engineering (Step 6).
    """
    price = pd.read_csv(price_path)

    # Parse time and ensure correct ordering.
    if "startTime" in price.columns:
        price["startTime"] = pd.to_datetime(price["startTime"], errors="coerce", utc=True)

    # Ensure consistent keys/types.
    if "settlementDate" in price.columns:
        price["settlementDate"] = pd.to_datetime(price["settlementDate"], errors="coerce").dt.date

    if "settlementPeriod" in price.columns:
        price["settlementPeriod"] = pd.to_numeric(price["settlementPeriod"], errors="coerce")

    # Drop invalid rows.
    price = price.dropna(subset=["startTime", "settlementPeriod"])
    price["settlementPeriod"] = price["settlementPeriod"].astype(int)

    # Sort for stable lag/rolling features.
    price = price.sort_values("startTime").reset_index(drop=True)

    df = price.copy()

    print("model_dataset rows:", len(df))
    if "settlementDate" in df.columns:
        print("date range:", df["settlementDate"].min(), "->", df["settlementDate"].max())

    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = build_model_dataset()
    df.to_csv(OUT_PATH, index=False)

    print(f"Saved → {OUT_PATH}")