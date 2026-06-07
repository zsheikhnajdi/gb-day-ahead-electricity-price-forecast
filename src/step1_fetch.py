import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index"
OUT_PATH = Path("data/raw/market_index_prices.csv")


# Step 1 — Fetch Elexon Market Index Prices (GB)
# Purpose: Download recent GB wholesale market index prices from the Elexon BMRS API.
# Approach: Pull data in small date chunks to avoid large responses/timeouts.
# Output: data/raw/market_index_prices.csv
# Notes: Minimal cleaning is applied here; filtering and feature prep happens in Step 2.
def fetch_market_index_history(days_back: int = 120, chunk_days: int = 5) -> pd.DataFrame:
    """
    Fetch market index price history from the Elexon BMRS API.

    Args:
        days_back: Lookback window in days (relative to current UTC time).
        chunk_days: Number of days per API call (smaller chunks reduce failure risk).

    Returns:
        DataFrame with raw market index records (minimal type cleaning only).
    """
    end = datetime.utcnow()
    start = end - timedelta(days=days_back)

    all_dfs = []
    current = start

    while current < end:
        chunk_end = min(current + timedelta(days=chunk_days), end)
        print(f"Fetching {current.date()} → {chunk_end.date()}")

        params = {
            "from": current.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "to": chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "format": "json",
        }

        # Fetch a small time window to keep responses manageable and reduce API failures.
        r = requests.get(BASE_URL, params=params, timeout=30)
        r.raise_for_status()

        data = r.json().get("data", [])
        df = pd.DataFrame(data)

        if not df.empty:
            all_dfs.append(df)

        current = chunk_end

    if not all_dfs:
        return pd.DataFrame()

    final_df = pd.concat(all_dfs, ignore_index=True)

    # Convert key fields to consistent types for downstream processing.
    if "startTime" in final_df.columns:
        final_df["startTime"] = pd.to_datetime(final_df["startTime"], errors="coerce", utc=True)
    if "price" in final_df.columns:
        final_df["price"] = pd.to_numeric(final_df["price"], errors="coerce")

    # Keep output stable and avoid duplicates across chunks.
    if "startTime" in final_df.columns:
        final_df = final_df.dropna(subset=["startTime"]).sort_values("startTime")

    final_df = final_df.drop_duplicates().reset_index(drop=True)

    return final_df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = fetch_market_index_history(days_back=120, chunk_days=5)

    print("Rows:", len(df))
    print(df.head())

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved → {OUT_PATH}")