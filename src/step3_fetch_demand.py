import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1/forecast/demand/day-ahead"
OUT_PATH = Path("data/raw/demand_forecast.csv")


# Step 3 — Fetch Day-ahead Demand Forecast
# Purpose: Download GB day-ahead demand forecast data from Elexon BMRS API.
# Approach: Pull data in date chunks and keep raw fields needed for later joins/features.
# Output: data/raw/demand_forecast.csv
# Notes:  Availability/history of this endpoint may be limited; this step is robust to missing columns.
def fetch_demand_history(days_back: int = 120, chunk_days: int = 5) -> pd.DataFrame:
    """
    Fetch day-ahead demand forecast history in small chunks.

    Args:
        days_back: Lookback window in days (relative to current UTC time).
        chunk_days: Number of days per API call.

    Returns:
        DataFrame of demand forecast records (cleaned types, sorted, de-duplicated).
    """
    end = datetime.utcnow()
    start = end - timedelta(days=days_back)

    parts = []
    cur = start

    while cur < end:
        nxt = min(cur + timedelta(days=chunk_days), end)
        print(f"Fetching {cur.date()} → {nxt.date()}")

        params = {
            "from": cur.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "to": nxt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "format": "json",
        }

        r = requests.get(BASE_URL, params=params, timeout=60)
        r.raise_for_status()

        data = r.json().get("data", [])
        if isinstance(data, list) and data:
            parts.append(pd.DataFrame(data))

        cur = nxt

    if not parts:
        return pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)

    # Parse common time field (keep UTC for consistency across the pipeline).
    if "startTime" in df.columns:
        df["startTime"] = pd.to_datetime(df["startTime"], errors="coerce", utc=True)

    # Demand column name can vary across payloads.
    demand_col = next((c for c in ["nationalDemand", "transmissionSystemDemand"] if c in df.columns), None)
    if demand_col:
        df[demand_col] = pd.to_numeric(df[demand_col], errors="coerce")

    # Keep only useful columns if present.
    keep_candidates = [
        "startTime",
        "settlementDate",
        "settlementPeriod",
        "nationalDemand",
        "transmissionSystemDemand",
    ]
    keep = [c for c in keep_candidates if c in df.columns]
    df = df[keep] if keep else df

    # Basic cleaning: drop missing timestamps, sort, de-duplicate.
    if "startTime" in df.columns:
        df = df.dropna(subset=["startTime"]).sort_values("startTime")

    if demand_col and demand_col in df.columns:
        df = df.dropna(subset=[demand_col])

    df = df.drop_duplicates().reset_index(drop=True)
    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = fetch_demand_history(days_back=120, chunk_days=5)

    print("Rows:", len(df))
    print(df.head())

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved → {OUT_PATH}")