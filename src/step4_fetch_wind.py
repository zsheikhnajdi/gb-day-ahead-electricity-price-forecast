import requests
import pandas as pd
from pathlib import Path

OUT_PATH = Path("data/raw/wind_forecast.csv")

BASE_URL = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE_ID = "b2f03146-f05d-4824-a663-3a4f36090c71"


# Step 4 — Fetch Day-ahead Wind Forecast (NESO)
# Purpose: Download GB day-ahead wind forecast data from the NESO CKAN API.
# Approach: Page through the CKAN datastore API using limit/offset until all rows are retrieved.
# Output: data/raw/wind_forecast.csv
# Notes:  Keeps only a timestamp and the wind forecast value (MW) for downstream joins/features.
def fetch_all_wind_forecast(limit: int = 5000) -> pd.DataFrame:
    """
    Fetch all records for the NESO day-ahead wind forecast dataset.

    Args:
        limit: Page size for CKAN datastore pagination.

    Returns:
        DataFrame containing all raw records returned by the API.
    """
    offset = 0
    rows = []

    while True:
        params = {"resource_id": RESOURCE_ID, "limit": limit, "offset": offset}
        r = requests.get(BASE_URL, params=params, timeout=60)
        r.raise_for_status()

        result = r.json().get("result", {})
        records = result.get("records", [])
        total = result.get("total", 0)

        if not records:
            break

        rows.extend(records)
        offset += limit

        if offset >= total:
            break

    return pd.DataFrame(rows)


def prepare_wind_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal cleaning and standardisation for modeling.

    - Parse timestamp to UTC
    - Convert forecast value to numeric
    - Keep only required columns
    """
    # Column names in CKAN datasets can vary slightly; handle safely.
    time_col = "Datetime_GMT" if "Datetime_GMT" in df.columns else None
    value_col = "Incentive_forecast" if "Incentive_forecast" in df.columns else None

    if time_col is None or value_col is None:
        # Return raw df to help debugging if schema changes.
        return df

    df["startTime"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df["windGeneration"] = pd.to_numeric(df[value_col], errors="coerce")

    df = df[["startTime", "windGeneration"]].dropna()
    df = df.sort_values("startTime").drop_duplicates().reset_index(drop=True)
    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw = fetch_all_wind_forecast()
    print("Rows raw:", len(raw))

    df = prepare_wind_forecast(raw)
    print("Rows cleaned:", len(df))
    print(df.head())

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved → {OUT_PATH}")