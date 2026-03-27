import requests
import sqlite3
import os
import pandas as pd
from datetime import datetime, timedelta
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

EIA_API_KEY = os.getenv("EIA_API_KEY")
DB_PATH = "data/markets.db"

# EIA series IDs
# WTI Crude: RWTC (daily spot price, dollars per barrel)
# Brent Crude: RBRTE (daily spot price, dollars per barrel)
EIA_SERIES = {
    "wti": "RWTC",
    "brent": "RBRTE",
}


def fetch_oil_prices(start="2021-01-01"):
    """
    Fetch WTI and Brent crude daily spot prices from EIA API.
    Free API key: register at https://www.eia.gov/opendata/
    Takes 2 minutes. Instant activation.
    """
    base_url = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
    all_data = {}

    for name, series_id in EIA_SERIES.items():
        params = {
            "api_key": EIA_API_KEY,
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": series_id,
            "start": start,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": 0,
            "length": 5000,
        }

        try:
            r = requests.get(base_url, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()["response"]["data"]
            df = pd.DataFrame(data)
            df["period"] = pd.to_datetime(df["period"])
            df["price"] = pd.to_numeric(df["value"], errors="coerce")
            all_data[name] = df[["period", "price"]].rename(
                columns={"period": "date", "price": f"{name}_price"}
            ).set_index("date")
            logger.info(f"Fetched {len(df)} {name.upper()} price records")

        except Exception as e:
            logger.error(f"Failed to fetch {name} prices: {e}")

    if all_data:
        combined = pd.concat(all_data.values(), axis=1).reset_index()
        return combined
    return pd.DataFrame()


def save_oil_to_db(df, db_path=DB_PATH):
    """Save oil prices to SQLite."""
    conn = sqlite3.connect(db_path)
    saved = 0

    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT OR REPLACE INTO oil_prices (date, wti_price, brent_price)
                VALUES (?, ?, ?)
            """, (
                str(row["date"].date()),
                row.get("wti_price"),
                row.get("brent_price"),
            ))
            saved += 1
        except Exception as e:
            logger.warning(f"Failed to save oil row: {e}")

    conn.commit()
    conn.close()
    logger.info(f"Saved {saved} oil price records")


if __name__ == "__main__":
    df = fetch_oil_prices(start="2021-01-01")
    if not df.empty:
        save_oil_to_db(df)