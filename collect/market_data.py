import yfinance as yf
import sqlite3
import pandas as pd
from loguru import logger

DB_PATH = "data/markets.db"

TICKERS = {
    "sp500": "^GSPC",
    "dow": "^DJI",
    "nasdaq": "^IXIC",
    "vix": "^VIX",       # Fear index — spikes on geopolitical shocks
}


def fetch_market_data(start="2021-01-01"):
    """
    Fetch daily OHLCV data for S&P 500, Dow, Nasdaq, VIX.
    yfinance is completely free. No API key. No registration.
    """
    frames = {}

    for name, ticker in TICKERS.items():
        try:
            df = yf.download(ticker, start=start, progress=False)
            if df.empty:
                logger.warning(f"No data for {ticker}")
                continue

            # Flatten MultiIndex columns if present (newer yfinance)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]

            frames[name] = df[["Close", "Volume"]].rename(columns={
                "Close": f"{name}_close",
                "Volume": f"{name}_volume",
            })
            logger.info(f"Fetched {len(df)} records for {ticker}")

        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")

    if frames:
        combined = pd.concat(frames.values(), axis=1)
        # Flatten MultiIndex columns on the combined df too
        if isinstance(combined.columns, pd.MultiIndex):
            combined.columns = [col[0] for col in combined.columns]
        combined.index.name = "date"
        return combined.reset_index()

    return pd.DataFrame()


def fetch_intraday(ticker="^GSPC", period="5d", interval="15m"):
    """
    Fetch intraday data for correlation with specific posts.
    Use interval='15m' to detect the $580M 15-minute pattern.
    yfinance provides intraday free for last 60 days.
    """
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    df.index.name = "datetime"
    return df.reset_index()


def save_market_to_db(df, db_path=DB_PATH):
    """Save market data to SQLite."""
    conn = sqlite3.connect(db_path)
    saved = 0

    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT OR REPLACE INTO market_data
                (date, sp500_close, sp500_volume, dow_close, nasdaq_close, vix_close)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                str(pd.to_datetime(row["date"]).date()),
                row.get("sp500_close"),
                row.get("sp500_volume"),
                row.get("dow_close"),
                row.get("nasdaq_close"),
                row.get("vix_close"),
            ))
            saved += 1
        except Exception as e:
            logger.warning(f"Failed to save market row: {e}")

    conn.commit()
    conn.close()
    logger.info(f"Saved {saved} market data records")


if __name__ == "__main__":
    df = fetch_market_data(start="2021-01-01")
    if not df.empty:
        save_market_to_db(df)