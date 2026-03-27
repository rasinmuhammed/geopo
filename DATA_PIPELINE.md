# DATA_PIPELINE.md
## All Four Data Streams — Complete Code

---

## Stream 1: Trump Posts (Truth Social)

### collect/trump_posts.py

```python
import requests
import sqlite3
import os
from datetime import datetime
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

SCRAPECREATORS_KEY = os.getenv("SCRAPECREATORS_API_KEY")
DB_PATH = "data/markets.db"


def fetch_trump_posts(limit=50):
    """
    Fetch latest posts from @realDonaldTrump on Truth Social.
    ScrapeCreators free tier: 100 calls/month.
    """
    url = "https://api.scrapecreators.com/v1/truthsocial/user/posts"
    headers = {"x-api-key": SCRAPECREATORS_KEY}
    params = {
        "handle": "realDonaldTrump",
        "limit": limit
    }

    try:
        response = requests.get(url, headers=headers, params=params, timeout=30)
        response.raise_for_status()
        posts = response.json().get("posts", [])

        cleaned = []
        for p in posts:
            cleaned.append({
                "id": p["id"],
                "text": p.get("content", ""),
                "timestamp": p.get("created_at"),
                "likes": p.get("favourites_count", 0),
                "reposts": p.get("reblogs_count", 0),
            })

        logger.info(f"Fetched {len(cleaned)} Trump posts")
        return cleaned

    except Exception as e:
        logger.error(f"Failed to fetch Trump posts: {e}")
        return []


def load_historical_posts_from_csv(csv_path):
    """
    Load historical Trump Truth Social posts from CSV.
    Download archive from: https://www.thetrumparchive.com/
    or HuggingFace datasets: ajay-rai/trump-truth-social
    
    Expected CSV columns: id, text, timestamp, likes, reposts
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    # Normalise column names — archive may use different names
    column_map = {
        "content": "text",
        "body": "text",
        "created_at": "timestamp",
        "date": "timestamp",
        "favourites_count": "likes",
        "reblogs_count": "reposts",
    }
    df = df.rename(columns=column_map)

    required = ["id", "text", "timestamp"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["likes"] = df.get("likes", 0).fillna(0).astype(int)
    df["reposts"] = df.get("reposts", 0).fillna(0).astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    logger.info(f"Loaded {len(df)} historical posts from {csv_path}")
    return df.to_dict("records")


def save_posts_to_db(posts, db_path=DB_PATH):
    """Save posts to SQLite. Skips duplicates by id."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    saved = 0
    for post in posts:
        try:
            cursor.execute("""
                INSERT OR IGNORE INTO posts (id, text, timestamp, likes, reposts)
                VALUES (?, ?, ?, ?, ?)
            """, (
                post["id"],
                post["text"],
                post["timestamp"],
                post.get("likes", 0),
                post.get("reposts", 0),
            ))
            if cursor.rowcount > 0:
                saved += 1
        except Exception as e:
            logger.warning(f"Failed to save post {post.get('id')}: {e}")

    conn.commit()
    conn.close()
    logger.info(f"Saved {saved} new posts to DB")
    return saved


if __name__ == "__main__":
    posts = fetch_trump_posts(limit=50)
    save_posts_to_db(posts)
```

---

## Stream 2: Oil Prices (EIA API)

### collect/oil_prices.py

```python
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
```

---

## Stream 3: Stock Market (yfinance)

### collect/market_data.py

```python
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

            frames[name] = df[["Close", "Volume"]].rename(columns={
                "Close": f"{name}_close",
                "Volume": f"{name}_volume",
            })
            logger.info(f"Fetched {len(df)} records for {ticker}")

        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")

    if frames:
        combined = pd.concat(frames.values(), axis=1)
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
```

---

## Database Initialisation

### collect/init_db.py

```python
import sqlite3
import os

DB_PATH = "data/markets.db"


def init_database():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS posts (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            likes INTEGER DEFAULT 0,
            reposts INTEGER DEFAULT 0,
            sentiment_label TEXT,
            sentiment_score REAL,
            sentiment_compound REAL,
            primary_topic TEXT,
            topic_confidence REAL,
            sp500_1h_change REAL,
            sp500_6h_change REAL,
            sp500_24h_change REAL,
            oil_1h_change REAL,
            oil_6h_change REAL,
            oil_24h_change REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS oil_prices (
            date DATE PRIMARY KEY,
            wti_price REAL,
            brent_price REAL
        );

        CREATE TABLE IF NOT EXISTS market_data (
            date DATE PRIMARY KEY,
            sp500_close REAL,
            sp500_volume INTEGER,
            dow_close REAL,
            nasdaq_close REAL,
            vix_close REAL
        );

        CREATE TABLE IF NOT EXISTS correlations (
            computed_at DATETIME PRIMARY KEY,
            pearson_r REAL,
            granger_p_value REAL,
            granger_significant BOOLEAN,
            posts_analysed INTEGER,
            major_moves_preceded INTEGER,
            pct_moves_preceded REAL
        );

        CREATE INDEX IF NOT EXISTS idx_posts_timestamp ON posts(timestamp);
        CREATE INDEX IF NOT EXISTS idx_posts_topic ON posts(primary_topic);
        CREATE INDEX IF NOT EXISTS idx_posts_sentiment ON posts(sentiment_compound);
    """)

    conn.commit()
    conn.close()
    print("Database initialised at", DB_PATH)


if __name__ == "__main__":
    init_database()
```

---

## Run Order

```bash
# Step 1: Initialise database
python collect/init_db.py

# Step 2: Fetch all market data (runs in ~30 seconds)
python collect/market_data.py

# Step 3: Fetch oil prices (runs in ~10 seconds)
python collect/oil_prices.py

# Step 4: Fetch latest Trump posts
python collect/trump_posts.py

# Step 5: Load historical archive (download CSV first from thetrumparchive.com)
# python -c "from collect.trump_posts import load_historical_posts_from_csv, save_posts_to_db; save_posts_to_db(load_historical_posts_from_csv('data/trump_archive.csv'))"
```
