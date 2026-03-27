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