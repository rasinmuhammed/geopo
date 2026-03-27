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