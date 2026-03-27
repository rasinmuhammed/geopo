"""
Load Trump Truth Social posts from HuggingFace dataset: chrissoria/trump-truth-social
This dataset has 32,192 posts with pre-computed market impact data.
"""
from datasets import load_dataset
import sqlite3
from loguru import logger

DB_PATH = "data/markets.db"


def load_from_huggingface(db_path=DB_PATH):
    logger.info("Loading dataset from HuggingFace (chrissoria/trump-truth-social)...")
    ds = load_dataset("chrissoria/trump-truth-social")
    split = list(ds.keys())[0]
    data = ds[split]

    logger.info(f"Dataset loaded: {len(data)} posts")

    conn = sqlite3.connect(db_path)
    saved = 0
    skipped = 0

    for row in data:
        text = row.get("text", "")
        if not text or not text.strip():
            skipped += 1
            continue

        post_id = str(row.get("post_id", ""))
        timestamp = row.get("datetime", "")

        # Compute approximate 1h/24h S&P 500 changes from the pre-computed data
        sp500_at = row.get("sp500_at_post")
        sp500_1hr = row.get("sp500_1hr_after")
        sp500_close = row.get("sp500_close")

        sp500_1h_change = None
        sp500_24h_change = None
        if sp500_at and sp500_1hr and sp500_at != 0:
            sp500_1h_change = round(((sp500_1hr - sp500_at) / sp500_at) * 100, 4)
        if sp500_at and sp500_close and sp500_at != 0:
            sp500_24h_change = round(((sp500_close - sp500_at) / sp500_at) * 100, 4)

        try:
            conn.execute("""
                INSERT OR IGNORE INTO posts
                (id, text, timestamp, likes, reposts, sp500_1h_change, sp500_24h_change)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                post_id,
                text,
                timestamp,
                row.get("favourites_count", 0) or 0,
                row.get("reblogs_count", 0) or 0,
                sp500_1h_change,
                sp500_24h_change,
            ))
            if conn.total_changes:
                saved += 1
        except Exception as e:
            logger.warning(f"Failed to save post {post_id}: {e}")

    conn.commit()
    conn.close()
    logger.info(f"Done! Saved {saved} posts, skipped {skipped} empty posts.")


if __name__ == "__main__":
    load_from_huggingface()
