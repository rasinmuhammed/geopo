from transformers import pipeline
import sqlite3
import pandas as pd
from loguru import logger

DB_PATH = "data/markets.db"

finbert = None  # Lazy load — only initialise when needed


def load_finbert():
    global finbert
    if finbert is None:
        logger.info("Loading FinBERT model.")
        finbert = pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            device=-1,          # CPU. Change to device=0 if you have NVIDIA GPU
            max_length=512,
            truncation=True,
        )
        logger.info("FinBERT loaded")
    return finbert


def score_post(text):
    """
    Score a single post.
    Returns: {'label': 'positive'|'negative'|'neutral', 'score': 0-1, 'compound': -1 to +1}
    
    Compound convention:
        positive sentiment → +score (e.g. +0.87)
        negative sentiment → -score (e.g. -0.92)
        neutral sentiment  → 0
    """
    model = load_finbert()

    # Truncate to 512 tokens (BERT hard limit)
    text_clean = str(text)[:1000]  

    try:
        result = model(text_clean)[0]
        label = result["label"]   # 'positive', 'negative', 'neutral'
        score = result["score"]   # Confidence 0-1

        compound = score if label == "positive" else (
            -score if label == "negative" else 0.0
        )

        return {
            "label": label,
            "score": round(score, 4),
            "compound": round(compound, 4),
        }

    except Exception as e:
        logger.warning(f"Sentiment scoring failed: {e}")
        return {"label": "neutral", "score": 0.0, "compound": 0.0}


def score_all_unscored_posts(db_path=DB_PATH, batch_size=50):
    """
    Score all posts in DB that don't have sentiment scores yet.
    Processes in batches.
    """
    conn = sqlite3.connect(db_path)

    # Get unscored posts
    df = pd.read_sql("""
        SELECT id, text FROM posts
        WHERE sentiment_label IS NULL
        ORDER BY timestamp ASC
    """, conn)

    logger.info(f"Scoring {len(df)} unscored posts with FinBERT...")

    updated = 0
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size]

        for _, row in batch.iterrows():
            result = score_post(row["text"])
            conn.execute("""
                UPDATE posts
                SET sentiment_label = ?,
                    sentiment_score = ?,
                    sentiment_compound = ?
                WHERE id = ?
            """, (
                result["label"],
                result["score"],
                result["compound"],
                row["id"],
            ))
            updated += 1

        conn.commit()
        logger.info(f"Progress: {updated}/{len(df)} posts scored")

    conn.close()
    logger.info(f"Sentiment scoring complete. {updated} posts scored.")
    return updated


if __name__ == "__main__":
    score_all_unscored_posts()