from transformers import pipeline
import sqlite3
import pandas as pd
from loguru import logger

DB_PATH = "data/markets.db"

bart_classifier = None


def load_classifier():
    global bart_classifier
    if bart_classifier is None:
        logger.info("Loading zero-shot classifier (distilbart-mnli)...")
        bart_classifier = pipeline(
            "zero-shot-classification",
            model="valhalla/distilbart-mnli-12-3",
            device=-1,
        )
        logger.info("Classifier loaded")
    return bart_classifier

GEOPOLITICAL_TOPICS = [
    # --- Energy & Oil ---
    "Iran nuclear deal oil sanctions",
    "OPEC oil production cuts",
    
    # --- Trade & Economy ---
    "China trade war tariffs",
    "Federal Reserve interest rates economy",
    "Tariffs imports trade deficit",
    "US economy jobs GDP growth",
    "Cryptocurrency Bitcoin digital assets",
    
    # --- Military & Conflict ---
    "Russia Ukraine war energy prices",
    "Middle East conflict military",
    "North Korea threats military",
    "Israel Palestine Gaza conflict",
    
    # --- Domestic Politics ---
    "Immigration border wall policy",
    "Election campaign political rally",
    "Legal investigation court indictment",
    "Media criticism fake news attacks",
    
    # --- Diplomacy ---
    "NATO alliance European defense",
    "India trade technology partnership",
]


def classify_post(text):
    """
    Classify a post into geopolitical topics.
    Returns primary topic and confidence scores for all topics.
    """
    model = load_classifier()

    try:
        result = model(
            str(text)[:512],
            GEOPOLITICAL_TOPICS,
            multi_label=False,  # One primary topic
        )

        return {
            "primary_topic": result["labels"][0],
            "topic_confidence": round(result["scores"][0], 4),
            "all_topics": dict(zip(result["labels"], [round(s, 4) for s in result["scores"]])),
        }

    except Exception as e:
        logger.warning(f"Topic classification failed: {e}")
        return {
            "primary_topic": "Other",
            "topic_confidence": 0.0,
            "all_topics": {},
        }


def classify_all_unclassified_posts(db_path=DB_PATH, batch_size=20):
    """Classify all posts without topic labels."""
    conn = sqlite3.connect(db_path)

    df = pd.read_sql("""
        SELECT id, text FROM posts
        WHERE primary_topic IS NULL
        ORDER BY timestamp ASC
    """, conn)

    logger.info(f"Classifying {len(df)} posts...")

    updated = 0
    for _, row in df.iterrows():
        result = classify_post(row["text"])
        conn.execute("""
            UPDATE posts
            SET primary_topic = ?,
                topic_confidence = ?
            WHERE id = ?
        """, (
            result["primary_topic"],
            result["topic_confidence"],
            row["id"],
        ))

        updated += 1
        if updated % 20 == 0:
            conn.commit()
            logger.info(f"Classified {updated}/{len(df)} posts")

    conn.commit()
    conn.close()
    logger.info(f"Topic classification complete. {updated} posts classified.")


if __name__ == "__main__":
    classify_all_unclassified_posts()