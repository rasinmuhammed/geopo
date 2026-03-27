import sqlite3
import pandas as pd
from loguru import logger
import os

DB_PATH = "data/markets.db"
CSV_PATH = "data/classified_posts.csv"

def import_kaggle_results(csv_path=CSV_PATH, db_path=DB_PATH):
    if not os.path.exists(csv_path):
        logger.error(f"Cannot find {csv_path}. Please download it from Kaggle and place it in the data/ folder.")
        return

    logger.info(f"Loading results from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    conn = sqlite3.connect(db_path)
    
    updated = 0
    for _, row in df.iterrows():
        try:
            conn.execute("""
                UPDATE posts 
                SET primary_topic = ?, 
                    topic_confidence = ?
                WHERE id = ?
            """, (
                row['primary_topic'],
                row['topic_confidence'],
                str(row['id'])
            ))
            updated += 1
            if updated % 1000 == 0:
                conn.commit()
                logger.info(f"Imported {updated}/{len(df)} records...")
        except Exception as e:
            logger.warning(f"Failed to update post {row['id']}: {e}")
            
    conn.commit()
    conn.close()
    logger.info(f"Import complete! Successfully updated {updated} posts with Kaggle AI topics.")

if __name__ == "__main__":
    import_kaggle_results()
