import sqlite3
import os
import logging
import pandas as pd
from typing import List, Dict, Any, Optional

# Configure logger
logger = logging.getLogger("feedback_engine.database")

def init_db(db_path: str = "feedback_engine.db") -> None:
    """
    Initializes the SQLite database and creates the comments, classifications,
    and transcripts tables if they do not exist, enforcing strict constraints and foreign keys.
    """
    logger.debug(f"Initializing database at: '{db_path}'")
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        logger.info(f"Creating database directory: '{db_dir}'")
        os.makedirs(db_dir)
        
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            cursor = conn.cursor()
            
            # 1. Enforce schema for raw comments
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS comments (
                    video_id TEXT NOT NULL,
                    video_title TEXT NOT NULL,
                    video_url TEXT NOT NULL,
                    view_count INTEGER NOT NULL,
                    comment_id TEXT PRIMARY KEY,
                    comment_text TEXT NOT NULL,
                    like_count INTEGER DEFAULT 0,
                    channel_handle TEXT
                );
            """)
            
            # Migration check: add channel_handle column if missing
            cursor.execute("PRAGMA table_info(comments);")
            columns = [row[1] for row in cursor.fetchall()]
            if "channel_handle" not in columns:
                logger.info("Adding channel_handle column to comments table")
                cursor.execute("ALTER TABLE comments ADD COLUMN channel_handle TEXT;")
            
            # 2. Create the classifications table for model predictions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS classifications (
                    comment_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL CHECK (
                        category IN ('Feedback & Criticisms', 'Content Requests', 'Community & Sentiment', 'Spam / Irrelevant')
                    ),
                    confidence_score REAL NOT NULL,
                    detected_sentiment TEXT NOT NULL CHECK (
                        detected_sentiment IN ('Positive', 'Negative', 'Neutral')
                    ),
                    FOREIGN KEY(comment_id) REFERENCES comments(comment_id) ON DELETE CASCADE
                );
            """)
            
            # 3. Create the transcripts table for video transcripts
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS transcripts (
                    video_id TEXT PRIMARY KEY,
                    transcript_text TEXT NOT NULL
                );
            """)
            
            # Create indexes for fast filtering
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_video_id ON comments(video_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_class_comment_id ON classifications(comment_id);")
        logger.debug("Database schemas and indexes checked/initialized successfully.")
    except sqlite3.Error as e:
        logger.error(f"Error initializing SQLite database: {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def save_comments(comments: List[Dict[str, Any]], db_path: str = "feedback_engine.db") -> int:
    """
    Saves a list of comment dictionaries to the database using an upsert (INSERT OR REPLACE) strategy.
    """
    if not comments:
        logger.debug("No comments provided to save.")
        return 0
        
    logger.info(f"Saving {len(comments)} comments to database '{db_path}'...")
    init_db(db_path)
    
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            
            query = """
                INSERT OR REPLACE INTO comments (
                    video_id,
                    video_title,
                    video_url,
                    view_count,
                    comment_id,
                    comment_text,
                    like_count,
                    channel_handle
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """
            
            records = []
            for c in comments:
                like_count = c.get("like_count", 0)
                if like_count is None:
                    like_count = 0
                    
                records.append((
                    c["video_id"],
                    c["video_title"],
                    c["video_url"],
                    c["view_count"],
                    c["comment_id"],
                    c["comment_text"],
                    like_count,
                    c.get("channel_handle")
                ))
                
            cursor.executemany(query, records)
        logger.debug(f"Successfully bulk-inserted/updated {len(comments)} comments in database.")
        return len(comments)
    except sqlite3.Error as e:
        logger.error(f"Failed to bulk-insert comments into database: {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def save_classifications(classifications: List[Dict[str, Any]], db_path: str = "feedback_engine.db") -> int:
    """
    Saves a list of classification dictionaries to the classifications table.
    Uses INSERT OR REPLACE to update predictions dynamically.
    """
    if not classifications:
        logger.debug("No classifications provided to save.")
        return 0
        
    logger.info(f"Saving {len(classifications)} classifications to database '{db_path}'...")
    init_db(db_path)
    
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            cursor = conn.cursor()
            
            query = """
                INSERT OR REPLACE INTO classifications (
                    comment_id,
                    category,
                    confidence_score,
                    detected_sentiment
                ) VALUES (?, ?, ?, ?);
            """
            
            records = [
                (
                    cl["comment_id"],
                    cl["category"],
                    float(cl.get("confidence_score", 1.0)),
                    cl["detected_sentiment"]
                )
                for cl in classifications
            ]
            
            cursor.executemany(query, records)
        logger.debug(f"Successfully bulk-inserted/updated {len(classifications)} predictions in classifications table.")
        return len(classifications)
    except sqlite3.Error as e:
        logger.error(f"Failed to bulk-insert classifications into database: {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def load_comments_as_df(db_path: str = "feedback_engine.db") -> pd.DataFrame:
    """
    Loads all saved comments from the SQLite database as a Pandas DataFrame.
    """
    logger.debug(f"Loading comments from database: '{db_path}' as Pandas DataFrame.")
    if not os.path.exists(db_path):
        logger.warning(f"Database file '{db_path}' does not exist. Returning empty DataFrame.")
        return pd.DataFrame(columns=[
            "video_id", "video_title", "video_url", "view_count",
            "comment_id", "comment_text", "like_count", "channel_handle"
        ])
        
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM comments;", conn)
        logger.debug(f"Successfully loaded {len(df)} comment records into DataFrame.")
        return df
    except sqlite3.Error as e:
        logger.error(f"Failed to load comments as DataFrame: {e}", exc_info=True)
        return pd.DataFrame()
    finally:
        conn.close()

def load_enriched_comments(db_path: str = "feedback_engine.db", video_id: Optional[str] = None) -> pd.DataFrame:
    """
    Loads comments joined with their model classifications as a Pandas DataFrame.
    If video_id is specified, loads comments only for that video.
    """
    logger.debug(f"Loading enriched comments (comments JOIN classifications) from '{db_path}' (video_id={video_id}).")
    if not os.path.exists(db_path):
        logger.warning(f"Database file '{db_path}' does not exist. Returning empty DataFrame.")
        return pd.DataFrame()
        
    conn = sqlite3.connect(db_path)
    try:
        query = """
            SELECT 
                c.video_id, 
                c.video_title, 
                c.video_url, 
                c.view_count,
                c.comment_id, 
                c.comment_text, 
                c.like_count,
                c.channel_handle,
                cl.category, 
                cl.confidence_score, 
                cl.detected_sentiment
            FROM comments c
            LEFT JOIN classifications cl ON c.comment_id = cl.comment_id
        """
        
        if video_id:
            query += " WHERE c.video_id = ?;"
            df = pd.read_sql_query(query, conn, params=[video_id])
        else:
            query += ";"
            df = pd.read_sql_query(query, conn)
            
        logger.debug(f"Successfully loaded {len(df)} enriched comment records into DataFrame.")
        return df
    except sqlite3.Error as e:
        logger.error(f"Failed to load enriched comments as DataFrame: {e}", exc_info=True)
        return pd.DataFrame()
    finally:
        conn.close()

def save_transcript(video_id: str, transcript_text: str, db_path: str = "feedback_engine.db") -> None:
    """
    Saves a video transcript to the database using an upsert (INSERT OR REPLACE) strategy.
    """
    logger.info(f"Saving transcript for video '{video_id}' to database '{db_path}'...")
    init_db(db_path)
    
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO transcripts (video_id, transcript_text)
                VALUES (?, ?);
            """, (video_id, transcript_text))
        logger.debug(f"Successfully saved transcript for video '{video_id}'.")
    except sqlite3.Error as e:
        logger.error(f"Failed to save transcript for video '{video_id}': {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def load_transcripts(db_path: str = "feedback_engine.db") -> Dict[str, str]:
    """
    Loads all transcripts from the SQLite database as a dictionary mapping video_id to transcript_text.
    """
    logger.debug(f"Loading transcripts from database: '{db_path}'")
    if not os.path.exists(db_path):
        return {}
        
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT video_id, transcript_text FROM transcripts;")
        rows = cursor.fetchall()
        return {row[0]: row[1] for row in rows}
    except sqlite3.Error as e:
        logger.error(f"Failed to load transcripts: {e}", exc_info=True)
        return {}
    finally:
        conn.close()
