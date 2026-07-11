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

            # Migration check: add reply-tracking columns if missing (for comment-reply scraping)
            if "is_reply" not in columns:
                logger.info("Adding is_reply column to comments table")
                cursor.execute("ALTER TABLE comments ADD COLUMN is_reply INTEGER DEFAULT 0;")
            if "parent_comment_id" not in columns:
                logger.info("Adding parent_comment_id column to comments table")
                cursor.execute("ALTER TABLE comments ADD COLUMN parent_comment_id TEXT;")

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

            # 4. Create the channels table tracking your own channel vs. tracked competitors
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS channels (
                    channel_handle TEXT PRIMARY KEY,
                    channel_id TEXT,
                    channel_title TEXT,
                    role TEXT NOT NULL CHECK (role IN ('own', 'competitor'))
                );
            """)

            # 5. Create the videos table: one row per scraped video, carrying view_count and
            # published_at so downstream reporting can rank topics by view-outperformance and
            # velocity (views per day since publish) instead of only raw comment-mention counts.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    channel_handle TEXT,
                    video_title TEXT NOT NULL,
                    video_url TEXT NOT NULL,
                    view_count INTEGER NOT NULL,
                    published_at TEXT,
                    scraped_at TEXT
                );
            """)

            # 6. Create the topic_signals table: a cache of external market-demand signals
            # (YouTube autocomplete, Google Trends, YouTube search saturation) keyed by keyword,
            # so repeated report generations don't re-fetch the same external data every time.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS topic_signals (
                    keyword TEXT PRIMARY KEY,
                    autocomplete_json TEXT,
                    trend_direction TEXT,
                    trend_avg_interest REAL,
                    search_result_count INTEGER,
                    search_top_titles_json TEXT,
                    search_top_median_views INTEGER,
                    fetched_at TEXT
                );
            """)

            # Create indexes for fast filtering
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_video_id ON comments(video_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_class_comment_id ON classifications(comment_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_channel_handle ON comments(channel_handle);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_videos_channel_handle ON videos(channel_handle);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_comments_parent ON comments(parent_comment_id);")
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
                    channel_handle,
                    is_reply,
                    parent_comment_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                    c.get("channel_handle"),
                    1 if c.get("parent_comment_id") else 0,
                    c.get("parent_comment_id")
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

def save_channel_info(channel_handle: str, channel_id: str, channel_title: str, role: str, db_path: str = "feedback_engine.db") -> None:
    """
    Registers a tracked channel (your own channel or a competitor) using an upsert strategy.
    """
    logger.info(f"Saving channel registry entry: handle='{channel_handle}', role='{role}' in database '{db_path}'...")
    init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO channels (channel_handle, channel_id, channel_title, role)
                VALUES (?, ?, ?, ?);
            """, (channel_handle, channel_id, channel_title, role))
        logger.debug(f"Successfully saved channel registry entry for '{channel_handle}'.")
    except sqlite3.Error as e:
        logger.error(f"Failed to save channel registry entry for '{channel_handle}': {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def load_channels(db_path: str = "feedback_engine.db") -> List[Dict[str, str]]:
    """
    Loads all tracked channels (own + competitors) from the channels registry table.
    """
    logger.debug(f"Loading tracked channels from database: '{db_path}'")
    if not os.path.exists(db_path):
        return []

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT channel_handle, channel_id, channel_title, role FROM channels;")
        rows = cursor.fetchall()
        return [
            {"channel_handle": r[0], "channel_id": r[1], "channel_title": r[2], "role": r[3]}
            for r in rows
        ]
    except sqlite3.Error as e:
        logger.error(f"Failed to load tracked channels: {e}", exc_info=True)
        return []
    finally:
        conn.close()

def save_videos(videos: List[Dict[str, Any]], db_path: str = "feedback_engine.db") -> int:
    """
    Saves a list of video metadata dictionaries (video_id, channel_handle, video_title, video_url,
    view_count, published_at, scraped_at) using an upsert strategy. Powers view-outperformance and
    velocity scoring, which need one row per video rather than the denormalized per-comment copies
    in the `comments` table.
    """
    if not videos:
        logger.debug("No videos provided to save.")
        return 0

    logger.info(f"Saving {len(videos)} video records to database '{db_path}'...")
    init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT OR REPLACE INTO videos (
                    video_id, channel_handle, video_title, video_url, view_count, published_at, scraped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """, [
                (
                    v["video_id"], v.get("channel_handle"), v["video_title"], v["video_url"],
                    v["view_count"], v.get("published_at"), v.get("scraped_at")
                )
                for v in videos
            ])
        logger.debug(f"Successfully bulk-inserted/updated {len(videos)} video records.")
        return len(videos)
    except sqlite3.Error as e:
        logger.error(f"Failed to bulk-insert videos into database: {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def load_videos(db_path: str = "feedback_engine.db", channel_handle: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Loads video metadata rows, optionally scoped to a single channel_handle.
    """
    logger.debug(f"Loading videos from database: '{db_path}' (channel_handle={channel_handle})")
    if not os.path.exists(db_path):
        return []

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        if channel_handle:
            cursor.execute(
                "SELECT video_id, channel_handle, video_title, video_url, view_count, published_at, scraped_at FROM videos WHERE channel_handle = ?;",
                (channel_handle,)
            )
        else:
            cursor.execute("SELECT video_id, channel_handle, video_title, video_url, view_count, published_at, scraped_at FROM videos;")
        rows = cursor.fetchall()
        return [
            {
                "video_id": r[0], "channel_handle": r[1], "video_title": r[2], "video_url": r[3],
                "view_count": r[4], "published_at": r[5], "scraped_at": r[6]
            }
            for r in rows
        ]
    except sqlite3.Error as e:
        logger.error(f"Failed to load videos: {e}", exc_info=True)
        return []
    finally:
        conn.close()

def save_topic_signal(signal: Dict[str, Any], db_path: str = "feedback_engine.db") -> None:
    """
    Upserts a single external topic-signal cache row (autocomplete/trends/search-saturation data
    for one keyword).
    """
    logger.info(f"Saving topic signal cache for keyword='{signal.get('keyword')}' in database '{db_path}'...")
    init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO topic_signals (
                    keyword, autocomplete_json, trend_direction, trend_avg_interest,
                    search_result_count, search_top_titles_json, search_top_median_views, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                signal["keyword"],
                signal.get("autocomplete_json"),
                signal.get("trend_direction"),
                signal.get("trend_avg_interest"),
                signal.get("search_result_count"),
                signal.get("search_top_titles_json"),
                signal.get("search_top_median_views"),
                signal.get("fetched_at"),
            ))
        logger.debug(f"Successfully saved topic signal cache for '{signal.get('keyword')}'.")
    except sqlite3.Error as e:
        logger.error(f"Failed to save topic signal cache for '{signal.get('keyword')}': {e}", exc_info=True)
        raise e
    finally:
        conn.close()

def load_topic_signals(db_path: str = "feedback_engine.db") -> Dict[str, Dict[str, Any]]:
    """
    Loads all cached external topic signals as a dict keyed by keyword.
    """
    logger.debug(f"Loading topic signals from database: '{db_path}'")
    if not os.path.exists(db_path):
        return {}

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT keyword, autocomplete_json, trend_direction, trend_avg_interest,
                   search_result_count, search_top_titles_json, search_top_median_views, fetched_at
            FROM topic_signals;
        """)
        rows = cursor.fetchall()
        return {
            r[0]: {
                "keyword": r[0], "autocomplete_json": r[1], "trend_direction": r[2],
                "trend_avg_interest": r[3], "search_result_count": r[4],
                "search_top_titles_json": r[5], "search_top_median_views": r[6], "fetched_at": r[7]
            }
            for r in rows
        }
    except sqlite3.Error as e:
        logger.error(f"Failed to load topic signals: {e}", exc_info=True)
        return {}
    finally:
        conn.close()
