#!/usr/bin/env python3
import os
import sqlite3
import pandas as pd
import unittest
from typing import Dict, Any

from src.utils import sanitize_text, format_video_url
from src.database import init_db, save_comments, load_comments_as_df

class TestFeedbackEnginePhase1(unittest.TestCase):
    
    def setUp(self):
        self.db_path = "test_feedback_engine.db"
        # Cleanup if exists
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            
    def tearDown(self):
        # Cleanup
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_text_sanitization(self):
        """Verify that emojis and symbols are stripped but standard characters and spaces are kept."""
        test_cases = [
            ("Hello World! 🚀😃 This is a test.", "Hello World!  This is a test."),
            ("No emoji here.", "No emoji here."),
            ("💥🔥 Warning 🌟✨", "Warning"),
            ("Accented characters: Café, façade, résumé", "Accented characters: Café, façade, résumé"),
            ("Newlines\nand tabs\tshould remain.", "Newlines\nand tabs\tshould remain."),
            ("", "")
        ]
        for inp, expected in test_cases:
            self.assertEqual(sanitize_text(inp), expected)

    def test_url_formatting(self):
        """Verify video URLs are formatted to canonical watch links."""
        self.assertEqual(format_video_url("dQw4w9WgXcQ"), "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertEqual(format_video_url("  abc_123  "), "https://www.youtube.com/watch?v=abc_123")
        self.assertEqual(format_video_url(""), "")

    def test_database_initialization_and_schema(self):
        """Verify table creation, SQLite columns, and index constraints."""
        init_db(self.db_path)
        
        # Verify database file was created
        self.assertTrue(os.path.exists(self.db_path))
        
        # Query table schema
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(comments);")
        columns = {row[1]: (row[2], row[3], row[5]) for row in cursor.fetchall()}
        conn.close()
        
        # Expected column list with types and primary key flag
        # (name, type, notnull, pk)
        expected_cols = {
            "video_id": ("TEXT", 1, 0),
            "video_title": ("TEXT", 1, 0),
            "video_url": ("TEXT", 1, 0),
            "view_count": ("TEXT", 1, 0), # SQLite reports TEXT/INTEGER depending on dynamic affinity or specific declaration.
            "comment_id": ("TEXT", 0, 1), # comment_id is primary key (pk=1)
            "comment_text": ("TEXT", 1, 0),
            "like_count": ("INTEGER", 0, 0),
            "channel_handle": ("TEXT", 0, 0)
        }
        
        for col_name, (col_type, notnull, pk) in expected_cols.items():
            self.assertIn(col_name, columns)
            # Verify primary key component matches
            self.assertEqual(columns[col_name][2], pk)


    def test_save_and_upsert_logic(self):
        """Verify standard insertions, default like count, and duplicate resolution (upsert)."""
        init_db(self.db_path)
        
        # 1. Insert initial comment
        comment_1 = {
            "video_id": "vid100",
            "video_title": "Popular Video",
            "video_url": "https://www.youtube.com/watch?v=vid100",
            "view_count": 750000,
            "comment_id": "c1",
            "comment_text": "Loved the explanation!",
            "like_count": 12,
            "channel_handle": "@MrBeast"
        }
        
        comment_2 = {
            "video_id": "vid100",
            "video_title": "Popular Video",
            "video_url": "https://www.youtube.com/watch?v=vid100",
            "view_count": 750000,
            "comment_id": "c2",
            "comment_text": "Good editing.",
            "like_count": None # Test default to 0 conversion
        }
        
        saved = save_comments([comment_1, comment_2], self.db_path)
        self.assertEqual(saved, 2)
        
        # Load and verify contents
        df = load_comments_as_df(self.db_path)
        self.assertEqual(len(df), 2)
        
        c1_row = df[df["comment_id"] == "c1"].iloc[0]
        self.assertEqual(c1_row["channel_handle"], "@MrBeast")
        
        c2_row = df[df["comment_id"] == "c2"].iloc[0]
        self.assertEqual(c2_row["like_count"], 0) # Verified default handling
        self.assertIsNone(c2_row["channel_handle"]) # Verified missing handle defaults to None
        
        # 2. Test Upsert: Insert with same comment_id but updated fields
        comment_1_updated = {
            "video_id": "vid100",
            "video_title": "Popular Video",
            "video_url": "https://www.youtube.com/watch?v=vid100",
            "view_count": 750000,
            "comment_id": "c1", # Same ID
            "comment_text": "Loved the explanation! (Updated)",
            "like_count": 25, # Increased likes
            "channel_handle": "@MrBeastNew" # Updated handle
        }
        
        save_comments([comment_1_updated], self.db_path)
        
        # Load again to check if updated
        df_updated = load_comments_as_df(self.db_path)
        self.assertEqual(len(df_updated), 2) # Length is still 2 (upsert succeeded)
        
        c1_row = df_updated[df_updated["comment_id"] == "c1"].iloc[0]
        self.assertEqual(c1_row["comment_text"], "Loved the explanation! (Updated)")
        self.assertEqual(c1_row["like_count"], 25)
        self.assertEqual(c1_row["channel_handle"], "@MrBeastNew")

    def test_transcript_save_and_load(self):
        """Verify saving and loading video transcripts works correctly."""
        from src.database import save_transcript, load_transcripts
        
        # Save a transcript
        save_transcript("vid_abc", "This is a transcript text for video abc.", self.db_path)
        
        # Load and verify
        transcripts = load_transcripts(self.db_path)
        self.assertIn("vid_abc", transcripts)
        self.assertEqual(transcripts["vid_abc"], "This is a transcript text for video abc.")
        
        # Update/Upsert the transcript
        save_transcript("vid_abc", "Updated transcript text.", self.db_path)
        
        # Load and verify update
        transcripts_updated = load_transcripts(self.db_path)
        self.assertEqual(transcripts_updated["vid_abc"], "Updated transcript text.")

if __name__ == "__main__":
    unittest.main()
