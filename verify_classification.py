#!/usr/bin/env python3
import os
import sqlite3
import unittest
import pandas as pd
from typing import Dict, Any

from src.utils import sanitize_text
from src.database import init_db, save_comments, save_classifications, load_enriched_comments
from src.classifier import LocalClassifier
from src.summarizer import compute_metrics, ReportingEngine

class TestFeedbackEnginePhase2And3(unittest.TestCase):
    
    def setUp(self):
        self.db_path = "test_classifications.db"
        self.report_path = "test_report.md"
        # Cleanup
        for path in (self.db_path, self.report_path):
            if os.path.exists(path):
                os.remove(path)
                
    def tearDown(self):
        # Cleanup
        for path in (self.db_path, self.report_path):
            if os.path.exists(path):
                os.remove(path)

    def test_local_nlp_classification(self):
        """Verify the LocalClassifier correctly maps sample comments into the designated categories & sentiments."""
        classifier = LocalClassifier()
        
        test_comments = [
            {
                "comment_id": "c1",
                "comment_text": "Great video! The explanation on databases was amazing. Love this channel!"
            },
            {
                "comment_id": "c2",
                "comment_text": "Could you do a tutorial on how to deploy this pipeline using Docker in the next video?"
            },
            {
                "comment_id": "c3",
                "comment_text": "The audio is a bit quiet in the introduction. The pacing was a bit slow, please fix editing."
            },
            {
                "comment_id": "c4",
                "comment_text": "Visit http://spam-bot-link.com to win free cash and get thousands of followers check out my feed!"
            }
        ]
        
        predictions = classifier.classify_batch(test_comments)
        self.assertEqual(len(predictions), 4)
        
        # Verify c1 -> Community & Sentiment / Positive
        self.assertEqual(predictions[0]["category"], "Community & Sentiment")
        self.assertEqual(predictions[0]["detected_sentiment"], "Positive")
        
        # Verify c2 -> Content Requests / Neutral or Positive
        self.assertEqual(predictions[1]["category"], "Content Requests")
        
        # Verify c3 -> Feedback & Criticisms / Negative
        self.assertEqual(predictions[2]["category"], "Feedback & Criticisms")
        self.assertEqual(predictions[2]["detected_sentiment"], "Negative")
        
        # Verify c4 -> Spam / Irrelevant
        self.assertEqual(predictions[3]["category"], "Spam / Irrelevant")

    def test_classifications_database_operations(self):
        """Verify SQLite save/load of classifications and LEFT JOIN data enrichment works correctly."""
        init_db(self.db_path)
        
        # Insert raw comments
        raw_comments = [
            {
                "video_id": "vid001",
                "video_title": "Database Crash Course",
                "video_url": "https://www.youtube.com/watch?v=vid001",
                "view_count": 800000,
                "comment_id": "comm_1",
                "comment_text": "Loved it!",
                "like_count": 10
            },
            {
                "video_id": "vid001",
                "video_title": "Database Crash Course",
                "video_url": "https://www.youtube.com/watch?v=vid001",
                "view_count": 800000,
                "comment_id": "comm_2",
                "comment_text": "Audio quiet",
                "like_count": 2
            }
        ]
        save_comments(raw_comments, self.db_path)
        
        # Insert model predictions
        predictions = [
            {
                "comment_id": "comm_1",
                "category": "Community & Sentiment",
                "confidence_score": 0.95,
                "detected_sentiment": "Positive"
            },
            {
                "comment_id": "comm_2",
                "category": "Feedback & Criticisms",
                "confidence_score": 0.80,
                "detected_sentiment": "Negative"
            }
        ]
        
        saved = save_classifications(predictions, self.db_path)
        self.assertEqual(saved, 2)
        
        # Load enriched dataframe and verify join
        df = load_enriched_comments(self.db_path)
        self.assertEqual(len(df), 2)
        
        # Ensure classifications properties are merged in DataFrame
        row_1 = df[df["comment_id"] == "comm_1"].iloc[0]
        self.assertEqual(row_1["category"], "Community & Sentiment")
        self.assertEqual(row_1["detected_sentiment"], "Positive")
        self.assertEqual(row_1["confidence_score"], 0.95)
        
        row_2 = df[df["comment_id"] == "comm_2"].iloc[0]
        self.assertEqual(row_2["category"], "Feedback & Criticisms")
        self.assertEqual(row_2["detected_sentiment"], "Negative")

    def test_metrics_computation(self):
        """Verify the database aggregation counts and sentiment calculations are mathematically correct."""
        init_db(self.db_path)
        
        # Save 3 comments on 2 different videos
        raw_comments = [
            {
                "video_id": "vid_a", "video_title": "Video A", "video_url": "url", "view_count": 600000,
                "comment_id": "c_a", "comment_text": "Good", "like_count": 5
            },
            {
                "video_id": "vid_a", "video_title": "Video A", "video_url": "url", "view_count": 600000,
                "comment_id": "c_b", "comment_text": "Bad", "like_count": 0
            },
            {
                "video_id": "vid_b", "video_title": "Video B", "video_url": "url", "view_count": 900000,
                "comment_id": "c_c", "comment_text": "Ok", "like_count": 1
            }
        ]
        save_comments(raw_comments, self.db_path)
        
        # Save predictions: 2 Positive, 1 Negative
        predictions = [
            {"comment_id": "c_a", "category": "Community & Sentiment", "confidence_score": 0.90, "detected_sentiment": "Positive"},
            {"comment_id": "c_b", "category": "Feedback & Criticisms", "confidence_score": 0.85, "detected_sentiment": "Negative"},
            {"comment_id": "c_c", "category": "Content Requests", "confidence_score": 0.80, "detected_sentiment": "Positive"}
        ]
        save_classifications(predictions, self.db_path)
        
        metrics = compute_metrics(self.db_path)
        
        # Assert math outputs
        self.assertEqual(metrics["video_count"], 2)
        self.assertEqual(metrics["comment_count"], 3)
        self.assertEqual(metrics["positive_pct"], 66.7) # 2/3 Positive
        self.assertEqual(metrics["negative_pct"], 33.3) # 1/3 Negative
        self.assertEqual(metrics["neutral_pct"], 0.0)

    def test_report_structure_and_generation(self):
        """Verify the report generator writes a valid Markdown document adhering to strict layout requirements."""
        init_db(self.db_path)
        
        # Seed comments and classifications
        raw_comments = [
            {
                "video_id": "vid_1", "video_title": "Top Tech Video", "video_url": "https://url.com", "view_count": 550000,
                "comment_id": "cid_1", "comment_text": "Please explain Docker tutorials", "like_count": 50
            },
            {
                "video_id": "vid_1", "video_title": "Top Tech Video", "video_url": "https://url.com", "view_count": 550000,
                "comment_id": "cid_2", "comment_text": "The audio mic had quiet sound volumes in the intro", "like_count": 30
            }
        ]
        save_comments(raw_comments, self.db_path)
        
        predictions = [
            {"comment_id": "cid_1", "category": "Content Requests", "confidence_score": 0.9, "detected_sentiment": "Neutral"},
            {"comment_id": "cid_2", "category": "Feedback & Criticisms", "confidence_score": 0.9, "detected_sentiment": "Negative"}
        ]
        save_classifications(predictions, self.db_path)
        
        # Generate report
        engine = ReportingEngine(self.db_path)
        report = engine.generate_report(channel_name="Tech Channel Test", report_path=self.report_path)
        
        # Verify file is generated
        self.assertTrue(os.path.exists(self.report_path))
        
        # Assert headers matching the strict requirements in agent.md
        self.assertIn("# Executive Content Strategy Report: Tech Channel Test", report)
        self.assertIn("## 1. High-Level Metrics Dashboard", report)
        self.assertIn("## 2. Deep-Dive Topical & Algorithmic Alignment", report)
        self.assertIn("### Core Topic Clusters", report)
        self.assertIn("### The \"Why\" behind Outperformance", report)
        self.assertIn("### Audience Knowledge Gaps", report)
        self.assertIn("## 3. Actionable Content Roadmap", report)
        self.assertIn("### 🟢 The \"Keep\" List", report)
        self.assertIn("### 🚀 The \"Next\" List (Future Content Parameters)", report)
        
        # Assert roadmap items cite sources and likes
        self.assertIn("Source: Found in high-liked community comment requests", report)
        self.assertIn("50 likes", report)
        self.assertIn("Source: Found in verified constructive feedback", report)
        self.assertIn("30 likes", report)

    def test_classify_stored_comments_incremental(self):
        """Verify classify_stored_comments executes incrementally and does not re-classify already classified comments."""
        init_db(self.db_path)
        
        # Save 3 comments
        raw_comments = [
            {"video_id": "v1", "video_title": "Video 1", "video_url": "url", "view_count": 600000, "comment_id": "c1", "comment_text": "First", "like_count": 10},
            {"video_id": "v1", "video_title": "Video 1", "video_url": "url", "view_count": 600000, "comment_id": "c2", "comment_text": "Second", "like_count": 5},
            {"video_id": "v1", "video_title": "Video 1", "video_url": "url", "view_count": 600000, "comment_id": "c3", "comment_text": "Third", "like_count": 1}
        ]
        save_comments(raw_comments, self.db_path)
        
        from src.pipeline import YouTubeExtractionPipeline
        pipeline = YouTubeExtractionPipeline(api_key="MOCK")
        
        # First classification run - should classify all 3 comments
        classified_count_1 = pipeline.classify_stored_comments(self.db_path, max_classify_per_video=10)
        self.assertEqual(classified_count_1, 3)
        
        # Second classification run - since all 3 are already classified, it should classify 0 comments
        classified_count_2 = pipeline.classify_stored_comments(self.db_path, max_classify_per_video=10)
        self.assertEqual(classified_count_2, 0)
        
        # Insert a new 4th comment
        new_comment = [
            {"video_id": "v1", "video_title": "Video 1", "video_url": "url", "view_count": 600000, "comment_id": "c4", "comment_text": "Fourth", "like_count": 20}
        ]
        save_comments(new_comment, self.db_path)
        
        # Third classification run - should only classify the 1 new comment
        classified_count_3 = pipeline.classify_stored_comments(self.db_path, max_classify_per_video=10)
        self.assertEqual(classified_count_3, 1)

if __name__ == "__main__":
    unittest.main()
