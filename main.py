#!/usr/bin/env python3
import argparse
import os
import sys
import logging
from dotenv import load_dotenv, find_dotenv

from src.pipeline import YouTubeExtractionPipeline
from src.summarizer import ReportingEngine

def setup_logging(verbose: bool = False) -> None:
    """
    Sets up logging to both the console (stderr) and a persistent log file (pipeline.log).
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    # Get root logger and set its minimum level
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear any pre-existing handlers to prevent duplicated logs
    root_logger.handlers = []
    
    # Formatter for consistent timestamps and messages
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # 1. Console Handler (Prints to standard terminal output)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)
    
    # 2. Persistent File Handler (Saves logs to pipeline.log)
    log_file = "pipeline.log"
    try:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        root_logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not initialize log file '{log_file}': {e}", file=sys.stderr)

def main() -> None:
    load_dotenv()
    
    parser = argparse.ArgumentParser(
        description="YouTube Feedback Engine - Data Extraction, NLP Classification & Strategy Reporting Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Extraction parameters
    parser.add_argument(
        "-c", "--channel",
        help="YouTube channel handle (e.g., '@MrBeast') or 24-character Channel ID (starts with 'UC')"
    )
    parser.add_argument(
        "-t", "--threshold",
        type=int,
        default=500000,
        help="View count threshold to filter high-performing videos"
    )
    parser.add_argument(
        "-l", "--limit",
        type=int,
        default=500,
        help="Max number of top-level comments to scrape per video"
    )
    
    # Classification & Reporting parameters
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Execute NLP classification on scraped comments in the database"
    )
    parser.add_argument(
        "--max-classify",
        type=int,
        default=1000,
        help="Maximum comments to classify per video (prioritized by highest likes first)"
    )
    parser.add_argument(
        "--summarize",
        nargs="?",
        const="report.md",
        help="Generate executive strategy report. Can specify target output path (defaults to 'report.md' if flag passed)"
    )
    parser.add_argument(
        "--insights-path",
        default="video_insights.md",
        help="Path to save the video insights report mapping requests and sentiments"
    )
    
    # Configuration parameters
    parser.add_argument(
        "-d", "--db",
        default="feedback_engine.db",
        help="Path to SQLite database file"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable detailed debug logging to standard output"
    )
    parser.add_argument(
        "--api-key",
        help="Google YouTube Data API v3 Key (can also be set via YOUTUBE_API_KEY environment variable)"
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    # Basic parameter validation
    if not args.channel and not args.classify and not args.summarize:
        print("Error: No actions specified.", file=sys.stderr)
        print("Please provide a --channel to scrape, or pass the --classify or --summarize flags.", file=sys.stderr)
        sys.exit(1)
        
    print("=" * 70)
    print("                YouTube Feedback Engine - Pipeline")
    print("=" * 70)
    if args.channel:
        print(f"Action:          Scrape Channel Comments")
        print(f"Target Channel:  {args.channel}")
        print(f"View Threshold:  {args.threshold:,} views")
        print(f"Comment Limit:   {args.limit} comments/video")
    if args.classify:
        print(f"Action:          NLP Comment Classification Enabled")
        print(f"Max Classify:    {args.max_classify} comments/video (priority ordered by likes)")
    if args.summarize:
        print(f"Action:          Generate Content Strategy Report")
        print(f"Report Output:   {args.summarize}")
    print(f"Target DB Path:  {args.db}")
    print("-" * 70)
    
    # 1. Scraping Loop
    if args.channel:
        api_key = args.api_key or os.getenv("YOUTUBE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
        if not api_key:
            print("Error: YouTube API Key is missing for scraping.", file=sys.stderr)
            print("Please set the YOUTUBE_API_KEY or GEMINI_API_KEY environment variable.", file=sys.stderr)
            sys.exit(1)
            
        pipeline = YouTubeExtractionPipeline(api_key=api_key)
        pipeline.run(
            channel_input=args.channel,
            view_threshold=args.threshold,
            comment_limit=args.limit,
            db_path=args.db,
            classify=args.classify,
            max_classify=args.max_classify

        )
    # 2. Independent Classification Loop
    elif args.classify:
        pipeline = YouTubeExtractionPipeline(api_key="MOCK") # API key not needed for local database classification
        pipeline.classify_stored_comments(db_path=args.db, max_classify_per_video=args.max_classify)
        
    # 3. Independent Reporting Loop
    if args.summarize:
        # Infer channel name for the report header (can be customized or read from channel resolution)
        channel_name = args.channel or "YouTube Channel"
        if not args.channel and os.path.exists(args.db):
            # Try to read the most common video title's prefix or fallback
            import sqlite3
            try:
                conn = sqlite3.connect(args.db)
                cursor = conn.cursor()
                cursor.execute("SELECT video_title FROM comments LIMIT 1;")
                row = cursor.fetchone()
                if row:
                    channel_name = f"Analyzed Channel ({row[0][:20]}...)"
                conn.close()
            except Exception:
                pass
                
        engine = ReportingEngine(db_path=args.db)
        engine.generate_report(
            channel_name=channel_name, 
            report_path=args.summarize,
            insights_path=args.insights_path
        )

if __name__ == "__main__":
    main()
