#!/usr/bin/env python3
import os
import sys
import logging
from dotenv import load_dotenv

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import YouTubeExtractionPipeline
from src.summarizer import ReportingEngine

# =====================================================================
# PIPELINE CONFIGURATION
# Modify these variables to configure the feedback engine.
# =====================================================================

# YouTube channel handle (e.g. "@MrBeast") or 24-character channel ID (starts with "UC")
# This is YOUR channel — the one the Executive Strategy Report (REPORT_PATH) is about.
CHANNEL = ""

# Competitor channel handles/IDs to track for the Multi-Channel Feedback Report.
# Leave empty to only analyze your own channel.
COMPETITOR_CHANNELS = [
     "@JeffSu", "@danmartell", "@aiadvantage", "@aiexplained-official", "@mreflow"
]

# Free-text description of your intended channel niche/angle (e.g. "career advice for non-technical
# professionals"). Optional — surfaced in the report header and used by the LLM report path to
# weigh topic relevance. Leave empty to skip.
CHANNEL_ANGLE = ""

# View count threshold to filter out high-performing videos
VIEW_THRESHOLD = 100000

# Max number of top-level comments to scrape per qualifying video
COMMENT_LIMIT = 500

# True: also capture the inline replies YouTube returns with each comment thread (up to ~5 per
# thread, no extra quota cost) — carries "pile-on"/amplification signal that top-level-only misses.
INCLUDE_REPLIES = True

# True: fetch YouTube autocomplete suggestions, Google Trends direction, and YouTube search
# saturation for the top topic keywords before generating the report (adds real attention-signal
# data to Section A). Autocomplete/Trends need no API key; saturation needs YOUTUBE_API_KEY.
FETCH_EXTERNAL_SIGNALS = True

# SQLite database file path where scraped comments and classifications are stored
DB_PATH = "feedback_engine.db"

# True: Run NLP classification on comments (saves category/sentiment to DB)
# False: Skip classification
CLASSIFY = True

# Max comments to classify per video (ordered by highest like count first)
MAX_CLASSIFY = 1000

# True: Generate the executive strategy markdown report
# False: Skip report generation
GENERATE_REPORT = True

# Target file path for the generated markdown report (your channel only)
REPORT_PATH = "report.md"

# Target file path for the generated multi-channel feedback report (your channel + tracked competitors)
MULTICHANNEL_REPORT_PATH = "multichannel_feedback_report.md"

# True: Enable verbose debug logging to terminal and pipeline.log
# False: Standard info logging
VERBOSE = False

# =====================================================================

# ANSI color helper constants for beautiful terminal output
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def setup_logging(verbose: bool = False) -> None:
    """Sets up logging to both the console (stderr) and a persistent log file (pipeline.log)."""
    level = logging.DEBUG if verbose else logging.INFO
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = []
    
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console Handler
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)
    
    # Persistent File Handler
    log_file = "pipeline.log"
    try:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        root_logger.addHandler(file_handler)
    except Exception as e:
        print(f"{YELLOW}Warning: Could not initialize log file '{log_file}': {e}{RESET}", file=sys.stderr)

def main() -> None:
    load_dotenv()
    setup_logging(VERBOSE)
    
    print(f"{BLUE}{BOLD}" + "=" * 70)
    print("                YouTube Feedback Engine - Pipeline")
    print("=" * 70 + f"{RESET}")
    print(f"  {BOLD}Channel:{RESET}           {CHANNEL}")
    print(f"  {BOLD}Competitors:{RESET}       {', '.join(COMPETITOR_CHANNELS) if COMPETITOR_CHANNELS else '(none tracked)'}")
    print(f"  {BOLD}View Threshold:{RESET}    {VIEW_THRESHOLD:,} views")
    print(f"  {BOLD}Comment Limit:{RESET}      {COMMENT_LIMIT} comments per video")
    print(f"  {BOLD}Run Classifier:{RESET}    {'Yes' if CLASSIFY else 'No'}")
    print(f"  {BOLD}Max Classify:{RESET}      {MAX_CLASSIFY} comments per video")
    print(f"  {BOLD}Generate Report:{RESET}   {'Yes (at ' + REPORT_PATH + ' and ' + MULTICHANNEL_REPORT_PATH + ')' if GENERATE_REPORT else 'No'}")
    print(f"  {BOLD}Include Replies:{RESET}   {'Yes' if INCLUDE_REPLIES else 'No'}")
    print(f"  {BOLD}External Signals:{RESET}  {'Yes (autocomplete/trends/saturation)' if FETCH_EXTERNAL_SIGNALS else 'No'}")
    print(f"  {BOLD}SQLite DB Path:{RESET}    {DB_PATH}")
    print("-" * 70)
    
    # Check for API Key
    api_key = os.getenv("YOUTUBE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
    if not api_key:
        print(f"{RED}{BOLD}Error: API key is missing.{RESET}", file=sys.stderr)
        print(f"Please set YOUTUBE_API_KEY or GEMINI_API_KEY in your .env file.", file=sys.stderr)
        sys.exit(1)
        
    try:
        # 1. Initialize and Run Pipeline (Scraping + optional Auto-Classification) for your channel
        print(f"\n{YELLOW}Starting data extraction pipeline for your channel ({CHANNEL})...{RESET}")
        pipeline = YouTubeExtractionPipeline(api_key=api_key)
        total_comments = pipeline.run(
            channel_input=CHANNEL,
            view_threshold=VIEW_THRESHOLD,
            comment_limit=COMMENT_LIMIT,
            db_path=DB_PATH,
            classify=CLASSIFY,
            max_classify=MAX_CLASSIFY,
            role="own",
            include_replies=INCLUDE_REPLIES
        )

        # 1b. Run the same extraction pipeline for each tracked competitor channel
        for competitor in COMPETITOR_CHANNELS:
            print(f"\n{YELLOW}Starting data extraction pipeline for competitor ({competitor})...{RESET}")
            total_comments += pipeline.run(
                channel_input=competitor,
                view_threshold=VIEW_THRESHOLD,
                comment_limit=COMMENT_LIMIT,
                db_path=DB_PATH,
                classify=CLASSIFY,
                max_classify=MAX_CLASSIFY,
                role="competitor",
                include_replies=INCLUDE_REPLIES
            )

        # 2. Run Independent Report Generation
        if GENERATE_REPORT:
            if total_comments > 0 or os.path.exists(DB_PATH):
                print(f"\n{YELLOW}Generating executive strategy and multi-channel feedback reports...{RESET}")

                # Resolve channel title for the report
                channel_name = CHANNEL
                try:
                    _, resolved_name = pipeline.resolve_channel_id(CHANNEL)
                    if resolved_name:
                        channel_name = resolved_name
                except Exception:
                    # Fallback to database query if channel resolution fails offline
                    if os.path.exists(DB_PATH):
                        import sqlite3
                        try:
                            conn = sqlite3.connect(DB_PATH)
                            cursor = conn.cursor()
                            cursor.execute("SELECT video_title FROM comments LIMIT 1;")
                            row = cursor.fetchone()
                            if row:
                                channel_name = f"Analyzed Channel ({row[0][:20]}...)"
                            conn.close()
                        except Exception:
                            pass

                engine = ReportingEngine(db_path=DB_PATH, channel_angle=CHANNEL_ANGLE or None)
                engine.generate_report(
                    channel_name=channel_name,
                    report_path=REPORT_PATH,
                    multichannel_report_path=MULTICHANNEL_REPORT_PATH,
                    own_channel_handle=CHANNEL,
                    fetch_external_signals=FETCH_EXTERNAL_SIGNALS
                )
                print(f"\n{GREEN}{BOLD}Success! Reports generated at: {REPORT_PATH} and {MULTICHANNEL_REPORT_PATH}{RESET}")
            else:
                print(f"\n{YELLOW}No comments scraped and database does not exist. Skipping report.{RESET}")
        else:
            print(f"\n{GREEN}{BOLD}Pipeline run completed successfully!{RESET}")

    except Exception as e:
        print(f"\n{RED}{BOLD}Pipeline run failed:{RESET} {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
