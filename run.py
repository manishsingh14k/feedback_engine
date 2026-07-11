#!/usr/bin/env python3
import os
import sys
from dotenv import load_dotenv

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import YouTubeExtractionPipeline
from src.summarizer import ReportingEngine

# ANSI color helper constants
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def print_header(title: str):
    print(f"\n{BLUE}{BOLD}" + "=" * 60)
    print(f" {title.center(58)}")
    print("=" * 60 + f"{RESET}\n")

def run_interactive_wizard():
    print_header("YouTube Feedback Engine - Wizard")
    
    # 1. Get Channel Handle
    channel = input(f"{BOLD}Enter YOUR YouTube Channel Handle or ID (e.g., @MrBeast):{RESET} ").strip()
    if not channel:
        print(f"{RED}Error: Channel handle/ID cannot be empty.{RESET}")
        return

    # 1b. Get optional competitor channels to track
    competitors_str = input(f"{BOLD}Enter competitor channel handles/IDs to track, comma-separated (optional):{RESET} ").strip()
    competitors = [c.strip() for c in competitors_str.split(",") if c.strip()] if competitors_str else []

    # 1c. Get optional channel angle/niche description
    channel_angle = input(f"{BOLD}Describe your intended channel niche/angle (optional):{RESET} ").strip() or None

    # 2. Get View Count Threshold
    threshold_str = input(f"{BOLD}Enter View Count Threshold to filter high-performing videos [500000]:{RESET} ").strip()
    try:
        threshold = int(threshold_str) if threshold_str else 500000
    except ValueError:
        print(f"{YELLOW}Invalid number. Using default: 500,000.{RESET}")
        threshold = 500000

    # 3. Get Comment Limit
    limit_str = input(f"{BOLD}Enter Max Comments to Scrape per qualifying video [500]:{RESET} ").strip()
    try:
        limit = int(limit_str) if limit_str else 500
    except ValueError:
        print(f"{YELLOW}Invalid number. Using default: 500.{RESET}")
        limit = 500

    # 4. Ask about NLP Classification
    classify_choice = input(f"{BOLD}Classify comments using NLP Classifier? (y/n) [y]:{RESET} ").strip().lower()
    classify = classify_choice != 'n'

    # 5. Ask about Strategy Report
    summarize_choice = input(f"{BOLD}Generate Strategic Strategy Report? (y/n) [y]:{RESET} ").strip().lower()
    summarize = summarize_choice != 'n'

    db_path = "feedback_engine.db"
    report_path = "report.md"
    multichannel_report_path = "multichannel_feedback_report.md"

    # Print summary of tasks
    print_header("Pipeline Configuration")
    print(f"  {BOLD}Channel:{RESET}           {channel}")
    print(f"  {BOLD}Competitors:{RESET}       {', '.join(competitors) if competitors else '(none tracked)'}")
    print(f"  {BOLD}View Threshold:{RESET}    {threshold:,} views")
    print(f"  {BOLD}Scrape Limit:{RESET}      {limit} comments per video")
    print(f"  {BOLD}Run Classifier:{RESET}    {'Yes' if classify else 'No'}")
    print(f"  {BOLD}Generate Report:{RESET}   {'Yes (at ' + report_path + ')' if summarize else 'No'}")
    print(f"  {BOLD}SQLite DB Path:{RESET}    {db_path}")
    print(f"\n{YELLOW}Starting pipeline execution...{RESET}\n")

    # Load API keys from environment
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
    if not api_key:
        print(f"{RED}Error: YouTube/Gemini API Key is missing.{RESET}")
        print(f"{YELLOW}Please set YOUTUBE_API_KEY or GEMINI_API_KEY in your .env file.{RESET}")
        return

    # Run YouTube Extraction and Scraping
    try:
        pipeline = YouTubeExtractionPipeline(api_key=api_key)
        total_comments = pipeline.run(
            channel_input=channel,
            view_threshold=threshold,
            comment_limit=limit,
            db_path=db_path,
            classify=classify,
            max_classify=limit,
            role="own"
        )

        for competitor in competitors:
            print(f"\n{YELLOW}Scraping competitor channel: {competitor}...{RESET}")
            total_comments += pipeline.run(
                channel_input=competitor,
                view_threshold=threshold,
                comment_limit=limit,
                db_path=db_path,
                classify=classify,
                max_classify=limit,
                role="competitor"
            )

        # Run Independent Report Generation
        if summarize and total_comments > 0:
            print(f"\n{YELLOW}Generating executive strategy and multi-channel feedback reports...{RESET}")
            # Try to resolve channel name for report
            channel_name = channel
            try:
                _, resolved_name = pipeline.resolve_channel_id(channel)
                if resolved_name:
                    channel_name = resolved_name
            except Exception:
                pass

            engine = ReportingEngine(db_path=db_path, channel_angle=channel_angle)
            engine.generate_report(
                channel_name=channel_name,
                report_path=report_path,
                multichannel_report_path=multichannel_report_path,
                own_channel_handle=channel
            )
            print(f"{GREEN}{BOLD}Pipeline execution completed successfully!{RESET}")
            print(f"Strategic report generated at: {GREEN}{os.path.abspath(report_path)}{RESET}")
            print(f"Multi-channel feedback report generated at: {GREEN}{os.path.abspath(multichannel_report_path)}{RESET}")
        elif total_comments == 0:
            print(f"{YELLOW}No comments scraped. Report generation skipped.{RESET}")
        else:
            print(f"{GREEN}{BOLD}Scraping and classification completed successfully!{RESET}")

    except Exception as e:
        print(f"\n{RED}{BOLD}Pipeline execution failed:{RESET} {e}")

if __name__ == "__main__":
    run_interactive_wizard()
