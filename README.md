# YouTube Feedback Engine

A comprehensive system for analyzing YouTube comments, extracting actionable feedback, and generating data-driven content strategy reports.


## 💡 Overview

The **YouTube Feedback Engine** is a Python-based CLI tool that automates the process of scraping comments from popular YouTube videos, classifying them using AI-powered NLP models, and generating strategic content recommendations. It helps content creators and strategists understand audience sentiment and identify trends in their community.

### How It Works

1.  **Scrape** - Extracts top comments from high-performing videos of a specified channel
2.  **Classify** - Uses AI (Gemini, Claude, or OpenAI) or local rules to categorize comments
3.  **Analyze** - Calculates sentiment, topic clusters, and engagement metrics
4.  **Report** - Generates an executive summary with actionable insights

## ✨ Key Features

- **Comprehensive Comment Scraping**: Extracts comments from videos with high view counts (customizable threshold)
- **AI-Powered Classification**: Supports multiple NLP providers including **Gemini 3.1 Flash Lite**, Claude 3.5 Haiku, and OpenAI GPT-4o Mini
- **Local Fallback**: Rule-based classification for offline use
- **Intelligent Comment Filtering**: Classifies comments with most likes first (up to configurable limit)
- **Database Integration**: Persists all comments and classifications in SQLite for analysis
- **Strategic Reporting**: Generates detailed Markdown reports with:
  - Sentiment distribution analysis
  - Topic clustering
  - Actionable content strategy recommendations
- **Multi-Channel Competitor Tracking**: Track your channel alongside competitor channels and generate a cross-channel feedback report with whitespace maps, per-competitor sentiment benchmarks, niche-wide issue detection, and a content opportunity matrix
- **Robust Error Handling**: Graceful degradation and automatic retries for API issues
- **Flexible CLI**: Modular command-line interface with detailed logging

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed:

- **Python**: Version 3.12 or higher
- **pip**: Python package installer

## 🚀 Installation

1.  **Clone the repository**

    ```bash
    git clone https://github.com/manish14k/feedback_engine.git
    cd feedback_engine
    ```

2.  **Create a virtual environment** (recommended)

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies**

    ```bash
    pip install -r requirements.txt
    ```
