# Objective
Create an automated data pipeline that accepts a YouTube channel name as input, filters for high-performing videos, scrapes user comments, and performs an advanced sentiment/topical classification to generate an executive-level content strategy summary.

---

## Phase 1: Data Extraction Pipeline & Schema
1. **Input:** YouTube Channel Name / Handle.
2. **Video Filtering:** Scan the channel and extract only videos with a view count greater than or equal to 500,000 ($\ge \text{500K}$ views).
3. **Comment Scraping:** Extract all top-level user comments (and optionally top-level replies) for each filtered video.
4. **Data Storage:** Maintain the scraped data in a structured table format (SQL database, Pandas DataFrame, or CSV) with the following schema:
   | Column Name | Data Type | Description |
   | :--- | :--- | :--- |
   | `video_id` | String | Unique YouTube video identifier |
   | `video_title` | String | Full title of the video |
   | `video_url` | String | Direct link to the video |
   | `view_count` | Integer | Total views at time of scrape |
   | `comment_id` | String | Unique identifier for the comment |
   | `comment_text` | String | Raw text of the user comment |
   | `like_count` | Integer | Number of likes on the comment (for weighting analysis) |

---

## Phase 2: Comment Classification Framework
For each video separately, classify the comments into the following distinct buckets to understand audience behavior:
*   **Feedback & Criticisms:** Productive notes on video quality, pacing, hosting, or missed points.
*   **Content Requests:** Explicit requests for future topics, questions, or follow-ups ("Can you do a video on X?").
*   **Community & Sentiment:** General praise, jokes, quotes from the video, or shared personal anecdotes.
*   **Spam / Irrelevant:** Self-promotion, bots, or completely off-topic remarks (to be filtered out of the final summary).

---

## Phase 3: Executive-Level Summary Requirements
Provide an in-depth, executive-ready analysis aggregated across the high-performing videos, focusing on actionable content strategy. The summary must include:

### 1. High-Level Metrics Dashboard
*   Total videos analyzed meeting the $\ge \text{500K}$ threshold.
*   Total volume of comments processed.
*   Macro-sentiment split (Percentage of Positive vs. Negative vs. Neutral engagement).

### 2. Deep-Dive Topical & Algorithmic Alignment
*   **Core Topic Clusters:** Identify the top 3–5 specific sub-topics or themes users are discussing most frequently. 
*   **The "Why":** Analyze *why* these topics resonated in the $\ge \text{500K}$ view videos compared to standard content (e.g., did a specific explanation trigger a wave of questions?).
*   **Audience Knowledge Gaps:** Pinpoint common questions or areas of confusion expressed by users that represent untapped content opportunities.

### 3. Actionable Content Roadmap
*   **The "Keep" List:** Elements, formats, or topics to double down on based on overwhelming positive community reception.
*   **The "Next" List (Future Parameters):** A concrete list of 3–5 specific video ideas or structural changes derived directly from the "Content Requests" and "Feedback" classification buckets to align the future content calendar.