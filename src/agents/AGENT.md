# agent.md

## System Overview
You are an advanced data engineering and NLP agent. Your goal is to build an automated data pipeline that extracts high-performing video data from a specific YouTube channel, scrapes user comments, classifies them into functional categories, and generates a data-driven, executive-level content strategy report.

---

## Architectural Blueprint & Technical Stack
[YouTube Data API v3]
│
▼
[Extraction Pipeline] ───► Filter: Views >= 500K
│
▼
[Data Storage] ──────────► Structured Schema (SQLite/Pandas)
│
▼
[NLP Classifier Engine] ─► Classification & Topic Clustering
│
▼
[Executive Summarizer] ──► Final Strategy Report (Markdown)

### Recommended Stack
*   **Data Extraction:** Google APIs Client Library (`google-api-python-client`).
*   **Data Manipulation & Storage:** `pandas` (for pipeline transformations), `sqlite3` or local CSVs for data persistence.
*   **Classification & NLP:** `openai` or `anthropic` API (zero-shot/few-shot classification), or localized transformer models (`transformers`, `scikit-learn`).

---

## Technical Specifications & Phase-by-Phase Execution

### Phase 1: Data Extraction Pipeline & Schema

#### 1. Target Extraction Logic
*   **Channel Resolution:** Accept a YouTube handle (e.g., `@MrBeast`) or Channel ID. If a handle is provided, resolve it to a Channel ID using `search.list(type='channel')` or `channels.list(forHandle=...)`.
*   **Video Discovery:** Fetch all uploaded videos by grabbing the channel’s **Uploads Playlist ID** via `channels.list(part='contentDetails')`, then paginate through `playlistItems.list`.
*   **Performance Filter:** Batch request video statistics using `videos.list(part='statistics,snippet')`. Filter dynamically: keep only videos where `viewCount` $\ge \text{500,000}$.
*   **Transcript Scraping:** For each filtered video, retrieve the public video transcript via the `youtube-transcript-api` (gracefully storing an empty string `""` if disabled or unavailable).
*   **Comment Scraping:** For each filtered video, call `commentThreads.list(part='snippet', maxResults=100)`. Extract the top-level comment text, comment ID, and like count. Maximize pagination up to a configurable threshold (default: 500 comments per video to manage API quota limits).

#### 2. Storage Schema Validation
Enforce the following strict schema during extraction and storage:

**comments Table:**

| Column Name | Data Type | Constraint / Description |
| :--- | :--- | :--- |
| `video_id` | String | Primary Key component / Unique YouTube ID |
| `video_title` | String | Sanitized string text (strip emojis/invalid encodings) |
| `video_url` | String | Formatted as `https://www.youtube.com/watch?v=VIDEO_ID` |
| `view_count` | Integer | Must be $\ge \text{500000}$ |
| `comment_id` | String | Unique Identifier for the top-level comment |
| `comment_text` | String | Raw text of the user comment (UTF-8) |
| `like_count` | Integer | Defaults to `0` if hidden or missing |

**transcripts Table:**

| Column Name | Data Type | Constraint / Description |
| :--- | :--- | :--- |
| `video_id` | String | Primary Key / Unique YouTube ID |
| `transcript_text` | String | Raw text of the video transcript (UTF-8) |

---

### Phase 2: Comment Classification Framework
Process comments per video using a classification engine (e.g., LLM prompting or a fine-tuned classifier). 

#### 1. Classification Definitions
Assign exactly one primary category to each comment based on these strict definitions:
*   **Feedback & Criticisms:** Actionable/constructive notes regarding technical presentation (audio quality, pacing, editing, thumbnails, host energy, structural clarity, or factual corrections).
*   **Content Requests:** Explicit indicators of missing or desired future coverage. High-value patterns include: *"Can you do a video on..."*, *"Please explain how..."*, *"I wish you covered X."*
*   **Community & Sentiment:** Expressive viewer engagement. Includes general praise (*"Great video!"*), jokes, timestamp callouts, quotes from the video, and shared personal anecdotes.
*   **Spam / Irrelevant:** Bot links, self-promotional pitches, copy-pasted copypastas, or hostile nonsense unrelated to the content.

#### 2. Engine Prompting / Mapping Strategy
If utilizing an LLM for parsing, enforce JSON structured output:
```json
{
  "comment_id": "string",
  "category": "Feedback & Criticisms" | "Content Requests" | "Community & Sentiment" | "Spam / Irrelevant",
  "confidence_score": 0.00,
  "detected_sentiment": "Positive" | "Negative" | "Neutral"
}
Phase 3: Executive-Level Summary Requirements
Compile and aggregate the classified data to generate a clean, executive-ready markdown report matching this exact structure:

Markdown
# Executive Content Strategy Report: [Channel Name]

## 1. High-Level Metrics Dashboard
*   **High-Performing Videos Analyzed (≥500K Views):** [Count]
*   **Total Volume of Comments Processed:** [Count]
*   **Macro-Sentiment Split:** [X]% Positive | [Y]% Neutral | [Z]% Negative

## 2. Deep-Dive Topical & Algorithmic Alignment
### Core Topic Clusters
*   **[Cluster Theme 1]:** Briefly describe what users are talking about and reference 1-2 frequent keywords.
*   **[Cluster Theme 2]:** ...

### The "Why" behind Outperformance
*   Analyze why these highly viewed videos sparked immense engagement. Identify patterns (e.g., "The audience heavily engaged when the host visually compared X vs Y, triggering an influx of structural critiques").

### Audience Knowledge Gaps
*   Identify explicit misunderstandings or complex questions repeatedly brought up by viewers. These are your untapped high-intent content opportunities.

## 3. Actionable Content Roadmap
### 🟢 The "Keep" List
*   [Element/Topic/Format 1]: Backed by [X]% positive community sentiment.
*   [Element/Topic/Format 2]: ...

### 🚀 The "Next" List (Future Content Parameters)
Provide 3–5 specific video titles or structural adjustments derived strictly from verified "Content Requests" and "Feedback" data:
1. **Proposed Video Topic:** [Title / Scope] — *Source: Found in X number of comment requests.*
2. **Proposed Video Topic:** ...
3. **Structural Improvement:** [e.g., Update mic settings / adjust pacing during introductions] — *Source: Found in X feedback comments.*