---
name: nlp-engine
description: Classify comments, perform sentiment analysis, query/manage SQLite classifications, and generate executive-level strategy reports. Trigger this skill whenever the user wants to run or debug classifications, query/inspect SQLite comments or classifications, generate markdown summaries/reports, or run tests on the classification/reporting engines.
---

# NLP Engine Skill

Use this skill to orchestrate, debug, and execute comment classification, sentiment analysis, database storage/retrieval, and executive reporting in the feedback engine.

## Code References
- **CLI Entrypoint**: [main.py](file:///Users/manish14k/Documents/2026/feedback_engine/main.py)
- **Classifier Interface & Logic**: [src/classifier.py](file:///Users/manish14k/Documents/2026/feedback_engine/src/classifier.py)
- **Database Schema & Storage**: [src/database.py](file:///Users/manish14k/Documents/2026/feedback_engine/src/database.py)
- **Summarization & Reporting**: [src/summarizer.py](file:///Users/manish14k/Documents/2026/feedback_engine/src/summarizer.py)
- **NLP Test Suite**: [verify_classification.py](file:///Users/manish14k/Documents/2026/feedback_engine/verify_classification.py)

---

## 1. Comment Classification Framework

### Category Definitions
Comments are mapped to exactly one of the following category strings:
- **Feedback & Criticisms**: Actionable/constructive notes on technical presentation (mic/audio quality, video quality, pacing, editing, thumbnails, host energy, structural clarity, or factual corrections).
- **Content Requests**: Explicit indicators of missing or desired future coverage (e.g., *"Can you do a video on..."*, *"Please explain how..."*, *"I wish you covered..."*).
- **Community & Sentiment**: General engagement (praise, jokes, quotes, timestamp callouts, or shared personal anecdotes).
- **Spam / Irrelevant**: Bot links, self-promotions, copypastas, or hostile remarks unrelated to the content.

### Sentiment Definitions
Sentiment must be mapped to one of the following strings:
- **Positive**
- **Negative**
- **Neutral**

### Classifier Implementations
The system chooses a classifier dynamically via `get_classifier()` in [classifier.py](file:///Users/manish14k/Documents/2026/feedback_engine/src/classifier.py#L381-L406) based on available environment variables:
1. **Gemini Classifier (`gemini-3.1-flash-lite`)**: Instantiated if `GEMINI_API_KEY` is present.
2. **Anthropic Classifier (`claude-3-5-haiku-20241022`)**: Instantiated if `ANTHROPIC_API_KEY` is present.
3. **OpenAI Classifier (`gpt-4o-mini`)**: Instantiated if `OPENAI_API_KEY` is present.
4. **LocalClassifier**: Fallback rule-based classifier using token keyword matches and a lexicon-based sentiment count.

### Batch Processing and Rate Limits
- The pipeline batches comments in sizes of **20** comments per API call.
- To prevent rate limit errors when using LLM providers, introduce a polite delay of **4.0 seconds** between batches if there are more batches left.

---

## 2. Database Integration & Schema

The pipeline persists comment metadata and classifications to a SQLite database. Enforce foreign key constraints and use index optimizations.

### Schema Blueprint

```sql
-- Enforce constraints
PRAGMA foreign_keys = ON;

-- Raw YouTube Comments
CREATE TABLE IF NOT EXISTS comments (
    video_id TEXT NOT NULL,
    video_title TEXT NOT NULL,
    video_url TEXT NOT NULL,
    view_count INTEGER NOT NULL,
    comment_id TEXT PRIMARY KEY,
    comment_text TEXT NOT NULL,
    like_count INTEGER DEFAULT 0
);

-- NLP Classifications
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

-- Indexing for Query Performance
CREATE INDEX IF NOT EXISTS idx_video_id ON comments(video_id);
CREATE INDEX IF NOT EXISTS idx_class_comment_id ON classifications(comment_id);
```

### Useful SQLite Queries for Analysis

- **Join Comments with Predictions**:
  ```sql
  SELECT c.comment_id, c.comment_text, cl.category, cl.detected_sentiment, c.like_count
  FROM comments c
  LEFT JOIN classifications cl ON c.comment_id = cl.comment_id;
  ```

- **Get Category Counts for a Specific Video**:
  ```sql
  SELECT cl.category, COUNT(*) as volume
  FROM comments c
  JOIN classifications cl ON c.comment_id = cl.comment_id
  WHERE c.video_id = 'YOUR_VIDEO_ID'
  GROUP BY cl.category;
  ```

- **Fetch Top Strategic Feedback by Likes**:
  ```sql
  SELECT c.comment_text, c.like_count, c.video_title
  FROM comments c
  JOIN classifications cl ON c.comment_id = cl.comment_id
  WHERE cl.category = 'Feedback & Criticisms'
  ORDER BY c.like_count DESC
  LIMIT 5;
  ```

---

## 3. Executive Summarizer & Strategy Reporting

The `ReportingEngine` in [summarizer.py](file:///Users/manish14k/Documents/2026/feedback_engine/src/summarizer.py#L174-L422) compiles raw classifications into an actionable content strategy Markdown report.

### Report Structure Requirements
The report MUST match this exact markdown template:

```markdown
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
```

### Local Cluster Extraction
If no LLM API key is present, the engine falls back to extracting noun-based topic clusters locally. It filters out common stop words and matches against predefined themes:
- `audio` -> Audio Clarity & Voice Presentation
- `video` -> Visual Editing & Production Quality
- `pacing` -> Structure and Narrative Pacing
- `explain` -> Educational Scope Expansion
- `thumbnail` -> Thumbnail & CTR Aesthetics
- `tutorial` -> Coding and Hands-on Guides
- `host` -> On-screen Presentation and Energy

---

## 4. Run & Test Commands

Use these commands to invoke the pipeline components or run the verification suites:

- **Run Independent NLP Classification**:
  ```bash
  ./main.py --classify --db feedback_engine.db --max-classify 1000
  ```

- **Generate Strategy Summary Report**:
  ```bash
  ./main.py --summarize report.md --db feedback_engine.db
  ```

- **Run NLP & Summarization Verification Tests**:
  ```bash
  ./verify_classification.py
  ```

- **Run Extraction Pipeline Tests**:
  ```bash
  ./verify_pipeline.py
  ```
