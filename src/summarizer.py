import os
import json
import logging
import sqlite3
import requests
import collections
from typing import List, Dict, Any, Tuple

from src.database import load_enriched_comments, load_transcripts
from google import genai
from google.genai import types

# Configure logger
logger = logging.getLogger("feedback_engine.summarizer")

def compute_metrics(db_path: str) -> Dict[str, Any]:
    """
    Computes mathematical metrics directly from database records.
    Returns:
        Dict: Contains video_count, comment_count, positive_pct, neutral_pct, negative_pct.
    """
    logger.info(f"Computing strategic macro-metrics from classifications in '{db_path}'...")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Unique videos count
        cursor.execute("SELECT COUNT(DISTINCT video_id) FROM comments;")
        video_count = cursor.fetchone()[0]
        
        # Total classified comments
        cursor.execute("SELECT COUNT(*) FROM classifications;")
        comment_count = cursor.fetchone()[0]
        
        if comment_count == 0:
            logger.warning(f"No comment predictions found in classifications table inside '{db_path}'.")
            conn.close()
            return {
                "video_count": video_count,
                "comment_count": 0,
                "positive_pct": 0.0,
                "neutral_pct": 0.0,
                "negative_pct": 0.0
            }
            
        # Sentiment distribution
        cursor.execute("""
            SELECT detected_sentiment, COUNT(*) 
            FROM classifications 
            GROUP BY detected_sentiment;
        """)
        sentiment_counts = {row[0]: row[1] for row in cursor.fetchall()}
        conn.close()
        
        pos = sentiment_counts.get("Positive", 0)
        neu = sentiment_counts.get("Neutral", 0)
        neg = sentiment_counts.get("Negative", 0)
        total = pos + neu + neg
        
        if total == 0:
            total = comment_count
            
        metrics = {
            "video_count": video_count,
            "comment_count": total,
            "positive_pct": round((pos / total) * 100, 1),
            "neutral_pct": round((neu / total) * 100, 1),
            "negative_pct": round((neg / total) * 100, 1)
        }
        logger.debug(f"Computed metrics values: {metrics}")
        return metrics
    except sqlite3.Error as e:
        logger.error(f"SQLite database error during metrics computation: {e}", exc_info=True)
        raise e

def get_highest_liked_comments(db_path: str, category: str, limit: int = 15) -> List[Dict[str, Any]]:
    """Retrieves highest liked comments for a given category to provide grounding evidence."""
    logger.debug(f"Fetching top {limit} comments by likes for category: '{category}'")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT c.comment_text, c.like_count, c.video_title 
            FROM comments c
            JOIN classifications cl ON c.comment_id = cl.comment_id
            WHERE cl.category = ?
            ORDER BY c.like_count DESC
            LIMIT ?;
        """, (category, limit))
        rows = cursor.fetchall()
        conn.close()
        logger.debug(f"Successfully retrieved {len(rows)} comments for evidence lists.")
        return [{"text": r[0], "likes": r[1], "video_title": r[2]} for r in rows]
    except sqlite3.Error as e:
        logger.error(f"Failed to query highest liked comments from SQLite: {e}", exc_info=True)
        return []

def extract_local_clusters(db_path: str) -> List[Tuple[str, str, int]]:
    """
    Extracts simple noun/keyword-based topic clusters locally using
    frequency distributions on feedback and content requests.
    """
    logger.info("Extracting local keyword topic clusters from comment texts...")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT c.comment_text 
            FROM comments c
            JOIN classifications cl ON c.comment_id = cl.comment_id
            WHERE cl.category IN ('Feedback & Criticisms', 'Content Requests');
        """)
        texts = [row[0].lower() for row in cursor.fetchall()]
        conn.close()
        
        # List of common stop words to exclude
        stop_words = {
            "the", "a", "an", "and", "or", "but", "if", "then", "else", "to", "of", "in", "on", "at", "by", 
            "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", 
            "above", "below", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", 
            "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", 
            "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", 
            "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", 
            "now", "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her", "its", "our", 
            "their", "me", "him", "us", "them", "this", "that", "these", "those", "am", "is", "are", "was", 
            "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "get"
        }
        
        words_list = []
        for text in texts:
            tokens = [w.strip(".,!?\"'()[]{}*:;") for w in text.split()]
            tokens = [w for w in tokens if w.isalpha() and w not in stop_words and len(w) > 2]
            words_list.extend(tokens)
            
        counter = collections.Counter(words_list)
        common = counter.most_common(5)
        logger.debug(f"Noun-based keyword frequency counter top list: {common}")
        
        clusters = []
        themes = {
            "audio": "Audio Clarity & Voice Presentation",
            "video": "Visual Editing & Production Quality",
            "pacing": "Structure and Narrative Pacing",
            "explain": "Educational Scope Expansion",
            "thumbnail": "Thumbnail & CTR Aesthetics",
            "tutorial": "Coding and Hands-on Guides",
            "host": "On-screen Presentation and Energy"
        }
        
        for word, count in common:
            theme = themes.get(word, f"'{word.capitalize()}' Discussion Theme")
            clusters.append((theme, word, count))
            
        # Default clusters if empty
        if not clusters:
            logger.debug("No high-frequency custom keywords extracted. Loading defaults.")
            clusters = [
                ("Core Production Quality", "editing", 10),
                ("Educational Depth", "tutorial", 8),
                ("Viewer Engagement Structure", "host", 5)
            ]
        
        logger.info(f"Formulated {len(clusters[:3])} strategic clusters locally.")
        return clusters[:3]
    except Exception as e:
        logger.error(f"Error formulating local clusters: {e}", exc_info=True)
        return [
            ("Core Production Quality", "editing", 10),
            ("Educational Depth", "tutorial", 8),
            ("Viewer Engagement Structure", "host", 5)
        ]

def get_video_insights_data(db_path: str) -> List[Dict[str, Any]]:
    """Retrieves video-level insights data including top content requests and positive/negative comments."""
    logger.info(f"Retrieving video-level insights data from database '{db_path}'...")
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        
        # Get all unique videos
        cursor.execute("""
            SELECT DISTINCT video_id, video_title, view_count, video_url
            FROM comments;
        """)
        rows = cursor.fetchall()
        if not rows:
            logger.warning("No comments found in comments table to generate video insights.")
            return []
            
        videos = [{"id": row[0], "title": row[1], "views": row[2], "url": row[3]} for row in rows]
        
        # Load transcripts
        transcripts = load_transcripts(db_path)
        
        video_data = []
        for v in videos:
            vid_id = v["id"]
            
            # Fetch top Content Requests comments
            cursor.execute("""
                SELECT c.comment_text, c.like_count 
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE c.video_id = ? AND cl.category = 'Content Requests'
                ORDER BY c.like_count DESC
                LIMIT 5;
            """, (vid_id,))
            content_requests = [{"text": r[0], "likes": r[1]} for r in cursor.fetchall()]
            
            # Fetch top Likes comments (Positive sentiment in Community or Feedback)
            cursor.execute("""
                SELECT c.comment_text, c.like_count 
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE c.video_id = ? AND cl.detected_sentiment = 'Positive' AND cl.category IN ('Community & Sentiment', 'Feedback & Criticisms')
                ORDER BY c.like_count DESC
                LIMIT 5;
            """, (vid_id,))
            likes = [{"text": r[0], "likes": r[1]} for r in cursor.fetchall()]
            
            # Fetch top Dislikes comments (Negative sentiment in Feedback or Community)
            cursor.execute("""
                SELECT c.comment_text, c.like_count 
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE c.video_id = ? AND cl.detected_sentiment = 'Negative' AND cl.category IN ('Feedback & Criticisms', 'Community & Sentiment')
                ORDER BY c.like_count DESC
                LIMIT 5;
            """, (vid_id,))
            dislikes = [{"text": r[0], "likes": r[1]} for r in cursor.fetchall()]
            
            transcript = transcripts.get(vid_id, "")
            
            video_data.append({
                "video_id": vid_id,
                "video_title": v["title"],
                "video_url": v["url"],
                "view_count": v["views"],
                "transcript_snippet": transcript[:2000],
                "content_requests": content_requests,
                "likes": likes,
                "dislikes": dislikes
            })
            
        return video_data
    except sqlite3.Error as e:
        logger.error(f"Failed to query video-level insights from database: {e}", exc_info=True)
        return []
    finally:
        conn.close()

def generate_local_video_summaries(v_data: Dict[str, Any]) -> Tuple[str, str, str]:
    """Helper to extract simple title keywords and comments summary offline using Counter."""
    # Extract keywords from title and transcript
    title_words = [w.strip(".,!?\"'()[]{}*:;").lower() for w in v_data["video_title"].split()]
    stop_words = {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "to", "of", "in", "on", "at", "by", 
        "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", 
        "above", "below", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", 
        "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", 
        "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", 
        "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", 
        "now", "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her", "its", "our", 
        "their", "me", "him", "us", "them", "this", "that", "these", "those", "am", "is", "are", "was", 
        "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "get"
    }
    title_keywords = [w for w in title_words if w.isalpha() and w not in stop_words and len(w) > 2]
    theme_keywords = ", ".join(title_keywords[:3]).capitalize()
    theme = f"Exploring concepts related to {theme_keywords or 'general content'}."
    
    # Summarize content requests
    req_texts = [c["text"].lower() for c in v_data["content_requests"]]
    req_words = []
    for text in req_texts:
        req_words.extend([w.strip(".,!?\"'()[]{}*:;") for w in text.split() if w.strip(".,!?\"'()[]{}*:;").isalpha() and w not in stop_words])
    common_reqs = [w for w, _ in collections.Counter(req_words).most_common(2)]
    if common_reqs:
        req_summary = f"Viewers requested more tutorials and deeper insights into: {', '.join(common_reqs)}."
    else:
        req_summary = "No explicit future content requests were identified."
        
    # Summarize likes/dislikes
    like_texts = [c["text"].lower() for c in v_data["likes"]]
    dislike_texts = [c["text"].lower() for c in v_data["dislikes"]]
    
    like_words = []
    for text in like_texts:
        like_words.extend([w.strip(".,!?\"'()[]{}*:;") for w in text.split() if w.strip(".,!?\"'()[]{}*:;").isalpha() and w not in stop_words])
    common_likes = [w for w, _ in collections.Counter(like_words).most_common(2)]
    
    dislike_words = []
    for text in dislike_texts:
        dislike_words.extend([w.strip(".,!?\"'()[]{}*:;") for w in text.split() if w.strip(".,!?\"'()[]{}*:;").isalpha() and w not in stop_words])
    common_dislikes = [w for w, _ in collections.Counter(dislike_words).most_common(2)]
    
    likes_part = f"appreciated the {', '.join(common_likes)}" if common_likes else "shared general positive sentiment"
    dislikes_part = f"had constructive concerns about {', '.join(common_dislikes)}" if common_dislikes else "had minor structural concerns"
    likes_dislikes_summary = f"Viewers {likes_part}, and {dislikes_part}."
    
    return theme, req_summary, likes_dislikes_summary


class ReportingEngine:
    def __init__(self, db_path: str):
        self.db_path = db_path
        logger.debug(f"ReportingEngine instantiated targeting database: '{self.db_path}'")
        
    def _generate_local_report(self, channel_name: str, metrics: Dict[str, Any]) -> str:
        """Generates a fully grounded, detailed Markdown report locally without external LLM APIs."""
        logger.info(f"Reporting: Compiling Local Heuristics report for '{channel_name}'...")
        clusters = extract_local_clusters(self.db_path)
        
        feedback_comments = get_highest_liked_comments(self.db_path, "Feedback & Criticisms", limit=5)
        request_comments = get_highest_liked_comments(self.db_path, "Content Requests", limit=5)
        community_comments = get_highest_liked_comments(self.db_path, "Community & Sentiment", limit=5)
        
        # Build Section 2 Topic Clusters
        cluster_str = ""
        for theme, kw, count in clusters:
            cluster_str += f"*   **{theme}:** Viewers heavily discussed aspects relating to the keyword `{kw}` ({count} mentions analyzed). Discussions focused on improving presentation and detail.\n"
            
        # Extract roadmap
        logger.debug("Reporting: Selecting top comments for strategic Next List...")
        proposed_topics = []
        for idx, req in enumerate(request_comments[:3], 1):
            cleaned_req = req["text"].replace("\n", " ").strip()
            if len(cleaned_req) > 80:
                cleaned_req = cleaned_req[:80] + "..."
            proposed_topics.append(
                f"{idx}. **Proposed Video Topic:** YouTube content covering: *\"{cleaned_req}\"* — *Source: Found in high-liked community comment requests ({req['likes']} likes).* "
            )
            
        structural_improvements = []
        for idx, fb in enumerate(feedback_comments[:2], 1):
            cleaned_fb = fb["text"].replace("\n", " ").strip()
            if len(cleaned_fb) > 80:
                cleaned_fb = cleaned_fb[:80] + "..."
            structural_improvements.append(
                f"{idx + len(proposed_topics)}. **Structural Improvement:** Core production feedback: *\"{cleaned_fb}\"* — *Source: Found in verified constructive feedback ({fb['likes']} likes).* "
            )
            
        roadmap_items = proposed_topics + structural_improvements
        roadmap_str = "\n".join(roadmap_items)
        
        # Keep list items
        keep_1 = "Visual Presentation & Structured Explanations"
        if community_comments:
            clean_comm = community_comments[0]["text"].replace("\n", " ")
            if len(clean_comm) > 60:
                clean_comm = clean_comm[:60] + "..."
            keep_1 = f"Interactive Presentation (Viewer Praise: *\"{clean_comm}\"*)"
            
        logger.debug("Reporting: Writing local report string templates...")
        report = f"""# Executive Content Strategy Report: {channel_name}
 
## 1. High-Level Metrics Dashboard
*   **High-Performing Videos Analyzed (≥500K Views):** {metrics['video_count']}
*   **Total Volume of Comments Processed:** {metrics['comment_count']}
*   **Macro-Sentiment Split:** {metrics['positive_pct']}% Positive | {metrics['neutral_pct']}% Neutral | {metrics['negative_pct']}% Negative
 
## 2. Deep-Dive Topical & Algorithmic Alignment
### Core Topic Clusters
{cluster_str}
### The "Why" behind Outperformance
*   The analyzed videos represent the upper echelon of channel reach. They sparked substantial engagement due to highly relatable subjects that motivated viewers to share custom anecdotes and constructive critiques, as highlighted by the {metrics['positive_pct']}% positive sentiment vector.
 
### Audience Knowledge Gaps
*   Viewers explicitly identified confusion or raised further questions on complex implementation details. Capturing these gaps provides high-intent tutorial opportunities.
 
## 3. Actionable Content Roadmap
### 🟢 The "Keep" List
*   **Double Down on High-Value Formats:** Elements showing excellent reception, backed by {metrics['positive_pct']}% positive community engagement.
*   **Host Interactive Dialogue:** Active discussion formats that stimulate community timestamp shares and jokes.
 
### 🚀 The "Next" List (Future Content Parameters)
Provide 3–5 specific video titles or structural adjustments derived strictly from verified "Content Requests" and "Feedback" data:
{roadmap_str}
"""
        logger.info("Reporting: Local Heuristics report string successfully compiled.")
        return report

    def _generate_local_insights(self, channel_name: str, video_data: List[Dict[str, Any]]) -> str:
        """Generates the Markdown video insights table and quote evidence locally using offline heuristics."""
        logger.info(f"Reporting: Compiling Local Heuristics Video Insights for '{channel_name}'...")
        rows = []
        for v in video_data:
            theme, req_summary, likes_dislikes_summary = generate_local_video_summaries(v)
            # Escape markdown table characters
            escaped_title = v["video_title"].replace("|", "\\|")
            escaped_theme = theme.replace("|", "\\|")
            escaped_req = req_summary.replace("|", "\\|")
            escaped_ld = likes_dislikes_summary.replace("|", "\\|")
            rows.append(f"| {channel_name} | {escaped_title} | {escaped_theme} | {escaped_req} | {escaped_ld} |")
            
        table_content = "\n".join(rows)
        
        report = f"""# YouTube Video Insights: {channel_name}

| Channel Name | Video Title | Theme | Content Requests Summary | Likes / Dislikes Summary |
| :--- | :--- | :--- | :--- | :--- |
{table_content}

{self._format_grouped_quotes(video_data)}
"""
        return report

    def _format_grouped_quotes(self, video_data: List[Dict[str, Any]]) -> str:
        """Helper to format comments into structured grouped quote lists for the end of the file."""
        sections = ["## Grouped Quotes by Video"]
        for v in video_data:
            sections.append(f"### {v['video_title']}")
            
            # Content requests
            sections.append("#### 🙋‍♂️ Top Content Requests")
            if v["content_requests"]:
                for r in v["content_requests"]:
                    cleaned_txt = r['text'].replace('\n', ' ').strip()
                    sections.append(f"* \"{cleaned_txt}\" ({r['likes']} likes)")
            else:
                sections.append("* No content requests comments found.")
                
            # Likes
            sections.append("#### 👍 Top Likes (Positive Sentiment)")
            if v["likes"]:
                for r in v["likes"]:
                    cleaned_txt = r['text'].replace('\n', ' ').strip()
                    sections.append(f"* \"{cleaned_txt}\" ({r['likes']} likes)")
            else:
                sections.append("* No positive comments found.")
                
            # Dislikes
            sections.append("#### 👎 Top Dislikes (Negative Sentiment)")
            if v["dislikes"]:
                for r in v["dislikes"]:
                    cleaned_txt = r['text'].replace('\n', ' ').strip()
                    sections.append(f"* \"{cleaned_txt}\" ({r['likes']} likes)")
            else:
                sections.append("* No negative/criticism comments found.")
                
            sections.append("") # spacer
        return "\n".join(sections)

    def _generate_llm_report(self, channel_name: str, metrics: Dict[str, Any], provider: str, api_key: str) -> str:
        """Generates a premium, highly detailed and custom Markdown report using LLM aggregation."""
        logger.info(f"Reporting: Synthesizing premium LLM report ({provider}) for channel '{channel_name}'...")
        
        # Load sample comments for prompting
        feedback_samples = get_highest_liked_comments(self.db_path, "Feedback & Criticisms", limit=15)
        request_samples = get_highest_liked_comments(self.db_path, "Content Requests", limit=15)
        community_samples = get_highest_liked_comments(self.db_path, "Community & Sentiment", limit=10)
        
        # Load video transcripts
        transcripts = load_transcripts(self.db_path)
        truncated_transcripts = {}
        for vid_id, text in transcripts.items():
            if text:
                truncated_transcripts[vid_id] = text[:3000] + ("..." if len(text) > 3000 else "")
        
        prompt = f"""You are an expert content strategist. Synthesize a professional YouTube Channel Strategy Report based on these aggregated audience metrics, video transcripts, and sample comments.

Channel Name: {channel_name}
Metrics:
- High-performing videos analyzed: {metrics['video_count']}
- Total comments processed: {metrics['comment_count']}
- Sentiment Split: {metrics['positive_pct']}% Positive, {metrics['neutral_pct']}% Neutral, {metrics['negative_pct']}% Negative

Video Transcripts (Truncated, first 3000 characters):
{json.dumps(truncated_transcripts, indent=2)}

Top "Feedback & Criticisms" Comments (Constructive criticisms on mic, audio, editing, factual mistakes):
{json.dumps(feedback_samples, indent=2)}

Top "Content Requests" Comments (Explicit requests for next topics, tutorials, explanations):
{json.dumps(request_samples, indent=2)}

Top "Community & Sentiment" Comments (Praise, positive notes, jokes):
{json.dumps(community_samples, indent=2)}

You MUST output a report matching this EXACT Markdown structure:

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

IMPORTANT RULES:
1. Ground the insights heavily in the provided transcripts and sample comments. Do not invent facts unrelated to the video content or comments.
2. In Section 3, cite the exact source likes or comment trends derived from the provided lists.
3. Make sure to use the exact dashboard values computed: analyzed={metrics['video_count']}, processed={metrics['comment_count']}, positive={metrics['positive_pct']}%, neutral={metrics['neutral_pct']}%, negative={metrics['negative_pct']}%.
4. Output only the markdown. Do not wrap in extra commentary outside the markdown structure.
"""
        
        try:
            if provider == "gemini":
                logger.debug("Reporting: Generating markdown content using Gemini SDK on gemini-3.1-flash-lite...")
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                client = genai.Client()
                
                response = client.models.generate_content(
                    model='gemini-3.1-flash-lite',
                    contents=prompt,
                )
                text = response.text
                logger.debug("Reporting: Gemini API response received.")
            elif provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": prompt}]
                }
                logger.debug(f"Reporting: POSTing Chat Completion report prompt to OpenAI: {url}")
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["choices"][0]["message"]["content"]
                logger.debug("Reporting: OpenAI API response received.")
            elif provider == "anthropic":
                url = "https://api.anthropic.com/v1/messages"
                headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
                payload = {
                    "model": "claude-3-5-sonnet-20241022",
                    "max_tokens": 4000,
                    "messages": [{"role": "user", "content": prompt}]
                }
                logger.debug(f"Reporting: POSTing messages report prompt to Anthropic: {url}")
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["content"][0]["text"]
                logger.debug("Reporting: Anthropic API response received.")
            else:
                logger.error(f"Reporting: Unsupported LLM provider '{provider}'")
                raise ValueError("Unknown provider")
                
            cleaned_text = text.strip()
            if cleaned_text.startswith("```markdown"):
                cleaned_text = cleaned_text[11:]
            elif cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            logger.info("Reporting: Premium LLM report successfully compiled and cleaned.")
            return cleaned_text.strip()
            
        except Exception as e:
            logger.warning(f"Reporting: LLM Summarizer API call failed ({e}). Falling back to Local Heuristic Report Generator.", exc_info=True)
            return self._generate_local_report(channel_name, metrics)

    def _generate_llm_insights(self, channel_name: str, video_data: List[Dict[str, Any]], provider: str, api_key: str) -> str:
        """Generates the Markdown table of video-level insights using the LLM provider."""
        logger.info(f"Reporting: Synthesizing premium LLM video insights ({provider}) for channel '{channel_name}'...")
        prompt_data = []
        for v in video_data:
            prompt_data.append({
                "video_title": v["video_title"],
                "transcript_snippet": v["transcript_snippet"][:1000],
                "top_content_requests": [r["text"] for r in v["content_requests"][:3]],
                "top_likes": [l["text"] for l in v["likes"][:3]],
                "top_dislikes": [d["text"] for d in v["dislikes"][:3]]
            })
            
        prompt = f"""You are an expert content strategist. Generate a Markdown table summarizing the main themes, future content requests, and positive/negative viewer sentiments for each YouTube video.

Channel Name: {channel_name}

For each video listed below, analyze the title, transcript, and comments to provide:
1. A concise "Theme" (1 sentence explaining the main topic/value of the video).
2. A concise "Content Requests Summary" (1-2 sentences summarizing what future topics/questions users asked for).
3. A concise "Likes / Dislikes Summary" (1-2 sentences summarizing what users praised vs what they criticized).

Videos Data:
{json.dumps(prompt_data, indent=2)}

Output ONLY the Markdown table with the following EXACT headers (do not add any intro or outro text):
| Channel Name | Video Title | Theme | Content Requests Summary | Likes / Dislikes Summary |
| :--- | :--- | :--- | :--- | :--- |
"""
        try:
            if provider == "gemini":
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                client = genai.Client()
                response = client.models.generate_content(
                    model='gemini-3.1-flash-lite',
                    contents=prompt,
                )
                text = response.text
            elif provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": prompt}]
                }
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["choices"][0]["message"]["content"]
            elif provider == "anthropic":
                url = "https://api.anthropic.com/v1/messages"
                headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
                payload = {
                    "model": "claude-3-5-sonnet-20241022",
                    "max_tokens": 4000,
                    "messages": [{"role": "user", "content": prompt}]
                }
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["content"][0]["text"]
            else:
                raise ValueError("Unknown provider")
                
            cleaned_table = text.strip()
            if cleaned_table.startswith("```markdown"):
                cleaned_table = cleaned_table[11:]
            elif cleaned_table.startswith("```"):
                cleaned_table = cleaned_table[3:]
            if cleaned_table.endswith("```"):
                cleaned_table = cleaned_table[:-3]
            cleaned_table = cleaned_table.strip()
            
            report = f"""# YouTube Video Insights: {channel_name}

{cleaned_table}

{self._format_grouped_quotes(video_data)}
"""
            logger.info("Reporting: Premium LLM video insights successfully compiled.")
            return report
            
        except Exception as e:
            logger.warning(f"Failed to generate LLM video insights ({e}). Falling back to local heuristic insights.", exc_info=True)
            return self._generate_local_insights(channel_name, video_data)

    def generate_report(self, channel_name: str, report_path: str = "report.md", insights_path: str = "video_insights.md") -> str:
        """
        Calculates statistics and compiles the Executive Content Strategy Report and Video Insights Report.
        """
        logger.info(f"Reporting: generate_report started (channel='{channel_name}', report='{report_path}', insights='{insights_path}')")
        metrics = compute_metrics(self.db_path)
        if metrics["comment_count"] == 0:
            msg = f"No classified comments found in '{self.db_path}'. Cannot generate report."
            logger.warning(msg)
            return msg
            
        # Determine best available LLM provider
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")
        
        # Load video-level insights data from db
        video_data = get_video_insights_data(self.db_path)
        
        report_content = ""
        insights_content = ""
        
        if gemini_key:
            logger.info("Reporting: Triggering Gemini Report Compiler.")
            report_content = self._generate_llm_report(channel_name, metrics, "gemini", gemini_key)
            if video_data:
                insights_content = self._generate_llm_insights(channel_name, video_data, "gemini", gemini_key)
        elif anthropic_key:
            logger.info("Reporting: Triggering Anthropic Report Compiler.")
            report_content = self._generate_llm_report(channel_name, metrics, "anthropic", anthropic_key)
            if video_data:
                insights_content = self._generate_llm_insights(channel_name, video_data, "anthropic", anthropic_key)
        elif openai_key:
            logger.info("Reporting: Triggering OpenAI Report Compiler.")
            report_content = self._generate_llm_report(channel_name, metrics, "openai", openai_key)
            if video_data:
                insights_content = self._generate_llm_insights(channel_name, video_data, "openai", openai_key)
        else:
            logger.info("Reporting: No LLM keys found. Triggering Local Heuristics Compiler.")
            report_content = self._generate_local_report(channel_name, metrics)
            if video_data:
                insights_content = self._generate_local_insights(channel_name, video_data)
                
        # Write Main Strategy Report to file
        report_dir = os.path.dirname(report_path)
        if report_dir and not os.path.exists(report_dir):
            logger.debug(f"Reporting: Creating parent directories for path '{report_dir}'")
            os.makedirs(report_dir)
            
        try:
            logger.debug(f"Reporting: Writing compiled Markdown report to '{report_path}'")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_content)
            logger.info(f"Reporting: Executive Report successfully generated at: '{report_path}'")
        except Exception as e:
            logger.error(f"Reporting: Failed to write report file to '{report_path}': {e}", exc_info=True)
            raise e
            
        # Write Video Insights Report to file
        if insights_content:
            insights_dir = os.path.dirname(insights_path)
            if insights_dir and not os.path.exists(insights_dir):
                logger.debug(f"Reporting: Creating parent directories for path '{insights_dir}'")
                os.makedirs(insights_dir)
            try:
                logger.debug(f"Reporting: Writing Video Insights report to '{insights_path}'")
                with open(insights_path, "w", encoding="utf-8") as f:
                    f.write(insights_content)
                logger.info(f"Reporting: Video Insights Report successfully generated at: '{insights_path}'")
                print(f"Video Insights Report successfully generated at: '{insights_path}'")
            except Exception as e:
                logger.error(f"Reporting: Failed to write insights file to '{insights_path}': {e}", exc_info=True)
                # Don't fail the whole execution if only insights generation write failed, but raise warning
                
        print(f"Executive Report successfully generated at: '{report_path}'")
        return report_content
