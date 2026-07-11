import os
import json
import logging
import re
import sqlite3
import requests
import collections
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional

from src.database import load_enriched_comments, load_transcripts, load_channels, load_videos, load_topic_signals
from google import genai
from google.genai import types

# Configure logger
logger = logging.getLogger("feedback_engine.summarizer")

# High-frequency, low-signal words that show up constantly in YouTube comments but are not
# content topics on their own. Used to suppress grammatical-fragment "topics" like "make video"
# or bare "want"/"thing" from the keyword-frequency clustering. A bigram is only dropped if BOTH
# of its words are generic (so "improve prompts" or "google workspace" survive), while a generic
# single word is dropped outright.
GENERIC_TOPIC_TERMS = {
    "make", "made", "making", "makes", "video", "videos", "channel", "content", "watch", "watching",
    "want", "wants", "wanted", "need", "needs", "needed", "thing", "things", "way", "ways", "lot",
    "guys", "guy", "stuff", "kind", "sort", "bit", "part", "time", "times", "day", "days", "year",
    "really", "actually", "basically", "literally", "probably", "maybe", "definitely", "totally",
    "going", "gonna", "wanna", "let", "lets", "put", "take", "took", "give", "gave", "keep", "kept",
    "one", "two", "three", "first", "next", "last", "new", "old", "good", "great", "nice", "cool",
    "love", "loved", "like", "liked", "please", "thanks", "thank", "hey", "yeah", "yes", "okay",
    "much", "many", "even", "still", "also", "well", "sure", "right", "someone", "something",
    "everything", "anything", "nothing", "everyone", "people", "person", "world", "life",
    "show", "showed", "shows", "tell", "told", "say", "said", "know", "knew", "think", "thought",
    "feel", "felt", "look", "looks", "looked", "use", "used", "using", "uses", "work", "works",
    "worked", "help", "helps", "helped", "start", "started", "come", "came", "find", "found",
}

# Salutation / request-framing words. Comments that MAKE a request are dominated by phrasing like
# "hey Jeff, would love to see..." — so any bigram containing one of these is framing, not a topic,
# and is dropped even if the other word looks meaningful (e.g. "hey jeff", "would love", "love see").
FRAMING_TERMS = {
    "hey", "hi", "hello", "yo", "sir", "bro", "man", "dude", "please", "thanks", "thank", "thankyou",
    "would", "could", "should", "wish", "wishing", "hoping", "hope", "see", "seeing", "seen",
    "love", "loved", "loving", "who", "whom", "whose", "pls", "plz", "kindly", "request", "requesting",
}

# Known product/tool/domain terms exempted from the proper-noun (person-name) suppression heuristic
# below — these ARE legitimate content topics even though they're almost always capitalized.
KNOWN_PRODUCT_TERMS = {
    "google", "workspace", "drive", "calendar", "gmail", "docs", "sheets", "chatgpt", "gpt", "openai",
    "claude", "anthropic", "gemini", "notion", "excel", "microsoft", "office", "slack", "zoom",
    "youtube", "linkedin", "instagram", "tiktok", "twitter", "facebook", "meta", "apple", "windows",
    "ai", "chrome", "firefox", "safari", "python", "javascript", "figma", "canva", "airtable",
    "zapier", "hubspot", "salesforce", "asana", "trello", "monday", "clickup", "obsidian", "evernote",
}

# Splits raw comment text into sentence-like chunks so proper-noun detection can ignore
# sentence-initial capitalization (which is just normal English grammar, not a name signal).
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")

# Matches a literal question sentence (a run of non-terminal-punctuation text ending in "?").
_QUESTION_RE = re.compile(r"[^.!?]*\?")
QUESTION_STARTERS = {
    "how", "what", "why", "when", "where", "which", "who", "can", "could", "would",
    "should", "is", "are", "do", "does", "did", "will", "any"
}
_QUESTION_GROUPING_STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "can", "you", "your", "for", "to", "of",
    "and", "or", "in", "on", "at", "it", "this", "that", "with", "how", "what", "why", "any",
}
# Content-free / politeness words. A question whose only "significant" tokens are these carries no
# topic to build a video around ("could you please share your thoughts?", "any tips on that?") and
# is dropped even when it repeats. A question needs >=1 token OUTSIDE this set (a real subject like
# "copilot", "claude", "resume") to survive.
_VAGUE_QUESTION_TERMS = {
    "share", "thoughts", "thought", "thinking", "opinion", "opinions", "view", "views", "take",
    "takes", "tip", "tips", "advice", "help", "helps", "wrong", "right", "doing", "anyone",
    "someone", "everyone", "somebody", "anybody", "guys", "guy", "please", "kindly", "thanks",
    "thank", "idea", "ideas", "suggest", "suggestion", "suggestions", "comment", "comments",
    "question", "questions", "info", "information", "details", "detail", "stuff", "things", "thing",
}

_HTML_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55; margin: 0; padding: 1.5rem clamp(0.75rem, 4vw, 3rem); max-width: 1400px;
  margin-inline: auto; color: #1a1a1a; background: #fff; }
h1 { font-size: clamp(1.4rem, 3vw, 2rem); } h2 { font-size: clamp(1.15rem, 2.4vw, 1.5rem); margin-top: 2rem; }
h3 { font-size: clamp(1rem, 2vw, 1.2rem); }
hr { border: none; border-top: 1px solid #e2e2e2; margin: 1.75rem 0; }
blockquote { margin: 1rem 0; padding: 0.6rem 1rem; border-left: 4px solid #f0b429; background: #fff9e6; border-radius: 4px; }
code { background: rgba(135,131,120,0.15); padding: 0.1em 0.35em; border-radius: 3px; font-size: 0.9em; }
/* Responsive tables: each table sits in a horizontally scrollable wrapper so a wide table never
   forces the whole page to scroll on a narrow screen; on wide screens it just spans the content. */
.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; margin: 1rem 0; border: 1px solid #e2e2e2; border-radius: 6px; }
table { border-collapse: collapse; width: 100%; min-width: 720px; font-size: 0.9rem; }
th, td { border-bottom: 1px solid #ececec; padding: 0.55rem 0.7rem; text-align: left; vertical-align: top; }
th { background: #f6f6f4; position: sticky; top: 0; font-weight: 600; }
tr:last-child td { border-bottom: none; }
@media (max-width: 640px) { body { padding: 1rem 0.75rem; } table { font-size: 0.82rem; } }
@media (prefers-color-scheme: dark) {
  body { color: #e6e6e6; background: #1b1b1b; }
  hr, .table-wrap { border-color: #383838; } th, td { border-color: #333; }
  th { background: #262626; } blockquote { background: #2a2410; border-left-color: #f0b429; }
}
"""

def render_markdown_to_html(md: str, title: str = "Multi-Channel Feedback Report") -> str:
    """Minimal, dependency-free Markdown→HTML converter covering exactly the constructs this report
    emits (headings, bold/italic/code, pipe tables, lists, blockquotes, horizontal rules). Each
    table is wrapped in a `.table-wrap` scroll container and the page ships responsive CSS, so the
    report's wide tables adapt to the browser width — full-span on desktop, horizontally scrollable
    on mobile — instead of overflowing the viewport."""
    import html as _html

    def inline(t: str) -> str:
        t = _html.escape(t, quote=False)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"<em>\1</em>", t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        return t

    lines = md.split("\n")
    out: List[str] = []
    i = 0
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Table block: a header row followed by a separator row of dashes/pipes.
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            close_list()
            header = [c.strip() for c in stripped.strip("|").split("|")]
            out.append('<div class="table-wrap"><table><thead><tr>' +
                       "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
                i += 1
            out.append("</tbody></table></div>")
            continue

        if not stripped:
            close_list(); out.append(""); i += 1; continue
        if stripped == "---":
            close_list(); out.append("<hr>"); i += 1; continue
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            close_list(); lvl = len(m.group(1)); out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>"); i += 1; continue
        if stripped.startswith(">"):
            close_list(); out.append(f"<blockquote>{inline(stripped.lstrip('> ').rstrip())}</blockquote>"); i += 1; continue
        if re.match(r"^[-*]\s+", stripped):
            if not in_list:
                out.append("<ul>"); in_list = True
            item_text = re.sub(r"^[-*]\s+", "", stripped)
            out.append(f"<li>{inline(item_text)}</li>"); i += 1; continue

        close_list(); out.append(f"<p>{inline(stripped)}</p>"); i += 1

    close_list()
    body = "\n".join(out)
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{_html.escape(title)}</title><style>{_HTML_STYLE}</style></head><body>{body}</body></html>")

_TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "multichannel_feedback_report_template.md")
try:
    with open(_TEMPLATE_PATH, "r", encoding="utf-8") as _template_file:
        MULTICHANNEL_REPORT_TEMPLATE = _template_file.read()
except OSError:
    logger.warning(f"Could not read multichannel report template at '{_TEMPLATE_PATH}'.")
    MULTICHANNEL_REPORT_TEMPLATE = "# Multi-Channel Feedback Engine — Report Template\n(template file not found on disk)"

def compute_metrics(db_path: str, channel_handle: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes mathematical metrics directly from database records.
    If channel_handle is given, metrics are scoped to that channel only.
    Returns:
        Dict: Contains video_count, comment_count, positive_pct, neutral_pct, negative_pct.
    """
    logger.info(f"Computing strategic macro-metrics from classifications in '{db_path}' (channel_handle={channel_handle})...")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Unique videos count
        if channel_handle:
            cursor.execute("SELECT COUNT(DISTINCT video_id) FROM comments WHERE channel_handle = ?;", (channel_handle,))
        else:
            cursor.execute("SELECT COUNT(DISTINCT video_id) FROM comments;")
        video_count = cursor.fetchone()[0]

        # Total classified comments
        if channel_handle:
            cursor.execute("""
                SELECT COUNT(*) FROM classifications cl
                JOIN comments c ON cl.comment_id = c.comment_id
                WHERE c.channel_handle = ?;
            """, (channel_handle,))
        else:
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
        if channel_handle:
            cursor.execute("""
                SELECT cl.detected_sentiment, COUNT(*)
                FROM classifications cl
                JOIN comments c ON cl.comment_id = c.comment_id
                WHERE c.channel_handle = ?
                GROUP BY cl.detected_sentiment;
            """, (channel_handle,))
        else:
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

def get_highest_liked_comments(db_path: str, category: str, limit: int = 15, channel_handle: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves highest liked comments for a given category to provide grounding evidence.
    If channel_handle is given, results are scoped to that channel only."""
    logger.debug(f"Fetching top {limit} comments by likes for category: '{category}' (channel_handle={channel_handle})")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        if channel_handle:
            cursor.execute("""
                SELECT c.comment_text, c.like_count, c.video_title
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE cl.category = ? AND c.channel_handle = ?
                ORDER BY c.like_count DESC
                LIMIT ?;
            """, (category, channel_handle, limit))
        else:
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

def extract_local_clusters(db_path: str, channel_handle: Optional[str] = None, category_filter: Optional[List[str]] = None) -> List[Tuple[str, str, int]]:
    """
    Extracts simple noun/keyword-based topic clusters locally using
    frequency distributions on feedback and content requests.
    If channel_handle is given, clusters are scoped to that channel only.
    If category_filter is given, restricts to those classification categories
    instead of the default (Feedback & Criticisms, Content Requests).
    """
    logger.info(f"Extracting local keyword topic clusters from comment texts (channel_handle={channel_handle})...")
    categories = category_filter or ['Feedback & Criticisms', 'Content Requests']
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        placeholders = ",".join("?" * len(categories))
        if channel_handle:
            cursor.execute(f"""
                SELECT c.comment_text
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE cl.category IN ({placeholders}) AND c.channel_handle = ?;
            """, (*categories, channel_handle))
        else:
            cursor.execute(f"""
                SELECT c.comment_text
                FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE cl.category IN ({placeholders});
            """, categories)
        raw_texts = [row[0] for row in cursor.fetchall()]
        conn.close()

        # List of common stop words to exclude
        stop_words = {
            "the", "a", "an", "and", "or", "but", "if", "then", "else", "to", "of", "in", "on", "at", "by",
            "for", "with", "about", "against", "between", "into", "through", "during", "before", "after",
            "above", "below", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
            "further", "then", "once", "here", "there", "when", "where", "why", "how", "what", "which", "all", "any", "please",
            "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
            "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should",
            "now", "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her", "its", "our",
            "their", "me", "him", "us", "them", "this", "that", "these", "those", "am", "is", "are", "was",
            "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "get"
        }

        # ---- Proper-noun (person/celebrity name) suppression ----
        # Names like "Tom McDonald" pollute frequency-based clustering because they're mentioned
        # often but aren't a content topic. We can't tell "Tom" from "Tutorial" by spelling alone,
        # but real names are capitalized almost every time they appear mid-sentence, while regular
        # nouns are only capitalized at a sentence's start. Track each word's original casing at
        # non-sentence-initial positions; if it's capitalized nearly every time, treat it as a
        # likely name — UNLESS it's a known product/topic term (Google, ChatGPT, AI, ...), which we
        # want to keep since those ARE real content topics for this niche.
        cap_occurrences: Dict[str, int] = collections.Counter()
        total_occurrences: Dict[str, int] = collections.Counter()
        words_list = []
        bigram_list = []
        for raw_text in raw_texts:
            for sentence in _SENTENCE_SPLIT_RE.split(raw_text):
                raw_tokens = [w.strip(".,!?\"'()[]{}*:;") for w in sentence.split()]
                raw_tokens = [w for w in raw_tokens if w.isalpha() and len(w) > 2]
                for i, w in enumerate(raw_tokens):
                    lw = w.lower()
                    if i > 0:  # skip sentence-initial word — capitalization there is uninformative
                        total_occurrences[lw] += 1
                        if w[0].isupper():
                            cap_occurrences[lw] += 1

                lower_tokens = [w.lower() for w in raw_tokens]
                words_list.extend(w for w in lower_tokens if w not in stop_words)
                for i in range(len(lower_tokens) - 1):
                    w1, w2 = lower_tokens[i], lower_tokens[i + 1]
                    if w1 not in stop_words and w2 not in stop_words:
                        bigram_list.append(f"{w1} {w2}")

        likely_names = {
            w for w, total in total_occurrences.items()
            if total >= 3 and (cap_occurrences[w] / total) >= 0.7 and w not in KNOWN_PRODUCT_TERMS
        }
        if likely_names:
            logger.debug(f"Suppressing likely proper-noun/name tokens from clustering: {likely_names}")

        unigram_counter = collections.Counter(w for w in words_list if w not in likely_names)
        bigram_counter = collections.Counter(
            bg for bg in bigram_list if not any(w in likely_names for w in bg.split())
        )
        logger.debug(f"Top unigrams: {unigram_counter.most_common(5)} | Top bigrams: {bigram_counter.most_common(5)}")

        themes = {
            "audio": "Audio Clarity & Voice Presentation",
            "video": "Visual Editing & Production Quality",
            "pacing": "Structure and Narrative Pacing",
            "explain": "Educational Scope Expansion",
            "thumbnail": "Thumbnail & CTR Aesthetics",
            "tutorial": "Coding and Hands-on Guides",
            "host": "On-screen Presentation and Energy"
        }

        # Prefer bigrams (more specific) that repeat at least 3 times; fill remaining slots with
        # top unigrams that aren't already part of a chosen bigram. Suppress generic-fragment
        # topics: drop a bigram only if BOTH tokens are generic, and drop any generic single word.
        def bigram_is_noise(bg: str) -> bool:
            words = bg.split()
            # Drop if it contains any salutation/framing word, or if both words are generic.
            if any(w in FRAMING_TERMS for w in words):
                return True
            return all(w in GENERIC_TOPIC_TERMS for w in words)

        common: List[Tuple[str, int]] = [
            (kw, count) for kw, count in bigram_counter.most_common(30)
            if count >= 3 and not bigram_is_noise(kw)
        ][:5]
        for word, count in unigram_counter.most_common(30):
            if len(common) >= 5:
                break
            if word in GENERIC_TOPIC_TERMS or word in FRAMING_TERMS:
                continue
            if any(word in kw.split() for kw, _ in common):
                continue
            common.append((word, count))
        common = sorted(common, key=lambda x: -x[1])[:5]

        clusters = []
        for kw, count in common:
            if " " in kw:
                theme = themes.get(kw, kw.title())
            else:
                theme = themes.get(kw, f"'{kw.capitalize()}' Discussion Theme")
            clusters.append((theme, kw, count))

        # No hardcoded fallback: an empty result means there's genuinely no classified signal yet
        # (e.g. this channel hasn't been classified). Presenting fabricated placeholder topics as
        # real findings is worse than honestly reporting "insufficient data".
        logger.info(f"Formulated {len(clusters[:3])} strategic clusters locally.")
        return clusters[:3]
    except Exception as e:
        logger.error(f"Error formulating local clusters: {e}", exc_info=True)
        return []

def extract_verbatim_questions(db_path: str, channel_handle: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
    """Pulls literal, real viewer questions out of Content Requests comments and groups
    near-identical phrasings together, so the most-repeated exact ask surfaces as a ready-made
    video title in the viewer's own words — often a stronger signal than keyword clustering,
    since it's not a paraphrase or abstraction, it's what people actually typed."""
    logger.info(f"Mining verbatim viewer questions (channel_handle={channel_handle})...")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        if channel_handle:
            cursor.execute("""
                SELECT c.comment_text, c.like_count FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE cl.category = 'Content Requests' AND c.channel_handle = ?;
            """, (channel_handle,))
        else:
            cursor.execute("""
                SELECT c.comment_text, c.like_count FROM comments c
                JOIN classifications cl ON c.comment_id = cl.comment_id
                WHERE cl.category = 'Content Requests';
            """)
        rows = cursor.fetchall()
        conn.close()
    except sqlite3.Error as e:
        logger.error(f"Failed to fetch content-request comments for question mining: {e}", exc_info=True)
        return []

    # 1. Extract literal question sentences (or, failing a "?", comments that open with a
    #    question-starter word — some viewers skip the question mark).
    candidates: List[Tuple[str, int]] = []
    for text, likes in rows:
        text = text or ""
        found = [q.strip() for q in _QUESTION_RE.findall(text) if len(q.split()) >= 3]
        if found:
            candidates.extend((q, likes or 0) for q in found)
        else:
            stripped = text.strip()
            first_word = stripped.split()[0].lower().strip(".,!?\"'") if stripped else ""
            if first_word in QUESTION_STARTERS and len(stripped.split()) >= 4:
                candidates.append((stripped, likes or 0))

    # 2. Group near-identical phrasings by their sorted significant-word signature, keeping the
    #    highest-liked exact wording as the representative example for each group. Requiring 2+
    #    genuinely content-bearing words (not just generic/framing filler) is what separates a
    #    real title candidate ("Claude vs Manus", "crypto market entry point") from vague pile-on
    #    phrasing ("what's your take on this approach", "any tips on that") that repeats often but
    #    names nothing to actually make a video about.
    groups: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for q, likes in candidates:
        tokens = tuple(sorted({
            w for w in (t.strip(".,!?\"'()[]{}*:;").lower() for t in q.split())
            if w.isalpha() and len(w) > 2
            and w not in _QUESTION_GROUPING_STOPWORDS and w not in FRAMING_TERMS and w not in GENERIC_TOPIC_TERMS
        }))
        # Require at least one genuinely substantive token (a real subject, not politeness/vague
        # filler). "could you please share your thoughts?" → {share, thoughts} ⊂ vague → dropped;
        # "should i use manus or claude?" → {manus, claude} survive → kept.
        substantive = [t for t in tokens if t not in _VAGUE_QUESTION_TERMS]
        if not substantive:
            continue
        g = groups.setdefault(tokens, {"count": 0, "best_likes": -1, "example": q})
        g["count"] += 1
        if likes > g["best_likes"]:
            g["best_likes"] = likes
            g["example"] = q

    ranked = sorted(groups.values(), key=lambda g: (-g["count"], -g["best_likes"]))
    logger.info(f"Verbatim question mining found {len(ranked)} distinct question(s), returning top {min(limit, len(ranked))}.")
    return [
        {"question": g["example"], "repeat_count": g["count"], "top_likes": max(g["best_likes"], 0)}
        for g in ranked[:limit]
    ]

def get_channel_video_titles(db_path: str, channel_handle: str) -> List[str]:
    """Retrieves the distinct video titles scraped for a given channel (used for topic-coverage checks)."""
    logger.debug(f"Fetching distinct video titles for channel_handle={channel_handle}")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT video_title FROM comments WHERE channel_handle = ?;", (channel_handle,))
        titles = [row[0] for row in cursor.fetchall()]
        conn.close()
        return titles
    except sqlite3.Error as e:
        logger.error(f"Failed to query video titles for channel '{channel_handle}': {e}", exc_info=True)
        return []

def _compute_video_velocity(view_count: int, published_at: Optional[str], now: datetime) -> Optional[float]:
    """Views-per-day since publish. Returns None when published_at isn't available (e.g. legacy
    rows scraped before this field was tracked) rather than fabricating a number."""
    if not published_at:
        return None
    try:
        published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        days = max(1, (now - published).days)
        return round(view_count / days, 1)
    except (ValueError, TypeError):
        return None

def get_channel_video_stats(db_path: str, channel_handle: str) -> Dict[str, Any]:
    """Loads per-video view_count/published_at for a channel and computes the channel's median
    view count and median view-velocity. These are the baselines individual topics get compared
    against for view-outperformance scoring (Tier 1): a topic isn't "hot" because it has many
    comments, it's hot if the videos covering it beat the channel's own normal performance."""
    videos = load_videos(db_path, channel_handle=channel_handle)
    if not videos:
        return {"videos": [], "median_views": 0, "median_velocity": 0.0}

    now = datetime.now(timezone.utc)
    for v in videos:
        v["_velocity"] = _compute_video_velocity(v["view_count"], v.get("published_at"), now)

    view_counts = sorted(v["view_count"] for v in videos)
    median_views = view_counts[len(view_counts) // 2] if view_counts else 0
    velocities = sorted(v["_velocity"] for v in videos if v["_velocity"] is not None)
    median_velocity = velocities[len(velocities) // 2] if velocities else 0.0

    return {"videos": videos, "median_views": median_views, "median_velocity": median_velocity}

def get_topic_video_performance(db_path: str, channel_handle: str, keyword: str, channel_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Finds the videos on this channel whose comments or title discuss `keyword`, and scores that
    topic's view-outperformance (avg views of matching videos ÷ channel median views) and velocity
    multiplier (avg velocity of matching videos ÷ channel median velocity). This is the core Tier 1
    fix: ranking by what the audience actually WATCHED, not just what they commented about."""
    if not channel_stats["videos"]:
        return {"matching_video_count": 0, "view_multiplier": None, "velocity_multiplier": None, "trend": None}
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        like_pattern = f"%{keyword.lower()}%"
        cursor.execute(
            "SELECT DISTINCT video_id FROM comments WHERE channel_handle = ? AND LOWER(comment_text) LIKE ?;",
            (channel_handle, like_pattern)
        )
        matching_ids = {row[0] for row in cursor.fetchall()}
        cursor.execute(
            "SELECT DISTINCT video_id FROM videos WHERE channel_handle = ? AND LOWER(video_title) LIKE ?;",
            (channel_handle, like_pattern)
        )
        matching_ids |= {row[0] for row in cursor.fetchall()}
        conn.close()
    except sqlite3.Error as e:
        logger.error(f"Failed to find topic videos for keyword '{keyword}': {e}", exc_info=True)
        return {"matching_video_count": 0, "view_multiplier": None, "velocity_multiplier": None, "trend": None}

    matching_videos = [v for v in channel_stats["videos"] if v["video_id"] in matching_ids]
    if not matching_videos:
        return {"matching_video_count": 0, "view_multiplier": None, "velocity_multiplier": None, "trend": None}

    avg_views = sum(v["view_count"] for v in matching_videos) / len(matching_videos)
    median_views = channel_stats["median_views"] or 1
    view_multiplier = round(avg_views / median_views, 2)

    velocities = [v["_velocity"] for v in matching_videos if v.get("_velocity") is not None]
    velocity_multiplier = None
    trend = None
    if velocities and channel_stats["median_velocity"]:
        avg_velocity = sum(velocities) / len(velocities)
        velocity_multiplier = round(avg_velocity / channel_stats["median_velocity"], 2)
        trend = "↗ outperforming" if velocity_multiplier >= 1.2 else ("↘ underperforming" if velocity_multiplier <= 0.8 else "→ steady")

    return {
        "matching_video_count": len(matching_videos),
        "view_multiplier": view_multiplier,
        "velocity_multiplier": velocity_multiplier,
        "trend": trend,
    }

def get_channel_classified_pct(db_path: str, channel_handle: str) -> float:
    """Returns the percentage of this channel's scraped comments that have been classified so far.
    Low completeness means topic clusters and sentiment splits for this channel are based on a thin
    (or empty) sample and should be treated as low-confidence, not as full-channel findings."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM comments WHERE channel_handle = ?;", (channel_handle,))
        total = cursor.fetchone()[0]
        cursor.execute(
            """
            SELECT COUNT(*) FROM classifications cl
            JOIN comments c ON cl.comment_id = c.comment_id
            WHERE c.channel_handle = ?;
            """,
            (channel_handle,)
        )
        classified = cursor.fetchone()[0]
        conn.close()
        return round(100 * classified / total, 1) if total else 0.0
    except sqlite3.Error as e:
        logger.error(f"Failed to compute classification completeness for '{channel_handle}': {e}", exc_info=True)
        return 0.0

def get_channel_dataset(db_path: str, channel_handle: str, channel_title: str, role: str) -> Dict[str, Any]:
    """Aggregates all per-channel signal needed for cross-channel reporting: metrics, topic clusters
    (split by content-request vs. pain-point category), grounding comments, and video-title coverage."""
    logger.info(f"Building channel dataset for '{channel_title}' (handle={channel_handle}, role={role})...")
    return {
        "channel_handle": channel_handle,
        "channel_title": channel_title or channel_handle,
        "role": role,
        "metrics": compute_metrics(db_path, channel_handle=channel_handle),
        "classified_pct": get_channel_classified_pct(db_path, channel_handle),
        "request_clusters": extract_local_clusters(db_path, channel_handle=channel_handle, category_filter=["Content Requests"]),
        "pain_clusters": extract_local_clusters(db_path, channel_handle=channel_handle, category_filter=["Feedback & Criticisms"]),
        "feedback_comments": get_highest_liked_comments(db_path, "Feedback & Criticisms", limit=10, channel_handle=channel_handle),
        "request_comments": get_highest_liked_comments(db_path, "Content Requests", limit=10, channel_handle=channel_handle),
        "community_comments": get_highest_liked_comments(db_path, "Community & Sentiment", limit=10, channel_handle=channel_handle),
        "video_titles": get_channel_video_titles(db_path, channel_handle),
        "video_stats": get_channel_video_stats(db_path, channel_handle),
        "verbatim_questions": extract_verbatim_questions(db_path, channel_handle=channel_handle, limit=10),
    }

TOOL_TYPE_TERMS = KNOWN_PRODUCT_TERMS | {
    "template", "templates", "tool", "tools", "app", "apps", "software", "system", "systems",
    "setup", "workflow", "workflows", "automation", "prompt", "prompts", "prompting",
}
OUTCOME_TYPE_TERMS = {
    "job", "jobs", "interview", "interviews", "offer", "offers", "hired", "salary", "promotion",
    "income", "money", "raise", "career", "negotiation", "negotiate", "hire", "hiring",
}

def classify_topic_type(keyword: str) -> str:
    """Tags a topic keyword as Tool (a product/technique), Outcome (a result the viewer wants),
    or Task (a how-to/process) — so Section A separates "teach a tool" videos from "sell an
    outcome" videos, which call for different titles, thumbnails, and hooks."""
    words = set(keyword.lower().split())
    if words & OUTCOME_TYPE_TERMS:
        return "Outcome"
    if words & TOOL_TYPE_TERMS:
        return "Tool"
    return "Task"

# Trigger words that, when present in the creator's stated angle, pull whole vocab families into
# the "on-angle" set. This is how a lexical scorer approximates semantic relevance without
# embeddings: an angle mentioning "AI/productivity/tools" makes every product/tool term on-angle;
# one mentioning "professional/career/work" makes career-task terms on-angle.
_ANGLE_TECH_TRIGGERS = {"ai", "productivity", "tool", "tools", "software", "app", "apps", "workflow",
                        "automation", "tech", "technical", "digital", "prompt", "prompting", "chatgpt"}
_ANGLE_WORK_TRIGGERS = {"professional", "professionals", "career", "job", "jobs", "work", "office",
                        "productivity", "business", "corporate", "employee", "workplace"}
_ANGLE_WORK_VOCAB = {"job", "jobs", "resume", "cover", "letter", "interview", "interviews", "email",
                     "emails", "inbox", "calendar", "meeting", "meetings", "workflow", "schedule",
                     "task", "tasks", "note", "notes", "document", "documents", "report", "reports",
                     "presentation", "slides", "spreadsheet", "spreadsheets", "productivity"}

def build_angle_vocab(channel_angle: Optional[str]) -> Tuple[set, set]:
    """Turns the creator's free-text angle into (core_terms, expanded_vocab). Core terms are the
    significant words literally in the angle; expanded vocab additionally pulls in whole product/
    tool and career-task families when the angle references those domains. Returns two empty sets
    when no angle is set (relevance scoring then becomes a no-op). This is deliberately lexical and
    high-precision-on-clear-cases: it reliably sinks obviously off-angle topics ("make money",
    "real estate", "crypto") and lifts clearly on-angle ones, while borderline semantic calls are
    left to the LLM report path, which receives the angle explicitly."""
    if not channel_angle:
        return set(), set()
    lower = channel_angle.lower()
    core = {
        w.strip(".,!?\"'()[]{}*:;/-") for w in lower.split()
        if len(w.strip(".,!?\"'()[]{}*:;/-")) >= 2
        and w.strip(".,!?\"'()[]{}*:;/-").isalpha()
        and w.strip(".,!?\"'()[]{}*:;/-") not in {"for", "and", "the", "with", "your", "you", "tips", "non"}
    }
    vocab = set(core)
    if core & _ANGLE_TECH_TRIGGERS or any(t in lower for t in _ANGLE_TECH_TRIGGERS):
        vocab |= TOOL_TYPE_TERMS
    if core & _ANGLE_WORK_TRIGGERS or any(t in lower for t in _ANGLE_WORK_TRIGGERS):
        vocab |= _ANGLE_WORK_VOCAB
    return core, vocab

def angle_relevance(text: str, core_terms: set, angle_vocab: set) -> Optional[float]:
    """Scores how well `text` (a topic keyword or a viewer question) fits the creator's angle.
    Returns None when no angle is configured (neutral). Otherwise: 1.0 when the text hits the
    expanded on-angle vocab, 0.8 when it only hits a core angle word, and a 0.25 floor for clearly
    off-angle text — a strong enough penalty to demote off-brand topics without hard-dropping them
    (they may still be worth a mention, just not rank 1)."""
    if not core_terms and not angle_vocab:
        return None
    tokens = {
        w.strip(".,!?\"'()[]{}*:;/-").lower() for w in text.split()
        if w.strip(".,!?\"'()[]{}*:;/-").isalpha()
    }
    if tokens & angle_vocab:
        return 1.0
    if tokens & core_terms:
        return 0.8
    return 0.25

_DISPLAY_NAME_MAP = {
    "chat gpt": "ChatGPT", "chatgpt": "ChatGPT", "gpt": "GPT", "ai": "AI",
    "google workspace": "Google Workspace", "google drive": "Google Drive",
    "google calendar": "Google Calendar", "google sheets": "Google Sheets", "google docs": "Google Docs",
    "inbox zero": "Inbox Zero", "cover letter": "Cover Letter", "real estate": "Real Estate",
    "vibe coding": "Vibe Coding", "data science": "Data Science", "data scientist": "Data Scientist",
    "computer science": "Computer Science", "prompt engineering": "Prompt Engineering",
}

def display_topic(kw: str) -> str:
    """Human-facing topic label: fixes known product casing (chat gpt → ChatGPT) and otherwise
    title-cases so the report reads professionally instead of showing raw keyword tokens."""
    low = kw.lower().strip()
    if low in _DISPLAY_NAME_MAP:
        return _DISPLAY_NAME_MAP[low]
    return " ".join(w.capitalize() for w in kw.split())

def draft_working_title(topic: str, ttype: str) -> str:
    """Generates a title-SHAPED draft (never an internal note) for the offline heuristic path.
    These are intentionally generic scaffolds — the LLM path produces real click-worthy titles —
    but they read like a video title so the "Working title" field is never a leaked caveat."""
    t = topic.strip()
    low = t.lower()
    if ttype == "Outcome":
        return f"The realistic way to {low} (no hype, just what works)"
    if ttype == "Tool":
        return f"{t}: the setup most people get wrong"
    return f"{t}, step by step — what actually works"

def suggested_creative_angle(topic: str, kind: str, is_whitespace: bool, covered_channels: List[str], primary_channel: str) -> str:
    """Returns a real creative DIRECTION for the 'Suggested angle' column (never a caveat about
    volume — those belong in the confidence note). Tailored to whether the topic is whitespace, a
    contested request, a competitor pain point to differentiate on, or the creator's own request."""
    t = topic.strip()
    covered = ", ".join(covered_channels) if covered_channels else ""
    if kind == "pain":
        return f'Cover "{t}" but fix the exact complaint {primary_channel}\'s viewers keep raising about it'
    if kind == "own_request":
        return f'Answer your audience\'s recurring "{t}" ask directly, in their own words'
    if is_whitespace:
        return f'Be first: a definitive "{t}" explainer nobody in the tracked set has nailed yet'
    return f'Out-depth {covered or "the incumbents"} — a more specific, more practical take on "{t}"'

def format_attention_signals(view_perf: Optional[Dict[str, Any]], topic_signal: Optional[Dict[str, Any]]) -> str:
    """Compact, honest summary of every attention signal available for a topic. Signals that
    weren't fetched/available are shown as explicit N/A notes rather than silently omitted, so a
    reader can tell "we checked and found nothing" apart from "we never checked"."""
    parts = []
    if view_perf and view_perf.get("matching_video_count"):
        vm = view_perf.get("view_multiplier")
        parts.append(f"views {vm}×" if vm is not None else "views: n/a")
        velm = view_perf.get("velocity_multiplier")
        if velm is not None:
            parts.append(f"velocity {velm}×")
        if view_perf.get("trend"):
            parts.append(view_perf["trend"])
    else:
        parts.append("views: N/A (re-scrape needed for view data)")

    if topic_signal:
        direction = topic_signal.get("trend_direction")
        if direction:
            parts.append(f"search trend: {direction}")
        result_count = topic_signal.get("search_result_count")
        if result_count is not None:
            saturation = "low" if result_count < 100_000 else ("medium" if result_count < 1_000_000 else "high")
            parts.append(f"saturation: {saturation} ({result_count:,} results)")
    else:
        parts.append("search signal: not fetched")

    return " · ".join(parts)

def compute_attention_score(
    mention_count: int, max_mention_count: int,
    view_perf: Optional[Dict[str, Any]], topic_signal: Optional[Dict[str, Any]],
    angle_fit: Optional[float] = None, velocity_perf: Optional[Dict[str, Any]] = None,
    winnability: Optional[float] = None,
) -> Tuple[str, str, float]:
    """Composite score blending demand (comment mentions), view-outperformance, view VELOCITY,
    search-trend direction, search saturation, and newcomer-WINNABILITY into a transparent 0-1
    score, bucketed for table display. Falls back to whatever sub-scores are available — the
    breakdown string always shows exactly which were used, so "High" never hides a guess.

    `angle_fit` (0-1, or None when no channel angle) is a MULTIPLIER on the final composite so an
    off-angle topic is genuinely demoted (×0.25) rather than rescued by strong attention elsewhere.
    `winnability` (0-1, or None) captures how realistically a NEW/small channel can win the topic:
    genuine whitespace scores high, a topic the tracked incumbent already dominates scores low — so
    a brand-new channel isn't told to go head-to-head on an established creator's home turf as its
    first video. It's an averaged sub-score (a strong nudge, not an override).
    Returns (bucket, breakdown, composite_float) so callers can sort candidates globally by score."""
    demand_score = mention_count / max_mention_count if max_mention_count else 0.5

    view_score = None
    if view_perf and view_perf.get("view_multiplier") is not None:
        view_score = min(1.0, view_perf["view_multiplier"] / 3.0)

    velocity_score = None
    vp = velocity_perf if velocity_perf is not None else view_perf
    if vp and vp.get("velocity_multiplier") is not None:
        velocity_score = min(1.0, vp["velocity_multiplier"] / 3.0)

    trend_score = None
    if topic_signal and topic_signal.get("trend_direction"):
        trend_score = {"Rising": 1.0, "Stable": 0.5, "Declining": 0.1}.get(topic_signal["trend_direction"])

    saturation_score = None
    if topic_signal and topic_signal.get("search_result_count") is not None:
        rc = topic_signal["search_result_count"]
        saturation_score = 1.0 if rc < 50_000 else (0.6 if rc < 500_000 else 0.2)

    sub_scores = [s for s in (view_score, velocity_score, trend_score, saturation_score, winnability) if s is not None]
    composite = 0.5 * demand_score + 0.5 * (sum(sub_scores) / len(sub_scores)) if sub_scores else demand_score

    if angle_fit is not None:
        composite *= angle_fit

    if composite >= 0.7:
        bucket = "High"
    elif composite >= 0.45:
        bucket = "Medium"
    elif composite >= 0.25:
        bucket = "Low-Medium"
    else:
        bucket = "Low"

    breakdown = f"{composite:.2f} (demand {demand_score:.2f}"
    if view_score is not None:
        breakdown += f", views {view_score:.2f}"
    if velocity_score is not None:
        breakdown += f", velocity {velocity_score:.2f}"
    if trend_score is not None:
        breakdown += f", trend {trend_score:.2f}"
    if saturation_score is not None:
        breakdown += f", saturation {saturation_score:.2f}"
    if winnability is not None:
        breakdown += f", winnability {winnability:.2f}"
    if angle_fit is not None:
        breakdown += f", ×angle-fit {angle_fit:.2f}"
    breakdown += ")"

    return bucket, breakdown, composite


class ReportingEngine:
    def __init__(self, db_path: str, channel_angle: Optional[str] = None):
        self.db_path = db_path
        # Optional free-text description of the creator's intended niche/angle for their own
        # channel (e.g. "career advice for non-technical professionals"). Surfaced in the report
        # header as context for the reader; passed to the LLM path so it can weigh relevance.
        self.channel_angle = channel_angle
        logger.debug(f"ReportingEngine instantiated targeting database: '{self.db_path}' (channel_angle={channel_angle})")
        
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

    def _build_channel_datasets(self) -> List[Dict[str, Any]]:
        """Loads the channel registry and builds a full per-channel dataset for each tracked channel."""
        channels = load_channels(self.db_path)
        return [
            get_channel_dataset(self.db_path, ch["channel_handle"], ch["channel_title"], ch["role"])
            for ch in channels
        ]

    @staticmethod
    def _top_matching_comment(comments: List[Dict[str, Any]], keyword: str) -> str:
        """Finds the highest-liked comment containing `keyword`, formatted as grounding evidence.
        Tries a few surface forms of the keyword so multi-word product terms match real usage
        (bigram keyword "chat gpt" also matches "chatgpt"/"ChatGPT"; the display name is tried too),
        but never loosens to individual tokens — the quote must genuinely be about the topic.
        Falls back to an honest 'no exact match' note rather than omitting the column silently."""
        low = keyword.lower()
        variants = {low, low.replace(" ", ""), display_topic(keyword).lower()}
        matches = [c for c in comments if any(v in c["text"].lower() for v in variants)]
        if not matches:
            return "*(no exact-match comment captured — based on aggregate keyword frequency only)*"
        best = max(matches, key=lambda c: c["likes"])
        cleaned = best["text"].replace("\n", " ").replace("|", "\\|").strip()
        if len(cleaned) > 90:
            cleaned = cleaned[:90] + "..."
        return f"\"{cleaned}\" ({best['likes']} likes)"

    def _generate_local_multichannel_report(self, datasets: List[Dict[str, Any]]) -> str:
        """Fills the multi-channel feedback report template locally from aggregated per-channel data.
        `own` may be None when no channel has been registered with role='own' yet (e.g. pre-launch
        competitor research before starting a channel) — every section degrades gracefully in that case."""
        logger.info("Reporting: Compiling Local Heuristics Multi-Channel Report...")
        own = next((d for d in datasets if d["role"] == "own"), None)
        competitors = [d for d in datasets if d is not own]
        evidence = self._top_matching_comment

        # Angle vocabulary drives relevance scoring below so an off-brand topic (however popular)
        # can't win rank 1 when the creator has declared a niche.
        angle_core, angle_vocab = build_angle_vocab(self.channel_angle)
        has_angle = bool(angle_core or angle_vocab)

        weakest_competitor = max(competitors, key=lambda c: c["metrics"]["negative_pct"]) if competitors else None
        if weakest_competitor and weakest_competitor["pain_clusters"]:
            theme, kw, count = weakest_competitor["pain_clusters"][0]
            top_weakness_line = f"**{weakest_competitor['channel_title']}** scores {weakest_competitor['metrics']['negative_pct']}% negative sentiment, driven by recurring complaints about {theme.lower()} (`{kw}`, {count} mentions)"
        elif weakest_competitor:
            top_weakness_line = f"**{weakest_competitor['channel_title']}** scores {weakest_competitor['metrics']['negative_pct']}% negative sentiment, but no dominant recurring complaint was identified"
        else:
            top_weakness_line = "No competitor channels tracked yet"

        # Niche-wide issue: a pain-point keyword shared by 2+ tracked channels (works with or without an own channel).
        pain_keyword_channels: Dict[str, set] = {}
        for ds in datasets:
            for _, kw, _ in ds["pain_clusters"]:
                pain_keyword_channels.setdefault(kw, set()).add(ds["channel_title"])
        niche_candidates = sorted(
            [(kw, chans) for kw, chans in pain_keyword_channels.items() if len(chans) >= 2],
            key=lambda x: -len(x[1])
        )
        if niche_candidates:
            kw, chans = niche_candidates[0]
            niche_issue_line = f"**{kw.capitalize()}** appears in feedback across {', '.join(sorted(chans))} — likely an audience-wide expectation for the niche, not a single-creator issue"
        else:
            niche_issue_line = "No persistent cross-channel issue identified yet — needs more tracked channels or comment volume"

        # ---- Section A: angle-aware scored candidate pool ----
        # Instead of a fixed sequence of branches that each hard-pick one topic (which let the
        # single loudest competitor topic take rank 1 regardless of the creator's niche), build ONE
        # candidate pool from BOTH content-request AND pain-point clusters across every channel,
        # score each by the angle-adjusted attention composite, and sort globally. Rank 1 is then
        # "highest attention among topics that fit this channel," not "most-mentioned topic anywhere."
        topic_signals_cache = load_topic_signals(self.db_path)
        title_index = {ds["channel_handle"]: " ".join(ds["video_titles"]).lower() for ds in datasets}

        candidates: Dict[str, Dict[str, Any]] = {}
        for ds in datasets:
            for kind, clusters, comments_key in (
                ("request", ds["request_clusters"], "request_comments"),
                ("pain", ds["pain_clusters"], "feedback_comments"),
            ):
                for _theme, kw, count in clusters:
                    cur = candidates.get(kw)
                    if cur is None or count > cur["count"]:
                        candidates[kw] = {
                            "kw": kw, "count": count, "ds": ds, "kind": kind,
                            "comments_key": comments_key,
                        }

        max_count = max((c["count"] for c in candidates.values()), default=1)
        scored = []  # (composite, tuple-for-rendering)
        for c in candidates.values():
            kw, count, ds, kind = c["kw"], c["count"], c["ds"], c["kind"]
            topic = display_topic(kw)
            ttype = classify_topic_type(kw)
            primary_title = ds["channel_title"]

            covered = [d["channel_title"] for d in datasets if d is not ds and kw in title_index[d["channel_handle"]]]
            if bool(own) and own is not ds and kw in title_index.get(own["channel_handle"], ""):
                covered.append("your channel")
            is_whitespace = not covered

            neg_pct = ds["metrics"]["negative_pct"]
            high_friction = neg_pct >= 15  # channel-level proxy: only frame feedback topics as
            #                                friction/complaints when this channel is genuinely
            #                                contentious; a low-neg channel's feedback topics are
            #                                just high-engagement discussion, not complaints (#4).

            # Source label is driven by BOTH origin (request vs feedback), coverage, AND sentiment,
            # so it never contradicts the Coverage column and never mislabels a merely-discussed
            # topic as a "complaint".
            if ds["role"] == "own":
                src = "Your audience's recurring request" if kind == "request" else "Your audience's recurring critique"
                support = f"{primary_title} ×{count}"
                effective_kind = "own_request"
            elif kind == "pain":
                # pain = "keyword frequent in critical-feedback comments" ≠ a complaint. Frame as a
                # complaint/differentiation play ONLY when the topic is already covered AND the
                # channel is high-friction; otherwise it's an engagement signal, not a fix-it.
                if is_whitespace:
                    src = "High engagement in feedback discussion (no dedicated video yet)"
                    effective_kind = "request"
                    support = f"{primary_title} — {count} mentions in feedback comments"
                elif high_friction:
                    src = "Covered but high-friction (differentiation play)"
                    effective_kind = "pain"
                    support = f"{primary_title} — {count} feedback mentions, {neg_pct}% negative"
                else:
                    src = "Actively discussed, not owned (deepen & out-do)"
                    effective_kind = "request"
                    support = f"{primary_title} — {count} mentions in feedback comments"
            elif is_whitespace:
                src = "Requested — nobody covers it (whitespace)"
                support = f"{primary_title} ×{count}"
                effective_kind = "request"
            else:
                src = "Requested — existing coverage is contested"
                support = f"{primary_title} ×{count}"
                effective_kind = "request"

            if is_whitespace:
                coverage = "Whitespace — nobody in the tracked set"
                winnability = 1.0
            elif effective_kind == "pain":
                coverage = f"Contested — covered by {', '.join(covered)}"
                winnability = 0.45  # incumbent already owns it — hard for a newcomer to win head-on
            else:
                coverage = f"Partial — also covered by {', '.join(covered)}"
                winnability = 0.65

            view_perf = get_topic_video_performance(self.db_path, ds["channel_handle"], kw, ds["video_stats"])
            topic_signal = topic_signals_cache.get(kw)
            fit = angle_relevance(kw, angle_core, angle_vocab)
            score_bucket, score_breakdown, composite = compute_attention_score(
                count, max_count, view_perf, topic_signal, angle_fit=fit, winnability=winnability)
            signals_str = format_attention_signals(view_perf, topic_signal)
            # Grounding evidence is computed IN CODE across all of this channel's comment categories
            # (never chosen by an LLM), so the Evidence column can't drift to a plausible-but-
            # unrelated quote — it's an exact keyword match or an honest "no exact-match" note.
            ev = evidence(ds["request_comments"] + ds["feedback_comments"] + ds["community_comments"], kw)

            angle_str = suggested_creative_angle(topic, effective_kind, is_whitespace, covered, primary_title)
            working_title = draft_working_title(topic, ttype)
            off_angle = fit is not None and fit < 0.5
            low_volume = count < max(3, 0.25 * max_count)
            notes = []
            if off_angle:
                notes.append("⚠ off-angle for your stated niche — included for completeness, not recommended")
            if low_volume:
                notes.append("low current volume — validate with a short before a full video")
            if winnability <= 0.5:
                notes.append("incumbent already owns this — harder to win as a new channel; lead with a sharper differentiation")
            confidence_note = "; ".join(notes) if notes else "—"

            scored.append((composite, {
                "topic": topic, "ttype": ttype, "source": src, "support": support, "src_channel": primary_title,
                "score_bucket": score_bucket, "score_full": f"{score_bucket} ({score_breakdown})",
                "signals": signals_str, "coverage": coverage, "angle": angle_str,
                "working_title": working_title, "confidence_note": confidence_note, "ev": ev,
            }))

        scored.sort(key=lambda x: -x[0])
        scored_rows = []
        for rank, (_composite, row) in enumerate(scored[:8], 1):
            row["rank"] = rank
            scored_rows.append(row)

        # #5 — warn when the backlog leans on a single channel (thin, one-audience signal dressed
        # up as multi-channel). Computed over the shown rows.
        src_channels = {row["src_channel"] for row in scored_rows}
        single_channel_warning = ""
        if len(competitors) >= 1 and len(src_channels) == 1 and len(scored_rows) >= 3:
            only = next(iter(src_channels))
            single_channel_warning = (
                f"\n> ⚠️ **Single-channel signal:** every ranked topic below traces to **{only}** — the other "
                f"tracked channel(s) contributed no on-angle topics. Treat this as \"{only}'s audience wants…\", "
                f"not cross-niche validation. Add 2-3 more on-angle competitors for stronger, corroborated signal.\n"
            )

        # Top signal for the executive summary is now literally rank 1 of the angle-aware pool.
        if scored_rows:
            r1 = scored_rows[0]
            fit_clause = "" if not has_angle else " (fits your stated angle)"
            top_signal_line = f"**{r1['topic']}** — {r1['source'].lower()}; ranked #1 by attention signal{fit_clause}. {r1['support']}"
        else:
            top_signal_line = "No topic signal available yet — scrape/classify more channels to populate the backlog"

        if not scored_rows:
            backlog_table = "| - | No content-request signal available yet | - | - | - | - | - | - | - | - |"
        else:
            backlog_table = "\n".join(
                f"| {row['rank']} | {row['topic']} | {row['ttype']} | {row['source']} | {row['support']} | {row['score_bucket']} | {row['signals']} | {row['coverage']} | {row['angle']} | {row['ev']} |"
                for row in scored_rows
            )

        # ---- Per-competitor sentiment & pain-point benchmark ----
        competitor_sections = []
        for comp in competitors:
            m = comp["metrics"]
            pct = comp.get("classified_pct", 0.0)
            confidence_note = (
                f"⚠️ Low confidence — only {pct}% of this channel's scraped comments have been classified so far; pain points below may be incomplete or placeholder."
                if pct < 20 else f"Based on {pct}% of scraped comments classified."
            )
            pain_lines = "\n".join(
                f"{i}) {theme} — appears in feedback ({count} mentions analyzed)"
                for i, (theme, kw, count) in enumerate(comp["pain_clusters"][:3], 1)
            ) or "No recurring pain points identified yet (insufficient classified feedback data)."
            if own:
                diff = "Higher negative sentiment than your channel" if m["negative_pct"] > own["metrics"]["negative_pct"] else "Comparable or lower negative sentiment than your channel"
                diff_line = f"- **Differentiator vs. your channel:** {diff}"
            else:
                diff_line = f"- **Opportunity for a new entrant:** {'Significant' if m['negative_pct'] >= 20 else 'Moderate'} audience friction ({m['negative_pct']}% negative) — room to win viewers by addressing these pain points from day one"
            competitor_sections.append(f"""### {comp['channel_title']}
- **Data completeness:** {confidence_note}
- **Praise ratio / critique ratio:** {m['positive_pct']}% / {m['negative_pct']}%
- **Top recurring pain points:** {pain_lines}
{diff_line}""")
        competitor_section_str = "\n\n".join(competitor_sections) if competitor_sections else "*(No competitor channels tracked yet.)*"

        # ---- Niche-wide persistent issues: pain points shared by 2+ channels (this is literally
        # the overlap of the per-channel pain points just listed above, so it's folded in as a
        # callout rather than a separate section repeating the same underlying data). ----
        value_disagreement_keywords = {"sponsor", "sponsorship", "ad", "ads", "advertisement", "paid"}
        niche_rows = []
        for kw, chans in niche_candidates:
            issue_type = "Value disagreement" if kw in value_disagreement_keywords else "Actionable critique"
            implication = "Audience-wide expectation — fixing this could be a genuine differentiator" if issue_type == "Actionable critique" else "Consider transparent disclosure as a trust differentiator"
            niche_rows.append((kw.capitalize(), ", ".join(sorted(chans)), issue_type, implication))
        if niche_rows:
            niche_callout = "\n\n**⚠️ Shared across channels (niche-wide, not one creator's problem):**\n" + "\n".join(
                f"- **{issue}** ({channels}) — {itype}. {implication}"
                for issue, channels, itype, implication in niche_rows
            )
        else:
            niche_callout = "\n\n*No persistent cross-channel issue identified yet — needs more tracked competitors or comment volume.*"
        competitor_section_str += niche_callout

        # ---- Cross-channel high-resonance & testimonial scan ----
        testimonial_markers = ["changed my life", "landed a job", "got the job", "helped me get", "thanks to this video", "because of this video"]
        resonance_rows = []
        for ds in datasets:
            comments = ds["community_comments"]
            if not comments:
                continue
            likes = sorted((c["likes"] for c in comments), reverse=True)
            median_likes = likes[len(likes) // 2] if likes else 0
            for c in comments:
                is_outlier = median_likes > 0 and c["likes"] >= 3 * median_likes
                is_testimonial = any(marker in c["text"].lower() for marker in testimonial_markers)
                if is_outlier or is_testimonial:
                    cleaned = c["text"].replace("\n", " ").strip()
                    if len(cleaned) > 100:
                        cleaned = cleaned[:100] + "..."
                    reason = "Testimonial-grade" if is_testimonial else "Outlier engagement (3x+ channel median)"
                    applicability = "Signals what kind of transformation story resonates in this niche" if is_testimonial else "Consider testing this as a headline angle"
                    resonance_rows.append((ds["channel_title"], cleaned, reason, applicability))
        if not resonance_rows:
            resonance_table = "| No high-resonance or testimonial comments identified yet | - | - | - |"
        else:
            resonance_table = "\n".join(f"| {ch} | {theme} | {reason} | {applic} |" for ch, theme, reason, applic in resonance_rows[:8])

        # ---- Ready-to-produce video concepts: turns the top 3 backlog rows into shoot-ready briefs.
        # Folded directly under the Section A table (rather than a separate section) since it's the
        # same 3 topics, just expanded — restating them under a new heading added no new information.
        format_by_source = {
            "Competitor whitespace (no one covers this well)": "Deep-dive explainer (first-mover) — 10–14 min",
            "Competitor covered poorly (differentiation play)": "Myth-buster / fix-it walkthrough — 7–10 min",
            "Validated demand (already contested)": "Definitive how-to with a downloadable template — 9–12 min",
            "Own-channel recurring request": "Direct-response tutorial — 8–12 min",
            "Own-channel pain point to fix": "Fix-it walkthrough — 7–10 min",
        }
        differentiator_hint = niche_rows[0][3] if niche_rows else (
            "Lead with a specific, measurable outcome instead of a generic tool tour"
        )
        concept_blocks = []
        for row in scored_rows[:3]:
            fmt = format_by_source.get(row["source"], "Tutorial / walkthrough — 8–12 min")
            ev = row["ev"]
            hook = (
                f"Open on the exact frustration a real viewer voiced: {ev}"
                if ev and "no exact-match" not in ev
                else f"Open by naming the '{row['topic']}' problem in the viewer's own words within the first 10 seconds"
            )
            coverage_suffix = "" if row["coverage"].split(" —")[0].lower() in row["source"].lower() else f" — {row['coverage']}"
            note_line = f"\n- **Heads-up:** {row['confidence_note']}" if row["confidence_note"] != "—" else ""
            concept_blocks.append(
                f"""### 🎬 Concept {row['rank']}: {row['topic']} [{row['ttype']}]
- **Working title (draft):** {row['working_title']}
- **Format & length:** {fmt}
- **Hook (first 15s):** {hook}
- **Suggested angle:** {row['angle']}
- **Differentiation angle:** {differentiator_hint}
- **Why it'll land ({row['score_full']}):** {row['source']} — {row['support']}{coverage_suffix}
- **Attention signals:** {row['signals']}{note_line}
- **Proof:** {ev}"""
            )
        section_g = "\n\n".join(concept_blocks) if concept_blocks else "*(No shoot-ready concept could be derived yet — populate Section A with more classified data first.)*"

        # ---- Audience voice: high-resonance/testimonial quotes + verbatim repeated questions.
        # Both are raw, unsummarized audience language (as opposed to Section A's paraphrased
        # topics), so they're grouped as two subsections under one "Audience Voice" header instead
        # of two separate top-level sections. ----
        if not resonance_rows:
            resonance_table = "| No high-resonance or testimonial comments identified yet | - | - | - |"
        else:
            resonance_table = "\n".join(f"| {ch} | {theme} | {reason} | {applic} |" for ch, theme, reason, applic in resonance_rows[:8])

        # Specificity is already enforced at the source (extract_verbatim_questions requires 2+
        # content-bearing words per group); this drops true one-offs, and — when a channel angle is
        # set — ranks on-angle questions above off-angle ones so an AI/productivity channel doesn't
        # lead its question list with crypto/real-estate asks that repeat often but don't fit.
        question_rows = []
        for ds in datasets:
            for q in ds.get("verbatim_questions", []):
                if q["repeat_count"] < 2 and q["top_likes"] < 10:
                    continue
                fit = angle_relevance(q["question"], angle_core, angle_vocab)
                fit_sort = fit if fit is not None else 1.0
                question_rows.append((fit_sort, ds["channel_title"], q["question"], q["repeat_count"], q["top_likes"]))
        # Sort by angle-fit first (on-angle to the top), then repeat count, then likes.
        question_rows.sort(key=lambda r: (-r[0], -r[3], -r[4]))
        def _clip_q(text: str) -> str:
            cleaned = " ".join(text.split()).replace("|", "\\|")
            return cleaned if len(cleaned) <= 120 else cleaned[:120] + "…"
        if not question_rows:
            questions_table = "| No repeated verbatim questions identified yet | - | - | - |"
        else:
            questions_table = "\n".join(
                f"| {ch} | \"{_clip_q(q)}\"{' ⚠ off-angle' if has_angle and fit_sort < 0.5 else ''} | {cnt}x | {likes} |"
                for fit_sort, ch, q, cnt, likes in question_rows[:10]
            )

        # ---- Assemble final report ----
        total_videos = sum(d["metrics"]["video_count"] for d in datasets)
        total_comments = sum(d["metrics"]["comment_count"] for d in datasets)
        competitor_names = ", ".join(c["channel_title"] for c in competitors) if competitors else "(none tracked yet)"

        your_channel_label = own["channel_title"] if own else "(not started yet — pre-launch competitor analysis)"
        angle_line = f"\n**Your stated channel angle:** {self.channel_angle}" if getattr(self, "channel_angle", None) else ""
        path_banner = (
            "> ⚙️ **Generated by the offline heuristic path** (no LLM key configured, or the LLM call "
            "failed and fell back here). Topic angles and working titles below are mechanical drafts, "
            "and topic labels are keyword-derived. Set `GEMINI_API_KEY`/`ANTHROPIC_API_KEY`/"
            "`OPENAI_API_KEY` for editorially-refined titles, hooks, and topic phrasing.\n\n"
        )
        angle_scoring_note = (
            ' Because you set a channel angle, every topic\'s score is multiplied by an "angle-fit" '
            "factor — off-brand topics (however popular) are demoted and flagged, so rank 1 fits your "
            "niche, not just the loudest competitor. "
            if has_angle else " "
        )
        report = f"""# Multi-Channel Feedback Engine — Report Template
{path_banner}**Your channel:** {your_channel_label} | **Tracked competitors:** {competitor_names}
**Corpus:** {total_videos} videos, {total_comments} comments across {len(datasets)} channel(s) | **Date range:** all comments currently scraped for these channels{angle_line}

---

## Executive summary
- **Top signal for your next video:** {top_signal_line}
- **Top competitor weakness to differentiate on:** {top_weakness_line}
- **Niche-wide expectation to watch:** {niche_issue_line}

---

## Section A — Content backlog & ready-to-shoot briefs (ranked by attention signal)

*"Attention Score" blends comment-demand with view-outperformance, view velocity, Google Trends direction, YouTube search saturation, and newcomer-winnability — not comment volume alone.{angle_scoring_note}The full numeric breakdown (including the ×angle-fit factor) is in the "Top 3 — ready to shoot" briefs below, not repeated in every table row. "Coverage" shows whether this is genuine whitespace or already contested — winnability weights whitespace up, since a new channel wins there more easily than head-to-head with an incumbent. Saturation counts near 1,000,000 are YouTube's rounded estimate cap for broad queries, not a precise number — read as "high," not literal.*
{single_channel_warning}
| Rank | Topic | Type | Signal source | Channels/videos supporting | Attention Score | Attention Signals | Coverage | Suggested angle | Evidence (top matching comment) |
|---|---|---|---|---|---|---|---|---|---|
{backlog_table}

**Top 3 — ready to shoot:**

{section_g}

---

## Section B — Competitor benchmark

*Per-channel sentiment and pain points, plus which issues are shared across multiple channels (a shared issue is an audience-wide expectation, not a single creator's mistake — worth addressing regardless of who you're compared to).*

{competitor_section_str}

---

## Section C — Audience voice: high-resonance quotes & verbatim questions

*Raw, unsummarized audience language — outlier-engagement and testimonial comments, plus literally repeated viewer questions. Often better title/hook material than any paraphrased topic label above, since it's the audience's own words.*

**High-resonance & testimonial comments:**

| Channel | Comment theme | Why flagged | Applicability to your strategy |
|---|---|---|---|
{resonance_table}

**Verbatim repeated questions:**

| Channel | Question (verbatim) | Repeated | Top comment likes |
|---|---|---|---|
{questions_table}

---

## Appendix — Methodology & refresh cadence
- **Data sources:** YouTube Data API (comments, metadata, view counts, publish dates), caption tracks with ASR fallback (transcripts), YouTube autocomplete (search-intent suggestions), Google Trends via pytrends (rising/declining direction), YouTube Search API (result-count and top-ranking view stats as a saturation proxy)
- **Classification taxonomy:** Feedback & Criticisms, Content Requests, Community & Sentiment, Spam / Irrelevant (see `src/classifier.py`)
- **Attention scoring:** composite of demand (comment mentions, normalized against the strongest row in this report), view-outperformance (topic videos' avg views ÷ channel median views), view velocity (views/day since publish ÷ channel median velocity), Google Trends direction, and YouTube search saturation. The Attention Score table column shows only the bucket (High/Medium/Low-Medium/Low); the full numeric breakdown of which sub-signals contributed is in the "Top 3 — ready to shoot" briefs.
- **External signal freshness:** autocomplete/trends/saturation are cached per keyword for up to 14 days before re-fetching; Google Trends is an unofficial, rate-limited client and may be unavailable for some keywords — those rows show "search trend: n/a" rather than a guessed value
- **Saturation-count caveat:** YouTube's Search API returns a rounded, capped estimate (often exactly 1,000,000) for broad queries — treat large result counts as "high saturation," not a precise number of competing videos
- **Refresh schedule:** re-run the extraction pipeline for each tracked channel (own + competitors) to refresh this report; there is no automatic recurring schedule configured
- **Data completeness caveat:** channels below ~20% classification completeness are explicitly flagged low-confidence in Section B — their topic clusters may be placeholder/thin-sample rather than settled findings
- **Known limitation:** view-outperformance/velocity require `published_at` and `view_count` captured in the `videos` table, which only exists for channels scraped after this feature was added — older channels will show "views: N/A (re-scrape needed for view data)" until re-scraped
"""
        logger.info("Reporting: Local Heuristics Multi-Channel Report string successfully compiled.")
        return report

    def _generate_llm_multichannel_report(self, datasets: List[Dict[str, Any]], provider: str, api_key: str) -> str:
        """Generates the multi-channel feedback report by asking an LLM to fill the template from grounded per-channel data."""
        own = next((d for d in datasets if d["role"] == "own"), None)
        competitors = [d for d in datasets if d is not own]
        logger.info(f"Reporting: Synthesizing premium LLM multi-channel report ({provider}) for '{own['channel_title'] if own else '(no own channel yet)'}'...")

        topic_signals_cache = load_topic_signals(self.db_path)
        angle_core, angle_vocab = build_angle_vocab(self.channel_angle)

        def coverage_and_winnability(ds: Dict[str, Any], keyword: str) -> Dict[str, Any]:
            covered = [d["channel_title"] for d in datasets if d is not ds and keyword in " ".join(d["video_titles"]).lower()]
            if own and own is not ds and keyword in " ".join(own["video_titles"]).lower():
                covered.append("your channel")
            if not covered:
                return {"coverage": "Whitespace — nobody in the tracked set", "winnability": 1.0}
            return {"coverage": f"Contested/partial — covered by {', '.join(covered)}", "winnability": 0.5}

        def attention_signal(ds: Dict[str, Any], keyword: str) -> Dict[str, Any]:
            view_perf = get_topic_video_performance(self.db_path, ds["channel_handle"], keyword, ds["video_stats"])
            topic_signal = topic_signals_cache.get(keyword)
            fit = angle_relevance(keyword, angle_core, angle_vocab)
            cw = coverage_and_winnability(ds, keyword)
            return {
                "view_multiplier": view_perf.get("view_multiplier"),
                "velocity_multiplier": view_perf.get("velocity_multiplier"),
                "velocity_trend": view_perf.get("trend"),
                "matching_video_count": view_perf.get("matching_video_count", 0),
                "google_search_trend_direction": topic_signal.get("trend_direction") if topic_signal else None,
                "youtube_search_result_count": topic_signal.get("search_result_count") if topic_signal else None,
                "topic_type": classify_topic_type(keyword),
                "angle_fit": fit,  # None if no channel angle set; <0.5 means off-brand for this niche
                "coverage": cw["coverage"],
                "newcomer_winnability": cw["winnability"],  # 1.0 whitespace; 0.5 incumbent already owns it
                # Grounded evidence is computed IN CODE (exact keyword match across all comment
                # categories, or an honest no-match note). The LLM MUST copy this verbatim into the
                # Evidence column — it must not choose or paraphrase its own quote.
                "grounded_evidence": self._top_matching_comment(
                    ds["request_comments"] + ds["feedback_comments"] + ds["community_comments"], keyword),
            }

        def slim(ds: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "channel_title": ds["channel_title"],
                "role": ds["role"],
                "metrics": ds["metrics"],
                "classified_pct": ds.get("classified_pct", 0.0),
                "top_content_request_topics": [
                    {"theme": t, "keyword": k, "mentions": c, "attention_signal": attention_signal(ds, k)}
                    for t, k, c in ds["request_clusters"]
                ],
                # NOTE: "feedback-discussion" topics = keywords frequent in critical-feedback comments.
                # This is an ENGAGEMENT signal (people discuss the topic a lot), NOT necessarily a
                # complaint — only treat as a complaint/differentiation play when this channel's
                # negative sentiment is genuinely high (metrics.negative_pct >= 15) AND it's covered.
                "top_feedback_discussion_topics": [
                    {"theme": t, "keyword": k, "mentions": c, "attention_signal": attention_signal(ds, k)}
                    for t, k, c in ds["pain_clusters"]
                ],
                "sample_content_requests": [{"text": c["text"], "likes": c["likes"]} for c in ds["request_comments"][:8]],
                "sample_feedback_criticisms": [{"text": c["text"], "likes": c["likes"]} for c in ds["feedback_comments"][:8]],
                "sample_community_comments": [{"text": c["text"], "likes": c["likes"]} for c in ds["community_comments"][:8]],
                "video_titles": ds["video_titles"],
                "verbatim_viewer_questions": ds.get("verbatim_questions", []),
            }

        own_data_str = json.dumps(slim(own), indent=2) if own else "None — no channel has been registered as your own yet. Treat this as pre-launch competitor/market research to inform the strategy for a channel that does not exist yet."

        # Precompute exact header stats so the LLM doesn't have to guess/invent values for fields
        # we don't actually track (e.g. transcript counts aren't part of this dataset at all).
        total_videos = sum(d["metrics"]["video_count"] for d in datasets)
        total_comments = sum(d["metrics"]["comment_count"] for d in datasets)
        your_channel_label = own["channel_title"] if own else "N/A — not started yet (pre-launch competitor analysis)"
        competitor_names = ", ".join(c["channel_title"] for c in competitors) if competitors else "(none tracked yet)"
        angle_context = f"\nThe creator's stated channel angle/niche: {self.channel_angle}\nThis is a HARD relevance filter, not a soft preference: Section A must be ranked so that topics fitting this angle appear first, and off-angle topics (any topic whose `attention_signal.angle_fit` is below 0.5) must NOT occupy the top ranks no matter how popular they are — demote them to the bottom with an explicit '⚠ off-angle' note, or drop them if there are enough on-angle candidates." if self.channel_angle else ""

        prompt = f"""You are an expert multi-channel content strategist. Using the grounded data below, fill in the Multi-Channel Feedback Engine report template.
{angle_context}
Your channel data:
{own_data_str}

Tracked competitor channels data:
{json.dumps([slim(c) for c in competitors], indent=2)}

Exact header stats to use verbatim (do not recompute or invent alternatives):
- Your channel: {your_channel_label}
- Tracked competitors: {competitor_names}
- Total videos across all tracked channels: {total_videos}
- Total classified comments across all tracked channels: {total_comments}
- Your stated channel angle: {self.channel_angle or "(none provided)"}

You MUST output markdown matching EXACTLY this template structure (replace bracketed placeholders, keep all headings and table structures, do not invent channels or numbers not present in the data above):

{MULTICHANNEL_REPORT_TEMPLATE}

IMPORTANT RULES:
0. The template above is a STRUCTURE GUIDE ONLY. Never copy any bracketed [placeholder] text, example value, or italic authoring-guidance sentence into your actual output — every placeholder must be replaced with real data, and any meta-commentary about the template itself must be omitted entirely.
1. Ground every claim in the provided metrics, topic clusters, and sample comments. Do not invent facts, channels, or numbers not present in the data.
2. Use the "Exact header stats" block verbatim for the report header. This dataset does not track transcript counts — omit any transcript figure entirely rather than guessing one (e.g. write "Corpus: {total_videos} videos, {total_comments} comments" with no transcript count). If "Your stated channel angle" is not "(none provided)", add a line under the header: "**Your stated channel angle:** <value>". If it IS "(none provided)", omit that line entirely.
3. If there are no tracked competitor channels, say so plainly in the relevant sections instead of fabricating competitor data.
4. If there is no own-channel data (pre-launch), say so plainly in the "Your channel" header and reframe sections that compare "your channel" as market-research findings to guide a not-yet-launched channel instead — do not invent an own channel.
5. GROUNDED EVIDENCE — CRITICAL: For every Section A row, the "Evidence" column MUST be copied VERBATIM from that topic's `attention_signal.grounded_evidence` field. This value is computed in code as an exact keyword match (or the honest note "(no exact-match comment captured — based on aggregate keyword frequency only)"). You must NOT select, paraphrase, or substitute your own quote, and you must NOT attach a high-liked comment that doesn't contain the topic keyword. If grounded_evidence is the no-match note, print that note — an honest "no direct quote" is required over a plausible-but-unrelated one. The same grounded_evidence string is the "Proof" line in that topic's ready-to-shoot brief.
6. Section A's "Attention Score" and "Attention Signals" columns MUST be derived only from each topic's `attention_signal` object (view_multiplier, velocity_multiplier, velocity_trend, google_search_trend_direction, youtube_search_result_count, newcomer_winnability). If a field is null, say so explicitly (e.g. "views: N/A", "search trend: not fetched") — never invent a multiplier, trend direction, or result count. Use `topic_type` verbatim for the "Type" column and `coverage` verbatim for the "Coverage" column — do not create a separate whitespace-map section, this column replaces it. The table's "Attention Score" column must show ONLY the bucket word (High/Medium/Low-Medium/Low) — the full numeric breakdown belongs exclusively in the "Top 3 — ready to shoot" briefs' "Why it'll land" field. When describing `youtube_search_result_count`, note that values near 1,000,000 are YouTube's rounded estimate cap, not a precise count.
6a. Section A candidates come from BOTH `top_content_request_topics` (things viewers ask for) AND `top_feedback_discussion_topics` (keywords frequent in critical-feedback comments). A feedback-discussion topic is an ENGAGEMENT signal — viewers talk about it a lot — NOT automatically a complaint. Only frame such a topic as a "complaint" or "differentiation play" when that channel's `metrics.negative_pct` is >= 15 AND the topic is already covered; otherwise label it as high-engagement discussion / an opportunity to own the topic, never as a "pain point the creator is failing at".
6b. NEWCOMER-WINNABILITY: factor each topic's `attention_signal.newcomer_winnability` into the ranking — genuine whitespace (1.0) should outrank an incumbent-owned/contested topic (0.5) of similar demand, because a new/small channel wins whitespace far more easily than going head-to-head with an established creator. When a top topic is contested, add a brief "harder to win as a newcomer — needs a sharper differentiation" caveat to its ready-to-shoot brief.
6c. When a channel angle is provided, apply each topic's `attention_signal.angle_fit` as a hard filter: on-angle topics rank first; topics with angle_fit < 0.5 are demoted to the bottom and marked "⚠ off-angle", never placed at rank 1-3. A wildly popular but off-angle topic is not "High" for THIS channel.
7. In Section B, use each channel's `classified_pct` value verbatim in the "Data completeness" line. If `classified_pct` is below 20, explicitly say the topics for that channel are low-confidence due to incomplete classification. Under "Top recurring pain points", only call something a "pain point"/complaint when `metrics.negative_pct` >= 15; for low-negative channels, phrase these as "most-discussed feedback topics" (engagement), not complaints. The "Shared across channels" callout at the end of Section B must only list keywords that appear in 2+ channels' `top_feedback_discussion_topics` — do not create a separate niche-wide-issues section, this callout replaces it.
8. In the Appendix, do not claim recency weighting or channel-size weighting as implemented — the only techniques actually implemented are: comment-mention counts, view-outperformance, view velocity, Google Trends direction, and YouTube search saturation, exactly as described in the template's Appendix section. Do not copy any other methodology language.
9. The "Top 3 — ready to shoot" concepts under Section A must contain exactly the top 3 rows from Section A's table, turned into concrete shoot-ready briefs — do not make this a separate top-level section, and do not introduce any topic that isn't already a table row. Working titles must be specific and click-worthy (not generic labels); hooks must reference a real viewer frustration/desire from the sample comments; the differentiation angle must name a specific competitor weakness from Section B.
10. Section C's verbatim-questions table must list only questions literally present in each channel's `verbatim_viewer_questions` (quote the `question` field verbatim, using its `repeat_count` and `top_likes`). Do not paraphrase or invent questions. When a channel angle is set, order on-angle questions first and mark clearly off-angle ones "⚠ off-angle". Truncate any question longer than ~120 characters with an ellipsis.
11. Output exactly 3 top-level sections (A, B, C) plus the Executive Summary and Appendix — do not reintroduce a separate whitespace-map, opportunity-matrix, niche-issues, or ready-to-produce section; those are intentionally folded into A/B/C as described above.
12. Output only the markdown. Do not wrap in extra commentary outside the markdown structure.
"""
        try:
            if provider == "gemini":
                if api_key:
                    os.environ["GEMINI_API_KEY"] = api_key
                client = genai.Client()
                response = client.models.generate_content(model='gemini-3.1-flash-lite', contents=prompt)
                text = response.text
            elif provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]}
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["choices"][0]["message"]["content"]
            elif provider == "anthropic":
                url = "https://api.anthropic.com/v1/messages"
                headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
                payload = {"model": "claude-3-5-sonnet-20241022", "max_tokens": 4000, "messages": [{"role": "user", "content": prompt}]}
                res = requests.post(url, headers=headers, json=payload, timeout=45)
                res.raise_for_status()
                text = res.json()["content"][0]["text"]
            else:
                raise ValueError("Unknown provider")

            cleaned_text = text.strip()
            if cleaned_text.startswith("```markdown"):
                cleaned_text = cleaned_text[11:]
            elif cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            logger.info("Reporting: Premium LLM multi-channel report successfully compiled and cleaned.")
            return cleaned_text.strip()

        except Exception as e:
            logger.warning(f"Reporting: LLM multi-channel report call failed ({e}). Falling back to Local Heuristic Report Generator.", exc_info=True)
            return self._generate_local_multichannel_report(datasets)

    def _enrich_external_signals(self, datasets: List[Dict[str, Any]]) -> None:
        """Fetches (or reuses cached) autocomplete/trends/saturation signals for the top
        request/pain keywords across all tracked channels, so Section A's Attention Score has
        real external data to draw on. Never blocks report generation on failure — logs and
        continues with whatever's available/cached (autocomplete/trends need no API key; YouTube
        search saturation is skipped gracefully if YOUTUBE_API_KEY isn't set)."""
        try:
            from src.external_signals import enrich_topic_signals
            keywords = set()
            for ds in datasets:
                for _, kw, _ in ds["request_clusters"][:3]:
                    keywords.add(kw)
                for _, kw, _ in ds["pain_clusters"][:3]:
                    keywords.add(kw)
            if not keywords:
                logger.info("Reporting: No topic keywords available yet to enrich with external signals.")
                return

            youtube_client = None
            api_key = os.getenv("YOUTUBE_API_KEY")
            if api_key:
                try:
                    from googleapiclient.discovery import build
                    youtube_client = build("youtube", "v3", developerKey=api_key)
                except Exception as e:
                    logger.warning(f"Reporting: Could not build YouTube client for saturation lookups ({e}). Saturation data will be unavailable.")

            logger.info(f"Reporting: Enriching external topic signals for {len(keywords)} keyword(s)...")
            enrich_topic_signals(youtube_client, sorted(keywords), self.db_path)
        except Exception as e:
            logger.warning(f"Reporting: External signal enrichment failed ({e}). Continuing without it.", exc_info=True)

    def generate_report(self, channel_name: str, report_path: str = "report.md", multichannel_report_path: str = "multichannel_feedback_report.md", own_channel_handle: Optional[str] = None, fetch_external_signals: bool = True) -> str:
        """
        Calculates statistics and compiles the Executive Content Strategy Report (your channel only)
        and the Multi-Channel Feedback Report (your channel + all tracked competitors).
        """
        logger.info(f"Reporting: generate_report started (channel='{channel_name}', report='{report_path}', multichannel='{multichannel_report_path}', own_channel_handle='{own_channel_handle}')")

        # Determine best available LLM provider
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")

        report_content = ""
        if own_channel_handle:
            metrics = compute_metrics(self.db_path, channel_handle=own_channel_handle)
            if metrics["comment_count"] == 0:
                msg = f"No classified comments found for own channel '{own_channel_handle}' in '{self.db_path}'. Cannot generate Executive Strategy Report."
                logger.warning(msg)
                return msg

            if gemini_key:
                logger.info("Reporting: Triggering Gemini Report Compiler.")
                report_content = self._generate_llm_report(channel_name, metrics, "gemini", gemini_key)
            elif anthropic_key:
                logger.info("Reporting: Triggering Anthropic Report Compiler.")
                report_content = self._generate_llm_report(channel_name, metrics, "anthropic", anthropic_key)
            elif openai_key:
                logger.info("Reporting: Triggering OpenAI Report Compiler.")
                report_content = self._generate_llm_report(channel_name, metrics, "openai", openai_key)
            else:
                logger.info("Reporting: No LLM keys found. Triggering Local Heuristics Compiler.")
                report_content = self._generate_local_report(channel_name, metrics)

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
                print(f"Executive Report successfully generated at: '{report_path}'")
            except Exception as e:
                logger.error(f"Reporting: Failed to write report file to '{report_path}': {e}", exc_info=True)
                raise e
        else:
            logger.info("Reporting: No own_channel_handle provided — skipping the single-channel Executive Strategy Report and generating only the Multi-Channel Feedback Report.")
            print("No own channel configured yet — skipping the single-channel Executive Strategy Report (report.md) and generating only the Multi-Channel Feedback Report.")

        # Build and write the Multi-Channel Feedback Report (your channel + tracked competitors)
        datasets = self._build_channel_datasets()
        if datasets and fetch_external_signals:
            self._enrich_external_signals(datasets)
        if datasets:
            if gemini_key:
                multichannel_content = self._generate_llm_multichannel_report(datasets, "gemini", gemini_key)
            elif anthropic_key:
                multichannel_content = self._generate_llm_multichannel_report(datasets, "anthropic", anthropic_key)
            elif openai_key:
                multichannel_content = self._generate_llm_multichannel_report(datasets, "openai", openai_key)
            else:
                multichannel_content = self._generate_local_multichannel_report(datasets)

            multichannel_dir = os.path.dirname(multichannel_report_path)
            if multichannel_dir and not os.path.exists(multichannel_dir):
                logger.debug(f"Reporting: Creating parent directories for path '{multichannel_dir}'")
                os.makedirs(multichannel_dir)
            try:
                logger.debug(f"Reporting: Writing Multi-Channel Feedback report to '{multichannel_report_path}'")
                with open(multichannel_report_path, "w", encoding="utf-8") as f:
                    f.write(multichannel_content)
                logger.info(f"Reporting: Multi-Channel Feedback Report successfully generated at: '{multichannel_report_path}'")
                print(f"Multi-Channel Feedback Report successfully generated at: '{multichannel_report_path}'")
                # Also emit a responsive HTML companion (tables adapt to browser width) next to the .md.
                html_path = os.path.splitext(multichannel_report_path)[0] + ".html"
                try:
                    with open(html_path, "w", encoding="utf-8") as hf:
                        hf.write(render_markdown_to_html(multichannel_content))
                    logger.info(f"Reporting: Responsive HTML report generated at: '{html_path}'")
                    print(f"Responsive HTML report generated at: '{html_path}'")
                except Exception as e:
                    logger.warning(f"Reporting: Failed to write HTML companion report ({e}). Markdown report is unaffected.")
            except Exception as e:
                logger.error(f"Reporting: Failed to write multi-channel report file to '{multichannel_report_path}': {e}", exc_info=True)
                # Don't fail the whole execution if only the multi-channel report write failed
        else:
            logger.warning("Reporting: No tracked channels found in channel registry. Skipping Multi-Channel Feedback Report.")

        return report_content or f"Multi-Channel Feedback Report generated at '{multichannel_report_path}' (no own-channel Executive Strategy Report requested)."
