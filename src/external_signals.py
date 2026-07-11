import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from googleapiclient.errors import HttpError

from src.database import load_topic_signals, save_topic_signal

# Configure logger
logger = logging.getLogger("feedback_engine.external_signals")

AUTOCOMPLETE_URL = "http://suggestqueries.google.com/complete/search"
CACHE_TTL_DAYS = 14  # re-fetch external signals for a keyword at most every N days


def get_youtube_autocomplete(query: str, timeout: float = 6.0) -> List[str]:
    """
    Scrapes YouTube's public autocomplete endpoint (unofficial, free, no API key) to see what
    people actually type into YouTube search for a given seed query. This is the closest proxy
    available to real search-intent demand, which comment volume alone cannot show.
    Fails soft: returns an empty list on any network/parsing error rather than raising.
    """
    logger.debug(f"Fetching YouTube autocomplete suggestions for query: '{query}'")
    try:
        res = requests.get(
            AUTOCOMPLETE_URL,
            params={"client": "firefox", "ds": "yt", "q": query},
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        res.raise_for_status()
        data = res.json()
        suggestions = data[1] if isinstance(data, list) and len(data) > 1 else []
        logger.debug(f"Autocomplete: got {len(suggestions)} suggestions for '{query}'.")
        return suggestions
    except Exception as e:
        logger.warning(f"YouTube autocomplete lookup failed for '{query}' ({e}). Returning empty list.")
        return []


def get_google_trend(keyword: str, timeframe: str = "today 12-m", geo: str = "") -> Dict[str, Any]:
    """
    Uses pytrends (unofficial Google Trends client) to determine whether a topic is rising, stable,
    or declining in search interest, and its average interest score (0-100). This is the only
    signal in the pipeline that captures a time dimension — everything else is a static snapshot.
    Google Trends aggressively rate-limits unofficial clients, so this fails soft: on any error
    (including the common 429) it returns direction=None / avg_interest=None rather than raising,
    so a single blocked call never takes down the enrichment loop.
    """
    logger.debug(f"Fetching Google Trends interest for keyword: '{keyword}' (timeframe={timeframe}, geo={geo})")
    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl="en-US", tz=360)
        pytrends.build_payload([keyword], timeframe=timeframe, geo=geo)
        df = pytrends.interest_over_time()
        if df.empty or keyword not in df.columns:
            logger.debug(f"Google Trends returned no data for '{keyword}'.")
            return {"trend_direction": None, "trend_avg_interest": None}

        series = df[keyword]
        avg_interest = round(float(series.mean()), 1)
        half = max(1, len(series) // 2)
        first_half_avg = series.iloc[:half].mean()
        second_half_avg = series.iloc[half:].mean()
        if second_half_avg > first_half_avg * 1.15:
            direction = "Rising"
        elif second_half_avg < first_half_avg * 0.85:
            direction = "Declining"
        else:
            direction = "Stable"

        logger.debug(f"Google Trends for '{keyword}': avg_interest={avg_interest}, direction={direction}")
        return {"trend_direction": direction, "trend_avg_interest": avg_interest}
    except Exception as e:
        logger.warning(f"Google Trends lookup failed for '{keyword}' ({e}). Treating as unavailable.")
        return {"trend_direction": None, "trend_avg_interest": None}


def search_youtube_saturation(youtube_client, query: str, max_results: int = 10) -> Dict[str, Any]:
    """
    Uses the existing YouTube Data API key to search for `query` and inspect what's already
    ranking: an approximate result-count (saturation proxy) plus the view counts of the
    top-ranking videos (is this "whitespace" actually contested by a few huge channels?).
    Uses the same YouTube quota already configured for the pipeline. Fails soft: returns zeroed
    defaults on any HttpError (e.g. quota exceeded) rather than raising.
    """
    logger.debug(f"Checking YouTube search saturation for query: '{query}'")
    if youtube_client is None:
        logger.debug("No YouTube client available (missing YOUTUBE_API_KEY) — skipping saturation lookup.")
        return {"search_result_count": None, "search_top_titles_json": None, "search_top_median_views": None}
    try:
        search_res = youtube_client.search().list(
            q=query, type="video", part="snippet", maxResults=max_results, order="relevance"
        ).execute()
        items = search_res.get("items", [])
        result_count = search_res.get("pageInfo", {}).get("totalResults", len(items))

        video_ids = [item["id"]["videoId"] for item in items if "videoId" in item.get("id", {})]
        titles = [item["snippet"]["title"] for item in items[:5]]

        median_views = None
        if video_ids:
            stats_res = youtube_client.videos().list(id=",".join(video_ids), part="statistics").execute()
            views = sorted(int(v["statistics"].get("viewCount", 0)) for v in stats_res.get("items", []))
            if views:
                median_views = views[len(views) // 2]

        logger.debug(f"Saturation for '{query}': result_count={result_count}, median_views={median_views}")
        return {
            "search_result_count": result_count,
            "search_top_titles_json": json.dumps(titles),
            "search_top_median_views": median_views,
        }
    except HttpError as e:
        logger.warning(f"YouTube search saturation lookup failed for '{query}' ({e}). Treating as unavailable.")
        return {"search_result_count": None, "search_top_titles_json": None, "search_top_median_views": None}
    except Exception as e:
        logger.warning(f"Unexpected error during saturation lookup for '{query}' ({e}). Treating as unavailable.")
        return {"search_result_count": None, "search_top_titles_json": None, "search_top_median_views": None}


def enrich_topic_signals(
    youtube_client,
    keywords: List[str],
    db_path: str = "feedback_engine.db",
    geo: str = "",
    trend_delay_seconds: float = 2.0,
    force_refresh: bool = False,
) -> int:
    """
    Fetches (or reuses cached) autocomplete/trends/saturation signals for each keyword and
    persists them to the topic_signals table. Cached entries younger than CACHE_TTL_DAYS are
    reused rather than re-fetched. Each keyword is isolated in its own try/except so one failing
    lookup never aborts the batch. Returns the number of keywords actually (re-)fetched.
    """
    logger.info(f"Enriching topic signals for {len(keywords)} keyword(s) (force_refresh={force_refresh})...")
    cached = load_topic_signals(db_path)
    now = datetime.now(timezone.utc)
    fetched_count = 0

    for keyword in keywords:
        existing = cached.get(keyword)
        if existing and not force_refresh and existing.get("fetched_at"):
            try:
                fetched_at = datetime.fromisoformat(existing["fetched_at"])
                if now - fetched_at < timedelta(days=CACHE_TTL_DAYS):
                    logger.debug(f"Skipping '{keyword}' — cached signal is still fresh.")
                    continue
            except ValueError:
                pass

        try:
            autocomplete = get_youtube_autocomplete(keyword)
            trend = get_google_trend(keyword, geo=geo)
            saturation = search_youtube_saturation(youtube_client, keyword)

            save_topic_signal({
                "keyword": keyword,
                "autocomplete_json": json.dumps(autocomplete),
                "trend_direction": trend["trend_direction"],
                "trend_avg_interest": trend["trend_avg_interest"],
                "search_result_count": saturation["search_result_count"],
                "search_top_titles_json": saturation["search_top_titles_json"],
                "search_top_median_views": saturation["search_top_median_views"],
                "fetched_at": now.isoformat(),
            }, db_path)
            fetched_count += 1
        except Exception as e:
            logger.error(f"Failed to enrich topic signal for '{keyword}': {e}", exc_info=True)

        # Google Trends is aggressively rate-limited; pace requests to reduce 429s.
        time.sleep(trend_delay_seconds)

    logger.info(f"Topic signal enrichment complete. Fetched/refreshed {fetched_count}/{len(keywords)} keyword(s).")
    return fetched_count
