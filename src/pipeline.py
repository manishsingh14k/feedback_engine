import logging
import sqlite3
import time
from datetime import datetime, timezone
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from typing import List, Dict, Any, Tuple, Optional

from src.utils import sanitize_text, format_video_url
from src.database import save_comments, save_classifications, init_db, save_transcript, save_channel_info, save_videos
from src.classifier import get_classifier
from youtube_transcript_api import YouTubeTranscriptApi

# Configure logger
logger = logging.getLogger("feedback_engine.pipeline")

class YouTubeExtractionPipeline:
    def __init__(self, api_key: str):
        """
        Initializes the pipeline with a YouTube Data API v3 Key.
        """
        logger.debug("Initializing YouTubeExtractionPipeline...")
        if not api_key:
            logger.error("Failed to initialize pipeline: API Key is empty.")
            raise ValueError("YouTube API Key must be provided.")
        self.youtube = build("youtube", "v3", developerKey=api_key)
        logger.debug("YouTube service client initialized successfully.")

    def resolve_channel_id(self, channel_input: str) -> Tuple[str, str]:
        """
        Resolves a YouTube handle, channel name, or channel ID to a standard 24-character Channel ID.
        """
        channel_input = channel_input.strip()
        logger.info(f"Resolving channel identifier: '{channel_input}'")
        
        # 1. Direct ID check
        if len(channel_input) == 24 and channel_input.startswith("UC"):
            logger.debug(f"Detected 24-character Channel ID format directly: '{channel_input}'")
            try:
                res = self.youtube.channels().list(
                    id=channel_input,
                    part="id,snippet"
                ).execute()
                items = res.get("items", [])
                if items:
                    title = items[0]["snippet"]["title"]
                    logger.info(f"Channel ID '{channel_input}' resolved directly to title: '{title}'.")
                    return channel_input, title
            except HttpError as e:
                logger.error(f"Error checking channel ID directly on YouTube API: {e}", exc_info=True)
        
        # 2. Handle Check
        handle = channel_input if channel_input.startswith("@") else f"@{channel_input}"
        logger.debug(f"Evaluating channel handle format query: '{handle}'")
        try:
            res = self.youtube.channels().list(
                forHandle=handle,
                part="id,snippet"
            ).execute()
            items = res.get("items", [])
            if items:
                channel_id = items[0]["id"]
                title = items[0]["snippet"]["title"]
                logger.info(f"Handle '{handle}' resolved to channel ID: '{channel_id}' ({title}).")
                return channel_id, title
        except HttpError as e:
            logger.warning(f"channels.list(forHandle) API call returned an error (handle={handle}): {e}")
            
        # 3. Search Fallback
        logger.debug(f"Falling back to search channel mapping query: '{channel_input}'")
        try:
            res = self.youtube.search().list(
                q=channel_input,
                type="channel",
                part="id,snippet",
                maxResults=1
            ).execute()
            items = res.get("items", [])
            if items:
                channel_id = items[0]["id"]["channelId"]
                title = items[0]["snippet"]["title"]
                logger.info(f"Search API match: resolved query '{channel_input}' to channel '{title}' (ID: {channel_id}).")
                return channel_id, title
        except HttpError as e:
            logger.error(f"Search API query failed: {e}", exc_info=True)
            
        logger.error(f"Failed to resolve channel identifier: '{channel_input}'")
        raise ValueError(f"Could not resolve YouTube channel: '{channel_input}'. Please verify the channel handle or ID.")

    def get_uploads_playlist_id(self, channel_id: str) -> str:
        """Retrieves the Uploads Playlist ID for a given Channel ID."""
        logger.info(f"Retrieving uploads playlist ID for resolved channel: '{channel_id}'")
        try:
            res = self.youtube.channels().list(
                id=channel_id,
                part="contentDetails"
            ).execute()
            items = res.get("items", [])
            if not items:
                logger.error(f"No channel metadata returned for channel ID: '{channel_id}'")
                raise ValueError(f"No channel found with ID '{channel_id}'.")
                
            uploads_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
            logger.debug(f"Found uploads playlist ID: '{uploads_id}' for channel '{channel_id}'")
            return uploads_id
        except HttpError as e:
            logger.error(f"Failed to fetch content details for channel '{channel_id}': {e}", exc_info=True)
            raise ValueError(f"Failed to fetch content details for channel '{channel_id}': {e}")

    def discover_video_ids(self, uploads_playlist_id: str) -> List[str]:
        """Paginates through all items in the Uploads Playlist to collect all video IDs."""
        video_ids = []
        next_page_token = None
        
        logger.info(f"Discovering uploaded videos from playlist '{uploads_playlist_id}'...")
        
        while True:
            try:
                logger.debug(f"PlaylistItems API: Fetching page (next_page_token={next_page_token}).")
                res = self.youtube.playlistItems().list(
                    playlistId=uploads_playlist_id,
                    part="contentDetails",
                    maxResults=50,
                    pageToken=next_page_token
                ).execute()
                
                items = res.get("items", [])
                for item in items:
                    video_id = item["contentDetails"]["videoId"]
                    video_ids.append(video_id)
                    
                next_page_token = res.get("nextPageToken")
                logger.debug(f"PlaylistItems API: Discovered {len(video_ids)} videos so far...")
                
                if not next_page_token:
                    logger.debug("PlaylistItems API: End of uploads playlist reached.")
                    break
            except HttpError as e:
                logger.error(f"Error fetching playlist items: {e}", exc_info=True)
                break
                
        logger.info(f"Uploads playlist pagination complete. Total discovered videos: {len(video_ids)}")
        return video_ids

    def filter_high_performing_videos(self, video_ids: List[str], view_threshold: int = 500000) -> List[Dict[str, Any]]:
        """Batches requests to video details, filtering for videos with views >= view_threshold."""
        logger.info(f"Filtering {len(video_ids)} discovered videos by view threshold (>= {view_threshold:,} views)...")
        high_performing = []
        batch_size = 50
        
        for i in range(0, len(video_ids), batch_size):
            batch = video_ids[i:i + batch_size]
            logger.debug(f"Videos API: Fetching stats details for batch of {len(batch)} videos.")
            try:
                res = self.youtube.videos().list(
                    id=",".join(batch),
                    part="statistics,snippet"
                ).execute()
                
                items = res.get("items", [])
                for item in items:
                    views = int(item["statistics"].get("viewCount", 0))
                    video_id = item["id"]
                    raw_title = item["snippet"]["title"]
                    published_at = item["snippet"].get("publishedAt")

                    if views >= view_threshold:
                        logger.debug(f"Video '{raw_title[:30]}...' ({video_id}) qualifies with {views:,} views.")
                        high_performing.append({
                            "video_id": video_id,
                            "video_title": sanitize_text(raw_title),
                            "video_url": format_video_url(video_id),
                            "view_count": views,
                            "published_at": published_at
                        })
                    else:
                        logger.debug(f"Video '{raw_title[:30]}...' ({video_id}) filtered out ({views:,} views < {view_threshold:,}).")
            except HttpError as e:
                logger.error(f"Error fetching video statistics: {e}", exc_info=True)
                
        logger.info(f"Video statistics filtering complete. {len(high_performing)} / {len(video_ids)} videos qualify.")
        return high_performing

    def scrape_comments_for_video(self, video_id: str, limit: int = 500, include_replies: bool = True) -> List[Dict[str, Any]]:
        """Scrapes top-level comments for a specific video, up to the specified limit.
        If include_replies=True, also captures the inline replies YouTube returns alongside each
        thread (up to ~5 per thread, at no extra quota cost) — these carry the "pile-on" signal
        ("same here", "+1", "this worked for me too") that top-level-only scraping misses."""
        logger.info(f"Scraping up to {limit} comments for video ID: '{video_id}' (include_replies={include_replies})...")
        comments = []
        reply_comments = []
        next_page_token = None
        part = "snippet,replies" if include_replies else "snippet"

        while len(comments) < limit:
            max_results = min(100, limit - len(comments))
            logger.debug(f"CommentThreads API: Requesting next {max_results} comments (next_page_token={next_page_token}).")
            try:
                res = self.youtube.commentThreads().list(
                    videoId=video_id,
                    part=part,
                    textFormat="plainText",
                    maxResults=max_results,
                    pageToken=next_page_token
                ).execute()

                items = res.get("items", [])
                if not items:
                    logger.debug("CommentThreads API: No comments returned. Ending pagination loop.")
                    break

                for item in items:
                    snippet = item["snippet"]["topLevelComment"]["snippet"]
                    comment_id = item["snippet"]["topLevelComment"]["id"]
                    raw_text = snippet.get("textOriginal", "") or snippet.get("textDisplay", "")
                    like_count = int(snippet.get("likeCount", 0))

                    comments.append({
                        "comment_id": comment_id,
                        "comment_text": sanitize_text(raw_text),
                        "like_count": like_count
                    })

                    if include_replies:
                        for reply in item.get("replies", {}).get("comments", []):
                            r_snippet = reply.get("snippet", {})
                            r_text = r_snippet.get("textOriginal", "") or r_snippet.get("textDisplay", "")
                            reply_comments.append({
                                "comment_id": reply["id"],
                                "comment_text": sanitize_text(r_text),
                                "like_count": int(r_snippet.get("likeCount", 0)),
                                "parent_comment_id": comment_id
                            })

                    if len(comments) >= limit:
                        break

                next_page_token = res.get("nextPageToken")
                logger.debug(f"CommentThreads API: Retreived {len(comments)} total comments so far ({len(reply_comments)} replies captured)...")
                if not next_page_token:
                    logger.debug("CommentThreads API: End of comment page threads reached.")
                    break
            except HttpError as e:
                error_details = e.error_details[0] if e.error_details else {}
                reason = error_details.get("reason", "")
                if reason == "commentsDisabled":
                    logger.warning(f"CommentThreads API: Comments are disabled for video {video_id}. Skipping.")
                else:
                    logger.error(f"HTTP Error occurred while scraping comments for video {video_id}: {e}", exc_info=True)
                break
            except Exception as e:
                logger.error(f"Unexpected error scraping comments for video {video_id}: {e}", exc_info=True)
                break

        logger.info(f"Finished scraping. Total top-level comments: {len(comments)}, replies: {len(reply_comments)}")
        return comments + reply_comments

    def backfill_video_metadata(self, db_path: str = "feedback_engine.db") -> int:
        """One-shot backfill: fetches `publishedAt` for videos in the `videos` table that are
        missing it (rows created before publish-date tracking existed, e.g. via the comments-table
        backfill). Read-only metadata, batched 50 IDs per request (~1 quota unit each), so refreshing
        ~500 videos costs ~10 units. Enables the view-velocity signal that otherwise shows N/A.
        Returns the number of videos updated. Fails soft per batch."""
        import sqlite3 as _sqlite
        init_db(db_path)
        conn = _sqlite.connect(db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT video_id FROM videos WHERE published_at IS NULL OR published_at = '';")
            missing = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

        if not missing:
            logger.info("backfill_video_metadata: no videos missing published_at. Nothing to do.")
            return 0

        logger.info(f"backfill_video_metadata: fetching publishedAt for {len(missing)} video(s)...")
        updated = 0
        for i in range(0, len(missing), 50):
            batch = missing[i:i + 50]
            try:
                res = self.youtube.videos().list(id=",".join(batch), part="snippet").execute()
            except HttpError as e:
                logger.warning(f"backfill_video_metadata: videos.list failed for a batch ({e}). Skipping batch.")
                continue
            rows = [(item["snippet"].get("publishedAt"), item["id"]) for item in res.get("items", []) if item["snippet"].get("publishedAt")]
            if rows:
                conn = _sqlite.connect(db_path)
                try:
                    with conn:
                        conn.executemany("UPDATE videos SET published_at = ? WHERE video_id = ?;", rows)
                    updated += len(rows)
                finally:
                    conn.close()
            logger.debug(f"backfill_video_metadata: updated {updated}/{len(missing)} so far...")

        logger.info(f"backfill_video_metadata: backfilled publishedAt for {updated} video(s).")
        return updated

    def classify_stored_comments(self, db_path: str = "feedback_engine.db", max_classify_per_video: int = 200, inter_batch_delay: float = 4.0) -> int:
        """
        Loads every not-yet-classified comment across all videos in a single query (capped at
        max_classify_per_video highest-liked comments per video), then runs the NLP classifier
        engine over them in uniform batches, pacing every batch consistently regardless of which
        video a comment came from. Already-classified comments (present in the `classifications`
        table) are always excluded, so re-running this is cheap and never reclassifies duplicates.
        """
        logger.info(f"Initiating comment classification pass (max_classify_per_video={max_classify_per_video}) on database '{db_path}'...")
        init_db(db_path)

        try:
            classifier = get_classifier()
            from src.classifier import LLMClassifier
            is_llm = isinstance(classifier, LLMClassifier)
            batch_size = 100 if is_llm else 20
            logger.info(f"Selected classifier: {classifier.__class__.__name__}. Using batch size: {batch_size}")

            # Single global query: rank each video's comments by likes and cap per-video,
            # while excluding anything that already has a saved classification.
            conn = sqlite3.connect(db_path)
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT comment_id, comment_text FROM (
                        SELECT c.comment_id AS comment_id, c.comment_text AS comment_text,
                               ROW_NUMBER() OVER (PARTITION BY c.video_id ORDER BY c.like_count DESC) AS rn
                        FROM comments c
                        LEFT JOIN classifications cl ON c.comment_id = cl.comment_id
                        WHERE cl.comment_id IS NULL
                    )
                    WHERE rn <= ?;
                    """,
                    (max_classify_per_video,)
                )
                rows = cursor.fetchall()
            finally:
                conn.close()

            if not rows:
                logger.info("No unclassified comments found across any tracked video. Nothing to do.")
                return 0

            comments_to_classify = [{"comment_id": r[0], "comment_text": r[1]} for r in rows]
            num_batches = -(-len(comments_to_classify) // batch_size)
            logger.info(f"Found {len(comments_to_classify)} unclassified comments across all videos. Classifying in {num_batches} batch(es) of up to {batch_size}...")

            total_classified = 0
            for batch_num, j in enumerate(range(0, len(comments_to_classify), batch_size), 1):
                batch = comments_to_classify[j:j + batch_size]
                logger.info(f"[{batch_num}/{num_batches}] Classifying batch of {len(batch)} comments...")
                try:
                    predictions = classifier.classify_batch(batch)
                    saved = save_classifications(predictions, db_path)
                    total_classified += saved
                except Exception as e:
                    logger.error(f"Failed to process classification batch {batch_num}/{num_batches}: {e}", exc_info=True)

                # Pace every batch consistently (not just within a single video) to respect API RPM limits.
                if is_llm and batch_num < num_batches:
                    logger.debug(f"Polite Rate-Limit Spacing: Sleeping {inter_batch_delay} seconds to respect API RPM...")
                    time.sleep(inter_batch_delay)

            logger.info(f"Classification pass complete. Saved a total of {total_classified} predictions in classifications database.")
            return total_classified
        except sqlite3.Error as e:
            logger.error(f"SQLite transaction error inside classify_stored_comments: {e}", exc_info=True)
            return 0

    def run(self, channel_input: str, view_threshold: int = 500000, comment_limit: int = 500, db_path: str = "feedback_engine.db", classify: bool = False, max_classify: int = 200, role: str = "own", include_replies: bool = True) -> int:
        """
        Executes the entire extraction pipeline.
        If classify=True, automatically executes classification on the scraped dataset.
        `role` tags the channel in the registry as 'own' (your channel) or 'competitor',
        so downstream reporting can build cross-channel comparisons.
        """
        logger.info(f"Pipeline orchestrator run started (channel={channel_input}, threshold={view_threshold}, limit={comment_limit}, db={db_path}, classify={classify}, role={role})")
        try:
            # Step 1: Channel Resolution
            channel_id, channel_title = self.resolve_channel_id(channel_input)
            print(f"Starting extraction for channel: {channel_title} ({channel_id})")
            save_channel_info(channel_handle=channel_input, channel_id=channel_id, channel_title=channel_title, role=role, db_path=db_path)

            # Step 2: Get Uploads Playlist
            uploads_playlist_id = self.get_uploads_playlist_id(channel_id)
            
            # Step 3: Discover Video IDs
            video_ids = self.discover_video_ids(uploads_playlist_id)
            if not video_ids:
                logger.warning(f"No videos found in uploads playlist for channel '{channel_title}'.")
                print("No videos found on the channel.")
                return 0
                
            # Step 4: Filter Videos
            high_performing = self.filter_high_performing_videos(video_ids, view_threshold)
            if not high_performing:
                logger.warning(f"No videos qualify with views >= {view_threshold:,} on channel '{channel_title}'.")
                print(f"No videos found with views >= {view_threshold:,}.")
                return 0
                
            print(f"Found {len(high_performing)} high-performing videos. Commencing transcript and comment scraping...")

            # Step 4b: Save video metadata (view_count, published_at) for view-outperformance/velocity scoring
            scraped_at = datetime.now(timezone.utc).isoformat()
            save_videos([
                {
                    "video_id": v["video_id"],
                    "channel_handle": channel_input,
                    "video_title": v["video_title"],
                    "video_url": v["video_url"],
                    "view_count": v["view_count"],
                    "published_at": v.get("published_at"),
                    "scraped_at": scraped_at
                }
                for v in high_performing
            ], db_path)

            # Step 5 & 6: Scrape & Save transcripts and comments
            total_comments_saved = 0
            for idx, video in enumerate(high_performing, 1):
                logger.info(f"[{idx}/{len(high_performing)}] Running extraction loop for '{video['video_title']}'")
                print(f"[{idx}/{len(high_performing)}] Processing '{video['video_title']}' ({video['view_count']:,} views)")
                
                # A. Scrape & Save transcript
                try:
                    logger.info(f"Fetching transcript for video ID: {video['video_id']}...")
                    print(f"  Fetching video transcript...")
                    if hasattr(YouTubeTranscriptApi, 'get_transcript'):
                        transcript_list = YouTubeTranscriptApi.get_transcript(video["video_id"])
                        transcript_text = " ".join([entry["text"] for entry in transcript_list])
                    else:
                        api = YouTubeTranscriptApi()
                        transcript_list = api.fetch(video["video_id"])
                        transcript_text = " ".join([entry.text for entry in transcript_list])
                    save_transcript(video["video_id"], transcript_text, db_path)
                    logger.info(f"Successfully saved transcript for video ID: {video['video_id']}")
                except Exception as e:
                    logger.warning(f"Could not retrieve transcript for video {video['video_id']}: {e}")
                    print(f"  Warning: Video transcript not available or disabled.")
                    # Save empty transcript to satisfy schema and indicate attempt completed
                    save_transcript(video["video_id"], "", db_path)
                
                # B. Scrape & Save comments (+ inline replies, tagged with parent_comment_id)
                comments_list = self.scrape_comments_for_video(video["video_id"], limit=comment_limit, include_replies=include_replies)
                if not comments_list:
                    logger.debug(f"No comments gathered for video '{video['video_id']}'. Skipping DB insert.")
                    continue

                db_records = []
                for c in comments_list:
                    db_records.append({
                        "video_id": video["video_id"],
                        "video_title": video["video_title"],
                        "video_url": video["video_url"],
                        "view_count": video["view_count"],
                        "comment_id": c["comment_id"],
                        "comment_text": c["comment_text"],
                        "like_count": c["like_count"],
                        "channel_handle": channel_input,
                        "parent_comment_id": c.get("parent_comment_id")
                    })
                    
                saved = save_comments(db_records, db_path)
                total_comments_saved += saved
                print(f"  Saved {saved} comments.")
                
            print(f"\nPipeline comments scraping complete! Successfully saved {total_comments_saved} comments in SQLite ({db_path}).")
            logger.info(f"Extraction loop complete. Total comments scraped and saved: {total_comments_saved}")
            
            if classify:
                logger.info("Auto-triggering comment classifications pipeline...")
                print("\nInitiating classification pipeline...")
                self.classify_stored_comments(db_path, max_classify)
                
            logger.info("Pipeline orchestrator run successfully finished.")
            return total_comments_saved
            
        except Exception as e:
            logger.exception("Pipeline orchestrator run encountered a fatal error")
            print(f"Error: {e}")
            return 0
