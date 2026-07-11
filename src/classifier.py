import os
import json
import logging
import requests
import time
import random
from typing import List, Dict, Any, Tuple, Optional, Literal

# Google GenAI SDK and Pydantic Schema Imports
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Configure logger
logger = logging.getLogger("feedback_engine.classifier")

class CommentClassificationItem(BaseModel):
    comment_id: str = Field(description="Unique comment identifier matching the input data.")
    category: Literal[
        'Feedback & Criticisms', 
        'Content Requests', 
        'Community & Sentiment', 
        'Spam / Irrelevant'
    ] = Field(description="Strict primary classification category assigned to this comment.")
    confidence_score: float = Field(description="Model confidence score between 0.00 and 1.00.")
    detected_sentiment: Literal['Positive', 'Negative', 'Neutral'] = Field(description="Detected sentiment tone.")

class BatchClassificationResponse(BaseModel):
    classifications: List[CommentClassificationItem] = Field(description="List of comment classification records.")


class BaseClassifier:
    def classify_batch(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Classifies a batch of comments.
        Each comment in the input list must contain:
          - comment_id (str)
          - comment_text (str)
          
        Returns a list of dictionaries containing:
          - comment_id (str)
          - category (str)
          - confidence_score (float)
          - detected_sentiment (str)
        """
        raise NotImplementedError("Subclasses must implement classify_batch.")


class LocalClassifier(BaseClassifier):
    """
    A local rule-based heuristic classifier that uses token matching, keyword search,
    and a lightweight sentiment lexicon to assign categories and sentiment.
    Requires no internet access or external APIs.
    """
    
    # Category Keywords (Case-insensitive)
    FEEDBACK_KEYWORDS = [
        "audio", "sound", "mic", "microphone", "voice", "volume", "quiet", "loud", "muffled",
        "pacing", "pace", "slow", "fast", "boring", "pacing", "editing", "edit", "editor", "cut",
        "transition", "thumbnail", "host", "energy", "intro", "outro", "factual", "wrong", "mistake",
        "error", "incorrect", "correction", "clarity", "camera", "video quality", "lighting", "screen"
    ]
    
    REQUEST_PHRASES = [
        "can you do", "can you make", "make a video", "please explain", "i wish you", 
        "would love to see", "could you show", "next video", "should cover", "please cover",
        "how to", "do a tutorial", "wish you covered", "explain how", "want to see",
        "can you cover", "make a tutorial", "please do a video", "can we get"
    ]
    
    SPAM_KEYWORDS = [
        "http://", "https://", "www.", ".com", "my channel", "check out my", "subscribe to",
        "free money", "whatsapp", "telegram", "follow me", "click here", "invest", "crypto",
        "sub to", "promoted", "giveaway"
    ]
    
    # Sentiment Lexicon
    POSITIVE_WORDS = {
        "great", "awesome", "best", "love", "good", "cool", "helpful", "amazing", "perfect",
        "thanks", "thank", "excellent", "wow", "nice", "funny", "haha", "lmao", "beautiful",
        "masterpiece", "informative", "enjoyed", "glad", "fantastic", "genius"
    }
    
    NEGATIVE_WORDS = {
        "bad", "worst", "dislike", "hate", "terrible", "wrong", "boring", "annoying", "poor",
        "muffled", "suck", "fail", "garbage", "trash", "disappointed", "disappointing", "sad",
        "confusing", "hard to", "difficult", "waste", "useless", "worse", "quiet", "slow", "fix", "loud"
    }

    def _analyze_sentiment(self, text: str) -> str:
        """Determines sentiment using a clean, lexicon-based word count, stripping punctuation."""
        if not text:
            return "Neutral"
            
        logger.debug(f"Lexicon sentiment analysis started on comment: '{text[:40]}...'")
        words = [w.strip(".,!?\"'()[]{}*:;") for w in text.lower().split()]
        logger.debug(f"Punctuation cleaned tokens: {words}")
        
        pos_count = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        score = pos_count - neg_count
        
        logger.debug(f"Sentiment counts -> Positive words: {pos_count}, Negative words: {neg_count} (Score: {score})")
        
        if score > 0:
            return "Positive"
        elif score < 0:
            return "Negative"
        return "Neutral"

    def classify_batch(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info(f"Executing Local Heuristic classification on batch of {len(comments)} comments...")
        results = []
        for c in comments:
            comment_id = c["comment_id"]
            text = c.get("comment_text", "") or ""
            text_lower = text.lower()
            
            # Default fallback category and scores
            category = "Community & Sentiment"
            confidence_score = 0.70
            
            # 1. Check Spam / Irrelevant
            if any(kw in text_lower for kw in self.SPAM_KEYWORDS):
                category = "Spam / Irrelevant"
                confidence_score = 0.90
                logger.debug(f"Comment {comment_id} classified as Spam (Heuristics matched keywords)")
            
            # 2. Check Content Requests
            elif any(phrase in text_lower for phrase in self.REQUEST_PHRASES):
                category = "Content Requests"
                confidence_score = 0.85
                logger.debug(f"Comment {comment_id} classified as Content Requests (Heuristics matched phrases)")
                
            # 3. Check Feedback & Criticisms
            elif any(kw in text_lower for kw in self.FEEDBACK_KEYWORDS):
                category = "Feedback & Criticisms"
                confidence_score = 0.80
                logger.debug(f"Comment {comment_id} classified as Feedback & Criticisms (Heuristics matched keywords)")
                
            else:
                logger.debug(f"Comment {comment_id} matched fallback: Community & Sentiment")
                
            # Detect Sentiment
            sentiment = self._analyze_sentiment(text)
            
            results.append({
                "comment_id": comment_id,
                "category": category,
                "confidence_score": confidence_score,
                "detected_sentiment": sentiment
            })
            
        logger.info(f"Local Heuristic classification complete for batch.")
        return results


class LLMClassifier(BaseClassifier):
    """
    An LLM-backed classifier that connects via standard HTTP requests to
    Gemini, OpenAI, or Anthropic depending on which API key is present.
    Processes comments in optimized batches.
    """
    
    def __init__(self, provider: str, api_key: str):
        self.provider = provider.lower()
        self.api_key = api_key
        self.fallback_to_local = False
        logger.debug(f"LLMClassifier initialized with provider: '{self.provider}'")
        
    def _classify_batch_gemini(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.debug(f"Gemini SDK: Constructing prompt for {len(comments)} comments.")
        prompt = self._build_prompt(comments)
        
        max_retries = 3
        backoff_factor = 2.0
        
        for attempt in range(max_retries):
            try:
                logger.debug(f"Gemini SDK: Calling generate_content on gemini-3.1-flash-lite (Attempt {attempt+1}/{max_retries})...")
                # The client automatically picks up the GEMINI_API_KEY environment variable
                if self.api_key:
                    os.environ["GEMINI_API_KEY"] = self.api_key
                client = genai.Client()
                
                response = client.models.generate_content(
                    model='gemini-3.1-flash-lite',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchClassificationResponse,
                        temperature=0.1
                    ),
                )
                
                logger.debug("Gemini SDK: Response content generated successfully.")
                text_out = response.text
                return self._parse_json_response(text_out, comments)
                
            except Exception as e:
                err_msg = str(e).lower()
                is_permanent = "resource_exhausted" in err_msg or "credits are depleted" in err_msg or "billing" in err_msg or "api key" in err_msg or "403" in err_msg
                
                # Capture rate limiting (429) or other API exceptions
                if attempt < max_retries - 1 and not is_permanent:
                    sleep_time = (backoff_factor ** attempt) + random.uniform(0.5, 1.5)
                    logger.warning(f"Gemini SDK: Request encountered an error ({e}). Retrying in {sleep_time:.2f} seconds...")
                    time.sleep(sleep_time)
                    continue
                else:
                    if is_permanent:
                        logger.error(f"Gemini SDK: Permanent API error (billing/key/exhausted): {e}. Skipping retries.")
                    else:
                        logger.error("Gemini SDK: Max retries reached or fatal API error occurred.", exc_info=True)
                    raise e

    def _classify_batch_openai(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        url = "https://api.openai.com/v1/chat/completions"
        logger.debug(f"OpenAI API: Constructing prompt for {len(comments)} comments.")
        prompt = self._build_prompt(comments)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "gpt-4o-mini",
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a professional NLP classifier that returns strictly structured JSON list objects."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1
        }
        
        try:
            logger.debug(f"OpenAI API: POSTing request to {url}")
            res = requests.post(url, headers=headers, json=payload, timeout=30)
            res.raise_for_status()
            res_json = res.json()
            
            logger.debug("OpenAI API: Response received successfully.")
            text_out = res_json["choices"][0]["message"]["content"]
            return self._parse_json_response(text_out, comments)
        except requests.RequestException as e:
            logger.error(f"OpenAI API Network/HTTP request failed: {e}", exc_info=True)
            raise e
        except Exception as e:
            logger.error(f"Failed to process OpenAI API response: {e}", exc_info=True)
            raise e

    def _classify_batch_anthropic(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        url = "https://api.anthropic.com/v1/messages"
        logger.debug(f"Anthropic API: Constructing prompt for {len(comments)} comments.")
        prompt = self._build_prompt(comments)
        
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }
        # Scale max_tokens with batch size so larger batches don't get silently truncated
        # mid-JSON (Claude 3.5 Haiku caps at 8192 output tokens).
        max_tokens = min(8192, 300 + len(comments) * 60)
        payload = {
            "model": "claude-3-5-haiku-20241022",
            "max_tokens": max_tokens,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1
        }
        
        try:
            logger.debug(f"Anthropic API: POSTing request to {url}")
            res = requests.post(url, headers=headers, json=payload, timeout=45)
            res.raise_for_status()
            res_json = res.json()
            
            logger.debug("Anthropic API: Response received successfully.")
            text_out = res_json["content"][0]["text"]
            return self._parse_json_response(text_out, comments)
        except requests.RequestException as e:
            logger.error(f"Anthropic API Network/HTTP request failed: {e}", exc_info=True)
            raise e
        except Exception as e:
            logger.error(f"Failed to process Anthropic API response: {e}", exc_info=True)
            raise e

    def _build_prompt(self, comments: List[Dict[str, Any]]) -> str:
        comments_list_str = []
        for c in comments:
            comments_list_str.append({
                "comment_id": c["comment_id"],
                "comment_text": c.get("comment_text", "")
            })
            
        return f"""You are an expert NLP classifier. Classify the following YouTube comments into exactly one of these categories:
- "Feedback & Criticisms": Actionable/constructive notes regarding technical presentation (audio quality, pacing, editing, thumbnails, host energy, structural clarity, or factual corrections).
- "Content Requests": Explicit indicators of missing or desired future coverage (e.g. "Can you do a video on...", "Please explain...", "I wish you covered...").
- "Community & Sentiment": General viewer engagement (praise, jokes, timestamp callouts, quotes, shared personal anecdotes).
- "Spam / Irrelevant": Bot links, self-promotion, copy-pastes, or hostile nonsense.

Also detect the sentiment of each comment: "Positive", "Negative", or "Neutral".
Provide a confidence score between 0.0 and 1.0.

Comments to classify (JSON format):
{json.dumps(comments_list_str, indent=2)}

You MUST respond with a single JSON object containing a "classifications" key whose value is an array of objects matching this exact schema:
{{
  "classifications": [
    {{
      "comment_id": "string",
      "category": "Feedback & Criticisms" | "Content Requests" | "Community & Sentiment" | "Spam / Irrelevant",
      "confidence_score": 0.00,
      "detected_sentiment": "Positive" | "Negative" | "Neutral"
    }}
  ]
}}
Do not write any intro or outro text. Output only the valid JSON object.
"""

    def _parse_json_response(self, text_out: str, original_comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.debug(f"Parsing LLM JSON response string (length {len(text_out)}).")
        try:
            # Clean up potential markdown formatting wrapping the JSON
            cleaned_text = text_out.strip()
            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]
            cleaned_text = cleaned_text.strip()
            
            data = json.loads(cleaned_text)
            
            # Support list format or classifications-wrapped format
            items = data.get("classifications", []) if isinstance(data, dict) else data
            logger.debug(f"JSON parsed successfully. Extracted {len(items)} classified predictions.")
            
            # Ensure index lookup for easy merging
            merged_results = {}
            for item in items:
                merged_results[item["comment_id"]] = {
                    "comment_id": item["comment_id"],
                    "category": item.get("category", "Community & Sentiment"),
                    "confidence_score": float(item.get("confidence_score", 0.90)),
                    "detected_sentiment": item.get("detected_sentiment", "Neutral")
                }
                
            # Make sure we return a result for every input comment (in case LLM skipped some)
            final_results = []
            for c in original_comments:
                cid = c["comment_id"]
                if cid in merged_results:
                    final_results.append(merged_results[cid])
                else:
                    logger.warning(f"Comment ID '{cid}' was missing in LLM response list. Generating default classification.")
                    final_results.append({
                        "comment_id": cid,
                        "category": "Community & Sentiment",
                        "confidence_score": 0.50,
                        "detected_sentiment": "Neutral"
                    })
            return final_results
            
        except Exception as e:
            logger.error(f"Error parsing LLM JSON response: {e}. Output was: {text_out}", exc_info=True)
            raise ValueError(f"Invalid JSON classification layout: {e}")

    def classify_batch(self, comments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not comments:
            return []
            
        if self.fallback_to_local:
            logger.info("LLM Classifier is permanently disabled for this run due to API errors. Using Local Heuristic Classifier.")
            local_clf = LocalClassifier()
            return local_clf.classify_batch(comments)
            
        logger.info(f"Executing batched LLM classification ({self.provider}) on {len(comments)} comments...")
        try:
            if self.provider == "gemini":
                return self._classify_batch_gemini(comments)
            elif self.provider == "openai":
                return self._classify_batch_openai(comments)
            elif self.provider == "anthropic":
                return self._classify_batch_anthropic(comments)
            else:
                raise ValueError(f"Unknown LLM provider: {self.provider}")
        except Exception as e:
            logger.warning(f"LLM Classification failed for batch ({e}). Falling back to Local Heuristic Classifier.")
            
            # Check for permanent billing or API key issues to disable LLM for all future batches
            err_msg = str(e).lower()
            if "resource_exhausted" in err_msg or "credits are depleted" in err_msg or "billing" in err_msg or "api key" in err_msg or "403" in err_msg or "429" in err_msg:
                logger.warning("Permanent LLM provider error detected (rate limit/billing/key). Disabling LLM classification for all subsequent batches.")
                self.fallback_to_local = True
                
            local_clf = LocalClassifier()
            return local_clf.classify_batch(comments)


def get_classifier() -> BaseClassifier:
    """
    Factory function that automatically constructs the best available classifier.
    It checks environment variables for GEMINI_API_KEY, GEMINI_API_Key, ANTHROPIC_API_KEY, or
    OPENAI_API_KEY. If none are found, returns a LocalClassifier fallback.
    """
    logger.debug("Factory: Evaluating environment keys to construct comment classifier...")
    
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_Key")
    if gemini_key:
        logger.info("Factory: Instantiating Gemini LLM Classifier.")
        return LLMClassifier("gemini", gemini_key)
        
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        logger.info("Factory: Instantiating Anthropic LLM Classifier.")
        return LLMClassifier("anthropic", anthropic_key)
        
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        logger.info("Factory: Instantiating OpenAI LLM Classifier.")
        return LLMClassifier("openai", openai_key)
        
    logger.info("Factory: No LLM credentials found. Falling back to Local Heuristic Classifier.")
    return LocalClassifier()
