"""
Live speech and video transcripts, used to count keyword mentions.

VideoMatcher finds the YouTube video a market question refers to. The
transcript sources scrape text from federalreserve.gov, YouTube live captions
or any web page and report mention counts; TranscriptAggregator keeps the
highest count seen across sources. The Fed and YouTube sources need
Playwright.
"""
from __future__ import annotations
import asyncio
import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional, Dict, List, Tuple

import httpx

from models.domain import MentionCount

logger = logging.getLogger(__name__)


@dataclass
class VideoMatch:
    """Best YouTube match for a market question."""
    video_url: str
    video_title: str
    channel_name: str
    confidence: float  # 0-1
    match_reason: str
    is_live: bool = False
    published_date: Optional[datetime] = None


class VideoMatcher:
    """
    Find the YouTube video a market question is about.

    We regex speaker, event and date out of the question, search the YouTube
    Data API with them, then score the results on title/description matches
    and whether the channel is an official one.

    For "Will Powell say 'inflation' more than 10 times in January 2025 FOMC
    press conference?" we search "powell fomc press conference january 2025"
    and expect the Federal Reserve channel to win.
    """

    # Matched against the lowercased question, first hit wins
    SPEAKER_PATTERNS = [
        r"\b(powell|yellen|biden|trump|harris|obama)\b",
        r"\b(fed chair|chairman|president|secretary)\s+(\w+)\b",
    ]

    EVENT_PATTERNS = [
        r"\b(state of the union|sotu)\b",
        r"\b(fomc|federal reserve|fed)\s*(press conference|meeting|minutes)?\b",
        r"\b(earnings call|investor call)\b",
        r"\b(debate|speech|address|testimony|hearing)\b",
        r"\b(conference|summit|announcement)\b",
    ]

    DATE_PATTERNS = [
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})\b",
        r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b",
        r"\b(q[1-4])\s*(\d{4})\b",
        r"\b(\d{4})\b",
    ]

    # Official channels get a score bonus in _rank_results
    OFFICIAL_CHANNELS = {
        "federal reserve": ["Federal Reserve", "FederalReserve", "Board of Governors"],
        "white house": ["The White House", "White House"],
        "c-span": ["C-SPAN", "CSPAN"],
        "congress": ["U.S. House of Representatives", "U.S. Senate"],
    }

    # Below this a match isn't trusted
    MIN_CONFIDENCE = 0.6

    def __init__(self, youtube_api_key: Optional[str] = None, min_confidence: float = MIN_CONFIDENCE):
        """
        SerpAPI was dropped, 100 searches a month is useless for this. The
        YouTube Data API gives 10,000 quota units a day (~100 searches), which
        is enough.
        """
        self.youtube_api_key = youtube_api_key
        self.min_confidence = min_confidence
        self._client: Optional[httpx.AsyncClient] = None

    async def start(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=10.0),
            follow_redirects=True
        )

    async def stop(self):
        if self._client:
            await self._client.aclose()

    def parse_market_question(self, question: str) -> Dict[str, Optional[str]]:
        """Pull speaker, event, date and the quoted keyword out of a market question."""
        q_lower = question.lower()
        result = {
            "speaker": None,
            "event": None,
            "date": None,
            "keyword": None,
            "raw_question": question
        }

        for pattern in self.SPEAKER_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                result["speaker"] = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
                break

        for pattern in self.EVENT_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                result["event"] = match.group(0)
                break

        for pattern in self.DATE_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                result["date"] = match.group(0)
                break

        # the keyword is the quoted word, e.g. 'inflation'
        keyword_match = re.search(r"['\"](\w+)['\"]", question)
        if keyword_match:
            result["keyword"] = keyword_match.group(1)

        return result

    def build_search_query(self, parsed: Dict[str, Optional[str]]) -> str:
        """Build a YouTube search query from the parsed question."""
        parts = []

        if parsed.get("speaker"):
            parts.append(parsed["speaker"])

        if parsed.get("event"):
            parts.append(parsed["event"])

        if parsed.get("date"):
            parts.append(parsed["date"])

        # Not enough to go on, pad with a few longer words from the question
        if len(parts) < 2:
            words = (parsed.get("raw_question") or "").split()
            significant = [w for w in words if len(w) > 4 and w.lower() not in
                          {"will", "does", "more", "than", "times", "many", "much"}]
            parts.extend(significant[:3])

        return " ".join(parts)

    async def find_video(self, question: str) -> Optional[VideoMatch]:
        """Find the video for a Polymarket question, or None if nothing scores >= min_confidence."""
        if not self._client:
            await self.start()

        parsed = self.parse_market_question(question)
        logger.info(f"[VideoMatcher] Parsed question: {parsed}")

        search_query = self.build_search_query(parsed)
        logger.info(f"[VideoMatcher] Search query: {search_query}")

        if self.youtube_api_key:
            results = await self._search_youtube_api(search_query)
        else:
            logger.warning("[VideoMatcher] No YouTube API key - cannot search videos")
            return None

        if not results:
            logger.warning(f"[VideoMatcher] No results for query: {search_query}")
            return None

        best_match = self._rank_results(results, parsed)

        if best_match and best_match.confidence >= self.min_confidence:
            logger.info(
                f"[VideoMatcher] Found video: {best_match.video_title} "
                f"(confidence={best_match.confidence:.2f})"
            )
            return best_match
        else:
            logger.warning(f"[VideoMatcher] No confident match found (best: {best_match})")
            return None

    async def _search_youtube_api(self, query: str) -> List[Dict]:
        """Search videos through the official YouTube Data API."""
        if not self._client or not self.youtube_api_key:
            return []

        try:
            url = "https://www.googleapis.com/youtube/v3/search"
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": 10,
                "key": self.youtube_api_key,
            }

            response = await self._client.get(url, params=params)
            response.raise_for_status()

            data = response.json()
            results = []

            for item in data.get("items", []):
                snippet = item.get("snippet", {})
                video_id = item.get("id", {}).get("videoId", "")

                results.append({
                    "title": snippet.get("title", ""),
                    "url": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
                    "channel": snippet.get("channelTitle", ""),
                    "description": snippet.get("description", ""),
                    "published": snippet.get("publishedAt", ""),
                    "is_live": snippet.get("liveBroadcastContent") == "live",
                })

            return results

        except Exception as e:
            logger.error(f"[VideoMatcher] YouTube API error: {e}")
            return []

    def _rank_results(self, results: List[Dict], parsed: Dict) -> Optional[VideoMatch]:
        """
        Score the results and return the best one, or None if nothing scores above 0.

        Speaker, event and date found in the title or description add 0.3, 0.25
        and 0.2. An official channel adds 0.25, while an unofficial one that
        matched anything loses 0.1. Live videos get +0.1 since the event may be
        happening right now.
        """
        scored_results: List[Tuple[float, Dict, List[str]]] = []

        for result in results:
            score = 0.0
            reasons = []

            title_lower = result.get("title", "").lower()
            channel_lower = result.get("channel", "").lower()
            desc_lower = result.get("description", "").lower()
            combined = f"{title_lower} {desc_lower}"

            if parsed.get("speaker") and parsed["speaker"].lower() in combined:
                score += 0.3
                reasons.append(f"speaker match: {parsed['speaker']}")

            if parsed.get("event") and parsed["event"].lower() in combined:
                score += 0.25
                reasons.append(f"event match: {parsed['event']}")

            if parsed.get("date") and parsed["date"].lower() in combined:
                score += 0.2
                reasons.append(f"date match: {parsed['date']}")

            is_official = False
            for category, channels in self.OFFICIAL_CHANNELS.items():
                if any(ch.lower() in channel_lower for ch in channels):
                    is_official = True
                    score += 0.25
                    reasons.append(f"official channel: {category}")
                    break

            if not is_official and score > 0:
                score -= 0.1
                reasons.append("unofficial channel penalty")

            if result.get("is_live"):
                score += 0.1
                reasons.append("live video")

            scored_results.append((score, result, reasons))

        if not scored_results:
            return None

        scored_results.sort(key=lambda x: x[0], reverse=True)
        best_score, best_result, best_reasons = scored_results[0]

        if best_score > 0:
            return VideoMatch(
                video_url=best_result.get("url", ""),
                video_title=best_result.get("title", ""),
                channel_name=best_result.get("channel", ""),
                confidence=min(best_score, 1.0),
                match_reason="; ".join(best_reasons),
                is_live=best_result.get("is_live", False),
                published_date=self._parse_published(best_result.get("published", "")),
            )

        return None

    @staticmethod
    def _parse_published(value: str) -> Optional[datetime]:
        """Parse the API's publishedAt, e.g. "2025-01-29T19:30:00Z"."""
        if not value:
            return None
        try:
            published = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return published if published.tzinfo else published.replace(tzinfo=timezone.utc)

    async def validate_video_for_market(self, video: VideoMatch, question: str) -> Tuple[bool, str]:
        """
        Basic sanity check of a matched video for a market question -> (is_valid, reason).

        A YouTube match scoring at least min_confidence is trusted. The video
        date and content aren't checked against the question yet.
        """
        parsed = self.parse_market_question(question)
        video_url = video.video_url

        if not video_url:
            return False, "No video URL provided"

        if "youtube.com" not in video_url and "youtu.be" not in video_url:
            return False, "Not a YouTube URL"

        has_context = any([parsed.get("speaker"), parsed.get("event"), parsed.get("date")])
        if not has_context:
            return False, "Cannot extract context from market question"

        if video.confidence < self.min_confidence:
            return False, f"Match confidence {video.confidence:.2f} below {self.min_confidence}"

        return True, "Video URL appears valid for this market"

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None
    logger.warning("Playwright not installed - transcript sources disabled")


def _new_caption_text(previous: str, shown: str) -> str:
    """
    Return the part of the caption window that wasn't there on the previous read.

    Live captions scroll, so two reads a few seconds apart overlap: we drop
    the longest run of words that ends `previous` and starts `shown`.
    """
    prev_words = previous.split()
    new_words = shown.split()
    for size in range(min(len(prev_words), len(new_words)), 0, -1):
        if prev_words[-size:] == new_words[:size]:
            return " ".join(new_words[size:])
    return " ".join(new_words)


class BaseTranscriptSource(ABC):
    def __init__(self, on_update: Optional[Callable[[MentionCount], None]] = None):
        self.on_update = on_update
        self.running = False
        self.source_name = "base"
        self._current_transcript = ""
        self._keywords_count: Dict[str, int] = {}

    @abstractmethod
    async def start(self, url: Optional[str] = None):
        pass
    
    @abstractmethod
    async def stop(self):
        pass

    @property
    def transcript(self) -> str:
        return self._current_transcript

    def can_read(self, url: str) -> bool:
        """Whether this source can get a transcript out of url."""
        return True

    @abstractmethod
    async def poll(self, url: str) -> str:
        """Refresh the transcript from url once, starting the source if needed. Returns the text so far."""

    def is_finished(self) -> bool:
        """True once the source knows the speech is over. Sources that can't tell always say False."""
        return False
    
    def count_mentions(self, keyword: str, target: int, speech_title: str = "") -> MentionCount:
        keyword_lower = keyword.lower()
        text_lower = self._current_transcript.lower()
        
        pattern = r'\b' + re.escape(keyword_lower) + r'\b'
        count = len(re.findall(pattern, text_lower))
        
        self._keywords_count[keyword] = count
        
        mention = MentionCount(
            keyword=keyword,
            count=count,
            target=target,
            source=self.source_name,
            speech_title=speech_title,
        )
        
        return mention
    
    def get_all_counts(self) -> Dict[str, int]:
        return dict(self._keywords_count)


class FedTranscriptSource(BaseTranscriptSource):
    FED_URLS = {
        'press_conference': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',
        'speeches': 'https://www.federalreserve.gov/newsevents/speeches.htm',
    }
    
    def __init__(self, on_update: Optional[Callable[[MentionCount], None]] = None):
        super().__init__(on_update)
        self.source_name = "fed_transcript"
        self._playwright = None
        self.browser = None
        self.page = None
        self._speech_finished = False

    async def start(self, url: Optional[str] = None):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.error("[FedTranscript] Playwright not available")
            return

        self._playwright = await async_playwright().start()
        self.browser = await self._playwright.chromium.launch(headless=True)
        context = await self.browser.new_context()
        self.page = await context.new_page()

        logger.info("[FedTranscript] Source initialized")
        self.running = True
        
    async def stop(self):
        self.running = False
        if self.browser:
            await self.browser.close()
            self.browser = None
            self.page = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    def can_read(self, url: str) -> bool:
        return PLAYWRIGHT_AVAILABLE and "federalreserve.gov" in url

    async def poll(self, url: str) -> str:
        if not self.page:
            await self.start(url)
        return await self.fetch_latest_transcript(url)
    
    async def fetch_latest_transcript(self, url: Optional[str] = None) -> str:
        if not self.page:
            return ""
        
        target_url = url or self.FED_URLS['speeches']
        
        try:
            await self.page.goto(target_url, wait_until="networkidle", timeout=30000)
            
            content = await self.page.query_selector('.col-xs-12.col-md-8')
            if content:
                self._current_transcript = await content.inner_text()
            else:
                body = await self.page.query_selector('body')
                if body:
                    self._current_transcript = await body.inner_text()
            
            return self._current_transcript
            
        except Exception as e:
            logger.error(f"[FedTranscript] Failed to fetch transcript: {e}")
            return ""
    
    async def monitor_live_transcript(
        self,
        url: str,
        keywords: List[str],
        targets: Dict[str, int],
        poll_interval: float = 5.0
    ):
        if not self.page:
            return
        
        try:
            await self.page.goto(url, wait_until="networkidle", timeout=60000)
            
            while self.running:
                try:
                    content = await self.page.query_selector('.transcript, .speech-content, article')
                    if content:
                        self._current_transcript = await content.inner_text()
                    
                    for keyword in keywords:
                        target = targets.get(keyword, 0)
                        mention = self.count_mentions(keyword, target, "Fed Speech")
                        if self.on_update:
                            self.on_update(mention)
                    
                    await asyncio.sleep(poll_interval)
                    await self.page.reload(wait_until="networkidle", timeout=30000)
                    
                except Exception as e:
                    logger.error(f"[FedTranscript] Monitor error: {e}")
                    await asyncio.sleep(poll_interval)
                    
        except Exception as e:
            logger.error(f"[FedTranscript] Failed to start monitoring: {e}")
    
    def is_speech_finished(self) -> bool:
        return self._speech_finished


class YouTubeCaptionsSource(BaseTranscriptSource):
    def __init__(self, on_update: Optional[Callable[[MentionCount], None]] = None):
        super().__init__(on_update)
        self.source_name = "youtube_captions"
        self._playwright = None
        self.browser = None
        self.page = None
        self._video_url: Optional[str] = None
        self._last_captions = ""
        self._video_ended = False

    async def start(self, url: Optional[str] = None):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.error("[YouTubeCaptions] Playwright not available")
            return

        self._playwright = await async_playwright().start()
        self.browser = await self._playwright.chromium.launch(headless=True)
        context = await self.browser.new_context()
        self.page = await context.new_page()

        logger.info("[YouTubeCaptions] Source initialized")
        self.running = True
        
    async def stop(self):
        self.running = False
        if self.browser:
            await self.browser.close()
            self.browser = None
            self.page = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    def can_read(self, url: str) -> bool:
        return PLAYWRIGHT_AVAILABLE and ("youtube.com" in url or "youtu.be" in url)

    async def poll(self, url: str) -> str:
        if not self.page:
            await self.start(url)
            if not self.page:
                return ""
        if url != self._video_url:
            await self._open_video(url)
        await self._read_captions()
        return self._current_transcript

    async def _open_video(self, video_url: str) -> None:
        """Load the video page, reset the transcript and turn captions on."""
        # networkidle may never come on a playing video, the sleep gives the player time instead
        await self.page.goto(video_url, wait_until="domcontentloaded", timeout=60000)
        self._video_url = video_url
        self._current_transcript = ""
        self._last_captions = ""
        self._video_ended = False

        await asyncio.sleep(5)

        try:
            cc_button = await self.page.query_selector('button.ytp-subtitles-button')
            if cc_button:
                aria_pressed = await cc_button.get_attribute('aria-pressed')
                if aria_pressed == 'false':
                    await cc_button.click()
                    await asyncio.sleep(1)
        except Exception:
            logger.debug("[YouTubeCaptions] Could not enable captions automatically")

    async def _read_captions(self) -> None:
        """Append the captions shown since the last read and check whether the video ended."""
        caption_elements = await self.page.query_selector_all('.ytp-caption-segment')
        parts = [await elem.inner_text() for elem in caption_elements]
        shown = " ".join(" ".join(parts).split())

        added = _new_caption_text(self._last_captions, shown)
        if added:
            self._current_transcript += " " + added
        if shown:
            self._last_captions = shown

        if not self._video_ended and await self.page.query_selector('.ytp-endscreen-content'):
            self._video_ended = True
            logger.info("[YouTubeCaptions] Video ended")

    async def monitor_live_captions(
        self,
        video_url: str,
        keywords: List[str],
        targets: Dict[str, int],
        poll_interval: float = 3.0
    ):
        if not self.page:
            return
        
        try:
            await self._open_video(video_url)
            
            while self.running:
                try:
                    await self._read_captions()
                    
                    for keyword in keywords:
                        target = targets.get(keyword, 0)
                        mention = self.count_mentions(keyword, target, "YouTube Live")
                        if self.on_update:
                            self.on_update(mention)
                    
                    if self._video_ended:
                        break
                    
                    await asyncio.sleep(poll_interval)
                    
                except Exception as e:
                    logger.error(f"[YouTubeCaptions] Monitor error: {e}")
                    await asyncio.sleep(poll_interval)
                    
        except Exception as e:
            logger.error(f"[YouTubeCaptions] Failed to start monitoring: {e}")
    
    def is_video_ended(self) -> bool:
        return self._video_ended

    def is_finished(self) -> bool:
        return self._video_ended


class GenericWebTranscriptSource(BaseTranscriptSource):
    def __init__(self, on_update: Optional[Callable[[MentionCount], None]] = None):
        super().__init__(on_update)
        self.source_name = "web_transcript"
        self._client: Optional[httpx.AsyncClient] = None

    async def start(self, url: Optional[str] = None):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True
        )
        logger.info("[WebTranscript] Source initialized")
        self.running = True
        
    async def stop(self):
        self.running = False
        if self._client:
            await self._client.aclose()
            self._client = None

    def can_read(self, url: str) -> bool:
        # A YouTube page's HTML is mostly player code and recommendations, not a transcript
        return url.startswith("http") and "youtube.com" not in url and "youtu.be" not in url

    async def poll(self, url: str) -> str:
        if not self._client:
            await self.start(url)
        return await self.fetch_transcript(url)
    
    async def fetch_transcript(self, url: str) -> str:
        if not self._client:
            return ""
        
        try:
            response = await self._client.get(url)
            response.raise_for_status()
            
            html = response.text
            
            text = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            
            self._current_transcript = text
            return text
            
        except Exception as e:
            logger.error(f"[WebTranscript] Failed to fetch: {e}")
            return ""
    
    async def monitor_transcript(
        self,
        url: str,
        keywords: List[str],
        targets: Dict[str, int],
        poll_interval: float = 10.0
    ):
        while self.running:
            try:
                await self.fetch_transcript(url)
                
                for keyword in keywords:
                    target = targets.get(keyword, 0)
                    mention = self.count_mentions(keyword, target, url)
                    if self.on_update:
                        self.on_update(mention)
                
                await asyncio.sleep(poll_interval)
                
            except Exception as e:
                logger.error(f"[WebTranscript] Monitor error: {e}")
                await asyncio.sleep(poll_interval)


# Names used in config.mention_count.speech_sources
TRANSCRIPT_SOURCES: Dict[str, type[BaseTranscriptSource]] = {
    "fed_transcript": FedTranscriptSource,
    "youtube_captions": YouTubeCaptionsSource,
    "web_transcript": GenericWebTranscriptSource,
}


class TranscriptAggregator:
    def __init__(self, on_update: Callable[[MentionCount], None]):
        self.on_update = on_update
        self.sources: List[BaseTranscriptSource] = []
        self._mention_counts: Dict[str, Dict[str, MentionCount]] = {}
        
    def add_source(self, source: BaseTranscriptSource):
        original_callback = source.on_update
        
        def wrapped_callback(mention: MentionCount):
            self._on_source_update(mention)
            if original_callback:
                original_callback(mention)
                
        source.on_update = wrapped_callback
        self.sources.append(source)
        
    def _on_source_update(self, mention: MentionCount):
        keyword = mention.keyword.lower()
        
        if keyword not in self._mention_counts:
            self._mention_counts[keyword] = {}
            
        self._mention_counts[keyword][mention.source] = mention
        
        best_mention = self._get_best_count(keyword)
        if best_mention:
            self.on_update(best_mention)
            
    def _get_best_count(self, keyword: str) -> Optional[MentionCount]:
        sources = self._mention_counts.get(keyword, {})
        if not sources:
            return None
        
        return max(sources.values(), key=lambda m: m.count)
    
    def get_count(self, keyword: str) -> int:
        best = self._get_best_count(keyword)
        return best.count if best else 0
    
    def get_distance_to_target(self, keyword: str, target: int) -> int:
        count = self.get_count(keyword)
        return target - count
    
    async def start_all(self):
        for source in self.sources:
            await source.start()
            
    async def stop_all(self):
        for source in self.sources:
            await source.stop()