"""
Twitter/X data scraped from Nitter mirrors, so no Twitter API key is needed.

Used for tweet-count markets (e.g. "Elon 240-259 tweets Dec 9-16") and as a
news source. An account is trusted if it has the blue badge or is on the
whitelist.
"""
from __future__ import annotations
import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional, List, Tuple
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo

import httpx
from bs4 import BeautifulSoup

from models.domain import Tweet, TweetCountResult, TweetMarketMatch
from config.settings import TwitterConfig

logger = logging.getLogger(__name__)


# Trusted even without a blue badge (default whitelist)
# Polymarket's tweet-count windows open and close at noon New York time
WINDOW_TZ = ZoneInfo("America/New_York")
WINDOW_TIME = time(12, 0)

DEFAULT_WHITELISTED_ACCOUNTS = {
    # News agencies
    "reuters", "ap", "bbcbreaking", "afp",
    # Crypto
    "whale_alert", "coindesk", "cointelegraph",
    # Finance
    "wsj", "bloomberg", "ft", "cnbc",
    # Politics/Government
    "potus", "whitehouse", "federalreserve",
    # Tech influencers
    "elonmusk", "sama", "naval",
}


class NitterClient:
    """
    Scrapes Twitter through Nitter, a free alternative frontend that serves
    tweets without auth or tight rate limits.

    Nitter instances die often, so on any failure we rotate to the next one
    and retry. Tweets are parsed out of the HTML.
    """

    DEFAULT_INSTANCES = [
        "nitter.poast.org",
        "nitter.privacydev.net",
        "nitter.woodland.cafe",
        "nitter.lucabased.xyz",
    ]

    # About 20 tweets per timeline page
    MAX_TIMELINE_PAGES = 50

    def __init__(
        self,
        config: Optional[TwitterConfig] = None,
        instances: Optional[List[str]] = None,
        whitelisted_accounts: Optional[set[str]] = None,
    ):
        """Explicit instances/whitelisted_accounts override the config values."""
        self._config = config
        self._instances = instances or (
            config.nitter_instances if config else self.DEFAULT_INSTANCES
        )
        self._whitelisted = whitelisted_accounts or (
            set(config.whitelisted_accounts) if config else DEFAULT_WHITELISTED_ACCOUNTS
        )
        self._current_instance_idx = 0
        self._client: Optional[httpx.AsyncClient] = None

        self._timeout = config.request_timeout if config else 15
        self._max_retries = config.max_retries if config else 3

    @property
    def current_instance(self) -> str:
        return self._instances[self._current_instance_idx]

    def _rotate_instance(self) -> str:
        self._current_instance_idx = (self._current_instance_idx + 1) % len(self._instances)
        logger.info(f"[NitterClient] Rotating to instance: {self.current_instance}")
        return self.current_instance

    async def start(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout, connect=10.0),
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        logger.info("[NitterClient] Client initialized")

    async def stop(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _fetch_with_retry(self, path: str) -> Optional[str]:
        """
        Fetch a Nitter page (path like "/elonmusk") and return its HTML, or None.

        Makes up to max_retries passes over all instances, rotating after
        every failed attempt.
        """
        if not self._client:
            await self.start()

        for attempt in range(self._max_retries * len(self._instances)):
            url = f"https://{self.current_instance}{path}"

            try:
                response = await self._client.get(url)

                if response.status_code == 200:
                    return response.text

                logger.warning(
                    f"[NitterClient] {self.current_instance} returned {response.status_code}"
                )
                self._rotate_instance()

            except httpx.TimeoutException:
                logger.warning(f"[NitterClient] Timeout on {self.current_instance}")
                self._rotate_instance()

            except httpx.HTTPError as e:
                logger.warning(f"[NitterClient] HTTP error on {self.current_instance}: {e}")
                self._rotate_instance()

            except Exception as e:
                logger.error(f"[NitterClient] Unexpected error: {e}")
                self._rotate_instance()

            await asyncio.sleep(0.5)

        logger.error(f"[NitterClient] All instances failed for path: {path}")
        return None

    def _parse_tweet_from_element(self, tweet_elem, username: str) -> Optional[Tweet]:
        """Parse one Nitter tweet element into a Tweet, or None on failure."""
        try:
            tweet_link = tweet_elem.select_one("a.tweet-link")
            if not tweet_link:
                return None

            href = tweet_link.get("href", "")
            tweet_id_match = re.search(r"/status/(\d+)", href)
            tweet_id = tweet_id_match.group(1) if tweet_id_match else ""

            content_elem = tweet_elem.select_one(".tweet-content")
            text = content_elem.get_text(strip=True) if content_elem else ""

            fullname_elem = tweet_elem.select_one(".fullname")
            author_name = fullname_elem.get_text(strip=True) if fullname_elem else username

            verified_icon = tweet_elem.select_one(".verified-icon, .icon-ok")
            is_verified = verified_icon is not None

            date_elem = tweet_elem.select_one(".tweet-date a")
            created_at = None
            if date_elem:
                created_at = self._parse_tweet_date(date_elem.get("title", ""))

            stats = tweet_elem.select(".tweet-stat")
            likes = retweets = replies = 0
            for stat in stats:
                stat_text = stat.get_text(strip=True)
                icon = stat.select_one(".icon-heart, .icon-retweet, .icon-comment")
                if icon:
                    icon_class = icon.get("class", [])
                    num_match = re.search(r"(\d+)", stat_text.replace(",", ""))
                    num = int(num_match.group(1)) if num_match else 0
                    if "heart" in str(icon_class):
                        likes = num
                    elif "retweet" in str(icon_class):
                        retweets = num
                    elif "comment" in str(icon_class):
                        replies = num

            return Tweet(
                tweet_id=tweet_id,
                author_username=username,
                author_name=author_name,
                author_verified=is_verified,
                text=text,
                created_at=created_at or datetime.now(timezone.utc),
                likes=likes,
                retweets=retweets,
                replies=replies,
            )

        except Exception as e:
            logger.debug(f"[NitterClient] Failed to parse tweet: {e}")
            return None

    @staticmethod
    def _parse_tweet_date(title: str) -> Optional[datetime]:
        """
        Parse the title of a tweet's date link into a UTC datetime.

        The title is "Dec 9, 2024" and "3:45 PM UTC" joined by a middle dot.
        Without a usable time part we fall back to midnight UTC of that day.
        """
        date_part, _, time_part = title.partition("\u00b7")
        date_part = date_part.strip()
        time_part = time_part.replace("UTC", "").strip()
        if time_part:
            try:
                return datetime.strptime(
                    f"{date_part} {time_part}", "%b %d, %Y %I:%M %p"
                ).replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        try:
            return datetime.strptime(date_part, "%b %d, %Y").replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    async def get_user_tweets(
        self,
        username: str,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        max_tweets: Optional[int] = None,
        max_pages: int = MAX_TIMELINE_PAGES,
    ) -> TweetCountResult:
        """
        Get a user's tweets, optionally limited to [since, until], plus their count.

        Follows the timeline's "Load more" cursor until a tweet older than
        since shows up, the timeline ends or max_pages is hit. Pinned tweets
        and retweets carry their original date, so they don't stop the walk.
        If we stop before getting that far (page cap, max_tweets, fetch
        failure) the result is marked incomplete and the count is a lower bound.
        """
        username = username.lower().lstrip("@")
        tweets: List[Tweet] = []
        seen_ids: set[str] = set()
        visited: set[str] = set()
        path: Optional[str] = f"/{username}"
        complete = False
        pages = 0

        while path and path not in visited and pages < max_pages:
            visited.add(path)
            html = await self._fetch_with_retry(path)
            if not html:
                logger.warning(f"[NitterClient] Could not fetch tweets for @{username} ({path})")
                break
            pages += 1

            soup = BeautifulSoup(html, "html.parser")
            reached_since = False
            hit_max = False

            for elem in soup.select(".timeline-item, .tweet-body"):
                tweet = self._parse_tweet_from_element(elem, username)
                if not tweet:
                    continue
                if tweet.tweet_id:
                    if tweet.tweet_id in seen_ids:
                        continue
                    seen_ids.add(tweet.tweet_id)

                if since and tweet.created_at < since:
                    # Newest first, so everything after this is older too
                    if not self._is_pinned_or_retweet(elem):
                        reached_since = True
                        break
                    continue
                if until and tweet.created_at > until:
                    continue

                tweets.append(tweet)

                if max_tweets and len(tweets) >= max_tweets:
                    hit_max = True
                    break

            # .timeline-end is Nitter's "No more items", .timeline-none an empty account
            if reached_since or soup.select_one(".timeline-end, .timeline-none"):
                complete = True
                break
            if hit_max:
                break

            path = self._next_page_path(soup, username)

        if not complete:
            logger.warning(
                f"[NitterClient] Timeline of @{username} not fully read ({pages} pages), "
                f"count is a lower bound"
            )

        logger.info(
            f"[NitterClient] Found {len(tweets)} tweets for @{username} "
            f"(period: {since} - {until}, {pages} pages)"
        )

        now = datetime.now(timezone.utc)
        return TweetCountResult(
            username=username,
            count=len(tweets),
            start_date=since or now,
            end_date=until or now,
            tweets=tweets,
            complete=complete,
        )

    @staticmethod
    def _is_pinned_or_retweet(tweet_elem) -> bool:
        """Pinned tweets and retweets show the original tweet's date, not their place in the timeline."""
        return tweet_elem.select_one(".pinned, .retweet-header") is not None

    @staticmethod
    def _next_page_path(soup: BeautifulSoup, username: str) -> Optional[str]:
        """Path of the next timeline page from the "Load more" link, or None if there's none."""
        # The top "Load newest" link is also .show-more, but has no cursor
        for link in reversed(soup.select(".show-more a")):
            href = link.get("href", "")
            if "cursor=" not in href:
                continue
            if href.startswith("?"):
                return f"/{username}{href}"
            parts = urlsplit(href)
            return f"{parts.path}?{parts.query}"
        return None

    async def search_tweets(
        self,
        query: str,
        verified_only: bool = True,
        max_results: int = 20,
    ) -> List[Tweet]:
        """Search Nitter. With verified_only, keep only verified or whitelisted authors."""
        encoded_query = quote(query)
        path = f"/search?f=tweets&q={encoded_query}"

        html = await self._fetch_with_retry(path)
        if not html:
            return []

        soup = BeautifulSoup(html, "html.parser")
        tweet_elements = soup.select(".timeline-item, .tweet-body")

        tweets: List[Tweet] = []
        for elem in tweet_elements:
            username_elem = elem.select_one(".username")
            username = username_elem.get_text(strip=True).lstrip("@") if username_elem else ""

            tweet = self._parse_tweet_from_element(elem, username)
            if not tweet:
                continue

            if verified_only:
                if not self.is_verified_or_whitelisted(tweet.author_username, tweet.author_verified):
                    continue

            tweets.append(tweet)

            if len(tweets) >= max_results:
                break

        return tweets

    def is_verified_or_whitelisted(self, username: str, has_badge: bool) -> bool:
        """An account is trusted if it has the blue badge or is on the whitelist."""
        return has_badge or username.lower() in self._whitelisted


class TweetMatcher:
    """
    Parses tweet-count markets and counts the tweets through Nitter.

    "Will Elon Musk post 240-259 tweets from December 9 to December 16?" gives
    username="elonmusk", count_min=240, count_max=259 and the Dec 9-16 window;
    we then count the user's tweets in that window and check the range.
    """

    # Tweet-count question formats. Groups: name, min, max
    TWEET_COUNT_PATTERNS = [
        # "How many tweets will Elon Musk post: 240-259"
        r"(?:how many|number of)\s+tweets?\s+(?:will\s+)?(.+?)\s+(?:post|tweet|make|send)\b.*?(\d+)\s*[-–]\s*(\d+)",
        # "Will Elon Musk post 240-259 tweets from December 9 to December 16"
        r"(?:will\s+)?(.+?)\s+(?:post|tweet|make|send)\s+(\d+)[-–](\d+)\s+tweets?",
        # "Elon Musk # of tweets December 9 - December 16: 240-259"
        r"(.+?)\s+#?\s*(?:of\s+)?tweets?.*?:\s*(\d+)[-–](\d+)",
    ]

    # Date range formats
    DATE_RANGE_PATTERNS = [
        # "from December 9 to December 16"
        r"from\s+(\w+\s+\d+(?:,?\s+20\d{2})?)\s+to\s+(\w+\s+\d+(?:,?\s+20\d{2})?)",
        # "December 9 - December 16" or "Dec 9-16"
        r"(\w+)\s+(\d+)\s*[-–]\s*(?:(\w+)\s+)?(\d+)",
        # "week of December 9"
        r"week\s+(?:of\s+)?(\w+\s+\d+)",
    ]

    # Common names -> Twitter handle
    KNOWN_ACCOUNTS = {
        "elon musk": "elonmusk",
        "elon": "elonmusk",
        "musk": "elonmusk",
        "donald trump": "realDonaldTrump",
        "trump": "realDonaldTrump",
        "joe biden": "POTUS",
        "biden": "POTUS",
        "president biden": "POTUS",
        "fed": "federalreserve",
        "federal reserve": "federalreserve",
        "jerome powell": "federalreserve",
        "powell": "federalreserve",
        "kamala harris": "VP",
        "harris": "VP",
    }

    def __init__(self, nitter_client: Optional[NitterClient] = None):
        """If no client is passed, start() creates one."""
        self._client = nitter_client

    async def start(self, config: Optional[TwitterConfig] = None):
        if not self._client:
            self._client = NitterClient(config=config)
        await self._client.start()

    async def stop(self):
        if self._client:
            await self._client.stop()

    def parse_tweet_market(self, question: str) -> Optional[TweetMarketMatch]:
        """Parse a tweet-count market question, or return None if it isn't one or has no date range."""
        q_lower = question.lower()

        if not any(kw in q_lower for kw in ["tweet", "post", "x.com", "twitter"]):
            return None

        display_name = None
        count_min = count_max = 0

        for pattern in self.TWEET_COUNT_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                display_name = match.group(1).strip()
                count_min = int(match.group(2))
                count_max = int(match.group(3))
                break

        if not display_name or count_max < count_min:
            return None

        username = self._name_to_username(display_name)
        if not username:
            logger.warning(f"[TweetMatcher] Unknown account: {display_name}")
            return None

        start_date, end_date = self._parse_date_range(question)

        if not start_date or not end_date:
            # Without the window we'd be counting the wrong tweets
            logger.debug(f"[TweetMatcher] No date range in: {question}")
            return None

        return TweetMarketMatch(
            username=username,
            display_name=display_name.title(),
            count_min=count_min,
            count_max=count_max,
            start_date=start_date,
            end_date=end_date,
        )

    def _name_to_username(self, name: str) -> Optional[str]:
        """Map a display name to a Twitter handle, or None if we don't know it."""
        name_lower = name.lower().strip()

        if name_lower in self.KNOWN_ACCOUNTS:
            return self.KNOWN_ACCOUNTS[name_lower]

        # already a handle
        if name_lower.startswith("@"):
            return name_lower[1:]

        # partial match, e.g. "elon" in "elon musk"
        for key, username in self.KNOWN_ACCOUNTS.items():
            if name_lower in key or key in name_lower:
                return username

        return None

    def _parse_date_range(self, question: str) -> Tuple[Optional[datetime], Optional[datetime]]:
        """
        Pull (start, end) out of the question, or (None, None) if there's no range.

        Polymarket's tweet windows run from noon ET on the first day to noon
        ET on the last. Without a year in the question the current one is
        assumed, and "Dec 30 - Jan 5" rolls into the next year.
        """
        q_lower = question.lower()
        now = datetime.now(timezone.utc)
        current_year = now.year
        from_to, month_range, week_of = self.DATE_RANGE_PATTERNS

        match = re.search(from_to, q_lower)
        if match:
            start, end = self._parse_date_pair(match.group(1), match.group(2), current_year)
            if start and end:
                return self._window(start, end)

        # The range pattern also matches things like "post 240-259", so try
        # every hit until one parses as dates
        for match in re.finditer(month_range, q_lower):
            month1 = match.group(1)
            day1 = match.group(2)
            month2 = match.group(3) or month1  # same month if not repeated
            day2 = match.group(4)

            start = self._parse_date(f"{month1} {day1}", current_year)
            end = self._parse_date(f"{month2} {day2}", current_year)
            if start and end:
                return self._window(start, end)

        match = re.search(week_of, q_lower)
        if match:
            start = self._parse_date(match.group(1), current_year)
            if start:
                return self._window(start, start + timedelta(days=7))

        return None, None

    @staticmethod
    def _window(start: date, end: date) -> Tuple[datetime, datetime]:
        """Noon ET to noon ET, in UTC. End rolls into next year for ranges like "Dec 30 - Jan 5"."""
        if end < start:
            end = end.replace(year=end.year + 1)
        return (
            datetime.combine(start, WINDOW_TIME, WINDOW_TZ).astimezone(timezone.utc),
            datetime.combine(end, WINDOW_TIME, WINDOW_TZ).astimezone(timezone.utc),
        )

    def _parse_date_pair(self, first: str, second: str, year: int) -> Tuple[Optional[date], Optional[date]]:
        """
        Parse both ends of a range. A year written on only one side ("December
        9 to December 16, 2025") applies to both.
        """
        years = [re.search(r"(20\d{2})$", text.strip()) for text in (first, second)]
        if years[1] and not years[0]:
            end = self._parse_date(second, year)
            start = self._parse_date(first, end.year) if end else None
            if start and end and start > end:
                start = start.replace(year=start.year - 1)
            return start, end
        if years[0] and not years[1]:
            start = self._parse_date(first, year)
            return start, self._parse_date(second, start.year) if start else None
        return self._parse_date(first, year), self._parse_date(second, year)

    def _parse_date(self, date_str: str, year: int) -> Optional[date]:
        """Parse 'December 9', 'Dec 9' or 'December 9, 2025'. Without a year, `year` is used."""
        text = re.sub(r",?\s+(20\d{2})$", "", date_str.strip())
        explicit_year = re.search(r"(20\d{2})$", date_str.strip())
        for fmt in ("%B %d", "%b %d"):
            try:
                parsed = datetime.strptime(text, fmt)
            except ValueError:
                continue
            return parsed.date().replace(year=int(explicit_year.group(1)) if explicit_year else year)
        return None

    async def count_tweets(self, match: TweetMarketMatch) -> TweetCountResult:
        """Count the user's tweets in the market's date window."""
        if not self._client:
            raise RuntimeError("TweetMatcher not started. Call start() first.")

        return await self._client.get_user_tweets(
            username=match.username,
            since=match.start_date,
            until=match.end_date,
        )

    def evaluate_result(
        self,
        match: TweetMarketMatch,
        result: TweetCountResult
    ) -> Tuple[str, float, str]:
        """
        Check the tweet count against the market's range.

        Returns (outcome, confidence, reason), outcome being "YES", "NO" or
        "UNCERTAIN" and confidence 0-1. While the window is still open, or if
        the timeline wasn't read back to its start, the count is only a lower
        bound: that's enough to say NO once it's above the max, never YES.
        """
        count = result.count
        min_count = match.count_min
        max_count = match.count_max

        if count > max_count:
            distance = count - max_count
            confidence = 0.9 + min(distance / 50, 0.09)
            return "NO", confidence, f"count={count} above max={max_count}"

        if not result.complete:
            return "UNCERTAIN", 0.5, f"count={count} is a lower bound, timeline not fully read"

        if datetime.now(timezone.utc) < match.end_date:
            return "UNCERTAIN", 0.5, f"count={count} so far, window ends {match.end_date:%Y-%m-%d %H:%M} UTC"

        if min_count <= count <= max_count:
            # higher confidence the closer we are to the middle of the range
            range_size = max_count - min_count
            center = (min_count + max_count) / 2
            distance_from_center = abs(count - center)
            confidence = 0.95
            if range_size > 0:
                confidence -= (distance_from_center / range_size) * 0.1
            return "YES", confidence, f"count={count} in range [{min_count}-{max_count}]"

        distance = min_count - count
        if distance <= 3:
            # within 3 of the minimum, a few missed tweets would flip it
            return "UNCERTAIN", 0.5, f"count={count} close to min={min_count}"
        confidence = 0.9 + min(distance / 50, 0.09)
        return "NO", confidence, f"count={count} below min={min_count}"


@dataclass
class NewsItem:
    """A tweet picked up as news, with its relevance score."""
    tweet: Tweet
    relevance_score: float
    keywords_matched: List[str] = field(default_factory=list)


class TwitterNewsSource:
    """
    Twitter as a news source: looks for tweets from verified or whitelisted
    accounts that confirm a market event.
    """

    # Trusted accounts per market category
    TRUSTED_ACCOUNTS_BY_CATEGORY = {
        "politics": ["reuters", "ap", "bbcbreaking", "potus", "whitehouse"],
        "crypto": ["whale_alert", "coindesk", "cointelegraph"],
        "finance": ["wsj", "bloomberg", "ft", "cnbc"],
        "sports": ["espn", "bleacherreport", "sportscenter"],
        "tech": ["techcrunch", "verge", "wired"],
    }

    def __init__(self, nitter_client: Optional[NitterClient] = None):
        self._client = nitter_client

    async def start(self, config: Optional[TwitterConfig] = None):
        if not self._client:
            self._client = NitterClient(config=config)
        await self._client.start()

    async def stop(self):
        if self._client:
            await self._client.stop()

    async def search_news(
        self,
        keywords: List[str],
        category: Optional[str] = None,
        max_results: int = 10,
        hours_back: int = 24,
    ) -> List[NewsItem]:
        """
        Search recent tweets matching any of the keywords, best relevance first.

        category (politics, crypto, finance, sports, tech) limits results to
        that category's trusted accounts. Relevance is the share of keywords
        matched plus small bonuses for engagement and a verified author,
        capped at 1.
        """
        if not self._client:
            raise RuntimeError("TwitterNewsSource not started. Call start() first.")

        query = " OR ".join(keywords)
        tweets = await self._client.search_tweets(
            query=query,
            verified_only=True,
            max_results=max_results * 2,  # extra, some get filtered out below
        )

        if category and category in self.TRUSTED_ACCOUNTS_BY_CATEGORY:
            trusted = set(self.TRUSTED_ACCOUNTS_BY_CATEGORY[category])
            tweets = [t for t in tweets if t.author_username.lower() in trusted]

        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours_back)
        tweets = [t for t in tweets if t.created_at >= cutoff_time]

        news_items = []
        for tweet in tweets[:max_results]:
            keywords_matched = [kw for kw in keywords if kw.lower() in tweet.text.lower()]
            relevance = len(keywords_matched) / len(keywords) if keywords else 0

            # engagement bonus, at most 0.2
            engagement_score = min((tweet.likes + tweet.retweets * 2) / 1000, 0.2)
            relevance += engagement_score

            if tweet.author_verified:
                relevance += 0.1

            news_items.append(NewsItem(
                tweet=tweet,
                relevance_score=min(relevance, 1.0),
                keywords_matched=keywords_matched,
            ))

        news_items.sort(key=lambda x: x.relevance_score, reverse=True)

        return news_items

    async def verify_event(
        self,
        keywords: List[str],
        min_sources: int = 1,
    ) -> Tuple[bool, float, List[Tweet]]:
        """
        Check whether tweets from the last 12h confirm an event.

        Returns (is_confirmed, confidence, supporting_tweets). The event counts
        as confirmed when at least min_sources tweets have relevance >= 0.5.
        """
        news_items = await self.search_news(
            keywords=keywords,
            max_results=20,
            hours_back=12,
        )

        if len(news_items) < min_sources:
            return False, 0.0, []

        # 70% average relevance, 30% number of sources (maxes out at 5)
        avg_relevance = sum(n.relevance_score for n in news_items) / len(news_items)
        source_count_factor = min(len(news_items) / 5, 1.0)
        confidence = avg_relevance * 0.7 + source_count_factor * 0.3

        supporting = [n.tweet for n in news_items if n.relevance_score >= 0.5]

        return len(supporting) >= min_sources, confidence, supporting
