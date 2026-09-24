"""
Markets on how often something gets said or posted: word mentions in a live
speech ("Will Powell say 'inflation' more than 5 times?") and tweet counts
("Elon 240-259 tweets this week", ranges, thresholds or exact counts).

Tweets are counted by scraping Nitter, which is free and needs no Twitter API.
Speech mentions come from YouTube live captions or the Fed transcript, with
VideoMatcher picking the right video. Positions are held until resolution,
there is no TP/SL.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, MentionCount, SignalStrength,
    TweetMarketMatch, TweetCountResult, utc_now,
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import MentionCountConfig, TwitterConfig
from connectors.data_sources.transcripts import (
    VideoMatcher, VideoMatch, BaseTranscriptSource, TRANSCRIPT_SOURCES,
)
from connectors.data_sources.twitter import TweetMatcher


logger = logging.getLogger(__name__)


SPEECH_KEYWORDS = {
    "fed": [
        "inflation", "deflation", "rates", "interest rate", "unemployment",
        "employment", "recession", "soft landing", "quantitative",
        "tightening", "easing", "hawkish", "dovish", "transitory",
        "price stability", "maximum employment", "federal funds",
        "balance sheet", "tapering", "pivot"
    ],
    "political": [
        "ukraine", "russia", "china", "taiwan", "immigration",
        "border", "economy", "jobs", "healthcare", "climate",
        "democracy", "freedom", "unity", "bipartisan", "infrastructure"
    ],
    "tech": [
        "ai", "artificial intelligence", "regulation", "privacy",
        "antitrust", "competition", "innovation", "safety"
    ]
}


@dataclass
class MentionMarketMatch:
    market: Market
    keyword: str
    target_count: int
    comparison: str
    speech_type: str


@dataclass
class MentionTracker:
    keyword: str
    current_count: int = 0
    target: int = 0
    last_updated: datetime = field(default_factory=utc_now)
    speech_active: bool = False
    speech_title: str = ""
    video_url: Optional[str] = None  # validated video
    video_confidence: float = 0.0    # how sure we are it's the right video


class MentionCountStrategy(BaseStrategy):
    """
    Mention-count strategy with automatic video validation.

    For a speech market we look up the video and validate it (official
    channel, date, title). We only start tracking once the match confidence is
    at least 0.6, and signal when the count gets close to the target.
    """

    APPLICABLE_CATEGORIES = {MarketCategory.POLITICS, MarketCategory.OTHER}

    MIN_VIDEO_CONFIDENCE = 0.6

    # Seconds before a tweet count is fetched again. A full count walks up to
    # 50 Nitter pages, so it's refreshed less often than speech mentions.
    TWEET_COUNT_TTL = 60

    def __init__(
        self,
        config: MentionCountConfig,
        youtube_api_key: Optional[str] = None,
        twitter_config: Optional[TwitterConfig] = None,
    ):
        super().__init__("MentionCount", StrategyType.MENTION_COUNT)
        self.config = config

        # YouTube API quota is 10k units/day, roughly 100 searches
        self._video_matcher = VideoMatcher(
            youtube_api_key=youtube_api_key,
            min_confidence=config.min_video_confidence,
        )

        # Tweet counts come from Nitter scraping, no API key needed. Parsing
        # works right away, the Nitter client is only started on the first count.
        self._twitter_config = twitter_config
        self._tweet_matcher = TweetMatcher()
        self._tweet_matcher_started = False

        self._mention_trackers: dict[str, MentionTracker] = {}
        self._triggered_markets: set[str] = set()

        # market_id -> video we already matched
        self._market_video_cache: dict[str, VideoMatch] = {}

        # "{username}_{start}_{end}" -> (fetched at, count), shared by all the
        # range markets on the same window
        self._tweet_count_cache: dict[str, tuple[datetime, TweetCountResult]] = {}

        # video URL -> transcript sources reading it, shared by all the markets
        # on that video, and when they were last polled
        self._transcript_sources: dict[str, list[BaseTranscriptSource]] = {}
        self._last_transcript_poll: dict[str, datetime] = {}

    def is_applicable(self, market: Market) -> bool:
        tweet_match = self._parse_tweet_market(market)
        if tweet_match:
            return True

        parsed = self._parse_mention_market(market)
        if not parsed:
            return False

        return True

    def _parse_tweet_market(self, market: Market) -> Optional[TweetMarketMatch]:
        """Parse the question as a tweet-count market, or return None. No network."""
        if self._twitter_config is not None and not self._twitter_config.enabled:
            return None
        return self._tweet_matcher.parse_tweet_market(market.question)

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        """
        Tweet-count markets go through TweetMatcher. Anything else is treated
        as a speech market: find the video with VideoMatcher, then check the
        trigger rules against the current mention count.
        """
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        tweet_match = self._parse_tweet_market(market)
        if tweet_match:
            return await self._evaluate_tweet_market(market, tweet_match)

        # Speech/video mention market from here on
        market_match = self._parse_mention_market(market)
        if not market_match:
            return None

        video_match = await self._find_and_validate_video(market)

        if video_match is None:
            logger.warning(
                f"[MentionCount] Cannot find valid video for market: {market.question[:80]}..."
            )
            return None

        if video_match.confidence < self.MIN_VIDEO_CONFIDENCE:
            logger.warning(
                f"[MentionCount] Video confidence too low ({video_match.confidence:.2f} < {self.MIN_VIDEO_CONFIDENCE}): "
                f"{video_match.video_title}"
            )
            return None

        logger.info(
            f"[MentionCount] Using video: {video_match.video_title} "
            f"(confidence={video_match.confidence:.2f}, channel={video_match.channel_name})"
        )

        # extra_data and update_mention_count() override the transcript sources
        mention_data = context.extra_data.get("mention_count")
        speech_finished = context.extra_data.get("speech_finished")
        if not mention_data:
            tracker = self._mention_trackers.get(market_match.keyword.lower())
            if tracker:
                mention_data = MentionCount(
                    keyword=tracker.keyword,
                    count=tracker.current_count,
                    target=tracker.target,
                    source="tracker",
                    speech_title=tracker.speech_title,
                )
                if speech_finished is None:
                    speech_finished = not tracker.speech_active

        if not mention_data:
            live = await self._fetch_live_mentions(market_match, video_match)
            if live:
                mention_data, live_finished = live
                if speech_finished is None:
                    speech_finished = live_finished

        if not mention_data:
            return None

        speech_finished = bool(speech_finished)
        trigger_result = self._check_trigger(market_match, mention_data, speech_finished)
        if not trigger_result:
            return None

        outcome, confidence, trigger_info = trigger_result

        if outcome == "YES":
            side = OrderSide.BUY
            token_id = market.yes_token.token_id
            target_price = market.yes_price
        else:
            side = OrderSide.BUY
            token_id = market.no_token.token_id
            target_price = market.no_price

        signal_strength = SignalStrength.STRONG if confidence >= 0.90 else SignalStrength.MODERATE

        self._triggered_markets.add(market.id)

        logger.info(
            f"Mention count signal: {market.slug} -> {outcome} "
            f"(keyword={market_match.keyword}, {trigger_info})"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=side,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=Decimal(str(confidence)),
            signal_strength=signal_strength,
            reason=f"Mention count: {trigger_info}",
            data_sources=[mention_data.source] if mention_data.source else [],
            source_agreement=1,
            requires_hedge=False,
            confirmed_value=mention_data.count,
            outcome_is_final=speech_finished,
        )

    async def _evaluate_tweet_market(
        self,
        market: Market,
        tweet_match: TweetMarketMatch
    ) -> Optional[StrategySignal]:
        """Count the account's tweets via Nitter and signal if the outcome is clear."""
        if not self._tweet_matcher_started:
            await self._tweet_matcher.start(self._twitter_config)
            self._tweet_matcher_started = True

        cache_key = (
            f"{tweet_match.username}_{tweet_match.start_date:%Y-%m-%d}_{tweet_match.end_date:%Y-%m-%d}"
        )
        now = utc_now()
        cached = self._tweet_count_cache.get(cache_key)
        # A count fetched before the window closed can't settle it afterwards
        if (
            cached
            and (now - cached[0]).total_seconds() < self.TWEET_COUNT_TTL
            and (cached[0] >= tweet_match.end_date or now < tweet_match.end_date)
        ):
            tweet_result = cached[1]
            logger.debug(f"[MentionCount] Using cached tweet count for {tweet_match.username}")
        else:
            logger.info(
                f"[MentionCount] Counting tweets for @{tweet_match.username} "
                f"({tweet_match.start_date.date()} - {tweet_match.end_date.date()})"
            )
            tweet_result = await self._tweet_matcher.count_tweets(tweet_match)
            self._tweet_count_cache[cache_key] = (now, tweet_result)

        outcome, confidence, trigger_info = self._tweet_matcher.evaluate_result(
            tweet_match, tweet_result
        )

        if outcome == "UNCERTAIN":
            logger.info(
                f"[MentionCount] Tweet count uncertain for {market.slug}: {trigger_info}"
            )
            return None

        if outcome == "YES":
            side = OrderSide.BUY
            token_id = market.yes_token.token_id
            target_price = market.yes_price
        else:
            side = OrderSide.BUY
            token_id = market.no_token.token_id
            target_price = market.no_price

        signal_strength = SignalStrength.STRONG if confidence >= 0.90 else SignalStrength.MODERATE

        self._triggered_markets.add(market.id)

        logger.info(
            f"Tweet count signal: {market.slug} -> {outcome} "
            f"(@{tweet_match.username}, {trigger_info})"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=side,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=Decimal(str(confidence)),
            signal_strength=signal_strength,
            reason=f"Tweet count: {trigger_info}",
            data_sources=["nitter"],
            source_agreement=1,
            requires_hedge=False,
            confirmed_value=tweet_result.count,
            outcome_is_final=tweet_result.complete and now >= tweet_match.end_date,
        )

    def _parse_mention_market(self, market: Market) -> Optional[MentionMarketMatch]:
        q_lower = market.question.lower()

        patterns = [
            (r"(?:will|does)\s+.+?\s+(?:say|mention|use)\s+['\"]?(\w+)['\"]?\s+(?:more than|over)\s+(\d+)", "more_than"),
            (r"(?:will|does)\s+.+?\s+(?:say|mention|use)\s+['\"]?(\w+)['\"]?\s+at least\s+(\d+)", "at_least"),
            (r"(?:will|does)\s+.+?\s+(?:say|mention|use)\s+['\"]?(\w+)['\"]?\s+(?:less than|under|fewer than)\s+(\d+)", "less_than"),
            (r"(?:how many times|number of times)\s+.+?\s+(?:say|mention|use)\s+['\"]?(\w+)['\"]?", "count"),
            (r"['\"](\w+)['\"].*(?:mentioned|said)\s+(?:more than|over)\s+(\d+)", "more_than"),
            (r"['\"](\w+)['\"].*(?:mentioned|said)\s+at least\s+(\d+)", "at_least"),
            (r"['\"](\w+)['\"].*(?:mentioned|said)\s+(?:less than|under|fewer than)\s+(\d+)", "less_than"),
        ]

        keyword = None
        target_count = 0
        comparison = "more_than"

        for pattern, comp_type in patterns:
            match = re.search(pattern, q_lower)
            if match:
                keyword = match.group(1)
                if match.lastindex is not None and match.lastindex >= 2:
                    try:
                        target_count = int(match.group(2))
                    except ValueError:
                        pass
                comparison = comp_type
                break

        # The known keywords only count when the question is about saying
        # something: "Will the Fed cut rates?" is not a mention market
        if not keyword and re.search(r"\b(?:say|says|said|mention|mentions|mentioned)\b", q_lower):
            for category, keywords in SPEECH_KEYWORDS.items():
                for kw in keywords:
                    if re.search(r"\b" + re.escape(kw) + r"\b", q_lower):
                        keyword = kw
                        break
                if keyword:
                    break

        if not keyword:
            return None

        number_match = re.search(r'\b(\d+)\s*(?:times|mentions|occurrences)', q_lower)
        if number_match and target_count == 0:
            target_count = int(number_match.group(1))

        speech_type = "unknown"
        if "fed" in q_lower or "powell" in q_lower or "fomc" in q_lower:
            speech_type = "fed"
        elif "biden" in q_lower or "state of the union" in q_lower:
            speech_type = "political"
        elif "earnings" in q_lower or "call" in q_lower:
            speech_type = "earnings_call"

        return MentionMarketMatch(
            market=market,
            keyword=keyword,
            target_count=target_count,
            comparison=comparison,
            speech_type=speech_type,
        )

    def _check_trigger(
        self, match: MentionMarketMatch, mention: MentionCount,
        speech_finished: bool = False
    ) -> Optional[tuple[str, float, str]]:
        """
        Decide YES/NO from the current count, or None if it's too early.

        Counts only go up, so crossing a threshold is final right away, while
        staying under one is only final once the speech is over.

        "At least N" ("more than N" is at least N+1): reaching N is YES at
        0.99, a finished speech below N is NO at 0.99, and within
        config.trigger_distance of N is YES with confidence growing as the gap
        closes (0.90 at one away). "Less than N": reaching N is NO at 0.99, a
        finished speech below N is YES at 0.99, nothing in between.
        """
        current = mention.count
        target = match.target_count if match.target_count > 0 else mention.target
        if target <= 0:
            return None

        if match.comparison in ("more_than", "at_least"):
            needed = target + 1 if match.comparison == "more_than" else target

            if current >= needed:
                trigger_info = f"[REACHED] count={current} >= needed={needed}"
                logger.info(f"[MentionCount] Target reached: {trigger_info}")
                return "YES", 0.99, trigger_info

            if speech_finished:
                trigger_info = f"[FINAL] count={current} < needed={needed}, speech over"
                logger.info(f"[MentionCount] Speech over, below target: {trigger_info}")
                return "NO", 0.99, trigger_info

            distance = needed - current
            if distance == 1:
                trigger_info = f"[ONE AWAY] count={current}, needed={needed}"
                logger.info(f"[MentionCount] One mention away: {trigger_info}")
                return "YES", 0.90, trigger_info

            if distance <= self.config.trigger_distance:
                # +0.05 for each mention closer than trigger_distance
                confidence = min(0.85 + 0.05 * (self.config.trigger_distance - distance), 0.99)
                return "YES", confidence, f"count={current}, needed={needed}, distance={distance}"

            return None

        if match.comparison == "less_than":
            if current >= target:
                return "NO", 0.99, f"[EXCEEDED] count={current} >= target={target}"
            if speech_finished:
                return "YES", 0.99, f"[FINAL] count={current} < target={target}, speech over"
            return None

        return None

    def update_mention_count(
        self,
        keyword: str,
        count: int,
        target: int = 0,
        speech_active: bool = True,
        speech_title: str = ""
    ) -> None:
        keyword_lower = keyword.lower()

        if keyword_lower not in self._mention_trackers:
            self._mention_trackers[keyword_lower] = MentionTracker(
                keyword=keyword_lower,
                current_count=count,
                target=target,
                speech_active=speech_active,
                speech_title=speech_title,
            )
        else:
            tracker = self._mention_trackers[keyword_lower]
            tracker.current_count = count
            tracker.last_updated = utc_now()
            tracker.speech_active = speech_active
            if target > 0:
                tracker.target = target
            if speech_title:
                tracker.speech_title = speech_title

    def get_tracker(self, keyword: str) -> Optional[MentionTracker]:
        return self._mention_trackers.get(keyword.lower())

    def is_speech_active(self, keyword: str) -> bool:
        tracker = self._mention_trackers.get(keyword.lower())
        return tracker.speech_active if tracker else False

    async def _fetch_live_mentions(
        self, match: MentionMarketMatch, video: VideoMatch
    ) -> Optional[tuple[MentionCount, bool]]:
        """
        Count the keyword in the video's transcript -> (best count across sources, speech finished).

        Uses the sources in config.speech_sources that can read the video URL.
        They are shared by every market on the same video and polled at most
        once per poll_interval_seconds. Returns None while no source has any
        text: an empty transcript is no data, not a count of zero. A source that
        can't tell whether the speech is over counts as not finished.
        """
        url = video.video_url
        sources = self._transcript_sources.get(url)
        if sources is None:
            sources = self._create_transcript_sources(url)
            self._transcript_sources[url] = sources

        now = utc_now()
        last_poll = self._last_transcript_poll.get(url)
        if last_poll is None or (now - last_poll).total_seconds() >= self.config.poll_interval_seconds:
            self._last_transcript_poll[url] = now
            for source in list(sources):
                if source.is_finished():
                    continue
                try:
                    await source.poll(url)
                except Exception as e:
                    logger.warning(
                        f"[MentionCount] {source.source_name} failed on {url}, dropping it: {e}"
                    )
                    sources.remove(source)
                    await self._stop_source(source)
                    continue
                if source.is_finished():
                    logger.info(
                        f"[MentionCount] {source.source_name} reports the speech is over: "
                        f"{video.video_title}"
                    )
                    await self._stop_source(source)

        best: Optional[MentionCount] = None
        for source in sources:
            if not source.transcript:
                continue
            mention = source.count_mentions(match.keyword, match.target_count, video.video_title)
            if best is None or mention.count > best.count:
                best = mention

        if best is None:
            return None
        return best, any(source.is_finished() for source in sources)

    def _create_transcript_sources(self, url: str) -> list[BaseTranscriptSource]:
        sources: list[BaseTranscriptSource] = []
        for name in self.config.speech_sources:
            source_cls = TRANSCRIPT_SOURCES.get(name)
            if source_cls is None:
                logger.warning(f"[MentionCount] Unknown speech source in config: {name}")
                continue
            source = source_cls()
            if source.can_read(url):
                sources.append(source)
            else:
                logger.debug(f"[MentionCount] {name} can't read {url}, skipped")

        if not sources:
            logger.warning(
                f"[MentionCount] None of {self.config.speech_sources} can read {url}"
            )
        return sources

    @staticmethod
    async def _stop_source(source: BaseTranscriptSource) -> None:
        try:
            await source.stop()
        except Exception as e:
            logger.debug(f"[MentionCount] Error stopping {source.source_name}: {e}")

    async def _find_and_validate_video(self, market: Market) -> Optional[VideoMatch]:
        """
        Search YouTube for the market's video and validate it.

        Only valid matches are cached, so a miss means a new search (and API
        quota) on the next call.
        """
        if market.id in self._market_video_cache:
            cached = self._market_video_cache[market.id]
            logger.debug(f"[MentionCount] Using cached video for market {market.id}")
            return cached

        try:
            video_match = await self._video_matcher.find_video(market.question)

            if video_match:
                # Second check of the video against the market question
                is_valid, reason = await self._video_matcher.validate_video_for_market(
                    video_match,
                    market.question
                )

                if is_valid:
                    logger.info(
                        f"[MentionCount] Found valid video for market {market.id}: "
                        f"{video_match.video_title} ({video_match.match_reason})"
                    )
                    self._market_video_cache[market.id] = video_match
                    return video_match
                else:
                    logger.warning(
                        f"[MentionCount] Video validation failed for market {market.id}: {reason}"
                    )
            else:
                logger.debug(f"[MentionCount] No video found for market {market.id}")

            # Misses aren't cached yet. Caching them would save searches, but
            # they'd need to expire so we can retry later.
            return None

        except Exception as e:
            logger.error(f"[MentionCount] Error finding video for market {market.id}: {e}")
            return None

    def get_video_for_market(self, market_id: str) -> Optional[VideoMatch]:
        return self._market_video_cache.get(market_id)

    def clear_video_cache(self, market_id: Optional[str] = None):
        """Drop the cached video for one market, or for all of them."""
        if market_id:
            self._market_video_cache.pop(market_id, None)
        else:
            self._market_video_cache.clear()

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Mention count position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        logger.info(f"Mention count position closed: {position.id}")

    async def close(self) -> None:
        """Close the Nitter and YouTube clients and any open transcript source."""
        await self._tweet_matcher.stop()
        await self._video_matcher.stop()
        for sources in self._transcript_sources.values():
            for source in sources:
                await self._stop_source(source)
        self._transcript_sources.clear()