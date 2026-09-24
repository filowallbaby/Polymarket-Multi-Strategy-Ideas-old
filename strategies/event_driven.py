"""
Event-driven strategy for elections, politics and legal markets.

One authoritative source that reports the outcome clearly is enough to enter at
market; there is no confidence threshold to clear. Positions are held until
resolution. If the market is one option of a multi-option question, the other
options are flagged for NO entries. News comes from DuckDuckGo scraping and from
Twitter via Nitter.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, SignalStrength, EventType
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import EventDrivenConfig, TwitterConfig
from connectors.data_sources.web_search import domain_matches


logger = logging.getLogger(__name__)

# Phrases that mean a FIXED_DATE event is over and has a final result
RESOLUTION_KEYWORDS = {
    MarketCategory.SPORTS: [
        "wins", "defeats", "beats", "loses", "victory", "defeated",
        "final score", "final result", "match result", "game over",
        "champion", "winner is", "won the game", "won the match"
    ],
    MarketCategory.ESPORTS: [
        "wins", "defeats", "beats", "victory", "champion",
        "series winner", "match winner", "tournament winner",
        "advances to", "eliminated", "knocked out"
    ],
    MarketCategory.ELECTIONS: [
        "elected", "wins election", "projected winner", "victory speech",
        "concedes", "election winner", "votes counted", "official results",
        "declared winner", "wins presidency", "wins race"
    ],
    MarketCategory.EARNINGS: [
        "reported", "announces earnings", "beat estimates", "missed estimates",
        "eps of", "revenue of", "quarterly results", "earnings report",
        "exceeded expectations", "fell short", "surprise"
    ],
}


# "Will Donald J. Trump win ..." -> "Donald J. Trump". The name has to be
# capitalised, the question word doesn't
_QUESTION_SUBJECT = re.compile(
    r"^\s*(?i:will|would|did|does|do|has|have|is|are|was|can|could|should)\s+"
    r"(?i:the\s+)?([A-Z][\w.'&-]*(?:\s+[A-Z][\w.'&-]*)*)"
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _question_subject(question: str) -> Optional[str]:
    """
    Name right after the question word, e.g. "Donald Trump" in "Will Donald
    Trump win the election?". None for questions like "Who will win ...?".
    """
    match = _QUESTION_SUBJECT.match(question)
    if not match:
        return None
    return re.sub(r"'s$", "", match.group(1))


@dataclass
class NewsSource:
    name: str
    headline: str
    outcome: str
    confidence: Decimal
    url: str = ""
    timestamp: datetime = field(default_factory=_utc_now)
    is_authoritative: bool = False
    is_final: bool = False  # text has one of the category's RESOLUTION_KEYWORDS


class EventDrivenStrategy(BaseStrategy):
    """
    Event-driven strategy for elections, politics and verdicts.

    One authoritative source that states the outcome unambiguously is enough; we
    don't wait for several sources to agree. Entries are market orders for speed.

    Mutual exclusivity: for a multi-option question such as "Who acquires TikTok:
    Oracle/Microsoft/AppLovin?", confirming Oracle means YES on Oracle and NO on
    Microsoft and AppLovin. Always validate the question structure before
    entering NO.
    """

    APPLICABLE_CATEGORIES = {
        MarketCategory.ELECTIONS,
        MarketCategory.POLITICS,
        MarketCategory.LEGAL,
    }

    AUTHORITATIVE_SOURCES = {
        # News agencies
        "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
        # Major newspapers
        "nytimes.com", "washingtonpost.com", "theguardian.com",
        "wsj.com", "ft.com", "economist.com",
        # US news networks
        "cnn.com", "foxnews.com", "nbcnews.com", "abcnews.go.com",
        # Political news
        "politico.com", "thehill.com", "axios.com",
        # Financial news
        "bloomberg.com",
        # Reference
        "wikipedia.org",
        # Government
        "gov", "congress.gov", "whitehouse.gov", "supremecourt.gov",
    }

    # Twitter accounts we treat as authoritative (lowercase usernames)
    AUTHORITATIVE_TWITTER = {
        # News agencies
        "reuters", "ap", "bbcbreaking", "afp",
        # Major newspapers
        "nytimes", "washingtonpost", "guardian", "wsj", "ft",
        # US news networks
        "cnn", "foxnews", "nbcnews", "abc",
        # Financial
        "bloomberg", "cnbc",
        # Government
        "potus", "whitehouse", "federalreserve",
    }

    def __init__(
        self,
        config: EventDrivenConfig,
        twitter_config: Optional[TwitterConfig] = None,
    ):
        super().__init__("EventDriven", StrategyType.EVENT_DRIVEN)
        self.config = config
        self._twitter_config = twitter_config

        self._triggered_markets: set[str] = set()  # already entered, never signal again
        self._news_cache: dict[str, list[NewsSource]] = {}
        self._last_check: dict[str, datetime] = {}  # last news fetch per market, for rate limiting

        # Clients are created on first use, not at startup
        self._web_search = None
        self._twitter_news = None  # TwitterNewsSource
        self._scrapers_initialized = False

    async def _init_scrapers(self) -> None:
        """Create the web search and Twitter clients on first call."""
        if self._scrapers_initialized:
            return

        try:
            from connectors.data_sources.web_search import WebSearchNewsSource

            self._web_search = WebSearchNewsSource(max_results=8, timeout=15.0)
            await self._web_search.start()
            logger.info("Event-driven web search initialized")

        except ImportError as e:
            logger.warning(f"Web search module not available: {e}")
        except Exception as e:
            logger.error(f"Failed to initialize web search: {e}")

        # Twitter goes through Nitter
        try:
            from connectors.data_sources.twitter import TwitterNewsSource

            self._twitter_news = TwitterNewsSource()
            await self._twitter_news.start(self._twitter_config)
            logger.info("Event-driven Twitter/Nitter initialized")

        except ImportError as e:
            logger.warning(f"Twitter module not available: {e}")
        except Exception as e:
            logger.error(f"Failed to initialize Twitter: {e}")

        self._scrapers_initialized = True

    def is_applicable(self, market: Market) -> bool:
        """Election, politics or legal market whose question mentions an event keyword."""
        if market.category not in self.APPLICABLE_CATEGORIES:
            return False

        keywords = [
            "election", "vote", "verdict", "ruling", "decision",
            "announce", "confirm", "win", "winner", "elected",
            "convicted", "acquitted", "guilty", "innocent",
            "approve", "reject", "pass", "fail"
        ]
        question_lower = market.question.lower()

        return any(kw in question_lower for kw in keywords)

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        """
        Look for a definitive report on the outcome and signal the matching side.

        Fires at most once per market.
        """
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        # Markets resolving far out (2026, 2028) are already put in SCHEDULED by
        # MarketClassifier, so only CONTINUOUS markets get here

        definitive_source = await self._search_for_definitive_news(market)

        if definitive_source is None:
            return None

        self._triggered_markets.add(market.id)

        outcome = definitive_source.outcome.upper()
        if outcome == "YES":
            side = OrderSide.BUY
            token_id = market.yes_token.token_id
            target_price = market.yes_price
        else:
            side = OrderSide.BUY
            token_id = market.no_token.token_id
            target_price = market.no_price

        signal_strength = SignalStrength.VERY_STRONG if definitive_source.is_authoritative else SignalStrength.STRONG

        logger.info(
            f"Event signal: {market.slug} -> {definitive_source.outcome} "
            f"(source={definitive_source.name}, confidence={definitive_source.confidence})"
        )

        # If this market is one option of a multi-option group, a YES here
        # names the winning option and the other options can get NO signals.
        # A NO only rules out this option and says nothing about the others.
        confirmed_value = _question_subject(market.question) if outcome == "YES" else None
        related_market_ids: list[str] = []
        enable_no_signals = False

        if context.related_markets:
            related_market_ids = [m.id for m in context.related_markets if m.id != market.id]
            if related_market_ids and confirmed_value:
                enable_no_signals = True
                logger.info(
                    f"Mutual exclusivity: {len(related_market_ids)} related markets found for {market.slug}"
                )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=side,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=definitive_source.confidence,
            signal_strength=signal_strength,
            reason=f"Definitive source: {definitive_source.name} - {definitive_source.headline}",
            data_sources=[definitive_source.name],
            source_agreement=1,
            requires_hedge=False,
            # Mutual exclusivity
            related_markets=related_market_ids,
            no_signals_for_related=enable_no_signals,
            confirmed_value=confirmed_value,
            outcome_is_final=definitive_source.is_final,
        )

    async def _search_for_definitive_news(self, market: Market) -> Optional[NewsSource]:
        """
        Find a definitive source for the market.

        Within news_check_interval_seconds of the last fetch only the cache is checked.
        """
        now = _utc_now()
        last = self._last_check.get(market.id)

        if last and (now - last).total_seconds() < self.config.news_check_interval_seconds:
            cached = self._news_cache.get(market.id, [])
            definitive = self._find_definitive_in_sources(cached)
            if definitive:
                return definitive
            return None

        self._last_check[market.id] = now

        news_sources = await self._fetch_news(market)
        self._news_cache[market.id] = news_sources

        if not news_sources:
            return None

        return self._find_definitive_in_sources(news_sources)

    def _find_definitive_in_sources(self, sources: list[NewsSource]) -> Optional[NewsSource]:
        """
        Pick the source to trust, or None.

        One authoritative outlet (AP, Reuters, BBC...) is enough on its own.
        Other sources count from 85% confidence, then from 70% if nothing
        better turned up, and need config.min_sources_required of them to agree
        on the outcome.
        """
        if not sources:
            return None

        for source in sources:
            if source.is_authoritative:
                logger.info(
                    f"Definitive source found: {source.name} (authoritative) - {source.headline[:100]}"
                )
                return source

        for threshold in (Decimal("0.85"), Decimal("0.70")):
            confident = [s for s in sources if s.confidence >= threshold]
            for outcome in {s.outcome for s in confident}:
                agreeing = sorted(
                    (s for s in confident if s.outcome == outcome),
                    key=lambda s: s.confidence,
                    reverse=True,
                )
                if len(agreeing) >= self.config.min_sources_required:
                    best = agreeing[0]
                    logger.info(
                        f"Definitive source found: {best.name} ({len(agreeing)} agreeing at >= {threshold}) "
                        f"- {best.headline[:100]}"
                    )
                    return best

        return None

    async def _fetch_news(self, market: Market) -> list[NewsSource]:
        """
        Search the web and Twitter for news on the market question.

        For FIXED_DATE markets a source only counts if it contains one of the
        category's resolution keywords.
        """
        sources: list[NewsSource] = []

        category_keywords = RESOLUTION_KEYWORDS.get(market.category, [])
        resolution_keywords: list[str] = []
        if market.event_type == EventType.FIXED_DATE:
            resolution_keywords = category_keywords
            if resolution_keywords:
                logger.debug(
                    f"FIXED_DATE market {market.slug}: searching with resolution keywords"
                )

        logger.debug(f"Searching news for market {market.slug}: {market.question}")

        await self._init_scrapers()

        if self._web_search:
            try:
                # resolution_keywords aren't part of the query, they filter the results below
                result = await self._web_search.search_definitive(
                    market.question,
                    min_confidence=self.config.min_confidence
                )

                if result and result.outcome:
                    added = 0
                    for src in result.sources:
                        if src.outcome != result.outcome:
                            continue
                        is_final = self._has_resolution_keyword(
                            src.title + " " + src.content_snippet, category_keywords
                        )
                        if resolution_keywords and not is_final:
                            continue
                        sources.append(NewsSource(
                            name=src.source,
                            headline=src.title,
                            outcome=src.outcome,
                            confidence=Decimal(str(src.confidence)),
                            url=src.url,
                            is_authoritative=domain_matches(src.source, self.AUTHORITATIVE_SOURCES),
                            is_final=is_final,
                        ))
                        added += 1

                    # No source reports a final result yet, Twitter may still have one
                    if resolution_keywords and not added:
                        logger.debug(
                            f"FIXED_DATE market {market.slug}: no sources with resolution keywords"
                        )

                    logger.info(
                        f"[EventDriven] Web search result for {market.slug}: "
                        f"{result.outcome} (confidence={result.confidence:.2f}, "
                        f"sources={len(sources)}/{result.total_sources})"
                    )

            except Exception as e:
                logger.error(f"Error fetching news via web search: {e}")

        # Twitter, via Nitter
        if self._twitter_news:
            try:
                keywords = self._extract_keywords(market.question)
                if keywords:
                    # Picks which account list to search
                    twitter_category = None
                    if market.category == MarketCategory.POLITICS:
                        twitter_category = "politics"
                    elif market.category == MarketCategory.ELECTIONS:
                        twitter_category = "politics"
                    elif market.category == MarketCategory.LEGAL:
                        twitter_category = "politics"

                    twitter_news = await self._twitter_news.search_news(
                        keywords=keywords,
                        category=twitter_category,
                        max_results=5,
                        hours_back=24,
                    )

                    for news_item in twitter_news:
                        tweet = news_item.tweet
                        is_auth = tweet.author_username.lower() in self.AUTHORITATIVE_TWITTER

                        outcome = self._determine_outcome_from_text(
                            tweet.text, market.question
                        )
                        if not outcome:
                            continue

                        is_final = self._has_resolution_keyword(tweet.text, category_keywords)
                        if resolution_keywords and not is_final:
                            continue

                        # Relevance scaled to 0.85, plus a bump for trusted and verified accounts
                        base_confidence = news_item.relevance_score * 0.85
                        if is_auth:
                            base_confidence += 0.10
                        if tweet.author_verified:
                            base_confidence += 0.05

                        sources.append(NewsSource(
                            name=f"twitter/@{tweet.author_username}",
                            headline=tweet.text[:200],
                            outcome=outcome,
                            confidence=Decimal(str(min(base_confidence, 0.99))),
                            url=f"https://twitter.com/{tweet.author_username}/status/{tweet.tweet_id}",
                            is_authoritative=is_auth or tweet.author_verified,
                            is_final=is_final,
                        ))

                    if twitter_news:
                        logger.info(
                            f"[EventDriven] Twitter search found {len(twitter_news)} tweets for {market.slug}"
                        )

            except Exception as e:
                logger.error(f"Error fetching news via Twitter: {e}")

        return sources

    def _has_resolution_keyword(self, text: str, keywords: list[str]) -> bool:
        text_lower = text.lower()
        return any(kw.lower() in text_lower for kw in keywords)

    def _determine_outcome_from_text(self, text: str, question: str) -> Optional[str]:
        """Guess whether the text confirms "YES" or "NO" for the question. None if unclear."""
        text_lower = text.lower()

        yes_patterns = [
            r"\bconfirmed\b", r"\bwins\b", r"\bwon\b", r"\bvictory\b",
            r"\bapproved\b", r"\bpassed\b", r"\belected\b", r"\byes\b",
            r"\bbreaking:.*\bwins\b", r"\bofficial:.*\bwins\b",
            r"\bdeclared winner\b", r"\bhas won\b",
        ]

        no_patterns = [
            r"\bdenied\b", r"\brejected\b", r"\bfailed\b", r"\bloses\b",
            r"\blost\b", r"\bdefeated\b", r"\bno\b(?! longer)",
            r"\bnot\s+\w+ed\b", r"\bwill not\b",
        ]

        yes_score = sum(1 for p in yes_patterns if re.search(p, text_lower))
        no_score = sum(1 for p in no_patterns if re.search(p, text_lower))

        # Need a clear majority and at least two matches
        if yes_score > no_score and yes_score >= 2:
            return "YES"
        if no_score > yes_score and no_score >= 2:
            return "NO"

        # Otherwise look for the question's subject followed by a win/lose verb
        # in the same sentence. "X defeated Y" is a win for X, "X defeated by Y"
        # a loss
        subject = _question_subject(question)
        if subject:
            # full name first, then the surname ("Donald Trump" -> "Trump")
            names = [subject.lower()]
            surname = subject.split()[-1].lower()
            if surname != names[0] and len(surname) > 3:
                names.append(surname)
            for name in names:
                name = rf"(?<!\w){re.escape(name)}(?!\w)"
                if re.search(rf"{name}[^.!?]{{0,60}}?\b(wins|won|elected|victory|defeats|defeated(?!\s+by))\b", text_lower):
                    return "YES"
                if re.search(rf"{name}[^.!?]{{0,60}}?\b(loses|lost|defeated\s+by|fails)\b", text_lower):
                    return "NO"

        return None

    def _extract_keywords(self, question: str) -> list[str]:
        """Up to 5 search keywords from the question, minus punctuation and stop words."""
        question = re.sub(r'[^\w\s]', '', question.lower())

        stop_words = {
            'will', 'the', 'be', 'is', 'are', 'was', 'were', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'a', 'an',
            'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
            'with', 'by', 'from', 'as', 'this', 'that', 'it', 'they',
            'their', 'there', 'what', 'which', 'who', 'whom', 'when',
            'where', 'why', 'how', 'yes', 'no', 'before', 'after',
        }

        words = question.split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]

        return keywords[:5]

    def update_news(self, market_id: str, sources: list[NewsSource]) -> None:
        """Overwrite the cached news for a market, e.g. from tests."""
        self._news_cache[market_id] = sources

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Event position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        market_id = position.market_id
        self._news_cache.pop(market_id, None)
        self._triggered_markets.discard(market_id)
        logger.info(f"Event position closed: {position.id}")

    async def close(self) -> None:
        if self._web_search:
            await self._web_search.stop()
        if self._twitter_news:
            await self._twitter_news.stop()
