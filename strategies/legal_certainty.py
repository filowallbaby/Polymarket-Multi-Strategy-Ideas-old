"""
Trades markets that resolve on a confirmed real-world event: court verdicts,
rulings, sentencing and case outcomes, plus acquisitions ("Who will acquire
TikTok?"), diplomatic meetings, US military strikes and IPOs.

One clear official source is enough to enter: a court source at 95%+ confidence
on its own, otherwise a news consensus at 90%+. On multi-option markets we buy
YES on the confirmed option and NO on the others, e.g. TikTok bought by Oracle
-> YES Oracle, NO Microsoft, NO AppLovin. The question structure is checked
before taking the NO side.

Court questions are checked against the legal sources enabled in config
(CourtListener, SCOTUS, Reuters Legal); the other event types use the
DuckDuckGo web search consensus. Each market is polled at most once per
poll_interval_seconds.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, NewsConsensus, SignalStrength, utc_now
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import LegalCertaintyConfig
from connectors.data_sources.legal import LegalAggregator
from connectors.data_sources.web_search import WebSearchNewsSource


logger = logging.getLogger(__name__)


OFFICIAL_LEGAL_SOURCES = {"court_listener", "supreme_court", "pacer"}
OFFICIAL_NEWS_SOURCES = {"reuters", "ap", "bbc", "wsj", "bloomberg", "ft"}

# Entry rule: a court source alone at 95%+, otherwise a news consensus at 90%+
COURT_MIN_CONFIDENCE = 0.95
NEWS_MIN_CONFIDENCE = 0.90

# Ends a subject captured at the end of a pattern: a date qualifier, the "?"
# or the end of the question
_SUBJECT_END = r"(?=\s+(?:by|before|after|in|on|at|during|until|this|next)\b|\?|$)"

# Election wording. Loose patterns like "will X call Y?" would otherwise pull
# election markets away from EventDriven
ELECTION_WORDS = re.compile(
    r"\b(?:elect\w*|primar(?:y|ies)|nominee|nomination|caucus\w*|ballots?|runoff|recount|popular vote|race)\b"
)

# Legal
VERDICT_PATTERNS = [
    r"will (.+?) be found guilty",
    r"will (.+?) be convicted",
    r"will (.+?) be acquitted",
    r"guilty or not guilty.+?(.+?)\?",
    r"will the jury (?:convict|acquit) (.+?)" + _SUBJECT_END,
]

RULING_PATTERNS = [
    r"will (?:the )?(?:supreme court|scotus) (?:uphold|overturn|affirm|reverse) (.+?)" + _SUBJECT_END,
    r"will (.+?) be (?:upheld|overturned|affirmed|reversed)",
    r"how will (?:the )?(?:supreme court|scotus) rule on (.+?)" + _SUBJECT_END,
    r"will (?:the )?court rule (?:in favor of|against) (.+?)" + _SUBJECT_END,
]

SENTENCING_PATTERNS = [
    r"will (.+?) (?:receive|get|be sentenced to) (?:more than|at least) (\d+)",
    r"how (?:long|many years) will (.+?) be sentenced",
    r"will (.+?) (?:face|receive) (?:jail|prison) time",
]

CASE_PATTERNS = [
    r"will (.+?) (?:win|lose|settle) (?:the |their )?(?:case|lawsuit|suit)",
    r"will (.+?) vs\.? (.+?) (?:be decided|result) in",
    r"outcome of (.+?) (?:case|trial|lawsuit)",
]

# The named "option" group is what sets this market apart from the other
# options of the same question (the acquirer, who is met, the target). It
# becomes the signal's confirmed_value.

# Acquisitions
ACQUISITION_PATTERNS = [
    r"who will (?:acquire|buy|purchase) (.+?)\?",
    r"will (?P<option>.+?) (?:acquire|buy|purchase) (.+?)\?",
    r"(?:acquisition|acquirer) of (.+?)\?",
    r"will (.+?) be (?:sold|acquired) (?:to|by) (?P<option>.+?)\?",
]

# Meetings and diplomatic calls
MEETING_PATTERNS = [
    r"will (.+?) meet (?:with )?(?P<option>.+?)\?",
    r"who will (.+?) meet (?:with )?first",
    r"will (.+?) (?:call|speak with|talk to) (?P<option>.+?)\?",
    r"first (?:meeting|call|conversation) (?:with|between) (.+?)" + _SUBJECT_END,
]

# Military strikes
MILITARY_PATTERNS = [
    r"will (?:the )?(?:us|united states|america) (?:strike|attack|bomb) (?P<option>.+?)\?",
    r"next (?:us |american )?(?:military )?(?:strike|attack|target)",
    r"will there be (?:a |an )?(?:us |american )?(?:strike|attack) on (?P<option>.+?)\?",
    r"military action (?:against|in) (?P<option>.+?)\?",
]

# IPOs and valuations
IPO_PATTERNS = [
    r"will (.+?) (?:go public|ipo|have an ipo)",
    r"(.+?) ipo (?:market cap|valuation) (?:above|over|more than) \$?(\d+)",
    r"will (.+?) (?:be valued|valued at) (?:above|over|more than) \$?(\d+)",
    r"when will (.+?) (?:go public|ipo)",
]


# Answers "will X be convicted?"
VERDICT_OUTCOMES = {
    "guilty": "YES",
    "convicted": "YES",
    "not guilty": "NO",
    "acquitted": "NO",
    "innocent": "NO",
}

# Answers "will the ruling be upheld?"
RULING_OUTCOMES = {
    "affirmed": "YES",
    "upheld": "YES",
    "reversed": "NO",
    "overturned": "NO",
    "remanded": "PARTIAL",
    "vacated": "NO",
}


@dataclass
class GeneralEventMatch:
    """A market question parsed into event type, case type and subject."""
    market: Market
    event_type: str  # legal, acquisition, meeting, military, ipo
    case_type: str   # verdict, ruling, sentencing, etc.
    subject: str
    expected_outcome_type: str
    options: list[str] = None  # listed options for mutual exclusivity, e.g. Oracle, Microsoft
    option: str = ""  # this market's own option as written in the question, "" if none

    def __post_init__(self):
        if self.options is None:
            self.options = []


# Old name, kept for backward compatibility
LegalMarketMatch = GeneralEventMatch


class LegalCertaintyStrategy(BaseStrategy):
    """
    Enters on confirmed legal, acquisition, meeting, military and IPO events.

    On multi-option markets it buys YES on the confirmed option and NO on the
    others, once the question structure has been validated.
    """

    APPLICABLE_CATEGORIES = {MarketCategory.LEGAL, MarketCategory.POLITICS, MarketCategory.FINANCE, MarketCategory.OTHER}

    def __init__(self, config: LegalCertaintyConfig):
        super().__init__("LegalCertainty", StrategyType.LEGAL_CERTAINTY)
        self.config = config

        self._legal_results: dict[str, NewsConsensus] = {}
        self._triggered_markets: set[str] = set()
        self._last_check: dict[str, datetime] = {}  # last source poll per market

        # Created on first use
        self._legal_aggregator: Optional[LegalAggregator] = None
        self._web_search: Optional[WebSearchNewsSource] = None

    def is_applicable(self, market: Market) -> bool:
        """
        Question parses as a legal, acquisition, meeting, military or IPO event.

        Non-legal questions with election wording are left to EventDriven.
        """
        if market.category not in self.APPLICABLE_CATEGORIES:
            return False

        match = self._parse_legal_market(market)
        if match.event_type == "other":
            return False
        if match.event_type != "legal" and ELECTION_WORDS.search(market.question.lower()):
            return False
        return True

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        # Only poll the sources once the market is close to resolving
        hours = market.time_to_expiry_hours
        if hours is not None and hours > self.config.max_hours_to_expiry:
            return None

        market_match = self._parse_legal_market(market)
        if not market_match:
            return None

        # extra_data overrides what the sources say
        legal_result = context.extra_data.get("legal_result")
        if not legal_result:
            legal_result = await self._get_result(market_match)

        if not legal_result:
            return None

        trigger_result = self._check_trigger(market_match, legal_result)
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

        # Anything that passed _check_trigger is confirmed, so always VERY_STRONG
        signal_strength = SignalStrength.VERY_STRONG

        self._triggered_markets.add(market.id)

        source_names = [s.get("name", "unknown") for s in legal_result.sources[:3]]
        logger.info(
            f"General event signal: {market.slug} -> {outcome} "
            f"(type={market_match.event_type}/{market_match.case_type}, {trigger_info}, sources={source_names})"
        )

        # Multi-option market: a YES here confirms this market's option, so the
        # related markets for the other options get NO. A NO confirms nothing.
        # The mutual exclusivity engine checks each related question before
        # any NO is placed.
        confirmed_value = (market_match.option or None) if outcome == "YES" else None
        related_market_ids: list[str] = []
        enable_no_signals = False

        if confirmed_value and context.related_markets:
            related_market_ids = [m.id for m in context.related_markets if m.id != market.id]
            if related_market_ids:
                enable_no_signals = True
                logger.info(
                    f"Mutual exclusivity: {len(related_market_ids)} related markets for {market.slug}"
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
            reason=f"Event certainty ({market_match.event_type}): {trigger_info}",
            data_sources=source_names,
            source_agreement=legal_result.supporting_sources,
            requires_hedge=False,
            related_markets=related_market_ids,
            no_signals_for_related=enable_no_signals,
            confirmed_value=confirmed_value,
            # a court decision is final; from the news only a YES (it happened) is
            outcome_is_final=market_match.event_type == "legal" or outcome == "YES",
        )

    async def _get_result(self, match: GeneralEventMatch) -> Optional[NewsConsensus]:
        """
        Latest result for the market: court sources for legal questions, web
        search consensus for everything else.

        Sources are polled at most once per poll_interval_seconds. In between,
        or when a poll finds nothing, the last known result is returned (last
        poll or update_legal_result()).
        """
        market_id = match.market.id
        now = utc_now()
        last = self._last_check.get(market_id)

        if last is None or (now - last).total_seconds() >= self.config.poll_interval_seconds:
            self._last_check[market_id] = now
            if match.event_type == "legal":
                fetched = await self._fetch_court_result(match)
            else:
                fetched = await self._fetch_news_result(match)
            if fetched:
                self._legal_results[market_id] = fetched

        return self._legal_results.get(market_id)

    async def _fetch_court_result(self, match: GeneralEventMatch) -> Optional[NewsConsensus]:
        query = match.subject.strip()
        if not query:
            return None

        if self._legal_aggregator is None:
            aggregator = LegalAggregator(sources=self.config.sources)
            aggregator.add_default_sources()
            await aggregator.start_all()
            self._legal_aggregator = aggregator

        try:
            return await self._legal_aggregator.check_consensus(query)
        except Exception as e:
            logger.error(f"Legal sources failed for {match.market.slug}: {e}")
            return None

    async def _fetch_news_result(self, match: GeneralEventMatch) -> Optional[NewsConsensus]:
        if self._web_search is None:
            self._web_search = WebSearchNewsSource()
            await self._web_search.start()

        try:
            result = await self._web_search.search_definitive(
                match.market.question, min_confidence=NEWS_MIN_CONFIDENCE
            )
        except Exception as e:
            logger.error(f"Web search failed for {match.market.slug}: {e}")
            return None

        if result is None or result.outcome is None:
            return None

        return NewsConsensus(
            outcome=result.outcome,
            confidence=result.confidence,
            supporting_sources=result.supporting_sources,
            total_sources=result.total_sources,
            sources=[
                {"name": src.source, "headline": src.title, "outcome": src.outcome}
                for src in result.sources if src.outcome == result.outcome
            ],
        )

    def _parse_legal_market(self, market: Market) -> Optional[GeneralEventMatch]:
        """
        Classify the question by trying each pattern group in order.

        The first hit wins. Never returns None: an unmatched question comes
        back as a generic "other" event.
        """
        q_lower = market.question.lower()

        for pattern in VERDICT_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1)
                outcome_type = "acquittal" if "acquit" in q_lower else "guilty"
                return GeneralEventMatch(
                    market=market,
                    event_type="legal",
                    case_type="verdict",
                    subject=subject,
                    expected_outcome_type=outcome_type,
                )

        for pattern in RULING_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1)
                if "uphold" in q_lower or "upheld" in q_lower or "affirm" in q_lower:
                    outcome_type = "affirm"
                elif "overturn" in q_lower or "reverse" in q_lower:
                    outcome_type = "reverse"
                else:
                    outcome_type = "ruling"
                return GeneralEventMatch(
                    market=market,
                    event_type="legal",
                    case_type="ruling",
                    subject=subject,
                    expected_outcome_type=outcome_type,
                )

        for pattern in SENTENCING_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1)
                return GeneralEventMatch(
                    market=market,
                    event_type="legal",
                    case_type="sentencing",
                    subject=subject,
                    expected_outcome_type="sentence",
                )

        for pattern in CASE_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1)
                # which side of the case the question asks about
                verb = re.search(r"\b(win|lose|settle)\b", match.group(0))
                return GeneralEventMatch(
                    market=market,
                    event_type="legal",
                    case_type="case_outcome",
                    subject=subject,
                    expected_outcome_type=verb.group(1) if verb else "win_lose",
                )

        for pattern in ACQUISITION_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1) if match.lastindex else ""
                options = self._extract_options_from_question(q_lower)
                return GeneralEventMatch(
                    market=market,
                    event_type="acquisition",
                    case_type="acquirer",
                    subject=subject,
                    expected_outcome_type="who",
                    options=options,
                    option=self._option_as_written(pattern, market.question),
                )

        for pattern in MEETING_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1) if match.lastindex else ""
                return GeneralEventMatch(
                    market=market,
                    event_type="meeting",
                    case_type="diplomatic",
                    subject=subject,
                    expected_outcome_type="yes_no",
                    option=self._option_as_written(pattern, market.question),
                )

        for pattern in MILITARY_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1) if match.lastindex else ""
                options = self._extract_options_from_question(q_lower)
                return GeneralEventMatch(
                    market=market,
                    event_type="military",
                    case_type="strike",
                    subject=subject,
                    expected_outcome_type="target",
                    options=options,
                    option=self._option_as_written(pattern, market.question),
                )

        for pattern in IPO_PATTERNS:
            match = re.search(pattern, q_lower)
            if match:
                subject = match.group(1) if match.lastindex else ""
                return GeneralEventMatch(
                    market=market,
                    event_type="ipo",
                    case_type="public_offering",
                    subject=subject,
                    expected_outcome_type="yes_no",
                )

        return GeneralEventMatch(
            market=market,
            event_type="other",
            case_type="other",
            subject="",
            expected_outcome_type="other",
        )

    def _option_as_written(self, pattern: str, question: str) -> str:
        """
        The pattern's "option" group with the question's own capitalisation,
        minus trailing dates ("Putin in 2025" -> "Putin"). "" if the pattern has none.
        """
        match = re.search(pattern, question, re.IGNORECASE)
        if not match or not match.groupdict().get("option"):
            return ""
        option = re.split(
            r"\s+(?:by|before|after|in|on|at|during|until|this|next|first|again)\b",
            match.group("option"), maxsplit=1, flags=re.IGNORECASE,
        )[0]
        return re.sub(r"^the\s+", "", option.strip(), flags=re.IGNORECASE)

    def _extract_options_from_question(self, question: str) -> list[str]:
        """Extract options from questions like 'Who: Oracle, Microsoft, or AppLovin?'"""
        options = []

        # Pattern: "X, Y, or Z"
        match = re.search(r'([A-Za-z]+(?:\s+[A-Za-z]+)*),?\s+([A-Za-z]+(?:\s+[A-Za-z]+)*),?\s+or\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)', question)
        if match:
            options = [match.group(1).strip(), match.group(2).strip(), match.group(3).strip()]
            return options

        # Pattern: "X or Y"
        match = re.search(r'([A-Za-z]+(?:\s+[A-Za-z]+)*)\s+or\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)', question)
        if match:
            options = [match.group(1).strip(), match.group(2).strip()]
            return options

        return options

    def _check_trigger(
        self, match: LegalMarketMatch, result: NewsConsensus
    ) -> Optional[tuple[str, float, str]]:

        # The court source has to back the consensus outcome, not just be listed
        has_official_source = any(
            s.get("name", "").lower() in OFFICIAL_LEGAL_SOURCES
            and s.get("outcome", result.outcome) == result.outcome
            for s in result.sources
        )

        if has_official_source and result.confidence >= COURT_MIN_CONFIDENCE:
            outcome = self._map_result_to_outcome(match, result)
            if outcome:
                trigger_info = f"Official source: {result.outcome}"
                return outcome, 0.99, trigger_info

        if result.confidence >= NEWS_MIN_CONFIDENCE:
            outcome = self._map_result_to_outcome(match, result)
            if outcome:
                trigger_info = f"{result.supporting_sources} sources confirm: {result.outcome}"
                confidence = min(result.confidence, 0.97)
                return outcome, confidence, trigger_info

        return None

    def _map_result_to_outcome(
        self, match: LegalMarketMatch, result: NewsConsensus
    ) -> Optional[str]:
        """
        Turn the result's outcome label into YES/NO for this market's question.

        Anything that can't be mapped with certainty gives None, i.e. no trade.
        """
        outcome_text = result.outcome.lower().replace("_", " ").strip()

        # Plain YES/NO (news consensus or an extra_data override) already
        # answers the question
        if outcome_text in ("yes", "true"):
            return "YES"
        if outcome_text in ("no", "false"):
            return "NO"

        if match.case_type == "verdict":
            convicted = VERDICT_OUTCOMES.get(outcome_text)
            if convicted is None:
                if "not guilty" in outcome_text or "acquit" in outcome_text:
                    convicted = "NO"
                elif "guilty" in outcome_text or "convict" in outcome_text:
                    convicted = "YES"
            if convicted is None:
                return None
            if match.expected_outcome_type == "acquittal":
                return "NO" if convicted == "YES" else "YES"
            return convicted

        if match.case_type == "ruling":
            upheld = RULING_OUTCOMES.get(outcome_text)
            if upheld is None:
                if "affirm" in outcome_text or "upheld" in outcome_text:
                    upheld = "YES"
                elif "reverse" in outcome_text or "overturn" in outcome_text:
                    upheld = "NO"
            if upheld not in ("YES", "NO"):
                return None
            if match.expected_outcome_type == "affirm":
                return upheld
            if match.expected_outcome_type == "reverse":
                return "NO" if upheld == "YES" else "YES"
            # "how will the court rule on X": no side to map to
            return None

        if match.case_type == "case_outcome":
            won = re.search(r"\b(?:win|wins|won|in favor)\b", outcome_text)
            lost = re.search(r"\b(?:lose|loses|lost|against)\b", outcome_text)
            settled = "settle" in outcome_text
            # A settlement is neither a win nor a loss
            if match.expected_outcome_type == "win":
                if won:
                    return "YES"
                if lost or settled:
                    return "NO"
            elif match.expected_outcome_type == "lose":
                if lost:
                    return "YES"
                if won or settled:
                    return "NO"
            elif match.expected_outcome_type == "settle":
                if settled:
                    return "YES"
                if won or lost:
                    return "NO"
            return None

        # Sentencing needs the actual term, and court labels mean nothing for
        # acquisitions, meetings and the like
        return None

    def update_legal_result(self, market_id: str, result: NewsConsensus) -> None:
        self._legal_results[market_id] = result

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Legal certainty position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        self._legal_results.pop(position.market_id, None)
        self._last_check.pop(position.market_id, None)
        logger.info(f"Legal certainty position closed: {position.id}")

    async def close(self) -> None:
        if self._legal_aggregator:
            await self._legal_aggregator.stop_all()
        if self._web_search:
            await self._web_search.stop()
