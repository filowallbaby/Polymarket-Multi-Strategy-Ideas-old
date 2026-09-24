"""
Racing strategy for quarterly earnings (beat/miss) markets.

We look for the 8-K filing on SEC EDGAR RSS (~10-30s delay) and fall back to
Google News (~30-60s); both are free. Yahoo Finance lags 15-60 minutes, far too
slow to race on, and is off by default. As soon as a source settles the question
(EPS vs consensus or vs the market's own number, or beat/miss wording when
there are no numbers) we enter, with no confidence threshold.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from datetime import timedelta, timezone
from decimal import Decimal
from typing import AsyncIterator, Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, EarningsData, SignalStrength, utc_now
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import EarningsCalendarConfig


logger = logging.getLogger(__name__)


TICK_SIZE = Decimal("0.01")
MAX_PRICE = Decimal("0.99")

# Results older than this are from a previous report
MAX_RESULT_AGE = timedelta(days=2)

# Run on the question as written: tickers are matched in capitals only, the
# words around them in any case. Single letters are skipped ("U.S.", "S&P"),
# companies with one-letter tickers are found by name
TICKER_PATTERNS = [
    r"\b([A-Z]{2,5})\b(?=.*(?i:earnings|eps|revenue|report))",
    r"(?i:will|did)\s+([A-Z]{2,5})\s+(?i:beat|miss|report)",
    r"\b([A-Z]{2,5})(?:'s)?\s+(?i:Q[1-4]|quarterly|annual)\s+(?i:earnings|results)",
]

# Capitalised words that turn up in earnings questions but aren't tickers
NOT_TICKERS = {
    "EPS", "GAAP", "CEO", "CFO", "AI", "IPO", "ETF", "GDP", "CPI", "SEC", "FED",
    "NYSE", "US", "USA", "USD", "UK", "EU", "YOY", "ET", "PT",
}

EARNINGS_WORDS = re.compile(r"\b(?:earnings|eps|revenues?|quarterly results)\b")

# Questions that mention earnings but aren't settled by the numbers: what gets
# said on the call, or where the stock trades afterwards
NOT_EARNINGS_WORDS = re.compile(
    r"\b(?:say|says|said|mention|mentions|mentioned|stock|shares|price|market cap|close|closes)\b"
    r"|earnings call"
)

# A number the question sets as the bar: "$1.50", "above 90 billion", "at least 2.10"
THRESHOLD_PATTERN = re.compile(
    r"(?:\$|\b(?:above|over|below|under|exceeds?|than|least)\s+\$?)"
    r"(\d+(?:\.\d+)?)\s*(billion|million|b|m)?\b"
)

COMPANY_TO_TICKER = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "netflix": "NFLX",
    "disney": "DIS",
    "intel": "INTC",
    "amd": "AMD",
    "walmart": "WMT",
    "jpmorgan": "JPM",
    "goldman sachs": "GS",
    "bank of america": "BAC",
    "salesforce": "CRM",
    "oracle": "ORCL",
    "cisco": "CSCO",
    "paypal": "PYPL",
    "adobe": "ADBE",
    "qualcomm": "QCOM",
    "broadcom": "AVGO",
    "costco": "COST",
    "home depot": "HD",
    "target": "TGT",
    "starbucks": "SBUX",
    "nike": "NKE",
    "coca-cola": "KO",
    "pepsi": "PEP",
    "pepsico": "PEP",
    "johnson & johnson": "JNJ",
    "pfizer": "PFE",
    "merck": "MRK",
    "unitedhealth": "UNH",
    "visa": "V",
    "mastercard": "MA",
    "american express": "AXP",
    "chevron": "CVX",
    "exxon": "XOM",
    "exxonmobil": "XOM",
}


@dataclass
class EarningsMarketMatch:
    market: Market
    ticker: str
    expected_outcome: str
    threshold_type: str
    threshold_value: Optional[Decimal]


class EarningsCalendarStrategy(BaseStrategy):
    """
    Earnings racing on SEC EDGAR (primary) and Google News (backup).

    There is no confidence threshold: a clear result from a reliable source is
    enough to enter.
    """

    APPLICABLE_CATEGORIES = {MarketCategory.EARNINGS, MarketCategory.FINANCE, MarketCategory.OTHER}

    def __init__(self, config: EarningsCalendarConfig):
        super().__init__("EarningsCalendar", StrategyType.EARNINGS_CALENDAR)
        self.config = config

        self._monitored_markets: dict[str, EarningsMarketMatch] = {}
        # ticker -> source name -> latest result from that source
        self._earnings_data: dict[str, dict[str, EarningsData]] = {}
        self._triggered_markets: set[str] = set()

        # Data sources, created on first use
        self._sec_source = None  # SECEdgarSource
        self._google_news_source = None  # GoogleNewsEarningsSource
        self._yahoo_source = None  # YahooFinanceSource
        self._sources_initialized = False
        self._sec_tickers: set[str] = set()  # already passed to start_monitoring()

        self._use_sec_edgar = config.use_sec_edgar  # default True, primary source
        self._use_google_news = config.use_google_news  # default True, backup
        self._use_yahoo_finance = config.use_yahoo_finance  # default False, too slow
        self._entry_type = config.entry_type.upper()  # default "MARKET"

        logger.info(
            f"Earnings strategy initialized: SEC_EDGAR={self._use_sec_edgar}, "
            f"Google_News={self._use_google_news}, Yahoo={self._use_yahoo_finance}, "
            f"entry_type={self._entry_type}"
        )

    async def _init_sources(self) -> None:
        """Start the earnings sources on first call."""
        if self._sources_initialized:
            return

        # SEC EDGAR RSS is the primary source
        if self._use_sec_edgar:
            try:
                from connectors.data_sources.sec_edgar import SECEdgarSource
                self._sec_source = SECEdgarSource()
                logger.info("SEC EDGAR source initialized (PRIMARY)")
            except ImportError as e:
                logger.warning(f"Could not import the SEC EDGAR source: {e}")
            except Exception as e:
                logger.error(f"Failed to initialize SEC EDGAR: {e}")

        # Google News as backup
        if self._use_google_news:
            try:
                from connectors.data_sources.earnings import GoogleNewsEarningsSource
                self._google_news_source = GoogleNewsEarningsSource()
                logger.info("Google News source initialized (BACKUP)")
            except ImportError as e:
                logger.warning(f"Could not import the Google News source: {e}")
            except Exception as e:
                logger.error(f"Failed to initialize Google News: {e}")

        if self._use_yahoo_finance:
            try:
                from connectors.data_sources.earnings import YahooFinanceSource
                self._yahoo_source = YahooFinanceSource()
                logger.info("Yahoo Finance source initialized (SLOW)")
            except ImportError as e:
                logger.warning(f"Could not import the Yahoo Finance source: {e}")
            except Exception as e:
                logger.error(f"Failed to initialize Yahoo Finance: {e}")

        self._sources_initialized = True

    def is_applicable(self, market: Market) -> bool:
        ticker = self._extract_ticker(market.question)
        if not ticker:
            return False

        if not self._is_earnings_market(market.question):
            return False

        return True

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        market_match = self._parse_market_question(market)
        if not market_match:
            return None
        ticker = market_match.ticker

        await self._init_sources()

        # Take the first result that settles this market. One that can't
        # (SEC EPS with no consensus on a beat/miss question, say) shouldn't
        # stop us from asking the next source
        earnings = None
        outcome = None
        async for candidate in self._fetch_earnings_data(ticker, context):
            outcome = self._determine_outcome(market_match, candidate)
            if outcome is not None:
                earnings = candidate
                break
        if earnings is None:
            return None

        # No confidence threshold when racing: a clear result from a reliable
        # source is enough to enter
        confidence = self._calculate_confidence(earnings, market_match)

        side = OrderSide.BUY
        if outcome == "YES":
            token_id = market.yes_token.token_id
        else:
            token_id = market.no_token.token_id
        target_price = self._entry_price(market, outcome)

        signal_strength = SignalStrength.VERY_STRONG

        self._triggered_markets.add(market.id)

        surprise_str = f"{earnings.surprise_pct:.1f}%" if earnings.surprise_pct else "N/A"
        logger.info(
            f"[EARNINGS RACING] {market.slug} -> {outcome} @ {target_price} "
            f"(ticker={ticker}, EPS={earnings.eps_actual}, beat_miss={earnings.beat_miss}, "
            f"surprise={surprise_str}, source={earnings.source})"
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
            reason=(
                f"[RACING] {ticker} EPS={earnings.eps_actual} beat_miss={earnings.beat_miss} "
                f"(surprise: {surprise_str}) via {earnings.source}"
            ),
            data_sources=[earnings.source],
            source_agreement=1,
            requires_hedge=False,
        )

    async def _fetch_earnings_data(
        self, ticker: str, context: StrategyContext
    ) -> AsyncIterator[EarningsData]:
        """
        Yield recent results for the ticker, best first: the context, results
        we already have, then SEC EDGAR RSS (~10-30s), Google News (~30-60s)
        and Yahoo Finance (15-60 min), each only if enabled in the config.

        A source that already gave us a result isn't asked again.
        """
        earnings = context.extra_data.get("earnings_data")
        if earnings and earnings.symbol == ticker and self._is_recent(earnings):
            yield earnings

        known = self._earnings_data.setdefault(ticker, {})
        for name, earnings in list(known.items()):
            if self._is_recent(earnings):
                yield earnings
            else:
                del known[name]

        if self._use_sec_edgar and self._sec_source and ticker not in self._sec_tickers:
            self._sec_tickers.add(ticker)
            await self._sec_source.start_monitoring([ticker])

        sources = [
            (self._use_sec_edgar, self._sec_source),
            (self._use_google_news, self._google_news_source),
            (self._use_yahoo_finance, self._yahoo_source),
        ]
        for enabled, source in sources:
            if not enabled or source is None or source.source_name in known:
                continue
            try:
                result = await source.get_earnings_result(ticker)
            except Exception as e:
                logger.error(f"Error fetching earnings from {source.source_name}: {e}")
                continue
            if result is None or not result.has_result or not self._is_recent(result):
                continue

            logger.info(
                f"[{source.source_name}] Found earnings for {ticker}: "
                f"EPS={result.eps_actual}, beat_miss={result.beat_miss}"
            )
            known[source.source_name] = result
            yield result

    @staticmethod
    def _is_recent(earnings: EarningsData) -> bool:
        report_date = earnings.report_date
        # Calendar sources give naive dates, those are UTC
        if report_date.tzinfo is None:
            report_date = report_date.replace(tzinfo=timezone.utc)
        return utc_now() - report_date <= MAX_RESULT_AGE

    def _extract_ticker(self, question: str) -> Optional[str]:
        for pattern in TICKER_PATTERNS:
            for match in re.finditer(pattern, question):
                ticker = match.group(1)
                if ticker not in NOT_TICKERS:
                    return ticker

        # Whole words only: "intel" is in "intelligence", "meta" in "metals"
        q_lower = question.lower()
        for company, ticker in COMPANY_TO_TICKER.items():
            if re.search(rf"\b{re.escape(company)}\b", q_lower):
                return ticker

        return None

    def _is_earnings_market(self, question: str) -> bool:
        q_lower = question.lower()
        if NOT_EARNINGS_WORDS.search(q_lower):
            return False
        return bool(EARNINGS_WORDS.search(q_lower))

    def _parse_market_question(self, market: Market) -> Optional[EarningsMarketMatch]:
        ticker = self._extract_ticker(market.question)
        if not ticker:
            return None

        q_lower = market.question.lower()

        if "beat" in q_lower:
            expected_outcome = "beat"
        elif "miss" in q_lower:
            expected_outcome = "miss"
        elif "exceed" in q_lower or "above" in q_lower:
            expected_outcome = "above"
        elif "below" in q_lower or "under" in q_lower:
            expected_outcome = "below"
        else:
            expected_outcome = "beat"

        threshold_type = "eps"
        threshold_value = None

        if "revenue" in q_lower:
            threshold_type = "revenue"

        # Only numbers written as a bar count, so "Q3" or "2025" aren't thresholds
        number_match = THRESHOLD_PATTERN.search(q_lower)
        if number_match:
            threshold_value = Decimal(number_match.group(1))
            unit = number_match.group(2)
            if unit in ["billion", "b"]:
                threshold_value *= 1_000_000_000
            elif unit in ["million", "m"]:
                threshold_value *= 1_000_000

        pct_match = re.search(r'(\d+(?:\.\d+)?)\s*%', q_lower)
        if pct_match:
            threshold_value = Decimal(pct_match.group(1))
            threshold_type = "surprise_pct"

        return EarningsMarketMatch(
            market=market,
            ticker=ticker,
            expected_outcome=expected_outcome,
            threshold_type=threshold_type,
            threshold_value=threshold_value,
        )

    def _determine_outcome(
        self, match: EarningsMarketMatch, earnings: EarningsData
    ) -> Optional[str]:
        """
        "YES" or "NO" for the market, or None if this result can't settle it.

        A number in the question is the bar and EPS, revenue or surprise % is
        compared against it; beat/miss wording is about consensus, so it doesn't
        count there. Without a number we compare EPS actual vs expected when we
        have both, else use the source's beat/miss. Revenue questions need
        revenue figures, since headline verdicts are about EPS.
        """
        wants_beat = match.expected_outcome in ["beat", "above", "exceed"]

        if match.threshold_value is not None:
            if match.threshold_type == "surprise_pct":
                actual = earnings.surprise_pct
                threshold = match.threshold_value if wants_beat else -match.threshold_value
            elif match.threshold_type == "revenue":
                actual = earnings.revenue_actual
                threshold = match.threshold_value
            else:
                actual = earnings.eps_actual
                threshold = match.threshold_value

            # Exactly on the line depends on the market's rules ("above" vs
            # "at least"), not worth guessing
            if actual is None or actual == threshold:
                return None
            condition_met = actual > threshold if wants_beat else actual < threshold
            return "YES" if condition_met else "NO"

        if match.threshold_type == "revenue":
            actual, expected = earnings.revenue_actual, earnings.revenue_expected
        else:
            actual, expected = earnings.eps_actual, earnings.eps_expected

        if actual is not None and expected is not None:
            if actual > expected:
                result = "beat"
            elif actual < expected:
                result = "miss"
            else:
                result = "inline"
        elif match.threshold_type == "eps" and earnings.beat_miss:
            result = earnings.beat_miss
        else:
            return None

        # "inline" is neither a beat nor a miss, so NO either way
        return "YES" if result == ("beat" if wants_beat else "miss") else "NO"

    def _entry_price(self, market: Market, outcome: str) -> Decimal:
        """
        Limit price for the order on the token we buy.

        MARKET crosses the spread to get filled now: the best ask, or the last
        price plus a tick when there's no book. LIMIT sits at the last price.
        """
        price = market.yes_price if outcome == "YES" else market.no_price
        if self._entry_type != "MARKET":
            return price

        best_ask = None
        book = market.order_book
        if book is not None:
            # The book is the YES token's, so the NO ask mirrors the YES bid
            if outcome == "YES":
                best_ask = book.best_ask
            elif book.best_bid is not None:
                best_ask = Decimal("1") - book.best_bid

        if best_ask is None:
            best_ask = price + TICK_SIZE

        return min(best_ask, MAX_PRICE)

    def _calculate_confidence(
        self, earnings: EarningsData, match: EarningsMarketMatch
    ) -> float:
        base_confidence = 0.90

        if earnings.surprise_pct is not None:
            surprise_abs = abs(float(earnings.surprise_pct))
            if surprise_abs > 10:
                base_confidence += 0.05
            elif surprise_abs > 5:
                base_confidence += 0.03
            elif surprise_abs < 1:
                base_confidence -= 0.05

        if match.threshold_value is not None:
            if match.threshold_type == "surprise_pct" and earnings.surprise_pct is not None:
                margin = abs(float(earnings.surprise_pct) - float(match.threshold_value))
                if margin > 5:
                    base_confidence += 0.03
                elif margin < 1:
                    base_confidence -= 0.10

        return min(max(base_confidence, 0.5), 0.99)

    def update_earnings(self, ticker: str, data: EarningsData) -> None:
        self._earnings_data.setdefault(ticker, {})[data.source] = data

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Earnings position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        logger.info(f"Earnings position closed: {position.id}")