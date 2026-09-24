"""
Async client for the Polymarket Gamma API, used for market discovery.

Parses raw markets into Market objects, guesses a category from keywords and
pulls the asset and strike out of crypto price questions for the fair value
strategy. Timeouts are 10s connect / 30s total. Only get_markets retries
(transient network errors, exponential backoff); the other calls log and return
None or [] on the first failure.
"""
from __future__ import annotations
import json
import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional
import re

import asyncio
import httpx

from models.domain import (
    Market, Token, MarketCategory, MarketStatus
)


# Retry configuration for transient network errors
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # seconds


logger = logging.getLogger(__name__)


# Checked in this order, first match wins. Esports and earnings go before
# sports and finance because their questions often mention those words too.
CATEGORY_KEYWORDS = {
    MarketCategory.CRYPTO: ["bitcoin", "btc", "ethereum", "eth", "crypto", "cryptocurrency", "solana", "sol", "xrp", "cardano"],
    MarketCategory.EARNINGS: [
        "earnings", "eps", "quarterly results", "quarterly report", "beat estimate", "miss estimate",
        "analyst estimate", "revenue estimate", "revenue guidance",
    ],
    MarketCategory.FINANCE: ["stock", "nasdaq", "s&p", "fed", "interest rate", "gdp", "inflation", "treasury"],
    MarketCategory.POLITICS: ["president", "congress", "senate", "governor", "mayor", "parliament", "minister"],
    MarketCategory.ELECTIONS: ["election", "vote", "ballot", "primary", "nominee", "electoral"],
    MarketCategory.ESPORTS: [
        "esports", "e-sports", "league of legends", "lck", "lpl", "lec", "lcs", "worlds", "msi",
        "mid-season invitational", "valorant", "cs2", "csgo", "counter-strike", "dota",
    ],
    MarketCategory.SPORTS: ["nfl", "nba", "mlb", "soccer", "football", "basketball", "tennis", "championship"],
    MarketCategory.LEGAL: ["court", "supreme", "verdict", "trial", "lawsuit", "judge", "ruling"],
    MarketCategory.ENTERTAINMENT: ["oscar", "grammy", "emmy", "movie", "album", "netflix", "spotify"],
    MarketCategory.SCIENCE: ["nasa", "spacex", "climate", "fda", "vaccine", "study"],
}

# Matched against the original text with case intact. Esports markets write the
# game as "LoL"; lowercase "lol" in a question is usually slang (tweet count markets)
CASE_SENSITIVE_KEYWORDS = {
    MarketCategory.ESPORTS: ["LoL"],
}


def _keyword_regex(keywords: list[str]) -> re.Pattern:
    """
    Compile a keyword list into one whole-word regex.

    A trailing plural "s" is allowed and phrases match across any whitespace.
    A digit right after a keyword is fine too, so "S&P500" still counts.
    """
    alternatives = [r"\s+".join(re.escape(word) for word in kw.split()) for kw in keywords]
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(alternatives) + r")s?(?![A-Za-z])")


_CATEGORY_PATTERNS = {category: _keyword_regex(kws) for category, kws in CATEGORY_KEYWORDS.items()}
_CASE_SENSITIVE_PATTERNS = {category: _keyword_regex(kws) for category, kws in CASE_SENSITIVE_KEYWORDS.items()}


# "$100,000", "100k", "$1.5m": group 1 is the number, group 2 an optional multiplier
_PRICE = r"\$?(\d[\d,]*(?:\.\d+)?)([kmb])?\b"
_PRICE_MULTIPLIERS = {"k": Decimal("1000"), "m": Decimal("1000000"), "b": Decimal("1000000000")}

CRYPTO_PATTERNS = [
    (r"\b(?:bitcoin|btc)\s+(?:above|below|over|under|reach|hit)\s+" + _PRICE, "BTCUSDT"),
    (r"\b(?:ethereum|eth)\s+(?:above|below|over|under|reach|hit)\s+" + _PRICE, "ETHUSDT"),
    (r"\b(?:solana|sol)\s+(?:above|below|over|under|reach|hit)\s+" + _PRICE, "SOLUSDT"),
    (r"\bxrp\s+(?:above|below|over|under|reach|hit)\s+" + _PRICE, "XRPUSDT"),
]


def _create_http_client(
    timeout: float = 30.0,
    connect_timeout: float = 10.0,
    follow_redirects: bool = True
) -> httpx.AsyncClient:
    """
    Build an httpx client with explicit timeouts and connection limits.

    httpx defaults differ from requests: a 5s timeout and no redirect
    following, so both are set explicitly here.
    """
    timeout_config = httpx.Timeout(
        timeout,
        connect=connect_timeout,
    )

    limits = httpx.Limits(
        max_keepalive_connections=5,
        max_connections=10,
        keepalive_expiry=30.0,
    )

    return httpx.AsyncClient(
        timeout=timeout_config,
        follow_redirects=follow_redirects,
        limits=limits,
    )


class GammaClient:
    """Read-only client for Gamma markets and events."""

    def __init__(
        self,
        base_url: str = "https://gamma-api.polymarket.com",
        timeout: float = 30.0,
        connect_timeout: float = 10.0
    ):
        self.base_url = base_url
        self._timeout = timeout
        self._connect_timeout = connect_timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> GammaClient:
        self._client = _create_http_client(
            timeout=self._timeout,
            connect_timeout=self._connect_timeout,
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        """HTTP client, created on first use if not opened via `async with`."""
        if not self._client:
            self._client = _create_http_client(
                timeout=self._timeout,
                connect_timeout=self._connect_timeout,
            )
        return self._client

    async def get_markets(
        self,
        active: bool = True,
        limit: int = 100,
        offset: int = 0,
        order: str = "volume24hr",
        ascending: bool = False,
    ) -> list[Market]:
        """
        Fetch one page of markets, sorted by 24h volume by default.

        Timeouts and network errors are retried with backoff; HTTP errors are
        not. Returns an empty list on failure.
        """
        params = {
            "limit": limit,
            "offset": offset,
            "order": order,
            "ascending": str(ascending).lower(),
        }
        
        if active:
            params["active"] = "true"
            params["closed"] = "false"
        
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                response = await self.client.get(
                    f"{self.base_url}/markets",
                    params=params
                )
                response.raise_for_status()
                data = response.json()

                markets = []
                for item in data:
                    market = self._parse_market(item)
                    if market:
                        markets.append(market)

                return markets

            except httpx.TimeoutException as e:
                last_error = e
                logger.warning(f"Timeout fetching markets (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
            except httpx.HTTPStatusError as e:
                # Don't retry HTTP errors (4xx, 5xx) - they're not transient
                logger.error(f"HTTP error fetching markets: {e.response.status_code} - {e.response.text[:200]}")
                return []
            except httpx.RequestError as e:
                # Retry network errors (DNS, connection refused, etc.)
                last_error = e
                logger.warning(f"Request error fetching markets (attempt {attempt + 1}/{MAX_RETRIES}): {e}")

            # Exponential backoff before retry
            if attempt < MAX_RETRIES - 1:
                wait_time = RETRY_BACKOFF_BASE ** attempt
                logger.info(f"Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)

        logger.error(f"Failed to fetch markets after {MAX_RETRIES} attempts: {last_error}")
        return []

    async def get_market_by_id(self, market_id: str) -> Optional[Market]:
        try:
            response = await self.client.get(f"{self.base_url}/markets/{market_id}")
            response.raise_for_status()
            data = response.json()
            return self._parse_market(data)
        except httpx.TimeoutException as e:
            logger.error(f"Timeout fetching market {market_id}: {e}")
            return None
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching market {market_id}: {e.response.status_code}")
            return None
        except httpx.RequestError as e:
            logger.error(f"Request error fetching market {market_id}: {e}")
            return None

    async def get_market_by_condition_id(self, condition_id: str) -> Optional[Market]:
        """Look up a market by its on-chain condition ID."""
        try:
            response = await self.client.get(
                f"{self.base_url}/markets",
                params={"condition_id": condition_id}
            )
            response.raise_for_status()
            data = response.json()
            if data:
                return self._parse_market(data[0])
            return None
        except httpx.TimeoutException as e:
            logger.error(f"Timeout fetching market by condition {condition_id}: {e}")
            return None
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching market by condition {condition_id}: {e.response.status_code}")
            return None
        except httpx.RequestError as e:
            logger.error(f"Request error fetching market by condition {condition_id}: {e}")
            return None

    async def get_events(
        self,
        active: bool = True,
        limit: int = 50,
        offset: int = 0
    ) -> list[dict]:
        """Fetch events (groups of related markets) as raw, unparsed dicts."""
        params: dict[str, int | str] = {
            "limit": limit,
            "offset": offset,
        }

        if active:
            params["active"] = "true"
            params["closed"] = "false"
        
        try:
            response = await self.client.get(
                f"{self.base_url}/events",
                params=params
            )
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as e:
            logger.error(f"Timeout fetching events: {e}")
            return []
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching events: {e.response.status_code}")
            return []
        except httpx.RequestError as e:
            logger.error(f"Request error fetching events: {e}")
            return []

    async def search_markets(self, query: str, limit: int = 20) -> list[Market]:
        """Free-text search over active markets (e.g. "Bitcoin", "Trump")."""
        try:
            response = await self.client.get(
                f"{self.base_url}/markets",
                params={"_q": query, "limit": limit, "active": "true"}
            )
            response.raise_for_status()
            data = response.json()
            
            return [m for item in data if (m := self._parse_market(item))]
            
        except httpx.TimeoutException as e:
            logger.error(f"Timeout searching markets for '{query}': {e}")
            return []
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error searching markets for '{query}': {e.response.status_code}")
            return []
        except httpx.RequestError as e:
            logger.error(f"Request error searching markets for '{query}': {e}")
            return []

    def _parse_market(self, data: dict) -> Optional[Market]:
        """
        Turn a raw Gamma market into a Market.

        Returns None if required fields are missing, the market has no CLOB
        token IDs, or parsing fails.
        """
        try:
            market_id = data.get("id", "")
            condition_id = data.get("conditionId", "")
            question = data.get("question", "")
            slug = data.get("slug", "")
            
            if not all([market_id, condition_id, question]):
                return None

            # clobTokenIds, outcomes and outcomePrices can come back as JSON-encoded strings
            clob_token_ids_raw = data.get("clobTokenIds", [])
            if isinstance(clob_token_ids_raw, str):
                try:
                    clob_token_ids = json.loads(clob_token_ids_raw)
                except json.JSONDecodeError:
                    clob_token_ids = []
            else:
                clob_token_ids = clob_token_ids_raw or []

            outcomes_raw = data.get("outcomes", ["Yes", "No"])
            if isinstance(outcomes_raw, str):
                try:
                    outcomes = json.loads(outcomes_raw)
                except json.JSONDecodeError:
                    outcomes = ["Yes", "No"]
            else:
                outcomes = outcomes_raw or ["Yes", "No"]

            outcome_prices_raw = data.get("outcomePrices", ["0", "0"])
            if isinstance(outcome_prices_raw, str):
                try:
                    outcome_prices = json.loads(outcome_prices_raw)
                except json.JSONDecodeError:
                    outcome_prices = ["0", "0"]
            else:
                outcome_prices = outcome_prices_raw or ["0", "0"]

            # YES is always the first token, NO the second. Without both we can't trade it
            if not clob_token_ids or len(clob_token_ids) < 2:
                return None
            yes_token_id = clob_token_ids[0]
            no_token_id = clob_token_ids[1]

            if not yes_token_id or not no_token_id:
                return None

            # Prices can be empty strings or non-numeric
            yes_price = self._safe_decimal(outcome_prices[0]) if outcome_prices else Decimal("0")
            no_price = self._safe_decimal(outcome_prices[1]) if len(outcome_prices) > 1 else Decimal("0")

            yes_token = Token(token_id=yes_token_id, outcome=outcomes[0], price=yes_price)
            no_token = Token(token_id=no_token_id, outcome=outcomes[1] if len(outcomes) > 1 else "No", price=no_price)

            # Category drives which strategy the market is routed to
            raw_tags = data.get("tags") or []
            category = self._detect_category(question, raw_tags)
            tags = [t.get("label", "") if isinstance(t, dict) else str(t) for t in raw_tags]

            end_date = self._parse_date(data.get("endDate") or data.get("endDateIso"))

            # events[0].startDate is when the real-world event starts (game, speech...),
            # which is not the same as the market's endDate. Needed for SCHEDULED classification
            event_start_date = None
            event_end_date = None
            event_id = None
            events = data.get("events", [])
            if events and isinstance(events, list) and len(events) > 0:
                first_event = events[0]
                if isinstance(first_event, dict):
                    event_start_date = self._parse_date(first_event.get("startDate"))
                    event_end_date = self._parse_date(first_event.get("endDate"))
                    event_id = str(first_event["id"]) if first_event.get("id") else None

            volume_24h = self._safe_decimal(data.get("volume24hr"))
            liquidity = self._safe_decimal(data.get("liquidity"))

            active = data.get("active", True)
            closed = data.get("closed", False)
            status = MarketStatus.ACTIVE if active and not closed else MarketStatus.CLOSED

            # Options of one negative-risk event share negRiskMarketID, and
            # their orders need neg_risk set
            neg_risk = bool(data.get("negRisk", False))
            neg_risk_market_id = data.get("negRiskMarketID") or None

            crypto_asset, price_target = self._extract_crypto_target(question)
            
            return Market(
                id=market_id,
                condition_id=condition_id,
                question=question,
                slug=slug,
                yes_token=yes_token,
                no_token=no_token,
                category=category,
                tags=tags,
                end_date=end_date,
                volume_24h=volume_24h,
                liquidity=liquidity,
                status=status,
                neg_risk=neg_risk,
                crypto_asset=crypto_asset,
                price_target=price_target,
                event_start_date=event_start_date,
                event_end_date=event_end_date,
                event_id=event_id,
                neg_risk_market_id=neg_risk_market_id if neg_risk else None,
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse market: {e}")
            return None

    def _safe_decimal(self, value: str | None, default: Decimal = Decimal("0")) -> Decimal:
        """Parse a Decimal, falling back to `default` on None, empty or non-numeric input."""
        if not value or not str(value).strip():
            return default
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return default

    def _parse_date(self, value: object) -> Optional[datetime]:
        """
        Parse a Gamma ISO date into an aware UTC datetime, or None.

        Values come as "2025-12-31T12:00:00Z", with an offset, or as a bare
        "2025-12-31"; anything without an offset is taken to be UTC.
        """
        if not value or not isinstance(value, str):
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _detect_category(self, question: str, tags: list) -> MarketCategory:
        """
        Guess the category by keyword matching on the question and tag labels.

        First match in CATEGORY_KEYWORDS order wins. Keywords only match whole
        words, see _keyword_regex.
        """
        tag_labels = [t.get("label", "") if isinstance(t, dict) else str(t) for t in tags]
        raw_text = question + " " + " ".join(tag_labels)
        combined_text = raw_text.lower()

        for category, pattern in _CATEGORY_PATTERNS.items():
            if pattern.search(combined_text):
                return category
            case_pattern = _CASE_SENSITIVE_PATTERNS.get(category)
            if case_pattern and case_pattern.search(raw_text):
                return category

        return MarketCategory.OTHER

    def _extract_crypto_target(self, question: str) -> tuple[Optional[str], Optional[Decimal]]:
        """
        Pull the trading symbol and strike out of a crypto price question.

        "Bitcoin above $100,000?" -> ("BTCUSDT", Decimal("100000")), and
        "$100k" or "$1.5m" style suffixes are expanded. Returns (None, None) if
        nothing matches.
        """
        question_lower = question.lower()

        # e.g. "Bitcoin above $100,000" or "ETH below $3000"
        for pattern, symbol in CRYPTO_PATTERNS:
            match = re.search(pattern, question_lower, re.IGNORECASE)
            if match:
                # "100,000" -> "100000"
                price_str = match.group(1).replace(",", "")
                try:
                    price_target = Decimal(price_str)
                except (ValueError, InvalidOperation):
                    continue  # unparseable price, try the next pattern
                multiplier = match.group(2)
                if multiplier:
                    price_target *= _PRICE_MULTIPLIERS[multiplier]
                return symbol, price_target

        return None, None
    
    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None