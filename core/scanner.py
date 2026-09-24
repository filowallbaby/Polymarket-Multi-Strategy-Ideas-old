"""
Market scanner. Pulls active markets from the Gamma API and sorts each new one
into SKIP, SCHEDULED (watchlist, event hasn't started) or CONTINUOUS (actively
monitored, with an order book). Watchlist markets are promoted to CONTINUOUS
once their event starts.
"""

from __future__ import annotations
import logging
from datetime import datetime, timezone
from typing import Optional

from models.domain import Market, MarketStatus, MonitoringType
from connectors.polymarket.gamma import GammaClient
from connectors.polymarket.clob import PolymarketClobClient
from config.settings import ScannerConfig, FilterConfig
from core.classifier import MarketClassifier
from core.watchlist import Watchlist


logger = logging.getLogger(__name__)


class MarketScanner:
    """
    Keeps three sets of markets: active (CONTINUOUS), the watchlist (SCHEDULED)
    and skipped (SKIP).
    """
    def __init__(
        self,
        gamma_client: GammaClient,
        clob_client: PolymarketClobClient,
        config: ScannerConfig,
        filter_config: Optional[FilterConfig] = None
    ):
        self.gamma = gamma_client
        self.clob = clob_client
        self.config = config

        # Decides when each market should be monitored
        self._classifier = MarketClassifier(filter_config or FilterConfig())

        # SCHEDULED markets waiting for their event
        self._watchlist = Watchlist()

        # CONTINUOUS markets, actively monitored
        self._known_markets: dict[str, Market] = {}

        # SKIP market ids, so they aren't processed again
        self._skipped_markets: set[str] = set()

        self._last_scan: Optional[datetime] = None

        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info("Market scanner started")

    async def stop(self) -> None:
        self._running = False
        logger.info("Market scanner stopped")

    async def scan(self) -> list[Market]:
        """
        Fetch active markets, classify the new ones and return the CONTINUOUS set.

        SKIP markets are remembered and ignored, SCHEDULED ones go to the
        watchlist (and get their data refreshed on every scan), CONTINUOUS ones
        get an order book and join the active set. Watchlist markets whose event
        has started are promoted, and expired or closed markets are dropped.
        """
        if not self._running:
            return []

        logger.debug("Scanning markets...")

        # Fetch a wide set, since classification filters out a lot of them
        markets = await self.gamma.get_markets(
            active=True,
            limit=500,
            order="volume24hr",
            ascending=False,
        )

        stats = {"skip": 0, "scheduled": 0, "continuous": 0, "already_known": 0}
        classified = 0

        for market in markets:
            if market.id in self._skipped_markets or market.id in self._known_markets:
                stats["already_known"] += 1
                continue
            if self._watchlist.contains(market.id):
                # Gamma may have filled in the event start date since last time
                self._watchlist.update_market(market)
                stats["already_known"] += 1
                continue

            if market.status != MarketStatus.ACTIVE:
                self._skipped_markets.add(market.id)
                stats["skip"] += 1
                continue
            if market.volume_24h < self.config.min_volume_24h:
                continue  # not skipped for good, volume may still pick up
            if market.liquidity < self.config.min_liquidity:
                continue  # not skipped for good, liquidity may still pick up

            # Classifying CONTINUOUS markets costs an order book request each,
            # so cap the number of new markets handled per scan
            if classified >= self.config.max_markets_per_scan:
                break
            classified += 1

            classification = self._classifier.classify(market)
            market.monitoring_type = classification.monitoring_type

            if classification.monitoring_type == MonitoringType.SKIP:
                self._skipped_markets.add(market.id)
                logger.debug(f"SKIP: {market.slug} ({classification.reason})")
                stats["skip"] += 1

            elif classification.monitoring_type == MonitoringType.SCHEDULED:
                self._watchlist.add(market, classification.reason, classification.monitor_from)
                logger.debug(f"SCHEDULED: {market.slug} ({classification.reason})")
                stats["scheduled"] += 1

            else:
                order_book = await self.clob.get_order_book(market.yes_token.token_id)
                if order_book:
                    market.order_book = order_book
                self._known_markets[market.id] = market
                stats["continuous"] += 1

        promoted = self._promote_ready_markets()
        expired = self._drop_expired_markets()

        self._last_scan = datetime.now(timezone.utc)

        logger.info(
            f"Scan complete: {stats['continuous']} continuous, "
            f"{stats['scheduled']} scheduled, {stats['skip']} skipped, "
            f"{promoted} promoted from watchlist, {expired} expired. "
            f"Watchlist: {len(self._watchlist)}, Active: {len(self._known_markets)}"
        )

        return list(self._known_markets.values())

    def _drop_expired_markets(self) -> int:
        expired = [
            market_id for market_id, market in self._known_markets.items()
            if market.status != MarketStatus.ACTIVE or market.time_to_expiry_hours == 0
        ]
        for market_id in expired:
            self.forget(market_id)
        return len(expired)

    def forget(self, market_id: str) -> None:
        """Stop tracking a market (resolved or closed). It won't come back on later scans."""
        self._known_markets.pop(market_id, None)
        self._watchlist.remove(market_id)
        self._skipped_markets.add(market_id)

    def _promote_ready_markets(self) -> int:
        """Move watchlist markets whose event has started to CONTINUOUS and return how many moved."""
        ready_markets = self._watchlist.get_ready_markets()
        promoted_count = 0

        for market in ready_markets:
            self._watchlist.remove(market.id)

            market.monitoring_type = MonitoringType.CONTINUOUS
            self._known_markets[market.id] = market

            logger.info(f"PROMOTED: {market.slug} (event started)")
            promoted_count += 1

        return promoted_count

    async def get_market(self, market_id: str) -> Optional[Market]:
        """Return a market from the cache, or fetch it from Gamma and cache it."""
        if market_id in self._known_markets:
            return self._known_markets[market_id]

        market = await self.gamma.get_market_by_id(market_id)

        if market:
            self._known_markets[market_id] = market

        return market

    async def refresh_market(self, market: Market) -> Market:
        """
        Re-fetch a market (prices, volume, liquidity) and its order book, and
        update the cache. Returns the market passed in if the fetch fails.
        """
        fresh_market = await self.gamma.get_market_by_id(market.id)
        if not fresh_market:
            return market

        order_book = await self.clob.get_order_book(fresh_market.yes_token.token_id)
        if order_book:
            fresh_market.order_book = order_book

        # Keep what the classifier worked out, Gamma doesn't send it
        fresh_market.event_type = market.event_type
        fresh_market.monitoring_type = market.monitoring_type

        if market.id in self._known_markets:
            self._known_markets[market.id] = fresh_market
        return fresh_market

    async def search(self, query: str) -> list[Market]:
        """Text search (keyword, ticker) through the Gamma API, without a full scan."""
        return await self.gamma.search_markets(query)

    def get_cached_markets(self) -> list[Market]:
        return list(self._known_markets.values())

    def get_classification_stats(self) -> dict[str, int]:
        """Market counts per classification bucket."""
        watchlist_stats = self._watchlist.get_stats()
        return {
            "continuous": len(self._known_markets),
            "scheduled": watchlist_stats["total"],
            "scheduled_with_date": watchlist_stats["with_event_date"],
            "scheduled_ready": watchlist_stats["ready_to_promote"],
            "skipped": len(self._skipped_markets),
        }

    @property
    def watchlist(self) -> Watchlist:
        return self._watchlist

    @property
    def last_scan_time(self) -> Optional[datetime]:
        """When the last scan finished, or None if none has yet."""
        return self._last_scan
