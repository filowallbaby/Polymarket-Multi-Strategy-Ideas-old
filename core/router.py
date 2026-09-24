"""Routes markets to strategies. A market gets at most one strategy."""

from __future__ import annotations
import logging
from typing import Optional

from models.domain import Market, StrategyType
from strategies.base import BaseStrategy
from strategies.event_driven import EventDrivenStrategy
from strategies.fair_value import FairValueStrategy
from strategies.market_making import MarketMakingStrategy
from strategies.sports_live_racing import SportsLiveRacingStrategy
from strategies.esports_live_racing import EsportsLiveRacingStrategy
from strategies.earnings_calendar import EarningsCalendarStrategy
from strategies.mention_count import MentionCountStrategy
from strategies.legal_certainty import LegalCertaintyStrategy
from config.settings import Config


logger = logging.getLogger(__name__)

ROUTING_ORDER = [
    StrategyType.SPORTS_LIVE_RACING,
    StrategyType.ESPORTS_LIVE_RACING,
    StrategyType.EARNINGS_CALENDAR,
    StrategyType.MENTION_COUNT,
    StrategyType.LEGAL_CERTAINTY,
    StrategyType.EVENT_DRIVEN,
    StrategyType.FAIR_VALUE,
    StrategyType.MARKET_MAKING,
]


class StrategyRouter:
    """Picks a strategy for each market and caches the choice."""
    def __init__(self, config: Config):
        self.config = config
        self._strategies: dict[StrategyType, BaseStrategy] = {}
        # market_id -> strategy, so a market isn't re-routed on every scan
        self._market_assignments: dict[str, StrategyType] = {}
        self._init_strategies()

    def _init_strategies(self) -> None:
        """Instantiate every strategy enabled in the config."""
        # News and announcements
        if self.config.event_driven.enabled:
            self._strategies[StrategyType.EVENT_DRIVEN] = EventDrivenStrategy(
                self.config.event_driven,
                twitter_config=self.config.twitter if self.config.twitter.enabled else None,
            )

        # Fair value pricing for crypto/finance assets
        if self.config.fair_value.enabled:
            self._strategies[StrategyType.FAIR_VALUE] = FairValueStrategy(
                self.config.fair_value
            )

        # Profits from wide spreads
        if self.config.market_making.enabled:
            self._strategies[StrategyType.MARKET_MAKING] = MarketMakingStrategy(
                self.config.market_making
            )

        # Live sports events
        if self.config.sports_live_racing.enabled:
            self._strategies[StrategyType.SPORTS_LIVE_RACING] = SportsLiveRacingStrategy(
                self.config.sports_live_racing
            )

        # Live esports, e.g. League of Legends
        if self.config.esports_live_racing.enabled:
            self._strategies[StrategyType.ESPORTS_LIVE_RACING] = EsportsLiveRacingStrategy(
                self.config.esports_live_racing
            )

        # Company earnings calendar
        if self.config.earnings_calendar.enabled:
            self._strategies[StrategyType.EARNINGS_CALENDAR] = EarningsCalendarStrategy(
                self.config.earnings_calendar
            )

        # Mention counts on social media and in the press
        if self.config.mention_count.enabled:
            self._strategies[StrategyType.MENTION_COUNT] = MentionCountStrategy(
                self.config.mention_count,
                youtube_api_key=self.config.youtube_api_key or None,
                twitter_config=self.config.twitter,
            )

        # Legal events where the outcome is near certain
        if self.config.legal_certainty.enabled:
            self._strategies[StrategyType.LEGAL_CERTAINTY] = LegalCertaintyStrategy(
                self.config.legal_certainty
            )

        logger.info(f"Initialized {len(self._strategies)} strategies")

    def route(self, market: Market) -> StrategyType:
        """Return the strategy for a market (NONE if nothing fits). The result is cached."""
        if market.id in self._market_assignments:
            return self._market_assignments[market.id]

        strategy_type = self._determine_strategy(market)

        # NONE isn't cached: a market can become tradeable later (spread widens,
        # a game goes live)
        if strategy_type != StrategyType.NONE:
            self._market_assignments[market.id] = strategy_type
            logger.info(f"Routed {market.slug} to {strategy_type.name}")

        return strategy_type

    def _determine_strategy(self, market: Market) -> StrategyType:
        """
        Return the first strategy in ROUTING_ORDER whose is_applicable() accepts the market.

        Each strategy does its own matching (category, teams, tickers, question
        wording), so the router doesn't filter by category. The narrow,
        data-driven strategies go first and market making is the fallback.
        """
        for strategy_type in ROUTING_ORDER:
            strategy = self._strategies.get(strategy_type)
            if strategy and strategy.is_active and strategy.is_applicable(market):
                return strategy_type
        return StrategyType.NONE

    def get_strategy(self, strategy_type: StrategyType) -> Optional[BaseStrategy]:
        return self._strategies.get(strategy_type)

    async def close(self) -> None:
        """Close every strategy's data sources."""
        for strategy in self._strategies.values():
            try:
                await strategy.close()
            except Exception as e:
                logger.warning(f"Error closing {strategy.name}: {e}")

    def get_market_strategy(self, market_id: str) -> Optional[BaseStrategy]:
        """Strategy already assigned to this market, if any. Doesn't route."""
        strategy_type = self._market_assignments.get(market_id, StrategyType.NONE)
        return self._strategies.get(strategy_type)

    def unassign_market(self, market_id: str) -> None:
        """Drop a market's assignment so it gets routed again, e.g. once it resolves."""
        self._market_assignments.pop(market_id, None)

    def get_assigned_markets(self, strategy_type: StrategyType) -> list[str]:
        return [
            market_id for market_id, st in self._market_assignments.items()
            if st == strategy_type
        ]

    def get_all_assignments(self) -> dict[str, StrategyType]:
        """Copy of the market_id -> strategy map."""
        return dict(self._market_assignments)

    def get_strategy_stats(self) -> dict[str, int]:
        """Number of markets per strategy, including strategies with none."""
        stats = {st.name: 0 for st in StrategyType}
        for st in self._market_assignments.values():
            stats[st.name] += 1

        return stats

    def get_active_strategies(self) -> list[str]:
        """Names of the strategies enabled in config."""
        return [st.name for st in self._strategies.keys()]