"""
Fair value strategy for crypto price-target markets.

The fair YES price is the probability of the question's condition under
driftless GBM (see core/pricing.py), with volatility estimated from recent
Drift prices. We buy whichever side is cheap by at least
min_mispricing_threshold_pct, hedge it on Drift, and exit with a LIMIT order
at fair value once the mispricing on our side drops under
exit_mispricing_threshold_pct.
"""
from __future__ import annotations
import logging
import math
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Optional

from core.pricing import PriceCondition, condition_probability, parse_price_condition
from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, SignalStrength, utc_now,
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import FairValueConfig


logger = logging.getLogger(__name__)


DEFAULT_CRYPTO_VOLATILITY = 0.60
MIN_VOLATILITY = 0.10
MAX_VOLATILITY = 3.0
HOURS_PER_YEAR = 365 * 24


@dataclass
class FairValueResult:
    condition: PriceCondition
    fair_yes: Decimal
    volatility: Decimal
    time_to_expiry_hours: float

    def fair_price(self, outcome: str) -> Decimal:
        return self.fair_yes if outcome == "YES" else Decimal("1") - self.fair_yes


def mispricing_pct(fair_price: Decimal, market_price: Decimal) -> Optional[Decimal]:
    """How far fair value is above the market price, as a % of the market price."""
    if market_price <= 0:
        return None
    return (fair_price - market_price) / market_price * 100


class FairValueStrategy(BaseStrategy):
    """GBM fair value strategy for crypto markets, hedged on Drift."""

    APPLICABLE_CATEGORIES = {
        MarketCategory.CRYPTO,
        MarketCategory.FINANCE,
    }

    def __init__(self, config: FairValueConfig):
        super().__init__("FairValue", StrategyType.FAIR_VALUE)
        self.config = config
        self._triggered_markets: set[str] = set()
        self._min_mispricing_entry = config.min_mispricing_threshold_pct
        self._exit_mispricing = config.exit_mispricing_threshold_pct

    def is_applicable(self, market: Market) -> bool:
        """Crypto market with an asset, a strike, readable wording and expiry inside the configured window."""
        if market.category not in self.APPLICABLE_CATEGORIES:
            return False

        if not market.crypto_asset or not market.price_target:
            return False

        if parse_price_condition(market.question) is None:
            return False

        hours = market.time_to_expiry_hours
        if hours is None:
            return False

        return self.config.min_time_to_expiry_hours <= hours <= self.config.max_time_to_expiry_hours

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        """Buy the side whose market price is furthest below fair value, if the gap is big enough."""
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        if context.current_price is None:
            logger.debug(f"No current price for {market.crypto_asset}")
            return None

        fv = self._calculate_fair_value(market, context.current_price, context.historical_prices)
        if fv is None:
            return None

        candidates = []
        for outcome, token, price in (
            ("YES", market.yes_token, market.yes_price),
            ("NO", market.no_token, market.no_price),
        ):
            edge = mispricing_pct(fv.fair_price(outcome), price)
            if edge is not None:
                candidates.append((edge, outcome, token.token_id, price))

        if not candidates:
            return None

        edge, outcome, token_id, target_price = max(candidates)
        if edge < self._min_mispricing_entry:
            logger.debug(
                f"Mispricing {edge:.2f}% < entry threshold {self._min_mispricing_entry}% "
                f"for {market.slug}, skipping"
            )
            return None

        self._triggered_markets.add(market.id)

        # 20% edge -> 0.60, 80% -> 0.90, capped at 0.99
        confidence = min(Decimal("0.5") + edge / 200, Decimal("0.99"))
        signal_strength = SignalStrength.STRONG if edge >= 2 * self._min_mispricing_entry else SignalStrength.MODERATE
        fair = fv.fair_price(outcome)

        logger.info(
            f"Fair value signal: {market.slug} -> BUY {outcome} @ {target_price} "
            f"(fair={fair:.4f}, mispricing={edge:.2f}%, vol={fv.volatility:.2%}, {fv.condition.value})"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=OrderSide.BUY,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),
            confidence=confidence,
            signal_strength=signal_strength,
            reason=(
                f"Mispricing: {edge:.2f}% (threshold: {self._min_mispricing_entry}%), "
                f"Fair: {fair:.4f}, Market: {target_price:.4f}, "
                f"Exit when < {self._exit_mispricing}%"
            ),
            requires_hedge=True,
            hedge_exchange="drift",
            hedge_symbol=market.crypto_asset,
            delta_neutral_mode=True,
        )

    def _calculate_fair_value(
        self,
        market: Market,
        spot: Decimal,
        historical_prices: list[tuple[datetime, Decimal]],
    ) -> Optional[FairValueResult]:
        condition = parse_price_condition(market.question)
        hours = market.time_to_expiry_hours
        if condition is None or hours is None or market.price_target is None:
            return None
        if spot <= 0 or market.price_target <= 0 or hours <= 0:
            return None

        volatility = self._calculate_volatility(historical_prices, hours)
        probability = condition_probability(
            condition,
            spot=float(spot),
            strike=float(market.price_target),
            years=hours / HOURS_PER_YEAR,
            volatility=volatility,
        )

        return FairValueResult(
            condition=condition,
            fair_yes=Decimal(str(round(probability, 6))),
            volatility=Decimal(str(round(volatility, 4))),
            time_to_expiry_hours=hours,
        )

    def _calculate_volatility(
        self,
        historical_prices: list[tuple[datetime, Decimal]],
        time_to_expiry_hours: float,
    ) -> float:
        """
        Annualised volatility of log returns, clamped to [0.10, 3.0].

        The lookback is time to expiry times volatility_lookback_multiplier,
        capped at a week; if that window is too thin we use the last 100
        prices. Annualisation uses the actual spacing between samples.
        Without enough data we fall back to DEFAULT_CRYPTO_VOLATILITY.
        """
        if len(historical_prices) < 10:
            return DEFAULT_CRYPTO_VOLATILITY

        lookback_hours = min(time_to_expiry_hours * self.config.volatility_lookback_multiplier, 168)
        cutoff = utc_now() - timedelta(hours=lookback_hours)
        prices = [(ts, p) for ts, p in historical_prices if ts >= cutoff]
        if len(prices) < 10:
            prices = historical_prices[-100:]

        returns = [
            math.log(float(p1) / float(p0))
            for (_, p0), (_, p1) in zip(prices, prices[1:])
            if p0 > 0 and p1 > 0
        ]
        span_hours = (prices[-1][0] - prices[0][0]).total_seconds() / 3600
        if len(returns) < 2 or span_hours <= 0:
            return DEFAULT_CRYPTO_VOLATILITY

        hours_per_sample = span_hours / (len(prices) - 1)
        annualized = statistics.stdev(returns) * math.sqrt(HOURS_PER_YEAR / hours_per_sample)
        return min(max(annualized, MIN_VOLATILITY), MAX_VOLATILITY)

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Fair value position opened: {position.id}, hedge on {position.hedge_exchange}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        logger.info(f"Fair value position closed: {position.id}")

    def should_exit_position(
        self,
        position: Position,
        context: StrategyContext,
    ) -> tuple[bool, Optional[Decimal]]:
        """
        Return (should_exit, limit_price) for a position we hold.

        Exits once the token we hold is no longer cheap: its fair value is less
        than exit_mispricing_threshold_pct above the market price, or below it.
        The limit price is the higher of fair value and the market price.
        """
        market = context.market
        if context.current_price is None:
            return False, None

        fv = self._calculate_fair_value(market, context.current_price, context.historical_prices)
        if fv is None:
            return False, None

        market_price = market.yes_price if position.outcome == "YES" else market.no_price
        fair = fv.fair_price(position.outcome)
        edge = mispricing_pct(fair, market_price)
        if edge is None:
            return False, None

        if edge < self._exit_mispricing:
            logger.info(
                f"Fair value exit trigger: {market.slug} {position.outcome} "
                f"mispricing={edge:.2f}% < exit threshold {self._exit_mispricing}%"
            )
            return True, max(fair, market_price)

        return False, None
