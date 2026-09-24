"""
Market making on wide bid-ask spreads.

We place a LIMIT bid one tick above the best bid, which needs a spread of at
least 2 ticks (Polymarket ticks are 0.01: bid 0.36 / ask 0.38 -> we bid 0.37).
Take profit can sit one tick under the best ask. Crypto/finance markets can run
delta-neutral with a short on Drift, rebalanced every 30s when drift exceeds 1%.
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType, OrderSide,
)
from core.pricing import parse_price_condition
from strategies.base import BaseStrategy, StrategyContext
from config.settings import MarketMakingConfig


logger = logging.getLogger(__name__)

# Most Polymarket markets tick at 0.01, some at 0.001 or 0.0001. Assuming 0.01 is
# conservative: we may miss spreads on finer-tick markets but won't make bad trades
DEFAULT_TICK_SIZE = Decimal("0.01")


class MarketMakingStrategy(BaseStrategy):
    """
    Market making on wide spreads, optionally delta-neutral.

    In delta-neutral mode (crypto/finance only) a short on Drift cancels the
    directional exposure, so the profit comes from the spread alone whichever
    way the market moves. The hedge is rebalanced every 30s if drift exceeds 1%.
    """

    def __init__(self, config: MarketMakingConfig):
        super().__init__("MarketMaking", StrategyType.MARKET_MAKING)
        self.config = config
        self._triggered_markets: set[str] = set()  # already entered
        self._delta_neutral_mode = config.delta_neutral_mode
        self._tp_below_best_ask = config.tp_below_best_ask  # else TP is entry + 1 tick

    def is_applicable(self, market: Market) -> bool:
        """Needs an order book with a spread of at least 2 ticks and at most max_spread_pct."""
        if market.order_book is None:
            return False

        ob = market.order_book
        if ob.spread is None or ob.spread_pct is None:
            return False

        # Need a free price level between bid and ask, i.e. 0.02 with 0.01 ticks
        min_capturable_spread = DEFAULT_TICK_SIZE * 2
        if ob.spread < min_capturable_spread:
            return False

        # Wider than this usually means an illiquid market
        if ob.spread_pct > self.config.max_spread_pct:
            return False

        return True

    def _is_hedgeable(self, market: Market) -> bool:
        """A crypto price market whose wording tells us which way to hedge."""
        return bool(market.crypto_asset) and parse_price_condition(market.question) is not None

    def _check_market_conditions(self, market: Market, context: StrategyContext) -> bool:
        """
        Check order book balance and 24h price stability before quoting.

        Hedgeable markets always pass since the hedge covers the risk.
        """
        if self._is_hedgeable(market):
            return True

        ob = market.order_book
        if ob is None:
            return False

        if ob.bid_volume <= 0 or ob.ask_volume <= 0:
            return False

        imbalance = abs(ob.bid_volume - ob.ask_volume) / (ob.bid_volume + ob.ask_volume)
        if imbalance > float(self.config.bid_ask_imbalance_max):
            logger.debug(f"Order book imbalance too high: {imbalance:.2%}")
            return False

        if context.historical_prices:
            if not self._check_price_stability(context.historical_prices):
                logger.debug("Price not stable enough for market making")
                return False

        return True

    def _check_price_stability(self, prices: list[tuple[datetime, Decimal]]) -> bool:
        """True if the 24h price range is under 15%. Too little data counts as stable."""
        if len(prices) < 10:
            return True

        now = datetime.now(timezone.utc)
        last_24h = [p for ts, p in prices if (now - ts).total_seconds() < 86400]

        if len(last_24h) < 5:
            return True

        min_price = min(last_24h)
        max_price = max(last_24h)

        if min_price <= 0:
            return False

        price_range = (max_price - min_price) / min_price

        return float(price_range) < 0.15

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        """
        Signal a LIMIT bid at best_bid + 1 tick so we become the new best bid.

        With a 1-tick spread (bid 0.37, ask 0.38) there is no level in between;
        with 2 or more (bid 0.36, ask 0.38) we can bid 0.37.
        """
        market = context.market

        if not self.is_applicable(market):
            return None

        if len(self._triggered_markets) >= self.config.max_open_orders:
            return None

        if market.id in self._triggered_markets:
            return None

        if not self._check_market_conditions(market, context):
            return None

        ob = market.order_book
        if ob is None or ob.midpoint is None or ob.spread is None:
            return None

        if ob.best_bid is None or ob.best_ask is None:
            return None

        tick_size = DEFAULT_TICK_SIZE

        min_capturable_spread = tick_size * 2
        if ob.spread < min_capturable_spread:
            logger.debug(
                f"Spread not capturable: {ob.spread} < {min_capturable_spread} (2 ticks). "
                f"bid={ob.best_bid}, ask={ob.best_ask}, cannot improve market"
            )
            return None

        # Smallest possible improvement on the best bid
        bid_price = ob.best_bid + tick_size

        # Snap down to the tick grid
        bid_price = (bid_price / tick_size).quantize(Decimal("1"), rounding=ROUND_DOWN) * tick_size

        # Bid must sit strictly inside the spread
        if bid_price <= ob.best_bid:
            logger.debug(f"Bid price {bid_price} not better than best_bid {ob.best_bid}")
            return None

        if bid_price >= ob.best_ask:
            logger.debug(f"Bid price {bid_price} would cross spread (best_ask={ob.best_ask})")
            return None

        hedgeable = self._is_hedgeable(market)

        self._triggered_markets.add(market.id)

        spread_in_ticks = int(ob.spread / tick_size)

        # A TP one tick under the best ask fills as soon as someone wants to buy,
        # instead of waiting for a market order to reach entry + 1 tick
        if self._tp_below_best_ask:
            tp_price = ob.best_ask - tick_size
            # Spread too tight for that, fall back to entry + 1 tick
            if tp_price <= bid_price:
                tp_price = bid_price + tick_size
        else:
            # Legacy: TP one tick above entry
            tp_price = bid_price + tick_size

        # Cap at 0.99 to leave some room below 1.00
        tp_price = min(tp_price, Decimal("0.99"))

        # Only hedgeable markets can run delta-neutral
        delta_neutral = hedgeable and self._delta_neutral_mode

        logger.info(
            f"MM signal: {market.slug} bid={bid_price} TP={tp_price} "
            f"spread={ob.spread_pct:.2f}% ({spread_in_ticks} ticks) "
            f"hedgeable={hedgeable} delta_neutral={delta_neutral}"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=OrderSide.BUY,
            token_id=market.yes_token.token_id,
            target_price=bid_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=Decimal("0.7"),
            reason=f"MM: spread={spread_in_ticks} ticks, bid={ob.best_bid}+1tick={bid_price}, TP={tp_price}",
            requires_hedge=hedgeable,
            hedge_exchange="drift" if hedgeable and market.crypto_asset else None,
            hedge_symbol=market.crypto_asset if hedgeable else None,
            take_profit_price=tp_price,
            delta_neutral_mode=delta_neutral,
        )

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"MM position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        logger.info(f"MM position closed: {position.id}")
