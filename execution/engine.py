"""
Executes strategy signals on Polymarket, with an optional hedge on Drift.

A signal becomes a resting limit order and a PENDING position. Nothing else
happens until that order fills: then the position opens, the Drift hedge goes
on and any take-profit order is placed. An entry still resting after the
timeout is cancelled and whatever filled is kept.

Every position is long a YES or NO token, so closing one is always a SELL of
that token. The hedge is a Drift perp on the side that makes money when the
Polymarket bet loses, sized fixed_trade_size_usd x hedge_leverage (scaled
down for a partial fill). In delta-neutral mode DeltaManager keeps it at that
notional as the price moves.
"""
from __future__ import annotations
import logging
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from core.pricing import parse_price_condition
from models.domain import (
    Market, Position, StrategySignal, OrderSide, PositionStatus, TradeResult,
)
from connectors.polymarket.clob import PolymarketClobClient
from connectors.drift.executor import DriftTradeExecutor, DriftTradeConfig
from connectors.drift.symbols import is_supported_symbol, normalize_symbol
from config.settings import Config
from execution.delta_manager import DeltaManager, DeltaManagerConfig


logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    success: bool
    position: Optional[Position] = None
    polymarket_order_id: Optional[str] = None
    error_message: Optional[str] = None


def hedge_side_for(market: Market, outcome: str) -> Optional[OrderSide]:
    """
    Perp side that pays off when our Polymarket outcome loses.

    YES on "BTC above $100k" loses if BTC drops, so we short; NO on the same
    market loses if BTC rises, so we go long. None if the wording doesn't say
    which way the market points.
    """
    condition = parse_price_condition(market.question)
    if condition is None:
        return None
    yes_wins_on_rise = condition.is_bullish
    lose_on_drop = yes_wins_on_rise if outcome == "YES" else not yes_wins_on_rise
    return OrderSide.SELL if lose_on_drop else OrderSide.BUY


def opposite(side: OrderSide) -> OrderSide:
    return OrderSide.BUY if side == OrderSide.SELL else OrderSide.SELL


class ExecutionEngine:
    """Places Polymarket orders and the matching Drift hedges."""

    def __init__(self, clob_client: PolymarketClobClient, config: Config):
        self.clob = clob_client
        self.config = config

        # Stays None when Drift isn't configured, which turns hedging off
        self._drift_executor: Optional[DriftTradeExecutor] = None
        self._delta_manager: Optional[DeltaManager] = None

    @property
    def hedging_available(self) -> bool:
        return self._drift_executor is not None

    @property
    def delta_manager(self) -> Optional[DeltaManager]:
        return self._delta_manager

    async def initialize(self) -> bool:
        """
        Connect to Drift for hedging.

        Always returns True: if Drift can't be reached we run without hedges
        and signals that need one are refused.
        """
        if self.config.drift.private_key:
            try:
                drift_config = DriftTradeConfig(
                    private_key=self.config.drift.private_key,
                    rpc_url=self.config.drift.rpc_url,
                    sub_account_id=self.config.drift.sub_account_id,
                )
                self._drift_executor = DriftTradeExecutor(drift_config)
                if await self._drift_executor.connect():
                    logger.info("Drift executor connected, hedging enabled")
                else:
                    logger.warning("Failed to connect to Drift - hedging disabled")
                    self._drift_executor = None
            except ImportError as e:
                logger.warning(f"Drift not available (driftpy not installed): {e}")
                self._drift_executor = None
            except Exception as e:
                logger.warning(f"Failed to initialize Drift: {e}")
                self._drift_executor = None

        if not self._drift_executor:
            logger.warning("No hedge executor available - hedging disabled")
            return True

        if self.config.delta_management.enabled:
            dm = self.config.delta_management
            self._delta_manager = DeltaManager(
                drift_executor=self._drift_executor,
                config=DeltaManagerConfig(
                    rebalance_interval_seconds=dm.rebalance_interval_seconds,
                    drift_threshold_pct=dm.drift_threshold_pct,
                    max_rebalance_attempts=dm.max_rebalance_attempts,
                ),
            )
            logger.info(
                f"DeltaManager ready: every {dm.rebalance_interval_seconds}s, "
                f"threshold {dm.drift_threshold_pct}%"
            )

        return True

    async def execute_signal(self, signal: StrategySignal) -> ExecutionResult:
        """
        Place the entry order and return the PENDING position for it.

        The hedge and take-profit are only planned here (hedge side, symbol,
        TP price); follow_entry() puts them on once the entry fills. A signal
        that needs a hedge is refused up front when hedging isn't available.
        """
        if signal.requires_hedge:
            problem = self._hedge_problem(signal)
            if problem:
                return ExecutionResult(success=False, error_message=problem)

        logger.info(
            f"Placing Polymarket order: {signal.side.value} {signal.target_size:.2f} @ {signal.target_price}"
        )
        trade_result = await self.clob.place_limit_order(
            token_id=signal.token_id,
            side=signal.side,
            price=signal.target_price,
            size=signal.target_size,
            neg_risk=signal.market.neg_risk,
        )
        if not trade_result.success:
            return ExecutionResult(success=False, error_message=trade_result.error_message)

        outcome = "YES" if signal.token_id == signal.market.yes_token.token_id else "NO"
        entry_price = trade_result.filled_price or signal.target_price
        position = Position(
            id=str(uuid.uuid4()),
            market_id=signal.market.id,
            token_id=signal.token_id,
            outcome=outcome,
            size=Decimal("0"),
            avg_entry_price=entry_price,
            current_price=entry_price,
            status=PositionStatus.PENDING,
            strategy=signal.strategy,
            entry_order_id=trade_result.order_id,
            ordered_size=signal.target_size,
            take_profit_price=signal.take_profit_price,
            entry_reason=signal.reason,
        )
        if signal.requires_hedge and signal.hedge_symbol:
            position.hedge_exchange = "drift"
            position.hedge_symbol = normalize_symbol(signal.hedge_symbol)
            position.hedge_side = hedge_side_for(signal.market, outcome)
            position.delta_neutral = signal.delta_neutral_mode

        return ExecutionResult(success=True, position=position, polymarket_order_id=trade_result.order_id)

    def _hedge_problem(self, signal: StrategySignal) -> Optional[str]:
        if not self._drift_executor:
            return "Signal needs a hedge but Drift is not available"
        if not signal.hedge_symbol:
            return "Signal needs a hedge but has no hedge symbol"
        if not is_supported_symbol(normalize_symbol(signal.hedge_symbol)):
            return f"Symbol {signal.hedge_symbol} not supported on Drift"
        outcome = "YES" if signal.token_id == signal.market.yes_token.token_id else "NO"
        if hedge_side_for(signal.market, outcome) is None:
            return f"Can't tell the hedge direction from the question: {signal.market.question}"
        return None

    async def follow_entry(self, position: Position, timed_out: bool) -> str:
        """
        Check a PENDING position's entry order and act on it.

        Returns "filled" (the position is now open, hedge and TP placed as
        planned), "cancelled" (nothing filled, drop the position), "pending"
        (still resting) or "unknown" (the order couldn't be looked up). With
        timed_out set, a resting order is cancelled and any partial fill kept.
        """
        if not position.entry_order_id:
            return "unknown"

        state = await self.clob.get_order(position.entry_order_id)
        if state is None:
            return "unknown"

        if state.status == "open":
            if not timed_out:
                return "pending"
            await self.clob.cancel_order(position.entry_order_id)
            state = await self.clob.get_order(position.entry_order_id)
            if state is None or state.status == "open":
                return "unknown"

        filled = state.size_matched
        if state.status == "filled" and filled <= 0:
            filled = position.ordered_size or Decimal("0")
        if filled <= 0:
            logger.info(f"Entry order for {position.id} ended with nothing filled")
            return "cancelled"

        position.size = filled
        position.entry_order_id = None
        position.status = PositionStatus.OPEN
        logger.info(f"Entry filled for {position.id}: {filled} shares @ {position.avg_entry_price}")

        if position.hedge_side:
            await self.open_hedge(position)
        if position.take_profit_price and not position.take_profit_order_id:
            await self._place_planned_take_profit(position)
        return "filled"

    async def open_hedge(self, position: Position) -> TradeResult:
        """
        Put on the Drift hedge planned for an open position.

        The notional is scaled to the part of the entry that actually filled.
        On success the position is marked HEDGED and, in delta-neutral mode,
        handed to DeltaManager.
        """
        if not self._drift_executor or not position.hedge_symbol or not position.hedge_side:
            return TradeResult(success=False, error_message="Hedging not available")

        notional = self.config.fixed_trade_size_usd * self.config.hedge_leverage
        if position.ordered_size:
            notional = notional * min(position.size / position.ordered_size, Decimal("1"))

        logger.info(f"Opening hedge on Drift: {position.hedge_side.value} ${notional:.2f} {position.hedge_symbol}")
        result = await self._drift_executor.place_order(
            symbol=position.hedge_symbol,
            side=position.hedge_side,
            order_type="MARKET",
            quantity=notional,
        )
        if not result.success:
            logger.error(f"Hedge failed for {position.id}: {result.error_message}")
            return result

        position.hedge_entry_price = result.filled_price
        position.hedge_base_size = result.filled_size or None
        # Drift rounds the size down to its step size, so record what we got
        if result.filled_size and result.filled_price:
            position.hedge_size = result.filled_size * result.filled_price
        else:
            position.hedge_size = notional
        position.status = PositionStatus.HEDGED

        if position.delta_neutral:
            await self._register_with_delta_manager(position)
        return result

    async def _register_with_delta_manager(self, position: Position) -> None:
        if not self._delta_manager or not position.has_open_hedge:
            return

        price = position.hedge_entry_price
        if price is None and self._drift_executor and position.hedge_symbol:
            price = await self._drift_executor.get_oracle_price(position.hedge_symbol)
        if not price:
            logger.warning(f"No hedge price for {position.id}, not tracking it in DeltaManager")
            return

        try:
            await self._delta_manager.register_position(position, hedge_price=price)
        except Exception as e:
            logger.warning(f"Failed to register {position.id} with DeltaManager: {e}")

    async def track_existing_hedge(self, position: Position) -> None:
        """Hand a hedged position loaded from disk back to DeltaManager."""
        if position.delta_neutral and position.has_open_hedge:
            await self._register_with_delta_manager(position)

    async def _place_planned_take_profit(self, position: Position) -> None:
        result = await self.place_take_profit(position, position.take_profit_price)
        if result.success:
            position.take_profit_order_id = result.order_id
            logger.info(f"TP order placed: SELL {position.outcome} @ {position.take_profit_price}")
        else:
            logger.warning(f"Failed to place TP order for {position.id}: {result.error_message}")

    async def place_take_profit(
        self,
        position: Position,
        tp_price: Decimal,
        neg_risk: Optional[bool] = None,
    ) -> TradeResult:
        """
        Resting SELL of the whole position at `tp_price`.

        Used for market making take-profits and for fair value exits. The bot
        closes the hedge once this order fills.
        """
        logger.info(
            f"Placing TP order: SELL {position.size} {position.outcome} "
            f"@ {tp_price} (entry: {position.avg_entry_price})"
        )
        return await self.clob.place_limit_order(
            token_id=position.token_id,
            side=OrderSide.SELL,
            price=tp_price,
            size=position.size,
            neg_risk=neg_risk,
        )

    async def cancel_order(self, order_id: str) -> bool:
        return await self.clob.cancel_order(order_id)

    async def close_position(self, position: Position) -> TradeResult:
        """Sell the whole position at market, then unwind its Drift hedge."""
        result = await self.clob.place_market_order(
            token_id=position.token_id,
            side=OrderSide.SELL,
            amount=position.size,
        )

        if result.success and position.has_open_hedge:
            hedge_result = await self.close_hedge(position)
            if not hedge_result.success:
                logger.error(f"Position {position.id} closed but its hedge is still open")

        return result

    async def close_hedge(self, position: Position) -> TradeResult:
        """
        Close the Drift hedge in full, e.g. once the Polymarket TP order has
        filled or the market has expired.

        Trades the exact number of tokens this position holds, so nothing is
        left behind after DeltaManager has resized the hedge. Not reduce-only:
        Drift nets every hedge on a symbol into one position, and this
        position's share of it is exactly hedge_base_size.
        """
        if not position.has_open_hedge or not position.hedge_symbol or not position.hedge_side:
            return TradeResult(success=False, error_message="No hedge to close")

        if not self._drift_executor:
            return TradeResult(success=False, error_message="Drift executor not available")

        # Stop rebalancing first; this waits for a rebalance in flight, so the
        # size read below is final
        if self._delta_manager:
            await self._delta_manager.unregister_position(position.id)

        base_size = position.hedge_base_size
        unhedge_side = opposite(position.hedge_side)
        logger.info(f"Closing hedge on Drift: {unhedge_side.value} {base_size} {position.hedge_symbol}")

        result = await self._drift_executor.place_order(
            symbol=position.hedge_symbol,
            side=unhedge_side,
            order_type="MARKET",
            quantity=Decimal("0"),
            base_size=base_size,
        )

        if result.success:
            position.hedge_base_size = None
            if position.status == PositionStatus.HEDGED:
                position.status = PositionStatus.OPEN
            logger.info(f"Hedge closed for position {position.id}")
        else:
            logger.error(f"Failed to close hedge: {result.error_message}")
            if position.delta_neutral:
                await self._register_with_delta_manager(position)
        return result

    async def start_delta_monitoring(self) -> None:
        """Start the DeltaManager loop. Call after initialize()."""
        if self._delta_manager:
            await self._delta_manager.start_monitoring()
            logger.info("Delta monitoring started")

    async def stop_delta_monitoring(self) -> None:
        if self._delta_manager:
            await self._delta_manager.stop_monitoring()

    async def close(self) -> None:
        """Stop DeltaManager and disconnect from Drift."""
        if self._delta_manager:
            await self._delta_manager.stop_monitoring()

        if self._drift_executor:
            await self._drift_executor.disconnect()
            logger.info("Drift executor disconnected")
