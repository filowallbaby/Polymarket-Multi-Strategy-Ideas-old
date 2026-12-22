"""
Entry point for the Polymarket trading bot.

Loads settings from config/config.yaml and runs until Ctrl+C / SIGTERM. Run
with `python main.py`. Without a Polymarket private key the bot runs
read-only: it scans, routes and evaluates markets and logs the signals it
would trade, but places no orders.
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Optional

from models.domain import (
    Market, MarketStatus, OrderSide, Position, PositionStatus, StrategySignal, StrategyType, utc_now,
)
from connectors.polymarket.gamma import GammaClient
from connectors.polymarket.clob import PolymarketClobClient
from connectors.drift.market_data import DriftMarketDataClient, DriftMarketConfig
from connectors.drift.symbols import is_supported_symbol, normalize_symbol
from core.scanner import MarketScanner
from core.router import StrategyRouter
from core.trade_logger import TradeLogger
from execution.engine import ExecutionEngine
from strategies.base import StrategyContext
from strategies.fair_value import FairValueStrategy
from strategies.mutual_exclusivity import MutualExclusivityEngine
from config.settings import Config, load_config


logger = logging.getLogger(__name__)

# Open positions are saved here after every change and reloaded on start
POSITIONS_FILE = Path("data/positions.json")

MONITOR_INTERVAL_SECONDS = 5
POSITION_CHECK_INTERVAL_SECONDS = 15
PRICE_HISTORY_MAX = 2000
# A market whose signal couldn't be executed is left alone for this long
FAILED_SIGNAL_COOLDOWN = timedelta(minutes=5)
# Opening a hedge is retried this many times before the position is sold back
MAX_HEDGE_ATTEMPTS = 3
# How long stop() waits for the loops to finish what they're doing
SHUTDOWN_GRACE_SECONDS = 20


class TradingBot:
    """
    Polymarket trading bot.

    Three loops: _scan_loop finds and routes new markets, _monitor_loop runs
    each market's strategy and places orders for its signals, _position_loop
    follows orders and positions (entry fills, hedges, take-profit and exit
    orders, fair value exits, resolution).
    """

    def __init__(self, config: Config):
        self.config = config

        self._gamma: Optional[GammaClient] = None
        self._clob: Optional[PolymarketClobClient] = None
        self._drift_md: Optional[DriftMarketDataClient] = None

        self._scanner: Optional[MarketScanner] = None
        self._router: Optional[StrategyRouter] = None
        self._execution: Optional[ExecutionEngine] = None
        self._trade_logger: Optional[TradeLogger] = None
        self._mutual_exclusivity: Optional[MutualExclusivityEngine] = None

        self._running = False
        self._stopped = False
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

        self._monitored_markets: dict[str, Market] = {}  # market_id -> Market
        self._positions: dict[str, Position] = {}  # position_id -> Position
        self._price_history: dict[str, list[tuple[datetime, Decimal]]] = {}  # Drift symbol -> [(ts, price)]

        # Signals behind PENDING positions, used once the entry fills
        self._entry_signals: dict[str, StrategySignal] = {}
        self._hedge_attempts: dict[str, int] = {}
        self._unknown_entries_reported: set[str] = set()
        self._retry_after: dict[str, datetime] = {}  # market_id -> time

        # Order pacing, so Cloudflare doesn't block us
        self._last_order_time: Optional[datetime] = None
        self._backoff_until: Optional[datetime] = None

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> None:
        """Load saved positions, set up components and launch the loops."""
        logger.info("=" * 60)
        logger.info("Starting Polymarket Trading Bot")
        logger.info(f"Fixed trade size: ${self.config.fixed_trade_size_usd}")
        logger.info(f"Hedge notional: ${self.config.fixed_trade_size_usd * self.config.hedge_leverage} "
                    f"({self.config.hedge_leverage}x the trade size)")
        logger.info("=" * 60)

        self._validate_config()
        self._load_positions()
        await self._init_components()

        self._running = True
        self._tasks = [
            asyncio.create_task(self._scan_loop()),
            asyncio.create_task(self._monitor_loop()),
            asyncio.create_task(self._position_loop()),
        ]
        logger.info("Bot started - all loops running")

    async def stop(self) -> None:
        """
        Let the loops finish their current step, then save positions and close
        connections. Safe to call twice.
        """
        if self._stopped:
            return
        self._stopped = True
        self._running = False
        self._stop_event.set()

        logger.info("Stopping bot...")
        if self._tasks:
            # Don't cancel an order halfway through if we can help it
            _, still_running = await asyncio.wait(self._tasks, timeout=SHUTDOWN_GRACE_SECONDS)
            for task in still_running:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)

        # No rebalance may change a hedge after the last save
        if self._execution:
            await self._execution.stop_delta_monitoring()
        self._save_positions()
        await self._cleanup()
        logger.info("Bot stopped")

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake up straight away when the bot is stopping."""
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _validate_config(self) -> None:
        """Warn about missing keys. The bot still starts, just with less enabled."""
        warnings = []
        if not self.config.polymarket.private_key:
            warnings.append("Polymarket private_key not set, running read-only (no orders)")
        if not self.config.drift.private_key:
            warnings.append("Drift private_key not set, crypto hedging disabled (signals that need a hedge are skipped)")

        for warning in warnings:
            logger.warning(f"CONFIG: {warning}")

    # Persistence

    def _load_positions(self) -> None:
        """Reload the positions saved by the last run."""
        if not POSITIONS_FILE.exists():
            logger.debug("No positions file found, starting fresh")
            return

        def optional_decimal(value) -> Optional[Decimal]:
            return Decimal(str(value)) if value not in (None, "") else None

        try:
            with open(POSITIONS_FILE, "r", encoding="utf-8") as positions_file:
                snapshot = json.load(positions_file)

            for record in snapshot.get("positions", []):
                position = Position(
                    id=record["id"],
                    market_id=record["market_id"],
                    token_id=record["token_id"],
                    outcome=record["outcome"],
                    size=Decimal(str(record["size"])),
                    avg_entry_price=Decimal(str(record["avg_entry_price"])),
                    current_price=Decimal(str(record.get("current_price") or record["avg_entry_price"])),
                    status=PositionStatus(record.get("status", "open")),
                    strategy=StrategyType[record.get("strategy", "NONE")],
                    entry_order_id=record.get("entry_order_id"),
                    ordered_size=optional_decimal(record.get("ordered_size")),
                    hedge_exchange=record.get("hedge_exchange"),
                    hedge_symbol=record.get("hedge_symbol"),
                    hedge_side=OrderSide(record["hedge_side"]) if record.get("hedge_side") else None,
                    delta_neutral=bool(record.get("delta_neutral", False)),
                    hedge_size=optional_decimal(record.get("hedge_size")),
                    hedge_base_size=optional_decimal(record.get("hedge_base_size")),
                    hedge_entry_price=optional_decimal(record.get("hedge_entry_price")),
                    take_profit_price=optional_decimal(record.get("take_profit_price")),
                    take_profit_order_id=record.get("take_profit_order_id"),
                    entry_reason=record.get("entry_reason", ""),
                )
                if record.get("opened_at"):
                    position.opened_at = datetime.fromisoformat(record["opened_at"])
                if position.hedge_size and position.hedge_entry_price and position.hedge_base_size is None \
                        and position.status == PositionStatus.HEDGED:
                    position.hedge_base_size = position.hedge_size / position.hedge_entry_price
                self._positions[position.id] = position

            logger.info(f"Loaded {len(self._positions)} positions from file")

        except Exception as e:
            logger.error(f"Failed to load positions: {e}")

    def _save_positions(self) -> None:
        """Write every position that isn't closed to POSITIONS_FILE, atomically."""
        live_positions = [position for position in self._positions.values() if position.status != PositionStatus.CLOSED]

        def text(value) -> Optional[str]:
            return str(value) if value is not None else None

        snapshot = {
            "saved_at": utc_now().isoformat(),
            "positions": [
                {
                    "id": position.id,
                    "market_id": position.market_id,
                    "token_id": position.token_id,
                    "outcome": position.outcome,
                    "size": str(position.size),
                    "avg_entry_price": str(position.avg_entry_price),
                    "current_price": str(position.current_price),
                    "status": position.status.value,
                    "strategy": position.strategy.name,
                    "entry_order_id": position.entry_order_id,
                    "ordered_size": text(position.ordered_size),
                    "hedge_exchange": position.hedge_exchange,
                    "hedge_symbol": position.hedge_symbol,
                    "hedge_side": position.hedge_side.value if position.hedge_side else None,
                    "delta_neutral": position.delta_neutral,
                    "hedge_size": text(position.hedge_size),
                    "hedge_base_size": text(position.hedge_base_size),
                    "hedge_entry_price": text(position.hedge_entry_price),
                    "take_profit_price": text(position.take_profit_price),
                    "take_profit_order_id": position.take_profit_order_id,
                    "entry_reason": position.entry_reason,
                    "opened_at": position.opened_at.isoformat(),
                }
                for position in live_positions
            ],
        }

        try:
            POSITIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = POSITIONS_FILE.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as positions_file:
                json.dump(snapshot, positions_file, indent=2)
            # Replace in one step so a crash never leaves half a file
            os.replace(tmp_path, POSITIONS_FILE)
            logger.debug(f"Saved {len(live_positions)} positions to file")
        except Exception as e:
            logger.error(f"Failed to save positions: {e}")

    # Setup

    async def _init_components(self) -> None:
        """Create all components: connectors first, then scanner, router and execution."""
        self._gamma = GammaClient(self.config.polymarket.gamma_url)

        self._clob = PolymarketClobClient(self.config.polymarket)
        if not await self._clob.initialize():
            logger.warning("CLOB client initialization failed - read-only mode")

        # Oracle prices for fair value and hedging. Reading them needs no key
        if self.config.drift.rpc_url:
            try:
                self._drift_md = DriftMarketDataClient(DriftMarketConfig(rpc_url=self.config.drift.rpc_url))
                if await self._drift_md.connect():
                    self._drift_md.add_price_callback(self._on_price_update)
                    logger.info("Drift market data connected")
                else:
                    logger.warning("Drift market data connection failed - no crypto prices")
                    self._drift_md = None
            except ImportError:
                logger.warning("driftpy not installed - no crypto prices")
                self._drift_md = None
            except Exception as e:
                logger.warning(f"Failed to initialize Drift market data: {e}")
                self._drift_md = None

        self._scanner = MarketScanner(self._gamma, self._clob, self.config.scanner, self.config.filters)
        await self._scanner.start()

        self._router = StrategyRouter(self.config)
        self._trade_logger = TradeLogger(self.config.logging)

        if self.config.mutual_exclusivity.enabled:
            self._mutual_exclusivity = MutualExclusivityEngine(self.config.mutual_exclusivity)

        self._execution = ExecutionEngine(self._clob, self.config)
        await self._execution.initialize()
        if self._execution.delta_manager:
            self._execution.delta_manager.on_change = self._save_positions
        await self._execution.start_delta_monitoring()

        # Hedges opened before a restart go back under DeltaManager
        for position in self._positions.values():
            await self._execution.track_existing_hedge(position)

        logger.info("All components initialized")

    async def _cleanup(self) -> None:
        """Close components in reverse init order."""
        if self._router:
            await self._router.close()
        if self._execution:
            await self._execution.close()
        if self._trade_logger:
            self._trade_logger.close()
        if self._scanner:
            await self._scanner.stop()
        if self._drift_md:
            await self._drift_md.disconnect()
        if self._gamma:
            await self._gamma.close()
        if self._clob:
            await self._clob.close()

    # Scanning and evaluation

    async def _scan_loop(self) -> None:
        """Route newly scanned markets and subscribe to Drift prices for the crypto ones."""
        while self._running:
            try:
                markets = await self._scanner.scan()
                active_ids = {m.id for m in markets}

                for market in markets:
                    if self._router.route(market) == StrategyType.NONE:
                        continue
                    if market.id not in self._monitored_markets:
                        self._monitored_markets[market.id] = market

                    if market.crypto_asset and self._drift_md:
                        symbol = normalize_symbol(market.crypto_asset)
                        if is_supported_symbol(symbol):
                            await self._drift_md.subscribe_ticker(symbol)

                # Drop markets the scanner stopped tracking (expired, closed)
                for market_id in list(self._monitored_markets):
                    if market_id not in active_ids:
                        del self._monitored_markets[market_id]
                        self._router.unassign_market(market_id)

                logger.debug(f"Monitoring {len(self._monitored_markets)} markets")

            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Scan error: {e}", exc_info=True)

            await self._sleep(self.config.scanner.scan_interval_seconds)

    async def _monitor_loop(self) -> None:
        """Keep evaluating monitored markets we don't hold a position in yet."""
        while self._running:
            held = self._markets_with_positions()
            now = utc_now()
            for market in list(self._monitored_markets.values()):
                if not self._running:
                    break
                if market.id in held or self._retry_after.get(market.id, now) > now:
                    continue
                try:
                    await self._evaluate_market(market)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"Error evaluating {market.slug}: {e}", exc_info=True)

            await self._sleep(MONITOR_INTERVAL_SECONDS)

    def _markets_with_positions(self) -> set[str]:
        return {
            p.market_id for p in self._positions.values()
            if p.status != PositionStatus.CLOSED
        }

    async def _evaluate_market(self, market: Market) -> None:
        """Run the market's assigned strategy and act on any signal it returns."""
        strategy = self._router.get_market_strategy(market.id)
        if not strategy:
            return

        # Fresh prices and order book before evaluating
        market = await self._scanner.refresh_market(market)
        if market.status != MarketStatus.ACTIVE:
            return
        self._monitored_markets[market.id] = market

        context = self._build_context(market)
        signal = await strategy.evaluate(context)
        if signal:
            await self._execute(signal)

    def _build_context(self, market: Market) -> StrategyContext:
        current_price, history = None, []
        if market.crypto_asset and self._drift_md:
            symbol = normalize_symbol(market.crypto_asset)
            if is_supported_symbol(symbol):
                current_price = self._drift_md.get_price(symbol)
                history = self._price_history.get(symbol, [])

        related: list[Market] = []
        if self._mutual_exclusivity:
            group = self._mutual_exclusivity.find_related_markets(market, list(self._monitored_markets.values()))
            if group:
                related = group.related_markets

        return StrategyContext(
            market=market,
            current_positions=[p for p in self._positions.values() if p.market_id == market.id],
            current_price=current_price,
            historical_prices=history,
            related_markets=related,
        )

    async def _execute(self, signal: StrategySignal) -> Optional[Position]:
        """
        Size a signal and place its entry order. Returns the PENDING position,
        or None if nothing was placed.

        There is no risk sizing: every trade uses the fixed USD size from config.
        """
        now = utc_now()
        if self._backoff_until and now < self._backoff_until:
            remaining = (self._backoff_until - now).total_seconds()
            logger.warning(f"Cloudflare backoff active, skipping {signal.market.slug} ({remaining:.0f}s left)")
            await self._signal_failed(signal)
            return None

        if signal.market.id in self._markets_with_positions():
            logger.debug(f"Already holding {signal.market.slug}, ignoring signal")
            return None

        if signal.target_price <= 0 or signal.target_price >= 1:
            logger.warning(f"Signal for {signal.market.slug} has no usable price ({signal.target_price}), skipping")
            await self._signal_failed(signal)
            return None

        if self._last_order_time:
            elapsed = (now - self._last_order_time).total_seconds()
            cooldown = self.config.rate_limiting.order_cooldown_seconds
            if elapsed < cooldown:
                await asyncio.sleep(cooldown - elapsed)

        signal.target_size = self.config.fixed_trade_size_usd / signal.target_price

        if not self._clob.can_trade:
            logger.info(
                f"[read-only] Would {signal.side.value} ${self.config.fixed_trade_size_usd} of "
                f"{signal.market.slug} @ {signal.target_price} ({signal.strategy.name}: {signal.reason})"
            )
            self._trade_logger.log_signal_rejected(signal, "read_only", signal.market.question)
            return None

        logger.info(
            f"Executing signal: {signal.market.slug} -> {signal.side.value} "
            f"${self.config.fixed_trade_size_usd} @ {signal.target_price} ({signal.strategy.name})"
        )

        self._last_order_time = utc_now()
        result = await self._execution.execute_signal(signal)

        if not result.success or not result.position:
            error_msg = result.error_message or "Unknown error"
            self._trade_logger.log_trade_error(signal, error_msg, signal.market.question)
            logger.warning(f"Execution failed for {signal.market.slug}: {error_msg}")

            lowered = error_msg.lower()
            if "403" in error_msg or "blocked" in lowered or "cloudflare" in lowered:
                backoff = self.config.rate_limiting.cloudflare_backoff_seconds
                self._backoff_until = utc_now() + timedelta(seconds=backoff)
                logger.error(f"Looks like a Cloudflare block, backing off for {backoff}s")
            await self._signal_failed(signal)
            return None

        position = result.position
        self._positions[position.id] = position
        self._entry_signals[position.id] = signal
        self._save_positions()
        logger.info(f"Entry order placed for {signal.market.slug}: position {position.id} is pending")
        return position

    async def _signal_failed(self, signal: StrategySignal) -> None:
        """Let the strategy signal this market again, after a cooldown."""
        await self._release_market(signal.market.id, signal.strategy)

    async def _release_market(self, market_id: str, strategy_type: StrategyType) -> None:
        self._retry_after[market_id] = utc_now() + FAILED_SIGNAL_COOLDOWN
        strategy = self._router.get_strategy(strategy_type)
        if strategy:
            await strategy.on_signal_failed(market_id)

    async def _process_mutual_exclusivity(self, signal: StrategySignal) -> None:
        """Buy NO on the options the filled primary signal rules out."""
        if not self._mutual_exclusivity:
            return

        group = self._mutual_exclusivity.find_related_markets(
            signal.market, list(self._monitored_markets.values())
        )
        for no_signal in self._mutual_exclusivity.generate_complementary_signals(signal, group):
            await self._execute(no_signal)

    async def _on_price_update(self, symbol: str, price: Decimal, timestamp: datetime) -> None:
        """Drift price callback: append to the symbol's history, capped in size."""
        history = self._price_history.setdefault(normalize_symbol(symbol), [])
        history.append((timestamp, price))
        if len(history) > PRICE_HISTORY_MAX:
            del history[: len(history) - PRICE_HISTORY_MAX // 2]

    # Positions

    async def _position_loop(self) -> None:
        """Follow positions from the entry order until they're closed."""
        while self._running:
            for position in list(self._positions.values()):
                if not self._running:
                    break
                if position.status == PositionStatus.CLOSED:
                    continue
                try:
                    await self._check_position(position)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"Error checking position {position.id}: {e}", exc_info=True)

            closed = [pid for pid, p in self._positions.items() if p.status == PositionStatus.CLOSED]
            for position_id in closed:
                del self._positions[position_id]
                self._entry_signals.pop(position_id, None)
                self._hedge_attempts.pop(position_id, None)
            if closed:
                self._save_positions()

            await self._sleep(POSITION_CHECK_INTERVAL_SECONDS)

    async def _check_position(self, position: Position) -> None:
        if position.status == PositionStatus.PENDING:
            await self._check_entry(position)
            return

        # Take-profit or exit order resting on the book
        if position.take_profit_order_id:
            status = await self._clob.get_order_status(position.take_profit_order_id)
            if status == "filled":
                await self._close_position(position, position.take_profit_price, "take_profit")
                return
            if status == "cancelled":
                logger.warning(
                    f"Exit order {position.take_profit_order_id} for {position.id} was cancelled, "
                    f"position stays open"
                )
                position.take_profit_order_id = None
                self._save_positions()

        # hedge_size is only set once a hedge has been opened
        if position.hedge_side and position.hedge_size is None:
            if await self._retry_hedge(position):
                return

        market = await self._gamma.get_market_by_id(position.market_id)
        if market is None:
            return

        token_price = market.yes_price if position.outcome == "YES" else market.no_price
        if token_price > 0 or market.is_resolved:
            position.current_price = token_price

        if market.status != MarketStatus.ACTIVE:
            if market.is_resolved:
                await self._settle_position(position, market)
                return
            logger.debug(f"{market.slug} is closed but not resolved yet")
            # Resolution can take days; the hedge has no job left
            if position.has_open_hedge:
                await self._unwind_hedge(position)
            return

        if market.time_to_expiry_hours == 0:
            # The outcome is decided, only the resolution is pending. The hedge
            # has done its job, don't carry it past expiry.
            if position.has_open_hedge:
                await self._unwind_hedge(position)
            return

        if position.strategy == StrategyType.FAIR_VALUE and not position.take_profit_order_id:
            await self._check_fair_value_exit(position, market)

    async def _check_entry(self, position: Position) -> None:
        if not self._clob.can_trade:
            # Order lookups need the trading key
            return

        age = (utc_now() - position.opened_at).total_seconds()
        timed_out = age > self.config.entry_timeout_seconds
        outcome = await self._execution.follow_entry(position, timed_out)
        signal = self._entry_signals.get(position.id)

        if outcome == "unknown" and age > 3 * self.config.entry_timeout_seconds:
            if position.id not in self._unknown_entries_reported:
                self._unknown_entries_reported.add(position.id)
                logger.error(
                    f"Can't look up entry order {position.entry_order_id} for position {position.id}. "
                    f"Check it on Polymarket; if it's gone, remove the position from {POSITIONS_FILE}."
                )
            return

        if outcome == "cancelled":
            position.status = PositionStatus.CLOSED
            if signal:
                self._trade_logger.log_signal_rejected(signal, "entry_not_filled", signal.market.question)
            await self._release_market(position.market_id, position.strategy)
            logger.info(f"Entry for {position.id} expired unfilled, market released")
            return

        if outcome != "filled":
            return

        self._save_positions()
        question = signal.market.question if signal else ""
        if signal:
            self._trade_logger.log_trade_opened(position, signal, question)
        logger.info(f"Position opened: {position.id} ({position.strategy.name}, {position.size} shares)")

        strategy = self._router.get_strategy(position.strategy)
        if strategy:
            await strategy.on_position_opened(position)

        if position.hedge_side and not position.has_open_hedge:
            self._hedge_attempts[position.id] = 1
        if signal and signal.no_signals_for_related:
            await self._process_mutual_exclusivity(signal)

    async def _retry_hedge(self, position: Position) -> bool:
        """
        The entry filled but the hedge didn't go on. Try again a couple of
        times, then sell the position back rather than hold it unhedged.
        Returns True if the position was closed.
        """
        attempts = self._hedge_attempts.get(position.id, 0)
        if attempts >= MAX_HEDGE_ATTEMPTS:
            logger.error(f"Hedge for {position.id} failed {attempts} times, selling the position back")
            if position.take_profit_order_id:
                await self._execution.cancel_order(position.take_profit_order_id)
                position.take_profit_order_id = None
            result = await self._execution.close_position(position)
            if result.success:
                await self._close_position(position, position.current_price, "hedge_failed")
                return True
            return False

        self._hedge_attempts[position.id] = attempts + 1
        result = await self._execution.open_hedge(position)
        if result.success:
            self._save_positions()
        return False

    async def _check_fair_value_exit(self, position: Position, market: Market) -> None:
        strategy = self._router.get_strategy(StrategyType.FAIR_VALUE)
        if not isinstance(strategy, FairValueStrategy):
            return

        should_exit, exit_price = strategy.should_exit_position(position, self._build_context(market))
        if not should_exit or exit_price is None or exit_price <= 0:
            return

        result = await self._execution.place_take_profit(position, exit_price, market.neg_risk)
        if result.success:
            position.take_profit_order_id = result.order_id
            position.take_profit_price = exit_price
            self._save_positions()
            logger.info(f"Fair value exit order placed for {position.id}: SELL @ {exit_price}")
        else:
            logger.warning(f"Fair value exit order failed for {position.id}: {result.error_message}")

    async def _settle_position(self, position: Position, market: Market) -> None:
        """The market has resolved: book the result at the final price (1 or 0)."""
        if position.take_profit_order_id:
            await self._execution.cancel_order(position.take_profit_order_id)
        await self._close_position(position, position.current_price, "market_resolved")
        if position.status == PositionStatus.CLOSED:
            if self._scanner:
                self._scanner.forget(market.id)
            self._monitored_markets.pop(market.id, None)

    async def _unwind_hedge(self, position: Position) -> None:
        result = await self._execution.close_hedge(position)
        if result.success:
            self._save_positions()
        else:
            logger.error(
                f"Could not close the hedge for {position.id}: {result.error_message}. "
                f"Will retry; close it by hand on Drift if this keeps failing."
            )

    async def _close_position(self, position: Position, exit_price: Optional[Decimal], reason: str) -> None:
        if position.has_open_hedge:
            await self._unwind_hedge(position)
            if position.has_open_hedge:
                # Keep the position around so the next pass retries the hedge
                return

        position.exit_price = exit_price if exit_price is not None else position.current_price
        position.status = PositionStatus.CLOSED
        position.closed_at = utc_now()
        position.take_profit_order_id = None
        self._save_positions()

        market = self._monitored_markets.get(position.market_id)
        self._trade_logger.log_trade_closed(position, reason, market.question if market else "")
        logger.info(
            f"Position {position.id} closed ({reason}): "
            f"{position.avg_entry_price} -> {position.exit_price}, PnL ${position.realized_pnl:.2f}"
        )

        strategy = self._router.get_strategy(position.strategy)
        if strategy:
            await strategy.on_position_closed(position)

    def get_status(self) -> dict:
        """Snapshot of bot state for the periodic status line."""
        delta_stats = {}
        if self._execution and self._execution.delta_manager:
            dm = self._execution.delta_manager
            delta_stats = {
                "is_running": dm.is_running,
                "tracked_positions": len(dm.tracked_positions),
                "positions": dm.get_all_positions_status(),
            }

        return {
            "running": self._running,
            "monitored_markets": len(self._monitored_markets),
            "open_positions": len(self._positions),
            "strategy_assignments": self._router.get_strategy_stats() if self._router else {},
            "classification": self._scanner.get_classification_stats() if self._scanner else {},
            "delta_management": delta_stats,
        }


def setup_logging(config: Config) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if config.logging.app_log_file:
        log_path = Path(config.logging.app_log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, config.logging.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
    # One line per HTTP request is too much at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def main() -> None:
    config = load_config()
    setup_logging(config)

    bot = TradingBot(config)
    stop_requested = asyncio.Event()

    # add_signal_handler isn't available on Windows; there Ctrl+C cancels
    # this coroutine and the finally block below still runs
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_requested.set)

    try:
        await bot.start()
        while bot.is_running:
            try:
                await asyncio.wait_for(stop_requested.wait(), timeout=60)
                logger.info("Shutdown signal received")
                break
            except asyncio.TimeoutError:
                pass

            status = bot.get_status()
            classification = status["classification"]
            logger.info(
                f"Status: active={status['monitored_markets']}, "
                f"positions={status['open_positions']}, "
                f"continuous={classification.get('continuous', 0)}, "
                f"scheduled={classification.get('scheduled', 0)}, "
                f"skipped={classification.get('skipped', 0)}, "
                f"delta_tracked={status['delta_management'].get('tracked_positions', 0)}"
            )
    finally:
        await bot.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
