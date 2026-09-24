"""
Keeps Drift hedges at their target USD notional.

A hedge is opened for a fixed notional (stake x hedge_leverage). As the
underlying moves, the same number of tokens is worth more or less, so the
hedge drifts away from the exposure it's meant to cover. Every
rebalance_interval_seconds we compare the hedge's current value with its
target and trade the difference once it's off by more than
drift_threshold_pct.

The token count lives on the position (position.hedge_base_size), so it's
saved with the position and closing the hedge always sees the current size.
The target is the notional at entry (position.hedge_size), which is saved too,
so it survives restarts.
"""
from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Callable, Optional

from models.domain import OrderSide, Position, PositionStatus, utc_now

if TYPE_CHECKING:
    from connectors.drift.executor import DriftTradeExecutor


logger = logging.getLogger(__name__)


@dataclass
class DeltaManagerConfig:
    rebalance_interval_seconds: int = 30
    drift_threshold_pct: Decimal = Decimal("1.0")  # percent
    max_rebalance_attempts: int = 3  # consecutive failures before we give up on a hedge


@dataclass
class TrackedHedge:
    position: Position
    target_notional: Decimal  # USD
    entry_price: Decimal
    last_price: Decimal
    drift_threshold_pct: Decimal
    rebalance_count: int = 0
    failed_attempts: int = 0
    last_rebalance: Optional[datetime] = None

    @property
    def base_size(self) -> Decimal:
        return self.position.hedge_base_size or Decimal("0")

    def drift_pct(self, price: Decimal) -> Decimal:
        """How far the hedge's value is from its target, in percent."""
        if self.target_notional <= 0:
            return Decimal("0")
        return abs(self.base_size * price - self.target_notional) / self.target_notional * 100

    def status(self) -> dict:
        side = self.position.hedge_side
        return {
            "position_id": self.position.id,
            "symbol": self.position.hedge_symbol,
            "side": side.value if side else None,
            "target_notional": str(self.target_notional),
            "base_size": str(self.base_size),
            "entry_price": str(self.entry_price),
            "last_price": str(self.last_price),
            "drift_pct": f"{self.drift_pct(self.last_price):.2f}",
            "rebalances": self.rebalance_count,
            "last_rebalance": self.last_rebalance.isoformat() if self.last_rebalance else None,
        }


class DeltaManager:
    def __init__(self, drift_executor: DriftTradeExecutor, config: Optional[DeltaManagerConfig] = None):
        self._drift = drift_executor
        self.config = config or DeltaManagerConfig()
        self._hedges: dict[str, TrackedHedge] = {}
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        # Called after a hedge is resized, so the new size can be saved
        self.on_change: Optional[Callable[[], None]] = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def tracked_positions(self) -> dict[str, TrackedHedge]:
        return dict(self._hedges)

    async def register_position(
        self,
        position: Position,
        hedge_price: Decimal,
        drift_threshold: Optional[Decimal] = None,
    ) -> None:
        """
        Start tracking a position's open hedge.

        The target is position.hedge_size, the notional at entry; without it,
        the hedge's value at `hedge_price`. `drift_threshold` (a fraction,
        0.01 = 1%) overrides the configured threshold for this hedge.
        """
        if not position.has_open_hedge or not position.hedge_symbol or not position.hedge_side or hedge_price <= 0:
            raise ValueError(f"Position {position.id} has no open hedge to track")

        threshold_pct = drift_threshold * 100 if drift_threshold else self.config.drift_threshold_pct
        async with self._lock:
            self._hedges[position.id] = TrackedHedge(
                position=position,
                target_notional=position.hedge_size or position.hedge_base_size * hedge_price,
                entry_price=hedge_price,
                last_price=hedge_price,
                drift_threshold_pct=threshold_pct,
            )
        logger.info(
            f"Tracking hedge for {position.id}: {position.hedge_side.value} {position.hedge_base_size} "
            f"{position.hedge_symbol} @ {hedge_price}"
        )

    async def unregister_position(self, position_id: str) -> None:
        async with self._lock:
            if self._hedges.pop(position_id, None):
                logger.info(f"Stopped tracking hedge for {position_id}")

    async def start_monitoring(self) -> None:
        if self.is_running:
            return
        self._task = asyncio.create_task(self._monitor_loop())

    async def stop_monitoring(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def get_all_positions_status(self) -> list[dict]:
        return [hedge.status() for hedge in self._hedges.values()]

    async def _monitor_loop(self) -> None:
        while True:
            try:
                await self.check_and_rebalance()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Delta check failed: {e}")
            await asyncio.sleep(self.config.rebalance_interval_seconds)

    async def check_and_rebalance(self) -> int:
        """Check every tracked hedge once and rebalance the ones that drifted. Returns how many were adjusted."""
        adjusted = 0
        async with self._lock:
            for position_id, hedge in list(self._hedges.items()):
                position = hedge.position
                if position.status == PositionStatus.CLOSED or not position.has_open_hedge:
                    del self._hedges[position_id]
                    continue

                price = await self._drift.get_oracle_price(position.hedge_symbol)
                if price is None or price <= 0:
                    logger.debug(f"No oracle price for {position.hedge_symbol}, skipping {position_id}")
                    continue
                hedge.last_price = price

                if hedge.drift_pct(price) < hedge.drift_threshold_pct:
                    continue

                if await self._rebalance(hedge, price):
                    adjusted += 1
                    hedge.failed_attempts = 0
                else:
                    hedge.failed_attempts += 1
                    if hedge.failed_attempts >= self.config.max_rebalance_attempts:
                        logger.error(
                            f"Giving up on rebalancing {position_id} after "
                            f"{hedge.failed_attempts} failed attempts, hedge left as is"
                        )
                        del self._hedges[position_id]
        return adjusted

    async def _rebalance(self, hedge: TrackedHedge, price: Decimal) -> bool:
        position = hedge.position
        current_notional = hedge.base_size * price
        diff = hedge.target_notional - current_notional
        # Positive diff: the hedge is too small, add on its own side.
        # Negative: too big, trade the other way.
        adding = diff > 0
        side = position.hedge_side if adding else (
            OrderSide.BUY if position.hedge_side == OrderSide.SELL else OrderSide.SELL
        )

        logger.info(
            f"Rebalancing {position.id}: {position.hedge_symbol} hedge worth ${current_notional:.2f}, "
            f"target ${hedge.target_notional:.2f} -> {side.value} ${abs(diff):.2f}"
        )

        result = await self._drift.place_order(
            symbol=position.hedge_symbol,
            side=side,
            order_type="MARKET",
            quantity=abs(diff),
        )
        if not result.success:
            if "minimum order size" in (result.error_message or ""):
                # Too small to trade yet, it'll go through once the drift grows
                logger.debug(f"Rebalance for {position.id} below Drift's minimum size, waiting")
                return True
            logger.warning(f"Rebalance order failed for {position.id}: {result.error_message}")
            return False

        # The executor rounds to Drift's step size, so use what was actually sent
        traded = result.filled_size if result.filled_size > 0 else abs(diff) / price
        position.hedge_base_size = hedge.base_size + (traded if adding else -traded)
        hedge.rebalance_count += 1
        hedge.last_rebalance = utc_now()
        if self.on_change:
            self.on_change()
        return True
