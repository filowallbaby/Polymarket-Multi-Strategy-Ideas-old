from decimal import Decimal

import pytest

from execution.delta_manager import DeltaManager, DeltaManagerConfig
from models.domain import OrderSide, Position, PositionStatus, TradeResult


class FakeDrift:
    def __init__(self, price="100", succeed=True):
        self.price = Decimal(price)
        self.succeed = succeed
        self.orders = []

    async def get_oracle_price(self, symbol):
        return self.price

    async def place_order(self, symbol, side, order_type, quantity, price=None, leverage=None,
                          base_size=None, reduce_only=False):
        self.orders.append((symbol, side, quantity, reduce_only))
        if not self.succeed:
            return TradeResult(success=False, error_message="rejected")
        return TradeResult(success=True, order_id="o1", filled_size=quantity / self.price)


def hedged_position():
    # 0.5 tokens short, opened at 100: a $50 hedge
    return Position(
        id="p1", market_id="m1", token_id="t1", outcome="YES",
        size=Decimal("20"), avg_entry_price=Decimal("0.5"),
        status=PositionStatus.HEDGED, hedge_symbol="BTC", hedge_side=OrderSide.SELL,
        hedge_size=Decimal("50"), hedge_base_size=Decimal("0.5"),
    )


async def make_manager(drift, **config):
    manager = DeltaManager(drift, DeltaManagerConfig(**config))
    position = hedged_position()
    await manager.register_position(position, Decimal("100"))
    return manager, position


async def test_small_moves_are_left_alone():
    drift = FakeDrift("100.5")
    manager, _ = await make_manager(drift)
    assert await manager.check_and_rebalance() == 0
    assert drift.orders == []


async def test_short_hedge_is_reduced_when_price_rises():
    drift = FakeDrift("110")
    manager, position = await make_manager(drift)

    assert await manager.check_and_rebalance() == 1
    symbol, side, quantity, reduce_only = drift.orders[0]
    # 0.5 BTC short is now worth $55 against a $50 target: buy back $5
    assert (symbol, side, quantity) == ("BTC", OrderSide.BUY, Decimal("5"))
    # The new size is written back to the position, so it gets saved
    assert position.hedge_base_size * Decimal("110") == pytest.approx(Decimal("50"))


async def test_short_hedge_is_increased_when_price_falls():
    drift = FakeDrift("90")
    manager, position = await make_manager(drift)

    await manager.check_and_rebalance()
    symbol, side, quantity, reduce_only = drift.orders[0]
    assert (side, quantity, reduce_only) == (OrderSide.SELL, Decimal("5"), False)
    assert position.hedge_base_size * Decimal("90") == pytest.approx(Decimal("50"))


async def test_gives_up_after_repeated_failures():
    drift = FakeDrift("110", succeed=False)
    manager, _ = await make_manager(drift, max_rebalance_attempts=2)

    await manager.check_and_rebalance()
    assert "p1" in manager.tracked_positions
    await manager.check_and_rebalance()
    assert "p1" not in manager.tracked_positions


async def test_closed_positions_are_dropped():
    drift = FakeDrift("110")
    manager, position = await make_manager(drift)
    position.status = PositionStatus.CLOSED

    await manager.check_and_rebalance()
    assert manager.tracked_positions == {}
    assert drift.orders == []


async def test_refuses_positions_without_a_hedge():
    manager = DeltaManager(FakeDrift())
    position = hedged_position()
    position.hedge_base_size = None
    with pytest.raises(ValueError):
        await manager.register_position(position, Decimal("100"))


async def test_target_survives_a_restart():
    # The hedge was resized after a big move; a fresh DeltaManager must still
    # aim for the original $50, not for today's value of the resized hedge
    drift = FakeDrift("200")
    position = hedged_position()
    position.hedge_base_size = Decimal("0.25")
    manager = DeltaManager(drift)
    await manager.register_position(position, Decimal("100"))
    assert manager.tracked_positions["p1"].target_notional == Decimal("50")
    assert await manager.check_and_rebalance() == 0


async def test_close_waits_for_a_rebalance_in_flight():
    import asyncio
    drift = FakeDrift("90")
    manager, position = await make_manager(drift)

    rebalance = asyncio.create_task(manager.check_and_rebalance())
    await asyncio.sleep(0)
    await manager.unregister_position("p1")
    await rebalance
    # unregister only returned once the rebalance had written its size back
    assert position.hedge_base_size * Decimal("90") == pytest.approx(Decimal("50"))
    assert manager.tracked_positions == {}
