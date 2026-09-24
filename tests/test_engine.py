from decimal import Decimal

import pytest

from config.settings import Config
from connectors.polymarket.clob import OrderState
from execution.engine import ExecutionEngine, hedge_side_for
from models.domain import (
    MarketCategory, OrderSide, Position, PositionStatus, StrategySignal, StrategyType, TradeResult,
)
from factories import make_market


class FakeClob:
    def __init__(self):
        self.limit_orders = []
        self.market_orders = []
        self.cancelled = []
        self.states = {}

    async def place_limit_order(self, token_id, side, price, size, neg_risk=None):
        order_id = f"poly-{len(self.limit_orders) + 1}"
        self.limit_orders.append((token_id, side, price, size))
        self.states[order_id] = OrderState("open", size, Decimal("0"))
        return TradeResult(success=True, order_id=order_id, filled_price=price)

    async def place_market_order(self, token_id, side, amount, neg_risk=None):
        self.market_orders.append((token_id, side, amount))
        return TradeResult(success=True, order_id="poly-mkt")

    async def get_order(self, order_id):
        return self.states.get(order_id)

    async def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        state = self.states[order_id]
        self.states[order_id] = OrderState("cancelled", state.original_size, state.size_matched)
        return True


class FakeDrift:
    def __init__(self, succeed=True):
        self.orders = []
        self.succeed = succeed

    async def place_order(self, symbol, side, order_type, quantity, price=None, leverage=None,
                          base_size=None, reduce_only=False):
        self.orders.append((symbol, side, quantity, base_size, reduce_only))
        if not self.succeed:
            return TradeResult(success=False, error_message="rpc down")
        base = base_size if base_size is not None else (quantity / Decimal("100000")).quantize(Decimal("0.0001"))
        return TradeResult(success=True, order_id="sig", filled_size=base, filled_price=Decimal("100000"))

    async def get_oracle_price(self, symbol):
        return Decimal("100000")


@pytest.mark.parametrize("question, outcome, side", [
    ("Will Bitcoin be above $110,000 on Friday?", "YES", OrderSide.SELL),
    ("Will Bitcoin be above $110,000 on Friday?", "NO", OrderSide.BUY),
    ("Will Bitcoin be below $90,000 on Friday?", "YES", OrderSide.BUY),
    ("Will Bitcoin reach $120,000 in December?", "YES", OrderSide.SELL),
    ("Will Bitcoin dip to $80,000 in December?", "YES", OrderSide.BUY),
    ("Will Bitcoin dip to $80,000 in December?", "NO", OrderSide.SELL),
    ("Will the Bitcoin ETF be approved?", "YES", None),
])
def test_hedge_side(question, outcome, side):
    assert hedge_side_for(make_market(question), outcome) == side


def btc_signal(question="Will Bitcoin be above $110,000 on Friday?", outcome="YES", take_profit=None):
    market = make_market(question, category=MarketCategory.CRYPTO, crypto_asset="BTCUSDT")
    token = market.yes_token if outcome == "YES" else market.no_token
    return StrategySignal(
        market=market,
        strategy=StrategyType.FAIR_VALUE,
        side=OrderSide.BUY,
        token_id=token.token_id,
        target_price=Decimal("0.40"),
        target_size=Decimal("25"),
        requires_hedge=True,
        hedge_exchange="drift",
        hedge_symbol="BTCUSDT",
        take_profit_price=take_profit,
    )


def make_engine(with_drift=True, drift_ok=True):
    config = Config()
    config.fixed_trade_size_usd = Decimal("10")
    config.hedge_leverage = 5
    engine = ExecutionEngine(FakeClob(), config)
    if with_drift:
        engine._drift_executor = FakeDrift(succeed=drift_ok)
    return engine


def fill(engine, position, matched=None, status="filled"):
    state = engine.clob.states[position.entry_order_id]
    engine.clob.states[position.entry_order_id] = OrderState(
        status, state.original_size, state.original_size if matched is None else Decimal(matched)
    )


async def test_hedged_signal_is_refused_without_drift():
    engine = make_engine(with_drift=False)
    result = await engine.execute_signal(btc_signal())
    assert not result.success
    assert engine.clob.limit_orders == []


async def test_signal_with_unreadable_direction_is_refused():
    engine = make_engine()
    result = await engine.execute_signal(btc_signal(question="Will the Bitcoin ETF be approved?"))
    assert not result.success
    assert engine.clob.limit_orders == []


async def test_nothing_is_hedged_until_the_entry_fills():
    engine = make_engine()
    result = await engine.execute_signal(btc_signal(outcome="NO", take_profit=Decimal("0.45")))
    position = result.position

    assert position.status == PositionStatus.PENDING
    assert position.hedge_side == OrderSide.BUY
    assert await engine.follow_entry(position, timed_out=False) == "pending"
    assert engine._drift_executor.orders == []
    assert len(engine.clob.limit_orders) == 1  # no TP yet

    fill(engine, position)
    assert await engine.follow_entry(position, timed_out=False) == "filled"
    assert position.status == PositionStatus.HEDGED
    assert position.size == Decimal("25")
    symbol, side, quantity, _, reduce_only = engine._drift_executor.orders[0]
    assert (symbol, side, quantity, reduce_only) == ("BTC", OrderSide.BUY, Decimal("50"), False)
    assert position.hedge_base_size == Decimal("0.0005")
    # TP placed as a SELL once the tokens are there
    assert engine.clob.limit_orders[1][1:3] == (OrderSide.SELL, Decimal("0.45"))


async def test_timed_out_entry_keeps_the_partial_fill():
    engine = make_engine()
    position = (await engine.execute_signal(btc_signal())).position
    fill(engine, position, matched="10", status="open")

    assert await engine.follow_entry(position, timed_out=True) == "filled"
    assert engine.clob.cancelled == ["poly-1"]
    assert position.size == Decimal("10")
    # Hedge scaled to the 10 of 25 shares that filled
    assert engine._drift_executor.orders[0][2] == Decimal("20")


async def test_timed_out_entry_with_no_fill_is_cancelled():
    engine = make_engine()
    position = (await engine.execute_signal(btc_signal())).position
    assert await engine.follow_entry(position, timed_out=True) == "cancelled"
    assert engine._drift_executor.orders == []


async def test_failed_hedge_leaves_the_position_open_and_unhedged():
    engine = make_engine(drift_ok=False)
    position = (await engine.execute_signal(btc_signal())).position
    fill(engine, position)

    assert await engine.follow_entry(position, timed_out=False) == "filled"
    assert position.status == PositionStatus.OPEN
    assert position.hedge_size is None and not position.has_open_hedge


async def test_positions_are_always_closed_with_a_sell():
    engine = make_engine()
    position = Position(
        id="p1", market_id="m1", token_id="m1-no", outcome="NO",
        size=Decimal("25"), avg_entry_price=Decimal("0.4"),
    )

    await engine.place_take_profit(position, Decimal("0.45"))
    await engine.close_position(position)

    assert engine.clob.limit_orders[0][1] == OrderSide.SELL
    token_id, side, amount = engine.clob.market_orders[0]
    # Market sells are sized in shares, not dollars
    assert (token_id, side, amount) == ("m1-no", OrderSide.SELL, Decimal("25"))


async def test_close_hedge_trades_the_exact_size():
    engine = make_engine()
    position = Position(
        id="p1", market_id="m1", token_id="t", outcome="YES",
        size=Decimal("25"), avg_entry_price=Decimal("0.4"), status=PositionStatus.HEDGED,
        hedge_symbol="BTC", hedge_side=OrderSide.SELL,
        hedge_size=Decimal("50"), hedge_base_size=Decimal("0.000625"), hedge_entry_price=Decimal("80000"),
    )
    result = await engine.close_hedge(position)

    assert result.success
    symbol, side, _, base_size, reduce_only = engine._drift_executor.orders[0]
    assert (symbol, side, base_size, reduce_only) == ("BTC", OrderSide.BUY, Decimal("0.000625"), False)
    assert not position.has_open_hedge
    assert position.status == PositionStatus.OPEN
