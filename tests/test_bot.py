"""
End-to-end run of the bot's loops against fake Polymarket APIs: scan, route,
evaluate, place the entry, wait for the fill, follow the take-profit and
settle.
"""
import json
from datetime import timedelta
from decimal import Decimal

import pytest

import main
from config.settings import Config
from connectors.polymarket.clob import OrderState
from core.router import StrategyRouter
from core.scanner import MarketScanner
from core.trade_logger import TradeLogger
from execution.engine import ExecutionEngine
from main import TradingBot
from models.domain import MarketStatus, OrderBook, PositionStatus, StrategyType, TradeResult
from factories import make_market


class FakeGamma:
    def __init__(self, markets):
        self.markets = {m.id: m for m in markets}

    async def get_markets(self, **kwargs):
        return list(self.markets.values())

    async def get_market_by_id(self, market_id):
        return self.markets.get(market_id)

    async def close(self):
        pass


class FakeClob:
    def __init__(self, can_trade=True):
        self.can_trade = can_trade
        self.orders = {}
        self.states = {}

    async def get_order_book(self, token_id):
        return OrderBook(
            bids=[(Decimal("0.40"), Decimal("500"))],
            asks=[(Decimal("0.46"), Decimal("500"))],
        )

    async def place_limit_order(self, token_id, side, price, size, neg_risk=None):
        order_id = f"order-{len(self.orders) + 1}"
        self.orders[order_id] = (token_id, side, price, size)
        self.states[order_id] = OrderState("open", size, Decimal("0"))
        return TradeResult(success=True, order_id=order_id, filled_price=price)

    def fill(self, order_id):
        size = self.states[order_id].original_size
        self.states[order_id] = OrderState("filled", size, size)

    async def get_order(self, order_id):
        return self.states.get(order_id)

    async def get_order_status(self, order_id):
        state = self.states.get(order_id)
        return state.status if state else None

    async def cancel_order(self, order_id):
        state = self.states[order_id]
        self.states[order_id] = OrderState("cancelled", state.original_size, state.size_matched)
        return True

    async def close(self):
        pass


@pytest.fixture
async def bot(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "POSITIONS_FILE", tmp_path / "positions.json")
    config = Config()
    config.fixed_trade_size_usd = Decimal("10")
    config.logging.trade_log_file = str(tmp_path / "trades.log")
    config.scanner.min_volume_24h = Decimal("0")
    config.scanner.min_liquidity = Decimal("0")

    market = make_market("Will it rain in Paris tomorrow?", market_id="rain", yes_price="0.43", no_price="0.57")
    gamma, clob = FakeGamma([market]), FakeClob()

    bot = TradingBot(config)
    bot._gamma, bot._clob = gamma, clob
    bot._scanner = MarketScanner(gamma, clob, config.scanner, config.filters)
    await bot._scanner.start()
    bot._router = StrategyRouter(config)
    bot._trade_logger = TradeLogger(config.logging)
    bot._execution = ExecutionEngine(clob, config)
    await bot._execution.initialize()
    return bot


async def place_entry(bot):
    markets = await bot._scanner.scan()
    assert [m.id for m in markets] == ["rain"]
    assert bot._router.route(markets[0]) == StrategyType.MARKET_MAKING
    bot._monitored_markets["rain"] = markets[0]

    await bot._evaluate_market(markets[0])
    positions = list(bot._positions.values())
    assert len(positions) == 1
    return positions[0]


async def open_position(bot):
    position = await place_entry(bot)
    bot._clob.fill(position.entry_order_id)
    await bot._check_position(position)
    assert position.status == PositionStatus.OPEN
    return position


def trade_events(tmp_path):
    return [json.loads(line)["event"] for line in open(tmp_path / "trades.log")]


async def test_market_making_round_trip(bot, tmp_path):
    position = await place_entry(bot)
    clob = bot._clob

    # Entry one tick above the best bid; nothing else until it fills
    assert position.status == PositionStatus.PENDING
    assert clob.orders["order-1"][2] == Decimal("0.41")
    await bot._check_position(position)
    assert position.status == PositionStatus.PENDING
    assert len(clob.orders) == 1

    # Holding a pending entry means the market isn't traded again
    await bot._evaluate_market(bot._monitored_markets["rain"])
    assert len(clob.orders) == 1

    clob.fill("order-1")
    await bot._check_position(position)
    assert position.status == PositionStatus.OPEN
    assert position.size == Decimal("10") / Decimal("0.41")
    tp = clob.orders[position.take_profit_order_id]
    assert tp[1].value == "SELL" and tp[2] == Decimal("0.45")

    clob.fill(position.take_profit_order_id)
    await bot._check_position(position)
    assert position.status == PositionStatus.CLOSED
    assert position.exit_price == Decimal("0.45")
    assert position.realized_pnl == pytest.approx(Decimal("0.04") * position.size)
    assert trade_events(tmp_path) == ["TRADE_OPENED", "TRADE_CLOSED"]


async def test_unfilled_entry_expires_and_releases_the_market(bot, tmp_path):
    position = await place_entry(bot)
    position.opened_at -= timedelta(seconds=bot.config.entry_timeout_seconds + 1)

    await bot._check_position(position)
    assert position.status == PositionStatus.CLOSED
    assert bot._clob.states["order-1"].status == "cancelled"
    assert trade_events(tmp_path) == ["SIGNAL_REJECTED"]
    # The strategy may signal it again after the cooldown
    strategy = bot._router.get_strategy(StrategyType.MARKET_MAKING)
    assert "rain" not in strategy._triggered_markets
    assert "rain" in bot._retry_after


async def test_cancelled_tp_leaves_position_open(bot):
    position = await open_position(bot)
    await bot._clob.cancel_order(position.take_profit_order_id)

    await bot._check_position(position)
    assert position.status == PositionStatus.OPEN
    assert position.take_profit_order_id is None


async def test_closed_market_waits_for_resolution(bot):
    position = await open_position(bot)
    market = bot._gamma.markets["rain"]
    market.status = MarketStatus.CLOSED

    # Closed but prices not final yet: keep waiting
    await bot._check_position(position)
    assert position.status == PositionStatus.OPEN

    # Resolved against us: booked at 0, not at the last traded price
    market.yes_token.price = Decimal("0")
    market.no_token.price = Decimal("1")
    await bot._check_position(position)
    assert position.status == PositionStatus.CLOSED
    assert position.exit_price == Decimal("0")
    assert "rain" not in bot._monitored_markets


async def test_positions_survive_a_restart(bot, tmp_path):
    pending = await place_entry(bot)

    # Every change is saved straight away, no shutdown needed
    restarted = TradingBot(bot.config)
    restarted._load_positions()
    loaded = restarted._positions[pending.id]
    assert loaded.status == PositionStatus.PENDING
    assert loaded.entry_order_id == pending.entry_order_id
    assert loaded.strategy == StrategyType.MARKET_MAKING


async def test_read_only_mode_logs_instead_of_trading(bot, tmp_path):
    bot._clob.can_trade = False
    markets = await bot._scanner.scan()
    bot._router.route(markets[0])
    await bot._evaluate_market(markets[0])

    assert bot._positions == {}
    assert bot._clob.orders == {}
    entry = json.loads(open(tmp_path / "trades.log").readline())
    assert (entry["event"], entry["rejection_reason"]) == ("SIGNAL_REJECTED", "read_only")


async def test_stop_is_safe_to_call_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "POSITIONS_FILE", tmp_path / "positions.json")
    bot = TradingBot(Config())
    await bot.stop()
    await bot.stop()


async def test_unhedgeable_position_is_sold_back(bot):
    position = await open_position(bot)
    # Pretend this position needed a hedge that Drift keeps refusing
    position.hedge_symbol, position.hedge_side = "BTC", position.hedge_side or main.OrderSide.SELL
    tp_order = position.take_profit_order_id
    sold = []

    async def failing_hedge(p):
        return TradeResult(success=False, error_message="rpc down")

    async def market_sell(p):
        sold.append(p.id)
        return TradeResult(success=True)

    bot._execution.open_hedge = failing_hedge
    bot._execution.close_position = market_sell
    for _ in range(main.MAX_HEDGE_ATTEMPTS + 1):
        await bot._check_position(position)

    assert sold == [position.id]
    assert position.status == PositionStatus.CLOSED
    assert bot._clob.states[tp_order].status == "cancelled"


async def test_fifty_fifty_resolution_settles(bot):
    position = await open_position(bot)
    market = bot._gamma.markets["rain"]
    market.status = MarketStatus.CLOSED
    market.yes_token.price = market.no_token.price = Decimal("0.5")

    await bot._check_position(position)
    assert position.status == PositionStatus.CLOSED
    assert position.exit_price == Decimal("0.5")


async def test_hedge_is_closed_while_waiting_for_resolution(bot):
    position = await open_position(bot)
    position.hedge_symbol, position.hedge_side = "BTC", main.OrderSide.SELL
    position.hedge_size, position.hedge_base_size = Decimal("50"), Decimal("0.0005")
    closed = []

    async def close_hedge(p):
        closed.append(p.id)
        p.hedge_base_size = None
        return TradeResult(success=True)

    bot._execution.close_hedge = close_hedge
    bot._gamma.markets["rain"].status = MarketStatus.CLOSED
    await bot._check_position(position)

    assert closed == [position.id]
    assert position.status == PositionStatus.OPEN
