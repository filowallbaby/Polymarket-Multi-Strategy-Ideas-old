"""Offline tests for the Gamma parser, Drift symbols/executor and the IB ticker handling."""
import asyncio
import math
from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

import connectors.drift.executor as drift_executor
import connectors.drift.market_data as drift_market_data
from connectors.drift.executor import DriftTradeConfig, DriftTradeExecutor
from connectors.drift.market_data import DriftMarketConfig, DriftMarketDataClient
from connectors.drift.symbols import get_drift_market_index, normalize_symbol
from connectors.ib.market_data import IBConfig, IBMarketDataClient, _bar_time
from connectors.polymarket.gamma import GammaClient
from models.domain import MarketCategory, OrderSide


@pytest.fixture
def gamma():
    return GammaClient()


# Gamma category detection

@pytest.mark.parametrize("question", [
    "Will the solution be approved whether or not the federal budget passes?",
    "Will Elon tweet lol more than 10 times this week?",
    "Will Stockholm host the event?",
])
def test_category_keywords_need_whole_words(gamma, question):
    assert gamma._detect_category(question, []) == MarketCategory.OTHER


@pytest.mark.parametrize("question, expected", [
    ("Will ETH hit $5k in 2025?", MarketCategory.CRYPTO),
    ("Will Bitcoin's price double?", MarketCategory.CRYPTO),
    ("Will the S&P 500 close higher on Friday?", MarketCategory.FINANCE),
    ("S&P500 above 6000 by June?", MarketCategory.FINANCE),
    ("Will the Fed cut interest rates in March?", MarketCategory.FINANCE),
    ("Who will win the 2028 US presidential election?", MarketCategory.ELECTIONS),
    ("Will the Lakers win the NBA Finals?", MarketCategory.SPORTS),
])
def test_category_detection(gamma, question, expected):
    assert gamma._detect_category(question, []) == expected


@pytest.mark.parametrize("question", [
    "LoL: T1 vs Gen.G (BO5) - Worlds 2025 Final",
    "League of Legends World Championship winner?",
    "Will Team Spirit win The International (Dota 2)?",
    "Counter-Strike: Vitality vs NAVI, who wins the map?",
    "Valorant Champions 2025 winner?",
    "Will G2 win the LEC summer split?",
])
def test_esports_questions(gamma, question):
    assert gamma._detect_category(question, []) == MarketCategory.ESPORTS


@pytest.mark.parametrize("question", [
    "Will Nvidia beat earnings estimates in Q3?",
    "Tesla Q2 EPS above $0.60?",
    "Will Apple stock rise after its quarterly results?",
    "Will Microsoft raise revenue guidance?",
])
def test_earnings_questions(gamma, question):
    assert gamma._detect_category(question, []) == MarketCategory.EARNINGS


def test_category_from_tags(gamma):
    assert gamma._detect_category("Who will win?", [{"label": "Esports"}]) == MarketCategory.ESPORTS
    assert gamma._detect_category("Who will win?", ["NBA"]) == MarketCategory.SPORTS


# Gamma crypto strike parsing

@pytest.mark.parametrize("question, symbol, strike", [
    ("Bitcoin above $100,000 on March 1?", "BTCUSDT", Decimal("100000")),
    ("Will Bitcoin reach $100k by December 31?", "BTCUSDT", Decimal("100000")),
    ("Will BTC hit $1.5m before 2030?", "BTCUSDT", Decimal("1500000")),
    ("Will BTC hit 1b?", "BTCUSDT", Decimal("1000000000")),
    ("Will ETH hit $4.5k this month?", "ETHUSDT", Decimal("4500")),
    ("Ethereum below 3000 on Friday?", "ETHUSDT", Decimal("3000")),
    ("Solana above $250?", "SOLUSDT", Decimal("250")),
    ("XRP above $2.50 on Friday?", "XRPUSDT", Decimal("2.50")),
    ("Bitcoin above 95000.", "BTCUSDT", Decimal("95000")),
])
def test_crypto_target(gamma, question, symbol, strike):
    assert gamma._extract_crypto_target(question) == (symbol, strike)


@pytest.mark.parametrize("question", [
    "Will Bitcoin dominance go up?",
    "Will the solution reach 100 users?",
    "Will Trump win the election?",
])
def test_crypto_target_no_match(gamma, question):
    assert gamma._extract_crypto_target(question) == (None, None)


# Gamma dates

@pytest.mark.parametrize("value, expected", [
    ("2025-12-31", datetime(2025, 12, 31, tzinfo=timezone.utc)),
    ("2025-12-31T12:00:00Z", datetime(2025, 12, 31, 12, tzinfo=timezone.utc)),
    ("2025-12-31T12:00:00", datetime(2025, 12, 31, 12, tzinfo=timezone.utc)),
    ("2025-12-31T12:00:00.000Z", datetime(2025, 12, 31, 12, tzinfo=timezone.utc)),
    ("2025-12-31T14:00:00+02:00", datetime(2025, 12, 31, 12, tzinfo=timezone.utc)),
])
def test_parse_date_is_aware_utc(gamma, value, expected):
    parsed = gamma._parse_date(value)
    assert parsed == expected
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0


@pytest.mark.parametrize("value", [None, "", "not a date", 12345])
def test_parse_date_bad_input(gamma, value):
    assert gamma._parse_date(value) is None


# Gamma full market parse

GAMMA_MARKET = {
    "id": "516710",
    "question": "Will Bitcoin reach $150k by December 31, 2025?",
    "conditionId": "0x9c1a953fe92c8357f1b646ba25d983aa83e90c525992db14fb726fa895cb5763",
    "slug": "will-bitcoin-reach-150k-by-december-31-2025",
    "endDate": "2025-12-31T12:00:00Z",
    "endDateIso": "2025-12-31",
    "liquidity": "152340.5521",
    "volume24hr": 48211.73,
    "outcomes": "[\"Yes\", \"No\"]",
    "outcomePrices": "[\"0.235\", \"0.765\"]",
    "clobTokenIds": "[\"7132104567812345678901234567890\", \"4455667788990011223344556677889\"]",
    "active": True,
    "closed": False,
    "negRisk": False,
    "events": [
        {
            "id": "16085",
            "startDate": "2025-01-01T05:00:00Z",
            "endDate": "2025-12-31T12:00:00Z",
        }
    ],
}


def test_parse_market(gamma):
    market = gamma._parse_market(GAMMA_MARKET)

    assert market is not None
    assert market.id == "516710"
    assert market.slug == "will-bitcoin-reach-150k-by-december-31-2025"
    assert market.yes_token.token_id == "7132104567812345678901234567890"
    assert market.yes_token.outcome == "Yes"
    assert market.yes_token.price == Decimal("0.235")
    assert market.no_token.token_id == "4455667788990011223344556677889"
    assert market.no_token.price == Decimal("0.765")
    assert market.category == MarketCategory.CRYPTO
    assert market.crypto_asset == "BTCUSDT"
    assert market.price_target == Decimal("150000")
    assert market.volume_24h == Decimal("48211.73")
    assert market.liquidity == Decimal("152340.5521")
    assert market.end_date == datetime(2025, 12, 31, 12, tzinfo=timezone.utc)
    assert market.event_start_date == datetime(2025, 1, 1, 5, tzinfo=timezone.utc)
    assert market.event_end_date == datetime(2025, 12, 31, 12, tzinfo=timezone.utc)
    # Would raise on a naive end_date
    assert market.time_to_expiry_hours is not None


def test_parse_market_date_only_and_null_tags(gamma):
    data = dict(GAMMA_MARKET, tags=None, events=[])
    del data["endDate"]

    market = gamma._parse_market(data)

    assert market is not None
    assert market.end_date == datetime(2025, 12, 31, tzinfo=timezone.utc)
    assert market.event_start_date is None
    assert market.time_to_expiry_hours is not None


def test_parse_market_needs_both_tokens(gamma):
    data = dict(GAMMA_MARKET, clobTokenIds="[\"7132104567812345678901234567890\"]")
    assert gamma._parse_market(data) is None


# Drift symbols

@pytest.mark.parametrize("raw, expected", [
    ("BTC", "BTC"),
    ("btc", "BTC"),
    ("BTCUSDT", "BTC"),
    ("BTC-USD", "BTC"),
    ("BTC/USDT", "BTC"),
    ("BTC-PERP", "BTC"),
    ("btc-perp", "BTC"),
    ("ETHUSD", "ETH"),
    ("SOLPERP", "SOL"),
    ("XRPUSDC", "XRP"),
    ("1MPEPE", "PEPE"),
    ("1MPEPE-PERP", "PEPE"),
    (" eth ", "ETH"),
    ("W", "W"),
])
def test_normalize_symbol(raw, expected):
    assert normalize_symbol(raw) == expected


def test_drift_market_index():
    assert get_drift_market_index("BTC-PERP") == 1
    assert get_drift_market_index("1MPEPE-PERP") == 9
    assert get_drift_market_index("ETH/USDT") == 2
    assert get_drift_market_index("NOTACOIN") is None


# Drift executor, with the driftpy client stubbed out

BTC_PRICE = 100_000 * 10**6  # $100k at PRICE_PRECISION


class _StubUser:
    def __init__(self):
        self.fetches = 0
        self.account_subscriber = SimpleNamespace(fetch=self._fetch)

    async def _fetch(self):
        self.fetches += 1

    def get_token_amount(self, market_index):
        assert market_index == 0
        return 1_234_560_000  # USDC, 6 decimals


class _StubDriftClient:
    def __init__(self):
        self.user = _StubUser()
        self.orders = []
        # 0.0001 BTC step and minimum size, $0.1 tick
        self.perp_market = SimpleNamespace(amm=SimpleNamespace(
            oracle="oracle-pubkey",
            oracle_source="pyth",
            order_step_size=100_000,
            min_order_size=100_000,
            order_tick_size=100_000,
        ))

    def get_perp_market_account(self, market_index):
        return self.perp_market

    def get_user(self):
        return self.user

    async def place_perp_order(self, params):
        self.orders.append(params)
        return "5xTxSig"


@pytest.fixture
def executor(monkeypatch):
    async def fake_oracle(connection, oracle, oracle_source):
        return SimpleNamespace(data=SimpleNamespace(price=BTC_PRICE), slot=1)

    monkeypatch.setattr(drift_executor, "get_oracle_price_data_and_slot", fake_oracle)
    ex = DriftTradeExecutor(DriftTradeConfig())
    ex._drift_client = _StubDriftClient()
    ex._is_connected = True
    return ex


async def test_market_order_reports_estimated_fill(executor):
    result = await executor.place_order(
        symbol="BTCUSDT", side=OrderSide.BUY, order_type="MARKET", quantity=Decimal("1000"), leverage=3,
    )

    assert result.success
    assert result.order_id == "5xTxSig"
    assert result.filled_size == Decimal("0.01")
    assert result.filled_price == Decimal("100000")
    order = executor._drift_client.orders[0]
    assert order.base_asset_amount == 10_000_000
    assert order.price == 0
    assert executor._drift_client.user.fetches == 1


async def test_market_order_rounds_to_step_size(executor):
    result = await executor.place_order(
        symbol="BTC", side=OrderSide.SELL, order_type="MARKET", quantity=Decimal("1234"),
    )

    assert result.success
    assert executor._drift_client.orders[0].base_asset_amount == 12_300_000
    assert result.filled_size == Decimal("0.0123")


async def test_limit_order_reports_no_fill(executor):
    result = await executor.place_order(
        symbol="BTC", side=OrderSide.SELL, order_type="LIMIT",
        quantity=Decimal("1000"), price=Decimal("100000.05"),
    )

    assert result.success
    assert result.filled_size == Decimal("0")
    assert result.filled_price is None
    # Sells round up to the tick
    assert executor._drift_client.orders[0].price == 100_000_100_000


async def test_limit_order_needs_price(executor):
    result = await executor.place_order(
        symbol="BTC", side=OrderSide.BUY, order_type="LIMIT", quantity=Decimal("1000"),
    )
    assert not result.success
    assert executor._drift_client.orders == []


async def test_order_below_min_size_is_rejected(executor):
    result = await executor.place_order(
        symbol="BTC", side=OrderSide.BUY, order_type="MARKET", quantity=Decimal("5"),
    )
    assert not result.success
    assert executor._drift_client.orders == []


async def test_executor_oracle_price_and_balance(executor):
    assert await executor.get_oracle_price("BTC-PERP") == Decimal("100000")
    assert await executor.get_oracle_price("NOTACOIN") is None
    assert executor.get_balance() == Decimal("1234.56")


async def test_market_data_reads_oracle_on_update(monkeypatch):
    prices = iter([BTC_PRICE, BTC_PRICE, BTC_PRICE + 5 * 10**6])

    async def fake_oracle(connection, oracle, oracle_source):
        return SimpleNamespace(data=SimpleNamespace(price=next(prices)), slot=1)

    monkeypatch.setattr(drift_market_data, "get_oracle_price_data_and_slot", fake_oracle)
    client = DriftMarketDataClient(DriftMarketConfig())
    client._drift_client = _StubDriftClient()

    seen = []

    async def on_price(symbol, price, ts):
        seen.append((symbol, price))

    client.add_price_callback(on_price)
    for _ in range(3):
        await client._update_ticker("BTC")

    assert client.get_price("BTCUSDT") == Decimal("100005")
    # Unchanged prices don't fire the callback again
    assert seen == [("BTC", Decimal("100000")), ("BTC", Decimal("100005"))]


# IB

def _ib_ticker(last=math.nan, bid=math.nan, ask=math.nan, volume=math.nan):
    return SimpleNamespace(last=last, bid=bid, ask=ask, volume=volume)


async def test_ib_ticker_nan_is_missing():
    client = IBMarketDataClient(IBConfig())
    calls = []

    async def on_price(symbol, price, ts):
        calls.append((symbol, price))

    client.add_price_callback(on_price)
    client._on_ticker_update("stock:AAPL", _ib_ticker())
    await asyncio.sleep(0)

    data = client.get_ticker("AAPL")
    assert data is not None
    assert data.last_price == Decimal("0")
    assert data.bid_price == Decimal("0")
    assert data.volume == 0
    assert client.get_price("AAPL") is None
    assert calls == []


async def test_ib_ticker_falls_back_to_mid():
    client = IBMarketDataClient(IBConfig())
    calls = []

    async def on_price(symbol, price, ts):
        calls.append((symbol, price))

    client.add_price_callback(on_price)
    client._on_ticker_update("future:ES", _ib_ticker(bid=5000.25, ask=5000.75, volume=1200.0))
    await asyncio.sleep(0)

    assert client.get_price("ES", "future") == Decimal("5000.5")
    assert client.get_ticker("ES", "future").volume == 1200
    assert calls == [("ES", Decimal("5000.5"))]


def test_ib_ticker_ignores_negative_quotes():
    client = IBMarketDataClient(IBConfig())
    client._on_ticker_update("stock:AAPL", _ib_ticker(last=-1.0, bid=-1.0, ask=190.0, volume=None))

    data = client.get_ticker("AAPL")
    assert data.last_price == Decimal("0")
    assert data.bid_price == Decimal("0")
    assert data.ask_price == Decimal("190.0")


def test_ib_bar_times_are_utc():
    assert _bar_time(date(2025, 3, 14)) == datetime(2025, 3, 14, tzinfo=timezone.utc)
    assert _bar_time(datetime(2025, 3, 14, 15, 30)) == datetime(2025, 3, 14, 15, 30, tzinfo=timezone.utc)
    aware = datetime(2025, 3, 14, 15, 30, tzinfo=timezone.utc)
    assert _bar_time(aware) == aware


def test_drift_price_goes_stale():
    from datetime import timedelta
    from connectors.drift.market_data import DriftMarketConfig, DriftMarketDataClient, DriftTickerData
    from models.domain import utc_now

    client = DriftMarketDataClient(DriftMarketConfig(rpc_url="http://localhost"))
    client._tickers["BTC"] = DriftTickerData(symbol="BTC", market_index=1, oracle_price=Decimal("100000"))
    assert client.get_price("BTC") == Decimal("100000")

    client._tickers["BTC"].timestamp = utc_now() - timedelta(minutes=5)
    assert client.get_price("BTC") is None
