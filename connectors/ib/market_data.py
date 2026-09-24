"""
Real-time and historical prices from Interactive Brokers via ib_async.

Talks to a running TWS or IB Gateway. Supports stocks (SMART routing),
front-month futures on CME/CBOT/NYMEX/COMEX, forex pairs and CBOE indexes
such as VIX and SPX.
"""
from __future__ import annotations
import asyncio
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Coroutine, Optional

try:
    from ib_async import IB, Stock, Future, ContFuture, Forex, Index, Contract, Ticker
    IB_AVAILABLE = True
except ImportError:
    IB_AVAILABLE = False
    IB = None
    Stock = Future = ContFuture = Forex = Index = Contract = Ticker = None


logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ib_value(value: Optional[float]) -> Decimal:
    """Decimal for an ib_async quote field. Missing values (None, NaN, <= 0) become 0."""
    if value is None or math.isnan(value) or value <= 0:
        return Decimal("0")
    return Decimal(str(value))


def _bar_time(value: date | datetime) -> datetime:
    """
    Aware UTC timestamp for a bar's date.

    With formatDate=2 intraday bars are already UTC datetimes. Daily and longer
    bars come back as a plain date, which we stamp at midnight UTC.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)


PriceCallback = Callable[[str, Decimal, datetime], Coroutine[Any, Any, None]]


@dataclass
class IBConfig:
    """
    Connection settings for TWS / IB Gateway.

    readonly=True stops the API session from placing orders.
    """
    host: str = "127.0.0.1"
    port: int = 7497  # TWS paper: 7497, TWS live: 7496, Gateway paper: 4002, Gateway live: 4001
    client_id: int = 1
    timeout: float = 20.0
    readonly: bool = True


@dataclass
class IBTickerData:
    """Latest quote snapshot for one IB contract."""
    symbol: str
    contract_type: str  # "stock", "future", "forex", "index"
    last_price: Decimal
    bid_price: Decimal = Decimal("0")
    ask_price: Decimal = Decimal("0")
    volume: int = 0
    timestamp: datetime = field(default_factory=_utc_now)

    @property
    def mid_price(self) -> Decimal:
        """(bid + ask) / 2 when both sides are quoted, otherwise last_price."""
        if self.bid_price > 0 and self.ask_price > 0:
            return (self.bid_price + self.ask_price) / 2
        return self.last_price


# Preferred exchange per stock. "SMART" is IB's smart routing, which picks the
# best available exchange; symbols not listed here also get SMART.
STOCK_EXCHANGE_MAP = {
    "AAPL": "SMART",
    "MSFT": "SMART",
    "GOOGL": "SMART",
    "AMZN": "SMART",
    "META": "SMART",
    "NVDA": "SMART",
    "TSLA": "SMART",
    "JPM": "SMART",
    "GS": "SMART",
    "BAC": "SMART",
}

# Futures symbol -> (IB symbol, exchange). Requested as a ContFuture, which
# gets resolved to the front-month contract when qualified.
FUTURES_MAP = {
    "ES": ("ES", "CME"),      # S&P 500 E-mini
    "NQ": ("NQ", "CME"),      # Nasdaq 100 E-mini
    "YM": ("YM", "CBOT"),     # Dow E-mini
    "RTY": ("RTY", "CME"),    # Russell 2000 E-mini
    "CL": ("CL", "NYMEX"),    # Crude Oil
    "GC": ("GC", "COMEX"),    # Gold
    "SI": ("SI", "COMEX"),    # Silver
    "NG": ("NG", "NYMEX"),    # Natural Gas
    "ZB": ("ZB", "CBOT"),     # 30-Year Treasury Bond
    "ZN": ("ZN", "CBOT"),     # 10-Year Treasury Note
    "ZC": ("ZC", "CBOT"),     # Corn
    "ZS": ("ZS", "CBOT"),     # Soybeans
    "ZW": ("ZW", "CBOT"),     # Wheat
}

# Forex pair -> (base, quote). IB wants the pair as one string, e.g. "EURUSD"
FOREX_MAP = {
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "USDCHF": ("USD", "CHF"),
    "AUDUSD": ("AUD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "NZDUSD": ("NZD", "USD"),
}


class IBMarketDataClient:
    """
    Async market data client for Interactive Brokers.

    Streams quotes and keeps the latest snapshot per contract, keyed as
    "contract_type:SYMBOL" (e.g. "stock:AAPL", "future:ES").
    """

    def __init__(self, config: IBConfig):
        if not IB_AVAILABLE:
            raise ImportError(
                "ib_async not installed. Install with: pip install ib_async"
            )

        self._config = config
        self._ib: Optional[IB] = None
        self._connected = False

        # All of these are keyed by "contract_type:SYMBOL"
        self._tickers: dict[str, IBTickerData] = {}
        self._contracts: dict[str, Contract] = {}  # qualified contracts
        self._subscriptions: set[str] = set()

        self._price_callbacks: list[PriceCallback] = []
        # Live ib_async Ticker objects with our update handler attached
        self._pending_tickers: dict[str, Ticker] = {}

    async def connect(self) -> bool:
        """Connect to TWS/Gateway. Returns True straight away if already connected."""
        if self._connected:
            return True

        try:
            self._ib = IB()
            await self._ib.connectAsync(
                host=self._config.host,
                port=self._config.port,
                clientId=self._config.client_id,
                timeout=self._config.timeout,
                readonly=self._config.readonly,
            )

            self._connected = True
            logger.info(
                f"Connected to IB at {self._config.host}:{self._config.port}"
            )

            # IB sends warnings and info notices through errorEvent too
            self._ib.errorEvent += self._on_error

            return True

        except Exception as e:
            logger.error(f"Failed to connect to IB: {e}")
            self._connected = False
            return False

    async def disconnect(self) -> None:
        if self._ib and self._connected:
            self._ib.disconnect()
            self._connected = False
            logger.info("Disconnected from IB")

    def is_connected(self) -> bool:
        """True only if we connected and the IB socket is still up."""
        return self._connected and self._ib is not None and self._ib.isConnected()

    def _on_error(self, reqId: int, errorCode: int, errorString: str, contract: Contract) -> None:
        # 2104/2106/2158 are "data farm connection is OK" notices, not real errors
        if errorCode in (2104, 2106, 2158):
            logger.debug(f"IB info: {errorCode} - {errorString}")
        else:
            logger.warning(f"IB error {errorCode}: {errorString}")

    def _create_contract(self, symbol: str, contract_type: str) -> Optional[Contract]:
        """Build an unqualified IB contract, or None if the type or symbol is unknown."""
        try:
            if contract_type == "stock":
                exchange = STOCK_EXCHANGE_MAP.get(symbol.upper(), "SMART")
                return Stock(symbol.upper(), exchange, "USD")

            elif contract_type == "future":
                if symbol.upper() in FUTURES_MAP:
                    sym, exch = FUTURES_MAP[symbol.upper()]
                    return ContFuture(sym, exch)
                else:
                    logger.warning(f"Unknown future symbol: {symbol}")
                    return None

            elif contract_type == "forex":
                if symbol.upper() in FOREX_MAP:
                    base, quote = FOREX_MAP[symbol.upper()]
                    return Forex(base + quote)
                else:
                    logger.warning(f"Unknown forex pair: {symbol}")
                    return None

            elif contract_type == "index":
                # All indexes are assumed to be on CBOE (VIX, SPX)
                return Index(symbol.upper(), "CBOE", "USD")

            else:
                logger.warning(f"Unknown contract type: {contract_type}")
                return None

        except Exception as e:
            logger.error(f"Error creating contract for {symbol}: {e}")
            return None

    async def _qualify_contract(self, contract: Contract) -> Optional[Contract]:
        """
        Qualify `contract` (fills in conId, exact exchange...), or None if IB can't.

        A ContFuture is swapped for the dated front-month Future it points to,
        since market data and bars should come from one concrete contract.
        """
        qualified = await self._ib.qualifyContractsAsync(contract)
        if not qualified or qualified[0] is None:
            return None
        contract = qualified[0]

        if contract.secType == "CONTFUT":
            front_month = Future(conId=contract.conId)
            qualified = await self._ib.qualifyContractsAsync(front_month)
            if not qualified or qualified[0] is None:
                return None
            contract = qualified[0]

        return contract

    async def subscribe_stock(self, symbol: str) -> bool:
        return await self._subscribe(symbol, "stock")

    async def subscribe_future(self, symbol: str) -> bool:
        """Stream the front-month contract for `symbol` (e.g. "ES", "CL")."""
        return await self._subscribe(symbol, "future")

    async def subscribe_forex(self, symbol: str) -> bool:
        """Stream a pair listed in FOREX_MAP, e.g. "EURUSD"."""
        return await self._subscribe(symbol, "forex")

    async def subscribe_index(self, symbol: str) -> bool:
        """Stream a CBOE index such as VIX or SPX."""
        return await self._subscribe(symbol, "index")

    async def _subscribe(self, symbol: str, contract_type: str) -> bool:
        """
        Qualify the contract and start streaming market data for it.

        Returns True without doing anything if the key is already subscribed.
        """
        if not self.is_connected():
            logger.warning("Not connected to IB")
            return False

        key = f"{contract_type}:{symbol.upper()}"

        if key in self._subscriptions:
            return True

        contract = self._create_contract(symbol, contract_type)
        if not contract:
            return False

        try:
            contract = await self._qualify_contract(contract)
            if not contract:
                logger.warning(f"Could not qualify contract: {symbol}")
                return False

            self._contracts[key] = contract

            # genericTickList="", snapshot=False, regulatorySnapshot=False
            ticker = self._ib.reqMktData(contract, "", False, False)
            self._pending_tickers[key] = ticker

            ticker.updateEvent += lambda t: self._on_ticker_update(key, t)

            self._subscriptions.add(key)
            logger.info(f"Subscribed to {key}")

            return True

        except Exception as e:
            logger.error(f"Error subscribing to {key}: {e}")
            return False

    def _on_ticker_update(self, key: str, ticker: Ticker) -> None:
        """Convert an ib_async Ticker update to IBTickerData, cache it and notify callbacks."""
        try:
            contract_type, symbol = key.split(":", 1)

            last = _ib_value(ticker.last)
            bid = _ib_value(ticker.bid)
            ask = _ib_value(ticker.ask)
            vol = _ib_value(ticker.volume)

            # No last trade price, fall back to the mid
            if last <= 0 and bid > 0 and ask > 0:
                last = (bid + ask) / 2

            ticker_data = IBTickerData(
                symbol=symbol,
                contract_type=contract_type,
                last_price=last,
                bid_price=bid,
                ask_price=ask,
                volume=int(vol),
                timestamp=_utc_now(),
            )

            self._tickers[key] = ticker_data

            # Only notify once we have a usable price
            if last > 0:
                for callback in self._price_callbacks:
                    # Run as tasks so callbacks don't block the IB event handler
                    asyncio.create_task(
                        callback(symbol, last, ticker_data.timestamp)
                    )

        except Exception as e:
            logger.error(f"Error processing ticker update for {key}: {e}")

    async def unsubscribe(self, symbol: str, contract_type: str) -> None:
        """Stop the market data stream for a contract. No-op if we aren't subscribed."""
        key = f"{contract_type}:{symbol.upper()}"

        if key not in self._subscriptions:
            return

        if key in self._pending_tickers:
            del self._pending_tickers[key]
            if self._ib:
                self._ib.cancelMktData(self._contracts.get(key))

        self._subscriptions.discard(key)
        self._contracts.pop(key, None)
        self._tickers.pop(key, None)

        logger.info(f"Unsubscribed from {key}")

    def get_ticker(self, symbol: str, contract_type: str = "stock") -> Optional[IBTickerData]:
        key = f"{contract_type}:{symbol.upper()}"
        return self._tickers.get(key)

    def get_price(self, symbol: str, contract_type: str = "stock") -> Optional[Decimal]:
        """Last price, or None if we don't have a positive one yet."""
        ticker = self.get_ticker(symbol, contract_type)
        return ticker.last_price if ticker and ticker.last_price > 0 else None

    def get_mid_price(self, symbol: str, contract_type: str = "stock") -> Optional[Decimal]:
        """Mid price, falling back to last when bid and ask aren't both quoted."""
        ticker = self.get_ticker(symbol, contract_type)
        return ticker.mid_price if ticker else None

    def add_price_callback(self, callback: PriceCallback) -> None:
        """Register an async callback(symbol, price, timestamp). Duplicates are ignored."""
        if callback not in self._price_callbacks:
            self._price_callbacks.append(callback)

    def remove_price_callback(self, callback: PriceCallback) -> None:
        if callback in self._price_callbacks:
            self._price_callbacks.remove(callback)

    async def get_historical_data(
        self,
        symbol: str,
        contract_type: str,
        duration: str = "1 D",
        bar_size: str = "1 hour",
    ) -> list[tuple[datetime, Decimal]]:
        """
        Fetch historical bars as a list of (timestamp, close) tuples.

        `duration` and `bar_size` use IB's formats, e.g. "1 D" or "1 W" and
        "5 mins" or "1 hour". Only regular trading hours are included, and forex
        uses MIDPOINT bars instead of TRADES. Timestamps are UTC; daily and
        longer bars are stamped at midnight UTC of their date. Returns [] on
        any failure.
        """
        if not self.is_connected():
            return []

        key = f"{contract_type}:{symbol.upper()}"

        try:
            # Reuse the qualified contract if we're already subscribed
            contract = self._contracts.get(key)

            if not contract:
                contract = self._create_contract(symbol, contract_type)
                if not contract:
                    return []

                contract = await self._qualify_contract(contract)
                if not contract:
                    return []

            # endDateTime="" means up to now, useRTH=True drops pre/post-market
            # bars, formatDate=2 makes intraday bar times UTC instead of TWS local time
            bars = await self._ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES" if contract_type != "forex" else "MIDPOINT",
                useRTH=True,
                formatDate=2,
            )

            return [(_bar_time(bar.date), Decimal(str(bar.close))) for bar in bars]

        except Exception as e:
            logger.error(f"Error getting historical data for {symbol}: {e}")
            return []

    def get_all_tickers(self) -> dict[str, IBTickerData]:
        return dict(self._tickers)

    def get_subscribed_symbols(self) -> set[str]:
        """Subscription keys, in "contract_type:SYMBOL" form."""
        return set(self._subscriptions)
