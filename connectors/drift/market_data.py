"""
Real-time perp prices from Drift Protocol, the perpetuals DEX on Solana.

Prices are read from on-chain accounts over Solana RPC using the driftpy SDK
(driftpy>=0.7.0). Any public or private RPC endpoint works, and no private key
is needed since this is read-only.
"""
from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Optional

if TYPE_CHECKING:
    from solana.rpc.async_api import AsyncClient
    from driftpy.drift_client import DriftClient

try:
    from solana.rpc.async_api import AsyncClient as _AsyncClient
    from solders.keypair import Keypair as _Keypair
    from driftpy.drift_client import DriftClient as _DriftClient
    from driftpy.account_subscription_config import AccountSubscriptionConfig as _AccountSubscriptionConfig
    from driftpy.accounts.oracle import get_oracle_price_data_and_slot
    from driftpy.constants.numeric_constants import PRICE_PRECISION
    from solana.rpc.commitment import Commitment
    DRIFTPY_AVAILABLE = True
except ImportError:
    DRIFTPY_AVAILABLE = False
    _AsyncClient = None
    _Keypair = None
    _DriftClient = None
    _AccountSubscriptionConfig = None
    get_oracle_price_data_and_slot = None
    PRICE_PRECISION = 10**6
    Commitment = None

from connectors.drift.symbols import get_drift_market_index, normalize_symbol


logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# A price not refreshed for this long isn't used. Symbols are polled one after
# another, so leave room for a slow RPC with many subscriptions.
STALE_AFTER_SECONDS = 60

PriceCallback = Callable[[str, Decimal, datetime], Coroutine[Any, Any, None]]


@dataclass
class DriftMarketConfig:
    """RPC settings for the Drift market data client."""
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    commitment: str = "confirmed"
    # No private key here, market data is read-only


@dataclass
class DriftTickerData:
    """
    Price snapshot for one Drift perp market.

    oracle_price is the Pyth oracle price. For now only the oracle price is
    filled in (mark_price is set to the same value), the other fields stay at 0.
    """
    symbol: str
    market_index: int
    oracle_price: Decimal
    mark_price: Decimal = Decimal("0")
    index_price: Decimal = Decimal("0")
    funding_rate: Decimal = Decimal("0")
    open_interest: Decimal = Decimal("0")
    timestamp: datetime = field(default_factory=_utc_now)


class DriftMarketDataClient:
    """Read-only client that polls oracle prices for subscribed Drift perp markets."""

    def __init__(self, config: DriftMarketConfig):
        if not DRIFTPY_AVAILABLE:
            raise ImportError(
                "driftpy not installed. Install with: pip install driftpy"
            )

        self._config = config
        self._connection: Optional[AsyncClient] = None
        self._drift_client: Optional[DriftClient] = None
        self._is_connected = False

        self._tickers: dict[str, DriftTickerData] = {}
        self._subscribed_symbols: set[str] = set()
        self._price_callbacks: list[PriceCallback] = []

        self._poll_task: Optional[asyncio.Task] = None
        self._poll_interval = 5.0  # seconds

    @property
    def is_connected(self) -> bool:
        return self._is_connected and self._drift_client is not None

    async def connect(self) -> bool:
        """Connect to Solana RPC, subscribe the Drift client and start polling prices."""
        if not DRIFTPY_AVAILABLE or _AsyncClient is None or _Keypair is None or _DriftClient is None or _AccountSubscriptionConfig is None:
            logger.error("driftpy not available")
            return False

        try:
            logger.info(f"Connecting to Drift via {self._config.rpc_url}")

            commitment = Commitment(self._config.commitment) if Commitment else None
            self._connection = _AsyncClient(
                self._config.rpc_url,
                commitment=commitment
            )

            # Throwaway keypair: reading market data doesn't need a signer
            dummy_keypair = _Keypair()

            # "cached" loads market accounts once, which is all we need them for:
            # prices are read from the oracle accounts on every poll
            self._drift_client = _DriftClient(
                self._connection,
                dummy_keypair,
                account_subscription=_AccountSubscriptionConfig("cached"),
            )

            await self._drift_client.subscribe()

            self._is_connected = True
            logger.info("Connected to Drift Protocol")

            self._poll_task = asyncio.create_task(self._poll_prices())

            return True

        except Exception as e:
            logger.error(f"Failed to connect to Drift: {type(e).__name__}: {e}")
            self._is_connected = False
            return False

    async def disconnect(self) -> None:
        self._is_connected = False

        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass  # expected, we just cancelled it

        if self._drift_client:
            try:
                await self._drift_client.unsubscribe()
            except Exception as e:
                logger.warning(f"Error unsubscribing from Drift: {e}")

        if self._connection:
            try:
                await self._connection.close()
            except Exception:
                pass

        logger.info("Disconnected from Drift")

    async def _poll_prices(self) -> None:
        """Refresh every subscribed ticker each `_poll_interval` seconds until disconnected."""
        while self._is_connected:
            try:
                for symbol in self._subscribed_symbols.copy():
                    await self._update_ticker(symbol)

                await asyncio.sleep(self._poll_interval)

            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error polling Drift prices: {e}")
                await asyncio.sleep(self._poll_interval)

    async def _update_ticker(self, symbol: str) -> None:
        """Fetch the oracle price for `symbol`, cache it and notify callbacks if it moved."""
        if not self._drift_client:
            return

        market_index = get_drift_market_index(symbol)
        if market_index is None:
            return

        try:
            perp_market = self._drift_client.get_perp_market_account(market_index)
            if not perp_market:
                return

            # The client's own oracle data is a snapshot from connect(), so read
            # the oracle account the market points at
            oracle_data = await get_oracle_price_data_and_slot(
                self._connection,
                perp_market.amm.oracle,
                perp_market.amm.oracle_source,
            )

            # On-chain prices are integers scaled by PRICE_PRECISION
            oracle_price = Decimal("0")
            if oracle_data and oracle_data.data.price:
                oracle_price = Decimal(str(oracle_data.data.price)) / Decimal(str(PRICE_PRECISION))

            timestamp = _utc_now()
            ticker = DriftTickerData(
                symbol=symbol,
                market_index=market_index,
                oracle_price=oracle_price,
                mark_price=oracle_price,  # Drift uses the oracle price as mark
                timestamp=timestamp,
            )

            old_ticker = self._tickers.get(symbol)
            self._tickers[symbol] = ticker

            # Only notify when the price actually changed
            if old_ticker is None or old_ticker.oracle_price != oracle_price:
                for callback in self._price_callbacks:
                    try:
                        await callback(symbol, oracle_price, timestamp)
                    except Exception as e:
                        logger.error(f"Price callback error: {e}")

        except Exception as e:
            logger.debug(f"Error updating ticker for {symbol}: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Start tracking `symbol` ("BTC", "BTCUSDT", ...). False if Drift has no such market."""
        symbol = normalize_symbol(symbol)

        market_index = get_drift_market_index(symbol)
        if market_index is None:
            logger.warning(f"Symbol {symbol} not available on Drift")
            return False

        self._subscribed_symbols.add(symbol)
        logger.info(f"Subscribed to Drift {symbol} (market_index={market_index})")

        # Get a first price now rather than waiting for the next poll
        if self.is_connected:
            await self._update_ticker(symbol)

        return True

    async def subscribe_tickers(self, symbols: list[str]) -> bool:
        """Subscribe to each symbol; True only if all of them succeeded."""
        success = True
        for symbol in symbols:
            if not await self.subscribe_ticker(symbol):
                success = False
        return success

    def unsubscribe_ticker(self, symbol: str) -> bool:
        """Stop tracking `symbol`. Always returns True."""
        symbol = normalize_symbol(symbol)
        self._subscribed_symbols.discard(symbol)
        return True

    def get_ticker(self, symbol: str) -> Optional[DriftTickerData]:
        symbol = normalize_symbol(symbol)
        return self._tickers.get(symbol)

    def get_price(self, symbol: str) -> Optional[Decimal]:
        """
        Cached oracle price, or None if there's none yet or it's stale (not
        refreshed for a few poll intervals, e.g. during an RPC outage).
        """
        ticker = self.get_ticker(symbol)
        if not ticker or ticker.oracle_price <= 0:
            return None
        age = (_utc_now() - ticker.timestamp).total_seconds()
        if age > max(STALE_AFTER_SECONDS, self._poll_interval * 3):
            return None
        return ticker.oracle_price

    def add_price_callback(self, callback: PriceCallback) -> None:
        """Register an async callback, awaited with (symbol, price, timestamp) on every price change."""
        self._price_callbacks.append(callback)

    def remove_price_callback(self, callback: PriceCallback) -> None:
        if callback in self._price_callbacks:
            self._price_callbacks.remove(callback)

    def get_subscribed_symbols(self) -> set[str]:
        return self._subscribed_symbols.copy()

    def get_all_tickers(self) -> dict[str, DriftTickerData]:
        return self._tickers.copy()
