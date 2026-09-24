"""
Polymarket CLOB (central limit order book) client, a thin async wrapper
around the py-clob-client SDK.

The SDK is synchronous (plain HTTP), so every call runs in a worker thread to
keep the event loop free. Maker orders take 2 decimals for size, taker (FOK)
orders 4. Prices are rounded down to the market's tick size, which is looked
up once per token. signature_type is 0=EOA, 1=Email, 2=Browser.
"""
from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Optional

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import (
    OrderArgs, MarketOrderArgs, OrderType as ClobOrderType, OpenOrderParams,
    PartialCreateOrderOptions,
)
from py_clob_client.order_builder.constants import BUY, SELL
from py_clob_client.exceptions import PolyApiException

from models.domain import OrderSide, OrderBook, TradeResult
from config.settings import PolymarketConfig


logger = logging.getLogger(__name__)


MAKER_SIZE_DECIMALS = 2
TAKER_SIZE_DECIMALS = 4
DEFAULT_TICK_SIZE = "0.01"

# Order status values as the CLOB reports them
FILLED_STATUSES = {"MATCHED"}
DEAD_STATUSES = {"CANCELED", "CANCELLED", "UNMATCHED", "EXPIRED"}


@dataclass
class OrderState:
    """
    status is "filled" once all of the order has matched, "cancelled" if it's
    dead (it may still have partly filled, see size_matched), else "open".
    """
    status: str
    original_size: Decimal
    size_matched: Decimal

    @classmethod
    def from_api(cls, order: dict) -> OrderState:
        raw_status = str(order.get("status", "")).upper()
        try:
            original = Decimal(str(order.get("original_size") or 0))
            matched = Decimal(str(order.get("size_matched") or 0))
        except ArithmeticError:
            original = matched = Decimal("0")

        if raw_status in FILLED_STATUSES or (original > 0 and matched >= original):
            status = "filled"
        elif raw_status in DEAD_STATUSES:
            status = "cancelled"
        else:
            status = "open"
        return cls(status=status, original_size=original, size_matched=matched)


def _round_price(price: Decimal, tick_size: str = DEFAULT_TICK_SIZE) -> float:
    """
    Round price down to the nearest tick.

    Rounding down keeps us from paying more than intended.
    """
    tick = Decimal(tick_size)
    rounded = (price / tick).quantize(Decimal("1"), rounding=ROUND_DOWN) * tick
    return float(rounded)


def _round_size(size: Decimal, decimals: int) -> float:
    quantizer = Decimal(10) ** -decimals
    return float(size.quantize(quantizer, rounding=ROUND_DOWN))


def _parse_levels(levels) -> list[tuple[Decimal, Decimal]]:
    # Levels can come back as dicts or objects depending on the SDK version
    parsed = []
    for level in levels or []:
        if isinstance(level, dict):
            price, size = level.get("price", 0), level.get("size", 0)
        else:
            price, size = getattr(level, "price", 0), getattr(level, "size", 0)
        parsed.append((Decimal(str(price)), Decimal(str(size))))
    return parsed


class PolymarketClobClient:
    """Trading, order book and order management on the Polymarket CLOB."""

    def __init__(self, config: PolymarketConfig):
        # No connection here, that happens in initialize()
        self.config = config
        self._client: Optional[ClobClient] = None
        self._initialized = False
        self._can_trade = False
        self._api_key_prefix: Optional[str] = None  # first 8 chars, for logs only
        self._tick_sizes: dict[str, str] = {}

    async def initialize(self) -> bool:
        """
        Connect to the CLOB and set up API credentials.

        Without a private key the client runs read-only: order books and prices
        work, order placement is refused.
        """
        try:
            if not self.config.private_key:
                logger.warning("No private key configured - read-only mode")
                self._client = ClobClient(self.config.host)
                self._initialized = True
                return True

            client_kwargs = {
                "host": self.config.host,
                "key": self.config.private_key,
                "chain_id": self.config.chain_id,
                "signature_type": self.config.signature_type,
            }
            if self.config.funder_address:
                client_kwargs["funder"] = self.config.funder_address
            self._client = ClobClient(**client_kwargs)

            creds = await asyncio.to_thread(self._client.create_or_derive_api_creds)
            self._client.set_api_creds(creds)

            if getattr(creds, "api_key", None):
                self._api_key_prefix = creds.api_key[:8] + "..."

            # Cheap call to check the connection actually works
            ok = await asyncio.to_thread(self._client.get_ok)
            if ok:
                logger.info(f"Polymarket CLOB client initialized (API key: {self._api_key_prefix})")
                self._initialized = True
                self._can_trade = True
                return True

            logger.error("Failed to verify Polymarket connection")
            return False

        except PolyApiException as e:
            logger.error(f"Polymarket API error during initialization: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize CLOB client: {e}")
            return False

    @property
    def client(self) -> ClobClient:
        """Underlying SDK client. Raises if initialize() hasn't run."""
        if not self._client:
            raise RuntimeError("Client not initialized - call initialize() first")
        return self._client

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def can_trade(self) -> bool:
        return self._can_trade

    async def get_tick_size(self, token_id: str) -> str:
        """Tick size for a token ("0.01", "0.001"...), cached. Falls back to 0.01."""
        if token_id in self._tick_sizes:
            return self._tick_sizes[token_id]
        if self._client is None:
            return DEFAULT_TICK_SIZE
        try:
            tick = str(await asyncio.to_thread(self._client.get_tick_size, token_id))
        except Exception as e:
            logger.debug(f"Tick size lookup failed for {token_id[:16]}...: {e}")
            return DEFAULT_TICK_SIZE
        self._tick_sizes[token_id] = tick
        return tick

    async def get_order_book(self, token_id: str) -> Optional[OrderBook]:
        """Order book for a token, bids best (highest) first and asks best (lowest) first. None on error."""
        if self._client is None:
            return None
        try:
            book = await asyncio.to_thread(self._client.get_order_book, token_id)
        except PolyApiException as e:
            logger.error(f"API error getting order book for {token_id[:16]}...: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to get order book for {token_id[:16]}...: {e}")
            return None

        bids = _parse_levels(getattr(book, "bids", None))
        asks = _parse_levels(getattr(book, "asks", None))
        bids.sort(key=lambda x: x[0], reverse=True)
        asks.sort(key=lambda x: x[0])
        return OrderBook(bids=bids, asks=asks)

    async def get_midpoint(self, token_id: str) -> Optional[Decimal]:
        if self._client is None:
            return None
        try:
            mid = await asyncio.to_thread(self._client.get_midpoint, token_id)
        except Exception as e:
            logger.error(f"Failed to get midpoint for {token_id[:16]}...: {e}")
            return None
        # The API returns {"mid": "0.45"}
        if isinstance(mid, dict):
            mid = mid.get("mid")
        return Decimal(str(mid)) if mid else None

    async def get_price(self, token_id: str, side: OrderSide) -> Optional[Decimal]:
        """Best price for a side: best ask for BUY, best bid for SELL."""
        if self._client is None:
            return None
        try:
            price = await asyncio.to_thread(self._client.get_price, token_id, side.value)
        except Exception as e:
            logger.error(f"Failed to get price for {token_id[:16]}...: {e}")
            return None
        if isinstance(price, dict):
            price = price.get("price")
        return Decimal(str(price)) if price else None

    def _check_can_trade(self) -> Optional[TradeResult]:
        if not self._initialized or self._client is None:
            return TradeResult(success=False, error_message="Client not initialized")
        if not self._can_trade:
            return TradeResult(success=False, error_message="Read-only mode: no private key configured")
        return None

    async def place_limit_order(
        self,
        token_id: str,
        side: OrderSide,
        price: Decimal,
        size: Decimal,
        neg_risk: Optional[bool] = None,
    ) -> TradeResult:
        """
        Place a GTC limit order that rests on the book until filled or cancelled.

        `size` is in shares. Price is rounded down to the tick and size to 2
        decimals. filled_size is always 0 on success since the order is resting.
        neg_risk=None lets the SDK look it up.
        """
        refused = self._check_can_trade()
        if refused:
            return refused

        tick_size = await self.get_tick_size(token_id)
        rounded_price = _round_price(price, tick_size)
        rounded_size = _round_size(size, MAKER_SIZE_DECIMALS)

        if rounded_size < 0.01:
            return TradeResult(success=False, error_message=f"Size too small after rounding: {rounded_size}")
        if rounded_price <= 0:
            return TradeResult(success=False, error_message=f"Price too small after rounding: {rounded_price}")

        order_args = OrderArgs(
            token_id=token_id,
            price=rounded_price,
            size=rounded_size,
            side=BUY if side == OrderSide.BUY else SELL,
        )
        options = PartialCreateOrderOptions(tick_size=tick_size, neg_risk=neg_risk)

        logger.debug(
            f"Creating limit order: {side.value} {rounded_size} @ {rounded_price} token={token_id[:16]}..."
        )

        try:
            signed_order = await asyncio.to_thread(self._client.create_order, order_args, options)
            response = await asyncio.to_thread(self._client.post_order, signed_order, ClobOrderType.GTC)
        except PolyApiException as e:
            logger.error(f"API error placing limit order: {e}")
            return TradeResult(success=False, error_message=f"API error: {e}")
        except Exception as e:
            logger.error(f"Failed to place limit order: {e}")
            return TradeResult(success=False, error_message=str(e))

        if response and response.get("success", False):
            order_id = response.get("orderID", response.get("order_id", ""))
            logger.info(f"Limit order placed: {order_id}")
            return TradeResult(
                success=True,
                order_id=order_id,
                filled_size=Decimal("0"),
                filled_price=Decimal(str(rounded_price)),
            )

        error_msg = response.get("errorMsg", str(response)) if response else "No response"
        logger.warning(f"Limit order rejected: {error_msg}")
        return TradeResult(success=False, error_message=error_msg)

    async def place_market_order(
        self,
        token_id: str,
        side: OrderSide,
        amount: Decimal,
        neg_risk: Optional[bool] = None,
    ) -> TradeResult:
        """
        Place a FOK market order: it fills in full right away or not at all.

        As in the SDK, `amount` is USD for a BUY and shares for a SELL. It's
        rounded down to 4 decimals.
        """
        refused = self._check_can_trade()
        if refused:
            return refused

        rounded_amount = _round_size(amount, TAKER_SIZE_DECIMALS)
        if rounded_amount < 0.0001:
            return TradeResult(success=False, error_message=f"Amount too small after rounding: {rounded_amount}")

        tick_size = await self.get_tick_size(token_id)
        order_args = MarketOrderArgs(
            token_id=token_id,
            amount=rounded_amount,
            side=BUY if side == OrderSide.BUY else SELL,
        )
        options = PartialCreateOrderOptions(tick_size=tick_size, neg_risk=neg_risk)

        logger.debug(f"Creating market order: {side.value} {rounded_amount} token={token_id[:16]}...")

        try:
            signed_order = await asyncio.to_thread(self._client.create_market_order, order_args, options)
            response = await asyncio.to_thread(self._client.post_order, signed_order, ClobOrderType.FOK)
        except PolyApiException as e:
            logger.error(f"API error placing market order: {e}")
            return TradeResult(success=False, error_message=f"API error: {e}")
        except Exception as e:
            logger.error(f"Failed to place market order: {e}")
            return TradeResult(success=False, error_message=str(e))

        if response and response.get("success", False):
            order_id = response.get("orderID", response.get("order_id", ""))
            logger.info(f"Market order filled: {order_id}")
            return TradeResult(success=True, order_id=order_id)

        error_msg = response.get("errorMsg", str(response)) if response else "No response"
        logger.warning(f"Market order failed: {error_msg}")
        return TradeResult(success=False, error_message=error_msg)

    async def cancel_order(self, order_id: str) -> bool:
        if self._client is None:
            return False
        try:
            await asyncio.to_thread(self._client.cancel, order_id)
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False
        logger.info(f"Order cancelled: {order_id}")
        return True

    async def cancel_all_orders(self) -> bool:
        """Cancel every open order on the account (cleanup / emergency stop)."""
        if self._client is None:
            return False
        try:
            await asyncio.to_thread(self._client.cancel_all)
        except Exception as e:
            logger.error(f"Failed to cancel all orders: {e}")
            return False
        logger.info("All orders cancelled")
        return True

    async def get_open_orders(self, market_id: Optional[str] = None) -> Optional[list[dict]]:
        """Open orders on the account, optionally for one market. None if the request failed."""
        if self._client is None:
            return None
        params = OpenOrderParams(market=market_id) if market_id else OpenOrderParams()
        try:
            orders = await asyncio.to_thread(self._client.get_orders, params)
        except Exception as e:
            logger.error(f"Failed to get open orders: {e}")
            return None
        return orders or []

    async def get_order(self, order_id: str) -> Optional[OrderState]:
        """Where an order stands, or None if it can't be looked up."""
        if self._client is None:
            return None
        try:
            order = await asyncio.to_thread(self._client.get_order, order_id)
        except Exception as e:
            logger.warning(f"Failed to look up order {order_id}: {e}")
            return None
        if not order or not isinstance(order, dict):
            return None
        return OrderState.from_api(order)

    async def get_order_status(self, order_id: str) -> Optional[str]:
        """"filled", "open" or "cancelled", or None if the order can't be looked up."""
        state = await self.get_order(order_id)
        return state.status if state else None

    async def is_order_filled(self, order_id: str) -> bool:
        """True only once the whole order has matched. False if it's open, cancelled or unknown."""
        return await self.get_order_status(order_id) == "filled"

    async def close(self) -> None:
        """Drop the SDK client and reset state. Call initialize() again to reuse."""
        self._client = None
        self._initialized = False
        self._can_trade = False
        self._api_key_prefix = None
        logger.debug("CLOB client closed")
