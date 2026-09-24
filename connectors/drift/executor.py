"""
Order execution on Drift Protocol perps, used to hedge crypto positions.

Needs driftpy>=0.7.0, a Solana wallet private key, a little SOL for transaction
fees (~0.000005 SOL per tx) and USDC deposited on Drift as collateral.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional
import base58
import json

try:
    from solana.rpc.async_api import AsyncClient
    from solders.keypair import Keypair
    from driftpy.drift_client import DriftClient
    from driftpy.account_subscription_config import AccountSubscriptionConfig
    from driftpy.accounts.oracle import get_oracle_price_data_and_slot
    from driftpy.math.orders import standardize_base_asset_amount, standardize_price
    from driftpy.types import (
        MarketType,
        OrderType as DriftOrderType,
        OrderParams,
        PositionDirection,
    )
    from driftpy.constants.numeric_constants import (
        BASE_PRECISION,
        PRICE_PRECISION,
        QUOTE_PRECISION,
        QUOTE_SPOT_MARKET_INDEX,
    )
    DRIFTPY_AVAILABLE = True
except ImportError:
    DRIFTPY_AVAILABLE = False
    AsyncClient = None
    Keypair = None
    DriftClient = None
    AccountSubscriptionConfig = None
    get_oracle_price_data_and_slot = None
    standardize_base_asset_amount = None
    standardize_price = None
    MarketType = None
    DriftOrderType = None
    OrderParams = None
    PositionDirection = None
    BASE_PRECISION = 10**9
    PRICE_PRECISION = 10**6
    QUOTE_PRECISION = 10**6
    QUOTE_SPOT_MARKET_INDEX = 0

from models.domain import OrderSide, TradeResult
from connectors.drift.symbols import get_drift_market_index, normalize_symbol


logger = logging.getLogger(__name__)


@dataclass
class DriftTradeConfig:
    """Wallet and RPC settings for trading on Drift."""
    private_key: str = ""  # Solana wallet key: base58, JSON array or hex
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    commitment: str = "confirmed"
    sub_account_id: int = 0  # Drift sub-account, 0 is the default one


class DriftTradeExecutor:
    """Places market and limit orders on Drift perps to hedge crypto positions on Polymarket."""

    def __init__(self, config: DriftTradeConfig):
        if not DRIFTPY_AVAILABLE:
            raise ImportError(
                "driftpy not installed. Install with: pip install driftpy"
            )

        self._config = config
        self._connection: Optional[AsyncClient] = None
        self._drift_client: Optional[DriftClient] = None
        self._keypair: Optional[Keypair] = None
        self._is_connected = False

    @property
    def is_connected(self) -> bool:
        return self._is_connected and self._drift_client is not None

    def _load_keypair(self) -> Optional[Keypair]:
        """Build the wallet keypair from the configured key (JSON array, base58 or hex)."""
        pk = self._config.private_key.strip()

        if not pk:
            logger.error("No private key configured for Drift")
            return None

        try:
            # JSON byte array, as exported by Phantom/Solflare
            if pk.startswith("["):
                secret_bytes = bytes(json.loads(pk))
                return Keypair.from_bytes(secret_bytes)

            # Base58-encoded 64-byte secret key
            if len(pk) >= 64:
                try:
                    secret_bytes = base58.b58decode(pk)
                    return Keypair.from_bytes(secret_bytes)
                except Exception:
                    pass

            # Hex, with or without the 0x prefix
            if pk.startswith("0x"):
                pk = pk[2:]
            if len(pk) == 128:  # 64 bytes as hex
                secret_bytes = bytes.fromhex(pk)
                return Keypair.from_bytes(secret_bytes)

            logger.error("Unrecognized private key format")
            return None

        except Exception as e:
            logger.error(f"Failed to load keypair: {e}")
            return None

    async def connect(self) -> bool:
        """Load the wallet, open the RPC connection and subscribe the Drift client."""
        try:
            logger.info(f"Connecting to Drift for trading via {self._config.rpc_url}")

            self._keypair = self._load_keypair()
            if not self._keypair:
                logger.error("Failed to load wallet keypair")
                return False

            self._connection = AsyncClient(
                self._config.rpc_url,
                commitment=self._config.commitment
            )

            # The client needs the real keypair here to sign transactions.
            # "cached" loads accounts once and never updates them: see
            # refresh_account() and _fetch_oracle_price()
            self._drift_client = DriftClient(
                self._connection,
                self._keypair,
                account_subscription=AccountSubscriptionConfig("cached"),
                active_sub_account_id=self._config.sub_account_id,
            )

            await self._drift_client.subscribe()

            self._is_connected = True

            pubkey = self._keypair.pubkey()
            logger.info(f"Connected to Drift. Wallet: {pubkey}")

            return True

        except Exception as e:
            logger.error(f"Failed to connect to Drift: {type(e).__name__}: {e}")
            self._is_connected = False
            return False

    async def disconnect(self) -> None:
        self._is_connected = False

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

        logger.info("Disconnected from Drift executor")

    async def refresh_account(self) -> bool:
        """
        Re-fetch our Drift user account (positions, balances, open orders).

        With the "cached" subscription the account is only loaded on connect(),
        and get_position() / get_balance() read whatever was fetched last.
        """
        if not self.is_connected:
            return False

        try:
            await self._drift_client.get_user().account_subscriber.fetch()
            return True
        except Exception as e:
            logger.error(f"Failed to refresh Drift account: {e}")
            return False

    async def _fetch_oracle_price(self, perp_market) -> Optional[Decimal]:
        """Read a perp market's oracle over RPC, since the cached copy is from connect()."""
        oracle_data = await get_oracle_price_data_and_slot(
            self._connection,
            perp_market.amm.oracle,
            perp_market.amm.oracle_source,
        )
        if not oracle_data or not oracle_data.data.price:
            return None
        return Decimal(str(oracle_data.data.price)) / Decimal(str(PRICE_PRECISION))

    async def get_oracle_price(self, symbol: str) -> Optional[Decimal]:
        """
        Current oracle price of the Drift perp for `symbol`, or None.

        This is the price of one contract, so for 1MPEPE it's a million PEPE.
        """
        if not self.is_connected:
            return None

        market_index = get_drift_market_index(symbol)
        if market_index is None:
            return None

        try:
            perp_market = self._drift_client.get_perp_market_account(market_index)
            if not perp_market:
                return None
            return await self._fetch_oracle_price(perp_market)
        except Exception as e:
            logger.warning(f"Failed to get Drift oracle price for {symbol}: {e}")
            return None

    async def place_order(  # noqa: PLR0913
        self,
        symbol: str,
        side: OrderSide,
        order_type: str,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        category: str = "linear",  # noqa: ARG002 - part of common interface
        leverage: Optional[int] = None,  # noqa: ARG002 - part of common interface
        base_size: Optional[Decimal] = None,
        reduce_only: bool = False,
    ) -> TradeResult:
        """
        Place a perp order on Drift.

        `quantity` is the USD notional. It's converted to a base asset size at
        the current oracle price and rounded down to the market's step size.
        Pass `base_size` (tokens) instead to trade an exact amount, e.g. to
        close a hedge; `reduce_only` makes sure such an order can only shrink
        the position.
        Drift has no per-order `leverage`: it follows from position size vs
        collateral in the account. So `leverage` is ignored, like `category`;
        both only exist to match the common executor interface.

        A market order is reported as filled in full (base units) at the
        oracle price. That's an estimate, the real fill comes out of Drift's
        auction a few seconds later and isn't read back. Limit orders report
        filled_size 0 and no fill price.
        """
        if not self.is_connected:
            return TradeResult(
                success=False,
                error_message="Not connected to Drift"
            )

        symbol = normalize_symbol(symbol)
        market_index = get_drift_market_index(symbol)

        if market_index is None:
            return TradeResult(
                success=False,
                error_message=f"Symbol {symbol} not available on Drift"
            )

        is_market = order_type.upper() == "MARKET"
        if not is_market and price is None:
            return TradeResult(
                success=False,
                error_message="Price required for limit orders"
            )

        try:
            # The order instruction lists the markets we hold positions in, so
            # it needs the current user account
            await self.refresh_account()

            direction = PositionDirection.Long() if side == OrderSide.BUY else PositionDirection.Short()

            perp_market = self._drift_client.get_perp_market_account(market_index)
            if not perp_market:
                return TradeResult(
                    success=False,
                    error_message=f"Drift perp market {market_index} not loaded"
                )

            # Drift sizes orders in base asset units (tokens). To keep it simple
            # we divide the USD notional by the oracle price.
            oracle_price_decimal = await self._fetch_oracle_price(perp_market)
            if not oracle_price_decimal:
                return TradeResult(
                    success=False,
                    error_message=f"Cannot get oracle price for {symbol}"
                )

            if base_size is not None:
                base_amount_int = int(base_size * Decimal(str(BASE_PRECISION)))
            else:
                base_amount_int = int(quantity / oracle_price_decimal * Decimal(str(BASE_PRECISION)))
            # Sizes that aren't a multiple of the step size are rejected on-chain
            base_amount_int = standardize_base_asset_amount(base_amount_int, perp_market.amm.order_step_size)
            if base_amount_int <= 0 or base_amount_int < perp_market.amm.min_order_size:
                return TradeResult(
                    success=False,
                    error_message=f"${quantity} of {symbol} is below Drift's minimum order size"
                )
            base_asset_amount = Decimal(str(base_amount_int)) / Decimal(str(BASE_PRECISION))

            logger.info(
                f"Placing Drift order: {side.value} {symbol} "
                f"notional=${quantity}, base={base_asset_amount:.6f}, "
                f"oracle_price=${oracle_price_decimal:.2f}"
            )

            if is_market:
                drift_order_type = DriftOrderType.Market()
                price_int = 0  # market orders carry no price
            else:
                drift_order_type = DriftOrderType.Limit()
                price_int = standardize_price(
                    int(price * Decimal(str(PRICE_PRECISION))),
                    perp_market.amm.order_tick_size,
                    direction,
                )

            order_params = OrderParams(
                order_type=drift_order_type,
                market_type=MarketType.Perp(),
                direction=direction,
                base_asset_amount=base_amount_int,
                market_index=market_index,
                price=price_int,
                reduce_only=reduce_only,
            )

            tx_sig = await self._drift_client.place_perp_order(order_params)

            logger.info(f"Drift order placed: {tx_sig}")

            if not is_market:
                return TradeResult(success=True, order_id=str(tx_sig))

            return TradeResult(
                success=True,
                order_id=str(tx_sig),
                filled_size=base_asset_amount,
                filled_price=oracle_price_decimal,
            )

        except Exception as e:
            logger.error(f"Failed to place Drift order: {e}")
            return TradeResult(
                success=False,
                error_message=str(e)
            )

    async def cancel_order(
        self,
        order_id: Optional[str] = None,
        market_index: Optional[int] = None,
    ) -> TradeResult:
        """
        Cancel one order by Drift's numeric order ID, or every perp order on
        `market_index` if no ID is given. place_order() returns the transaction
        signature, not the order ID, so use market_index to cancel those.
        """
        if not self.is_connected:
            return TradeResult(
                success=False,
                error_message="Not connected to Drift"
            )

        try:
            if order_id:
                # Drift order IDs are numeric
                tx_sig = await self._drift_client.cancel_order(int(order_id))
            elif market_index is not None:
                tx_sig = await self._drift_client.cancel_orders(
                    market_type=MarketType.Perp(),
                    market_index=market_index
                )
            else:
                return TradeResult(
                    success=False,
                    error_message="Either order_id or market_index required"
                )

            logger.info(f"Drift order cancelled: {tx_sig}")
            return TradeResult(success=True, order_id=str(tx_sig))

        except Exception as e:
            logger.error(f"Failed to cancel Drift order: {e}")
            return TradeResult(success=False, error_message=str(e))

    def get_position(self, symbol: str) -> Optional[dict]:
        """
        Return the open perp position for `symbol`, or None if there isn't one.

        Reads the account as of the last refresh_account() (or connect()).
        """
        if not self.is_connected:
            return None

        symbol = normalize_symbol(symbol)
        market_index = get_drift_market_index(symbol)
        if market_index is None:
            return None

        try:
            user = self._drift_client.get_user()
            if not user:
                return None

            perp_position = user.get_perp_position(market_index)
            if not perp_position or perp_position.base_asset_amount == 0:
                return None

            return {
                "symbol": symbol,
                "market_index": market_index,
                "base_asset_amount": Decimal(str(perp_position.base_asset_amount)) / Decimal(str(BASE_PRECISION)),
                "quote_asset_amount": Decimal(str(perp_position.quote_asset_amount)) / Decimal(str(PRICE_PRECISION)),
                "side": "LONG" if perp_position.base_asset_amount > 0 else "SHORT",
            }

        except Exception as e:
            logger.error(f"Failed to get Drift position: {e}")
            return None

    def get_balance(self) -> Optional[Decimal]:
        """
        USDC deposited on Drift, interest included. Negative means borrowed.

        This is the deposit, not free collateral: unrealized PnL and margin used
        by open positions aren't taken into account. Like get_position(), it
        reads the account as of the last refresh.
        """
        if not self.is_connected:
            return None

        try:
            user = self._drift_client.get_user()
            if not user:
                return None

            # scaled_balance has to go through the market's cumulative interest
            # to become a token amount, get_token_amount does that
            token_amount = user.get_token_amount(QUOTE_SPOT_MARKET_INDEX)
            return Decimal(str(token_amount)) / Decimal(str(QUOTE_PRECISION))

        except Exception as e:
            logger.error(f"Failed to get Drift balance: {e}")
            return None
