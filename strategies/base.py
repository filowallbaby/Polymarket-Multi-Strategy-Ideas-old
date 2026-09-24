"""Base class and evaluation context shared by all strategies."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Any

from models.domain import Market, Position, StrategySignal, StrategyType


@dataclass
class StrategyContext:
    """Everything a strategy gets when it evaluates a market."""
    market: Market
    current_positions: list[Position] = field(default_factory=list)  # open positions on this market
    current_price: Optional[Decimal] = None  # spot price, crypto/finance markets only
    historical_prices: list[tuple[datetime, Decimal]] = field(default_factory=list)  # for volatility
    extra_data: dict[str, Any] = field(default_factory=dict)  # live scores, earnings and so on

    # Mutually exclusive markets, e.g. "Who acquires TikTok?" -> the Oracle,
    # Microsoft and AppLovin markets
    related_markets: list[Market] = field(default_factory=list)


class BaseStrategy(ABC):
    """
    Base class for all strategies.

    Most strategies hold a position until the market resolves: no stop loss,
    no exit logic, and one clear source is enough to enter. The exceptions are
    market making (take-profit order) and fair value (exits once the
    mispricing is gone); the bot's position loop handles both.
    """

    def __init__(self, name: str, strategy_type: StrategyType):
        self.name = name
        self.strategy_type = strategy_type
        self._active = True
        # Markets we've signalled on, so a market isn't entered twice
        self._triggered_markets: set[str] = set()

    @property
    def is_active(self) -> bool:
        return self._active

    def activate(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False

    @abstractmethod
    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        """Return a trading signal if the market is worth entering now, else None."""
        pass

    @abstractmethod
    def is_applicable(self, market: Market) -> bool:
        """Cheap check (category, tags) run before evaluate()."""
        pass

    async def on_signal_failed(self, market_id: str) -> None:
        """
        Called when a signal couldn't be executed, or its entry order expired
        without filling. By default the market can be signalled again.
        """
        self._triggered_markets.discard(market_id)

    async def on_position_opened(self, position: Position) -> None:
        """Called after a position is opened on this strategy's signal."""
        pass

    async def on_position_closed(self, position: Position) -> None:
        """Called when a position is closed (resolution, take-profit or exit). Use it to clean up state."""
        pass

    async def close(self) -> None:
        """Release data sources (HTTP clients, browsers). Called once on shutdown."""
        pass
