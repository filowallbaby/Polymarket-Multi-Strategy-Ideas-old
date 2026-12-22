"""Core types shared across the bot: markets, orders, positions, signals and the data feeds' records."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum, auto
from typing import Optional


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MarketCategory(Enum):
    CRYPTO = "crypto"
    FINANCE = "finance"
    POLITICS = "politics"
    ELECTIONS = "elections"
    SPORTS = "sports"
    ESPORTS = "esports"
    LEGAL = "legal"
    ENTERTAINMENT = "entertainment"
    SCIENCE = "science"
    EARNINGS = "earnings"
    OTHER = "other"


class StrategyType(Enum):
    EVENT_DRIVEN = auto()
    FAIR_VALUE = auto()
    MARKET_MAKING = auto()
    SPORTS_LIVE_RACING = auto()
    ESPORTS_LIVE_RACING = auto()
    EARNINGS_CALENDAR = auto()
    MENTION_COUNT = auto()
    LEGAL_CERTAINTY = auto()
    NONE = auto()


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    FOK = "FOK"
    GTC = "GTC"


class PositionStatus(Enum):
    PENDING = "pending"  # entry order resting, nothing filled yet
    OPEN = "open"
    HEDGED = "hedged"
    CLOSED = "closed"


class MarketStatus(Enum):
    ACTIVE = "active"
    RESOLVED = "resolved"
    CLOSED = "closed"


class MonitoringType(Enum):
    """When the scanner should start watching a market."""
    SKIP = "skip"              # never: resolved, expired or subjective
    SCHEDULED = "scheduled"    # later, once the event starts
    CONTINUOUS = "continuous"  # now


class EventType(Enum):
    """Whether the underlying event happens on a known date."""
    FIXED_DATE = "fixed_date"  # games, elections, earnings
    OPEN_ENDED = "open_ended"  # announcements, verdicts: can happen any time
    UNKNOWN = "unknown"


class SportType(Enum):
    NBA = "nba"
    NFL = "nfl"
    NHL = "nhl"
    MLB = "mlb"
    SOCCER = "soccer"
    TENNIS = "tennis"
    MMA = "mma"
    OTHER = "other"


class SignalStrength(Enum):
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    VERY_STRONG = "very_strong"


@dataclass
class Token:
    token_id: str
    outcome: str
    price: Decimal = Decimal("0")


@dataclass
class OrderBook:
    """Bids sorted best (highest) first, asks best (lowest) first."""
    bids: list[tuple[Decimal, Decimal]] = field(default_factory=list)
    asks: list[tuple[Decimal, Decimal]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=utc_now)

    @property
    def best_bid(self) -> Optional[Decimal]:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Optional[Decimal]:
        return self.asks[0][0] if self.asks else None

    @property
    def spread(self) -> Optional[Decimal]:
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None

    @property
    def midpoint(self) -> Optional[Decimal]:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None

    @property
    def spread_pct(self) -> Optional[Decimal]:
        """Spread as a percentage of the midpoint."""
        mid = self.midpoint
        if self.spread is not None and mid:
            return (self.spread / mid) * 100
        return None

    @property
    def bid_volume(self) -> Decimal:
        return sum((qty for _, qty in self.bids), Decimal("0"))

    @property
    def ask_volume(self) -> Decimal:
        return sum((qty for _, qty in self.asks), Decimal("0"))


@dataclass
class Market:
    id: str
    condition_id: str
    question: str
    slug: str

    yes_token: Token
    no_token: Token

    category: MarketCategory = MarketCategory.OTHER
    tags: list[str] = field(default_factory=list)

    end_date: Optional[datetime] = None
    created_at: Optional[datetime] = None

    # When the real-world event starts and ends (kickoff, speech...). Not the
    # same thing as end_date, which is when the market closes.
    event_start_date: Optional[datetime] = None
    event_end_date: Optional[datetime] = None

    volume_24h: Decimal = Decimal("0")
    liquidity: Decimal = Decimal("0")

    status: MarketStatus = MarketStatus.ACTIVE
    neg_risk: bool = False
    # Shared by every option of a negative-risk event ("Who will win X?"),
    # where exactly one option resolves YES
    neg_risk_market_id: Optional[str] = None
    event_id: Optional[str] = None

    order_book: Optional[OrderBook] = None

    crypto_asset: Optional[str] = None
    price_target: Optional[Decimal] = None

    # Filled in by the classifier
    event_type: EventType = EventType.UNKNOWN
    monitoring_type: Optional[MonitoringType] = None

    @property
    def time_to_expiry_hours(self) -> Optional[float]:
        if self.end_date:
            delta = self.end_date - utc_now()
            return max(0.0, delta.total_seconds() / 3600)
        return None

    @property
    def yes_price(self) -> Decimal:
        return self.yes_token.price

    @property
    def no_price(self) -> Decimal:
        return self.no_token.price

    @property
    def is_resolved(self) -> bool:
        """Closed with final prices: 1 and 0, or 0.5 each for a 50-50 resolution."""
        prices = {self.yes_price, self.no_price}
        return self.status != MarketStatus.ACTIVE and (
            prices == {Decimal("0"), Decimal("1")} or prices == {Decimal("0.5")}
        )


@dataclass
class Order:
    id: str
    market_id: str
    token_id: str

    side: OrderSide
    order_type: OrderType

    price: Decimal
    size: Decimal

    filled_size: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None

    status: str = "pending"
    created_at: datetime = field(default_factory=utc_now)

    client_order_id: Optional[str] = None

    @property
    def is_filled(self) -> bool:
        return self.filled_size >= self.size

    @property
    def remaining_size(self) -> Decimal:
        return self.size - self.filled_size


@dataclass
class Position:
    id: str
    market_id: str
    token_id: str
    outcome: str

    size: Decimal  # shares
    avg_entry_price: Decimal

    current_price: Decimal = Decimal("0")
    exit_price: Optional[Decimal] = None

    status: PositionStatus = PositionStatus.OPEN
    strategy: StrategyType = StrategyType.NONE

    # Resting entry order while PENDING
    entry_order_id: Optional[str] = None
    ordered_size: Optional[Decimal] = None

    # hedge_symbol, hedge_side and delta_neutral are set when the position is
    # opened; the other hedge fields once the hedge is actually on
    hedge_exchange: Optional[str] = None
    hedge_symbol: Optional[str] = None
    hedge_side: Optional[OrderSide] = None
    delta_neutral: bool = False
    hedge_size: Optional[Decimal] = None  # USD notional at entry
    hedge_base_size: Optional[Decimal] = None  # tokens held on Drift right now
    hedge_entry_price: Optional[Decimal] = None

    # Planned when the position is opened, placed once the entry fills
    take_profit_price: Optional[Decimal] = None
    take_profit_order_id: Optional[str] = None

    opened_at: datetime = field(default_factory=utc_now)
    closed_at: Optional[datetime] = None

    entry_reason: str = ""

    @property
    def has_open_hedge(self) -> bool:
        return bool(self.hedge_base_size)

    @property
    def unrealized_pnl(self) -> Decimal:
        return (self.current_price - self.avg_entry_price) * self.size

    @property
    def unrealized_pnl_pct(self) -> Decimal:
        if self.avg_entry_price > 0:
            return ((self.current_price / self.avg_entry_price) - 1) * 100
        return Decimal("0")

    @property
    def realized_pnl(self) -> Decimal:
        """PnL of the Polymarket leg once it's closed, 0 while it's still open."""
        if self.exit_price is None:
            return Decimal("0")
        return (self.exit_price - self.avg_entry_price) * self.size

    @property
    def realized_pnl_pct(self) -> Decimal:
        if self.exit_price is None or self.avg_entry_price <= 0:
            return Decimal("0")
        return ((self.exit_price / self.avg_entry_price) - 1) * 100


@dataclass
class StrategySignal:
    market: Market
    strategy: StrategyType

    side: OrderSide
    token_id: str

    target_price: Decimal
    # The bot sets the share count from fixed_trade_size_usd and target_price before execution.
    target_size: Decimal

    confidence: Decimal = Decimal("0")
    signal_strength: SignalStrength = SignalStrength.MODERATE

    reason: str = ""
    data_sources: list[str] = field(default_factory=list)
    source_agreement: int = 0

    created_at: datetime = field(default_factory=utc_now)

    requires_hedge: bool = False
    hedge_exchange: Optional[str] = None
    hedge_symbol: Optional[str] = None

    # Market making: sell back at this price once filled
    take_profit_price: Optional[Decimal] = None

    # Keep the hedge at its notional with DeltaManager
    delta_neutral_mode: bool = False

    # Mutual exclusivity: ids of the other options of the same question, and
    # whether they should get NO orders once this one is filled
    related_markets: list[str] = field(default_factory=list)
    no_signals_for_related: bool = False
    # What the signal is based on: the winning team or option ("Lakers",
    # "Oracle") or a count (250). outcome_is_final says the value can't change
    # any more (game over, speech finished); a live count can only go up.
    confirmed_value: Optional[str | int] = None
    outcome_is_final: bool = False


@dataclass
class TradeResult:
    success: bool
    order_id: Optional[str] = None
    filled_size: Decimal = Decimal("0")
    filled_price: Optional[Decimal] = None
    error_message: Optional[str] = None
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class LiveScore:
    match_id: str
    sport: SportType
    home_team: str
    away_team: str
    home_score: int = 0
    away_score: int = 0
    period: int = 1
    time_remaining: int = 0  # seconds left in the period (the half, for soccer)
    status: str = "live"
    source: str = ""
    timestamp: datetime = field(default_factory=utc_now)
    extra: dict = field(default_factory=dict)


@dataclass
class LoLMatchState:
    """Snapshot of a live League of Legends game, seen from team1."""
    match_id: str
    team1: str
    team2: str
    team1_side: str = "blue"
    status: str = "live"
    source: str = ""
    game_time_minutes: float = 0.0

    gold_difference: int = 0  # team1 - team2
    xp_difference: int = 0

    team1_kills: int = 0
    team2_kills: int = 0
    team1_towers: int = 0
    team2_towers: int = 0
    team1_inhibitors: int = 0
    team2_inhibitors: int = 0
    team1_dragons: int = 0
    team2_dragons: int = 0
    team1_dragon_soul: bool = False
    team2_dragon_soul: bool = False
    team1_elder_dragon: bool = False
    team2_elder_dragon: bool = False
    team1_heralds: int = 0
    team2_heralds: int = 0
    team1_barons: int = 0
    team2_barons: int = 0
    team1_baron_buff: bool = False
    team2_baron_buff: bool = False
    team1_baron_buff_players: int = 0
    team2_baron_buff_players: int = 0
    team1_alive: int = 5
    team2_alive: int = 5

    # "team1", "team2" or None if it hasn't happened yet
    first_blood_team: Optional[str] = None
    first_tower_team: Optional[str] = None
    first_dragon_team: Optional[str] = None
    first_herald_team: Optional[str] = None
    first_baron_team: Optional[str] = None

    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class EarningsData:
    symbol: str
    company_name: str
    report_date: datetime
    report_time: str = "unknown"
    eps_expected: Optional[Decimal] = None
    eps_actual: Optional[Decimal] = None
    revenue_expected: Optional[Decimal] = None
    revenue_actual: Optional[Decimal] = None
    surprise_pct: Optional[Decimal] = None
    # "beat", "miss" or "inline" when the source only gives a verdict (headlines)
    beat_miss: Optional[str] = None
    source: str = ""
    timestamp: datetime = field(default_factory=utc_now)

    @property
    def has_result(self) -> bool:
        return self.eps_actual is not None or self.beat_miss is not None


@dataclass
class MentionCount:
    keyword: str
    count: int
    target: int
    source: str = ""
    speech_title: str = ""
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class NewsConsensus:
    outcome: str
    confidence: float
    supporting_sources: int
    total_sources: int = 0
    sources: list[dict] = field(default_factory=list)
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class Tweet:
    tweet_id: str
    author_username: str
    text: str
    created_at: datetime
    author_name: str = ""
    author_verified: bool = False
    likes: int = 0
    retweets: int = 0
    replies: int = 0


@dataclass
class TweetMarketMatch:
    """A parsed "will X post N-M tweets between A and B" market."""
    username: str
    display_name: str
    count_min: int
    count_max: int
    start_date: datetime
    end_date: datetime


@dataclass
class TweetCountResult:
    username: str
    count: int
    start_date: datetime
    end_date: datetime
    tweets: list[Tweet] = field(default_factory=list)
    # False when we ran out of pages before reaching start_date, so the count
    # is a lower bound
    complete: bool = True
