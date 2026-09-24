"""
Bot configuration: one dataclass per component and strategy, filled from
config/config.yaml by load_config(). Anything missing from the YAML keeps the
default defined here.
"""

import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

import yaml


logger = logging.getLogger(__name__)


@dataclass
class PolymarketConfig:
    """
    Polymarket CLOB connection and wallet settings.

    chain_id 137 is Polygon mainnet. funder_address is the wallet that holds the
    funds. signature_type: 0 = EOA, 1 = email login, 2 = browser wallet.
    """
    host: str = "https://clob.polymarket.com"
    gamma_url: str = "https://gamma-api.polymarket.com"
    chain_id: int = 137
    private_key: str = ""
    funder_address: str = ""
    signature_type: int = 1


@dataclass
class DriftConfig:
    """
    Drift Protocol (Solana) settings, used for hedging.

    private_key can be base58, hex or a JSON byte array.
    """
    private_key: str = ""
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    sub_account_id: int = 0


@dataclass
class EventDrivenConfig:
    """
    Event-driven strategy (news, announcements).

    One authoritative outlet is always enough. min_sources_required is how many
    other sources have to agree before we trust them instead.
    """
    enabled: bool = True
    min_sources_required: int = 1
    min_confidence: Decimal = Decimal("0.90")
    news_check_interval_seconds: int = 30


@dataclass
class FairValueConfig:
    """
    Fair value strategy.

    Only markets expiring between min_time_to_expiry_hours and
    max_time_to_expiry_hours are considered (30 min to 7 days by default).
    """
    enabled: bool = True
    min_time_to_expiry_hours: float = 0.5
    max_time_to_expiry_hours: float = 168.0
    volatility_lookback_multiplier: float = 1.5
    min_mispricing_threshold_pct: Decimal = Decimal("20.0")  # need at least 20% mispricing to enter
    exit_mispricing_threshold_pct: Decimal = Decimal("2.0")  # exit with a LIMIT once mispricing < 2%


@dataclass
class MarketMakingConfig:
    """
    Market making. Quotes are LIMIT orders at best_bid + 1 tick to capture the spread.

    The tightest spread worth quoting is 2 ticks (0.02 with tick_size 0.01): at
    1 tick there's no room to sit between bid and ask. max_open_orders caps how
    many market making positions are open at once.

    With delta_neutral_mode on, hedgeable (crypto) markets also get a short on
    Drift to cancel the directional exposure. tp_below_best_ask puts the TP just
    under best_ask instead of at entry + 1 tick, so we get out faster.
    """
    enabled: bool = True
    max_spread_pct: Decimal = Decimal("30")
    bid_ask_imbalance_max: Decimal = Decimal("0.5")
    max_open_orders: int = 10
    delta_neutral_mode: bool = True
    tp_below_best_ask: bool = True


@dataclass
class SportsLiveRacingConfig:
    """
    Live sports racing: trade as soon as a game is effectively decided.

    Thresholds are conservative, we only enter at ~98%+ win probability:
    NBA 20+ points up in the last 5 minutes, NFL 21+ points up in the 4th
    quarter, soccer 2+ goals up after the 75th minute.
    """
    enabled: bool = True
    sports: list[str] = field(default_factory=lambda: ["nba", "nfl", "soccer", "nhl", "mlb"])
    data_sources: list[str] = field(default_factory=lambda: ["flashscore"])  # fastest source only
    min_confidence: Decimal = Decimal("0.98")
    poll_interval_seconds: int = 3
    min_lead_nba: int = 20   # points
    min_lead_nfl: int = 21   # points (3 TDs)
    min_lead_soccer: int = 2  # goals
    use_mutual_exclusivity: bool = True  # also buy NO on the other team


@dataclass
class EsportsLiveRacingConfig:
    """
    Live esports racing (League of Legends only for now).

    lolesports is Riot's official API: free and ~5-15s behind the game.
    PandaScore lags 20-30s, too slow for racing, so its key is deprecated.
    """
    enabled: bool = True
    games: list[str] = field(default_factory=lambda: ["lol"])
    data_sources: list[str] = field(default_factory=lambda: ["lolesports"])  # fastest source only
    min_confidence: Decimal = Decimal("0.95")
    poll_interval_seconds: int = 3
    min_gold_lead_lol: int = 10000
    min_towers_lead_lol: int = 5
    use_mutual_exclusivity: bool = True  # also buy NO on the other team


@dataclass
class EarningsCalendarConfig:
    """
    Earnings report trading.

    Source latency: SEC EDGAR RSS ~10-30s (primary, free), Google News ~30-60s
    (backup, free), Yahoo Finance 15-60 min (too slow for racing, off by default).
    """
    enabled: bool = True
    use_sec_edgar: bool = True
    use_google_news: bool = True
    use_yahoo_finance: bool = False
    entry_type: str = "MARKET"  # MARKET for speed, LIMIT for a better price
    poll_interval_seconds: int = 3


@dataclass
class MentionCountConfig:
    """
    Markets on how many times a word or phrase is said in a speech or transcript.

    trigger_distance is how close the count must get to the target before we
    trade (1 = within one mention).
    """
    enabled: bool = True
    trigger_distance: int = 1
    speech_sources: list[str] = field(default_factory=lambda: ["fed_transcript", "youtube_captions"])
    min_video_confidence: float = 0.6
    poll_interval_seconds: int = 3


@dataclass
class TwitterConfig:
    """
    Twitter/X via Nitter scraping.

    Nitter instances are rotated and max_retries applies per instance.
    whitelisted_accounts are trusted even without a blue check.
    """
    enabled: bool = True
    nitter_instances: list[str] = field(default_factory=lambda: [
        "nitter.poast.org",
        "nitter.privacydev.net",
        "nitter.woodland.cafe",
        "nitter.lucabased.xyz",
    ])
    whitelisted_accounts: list[str] = field(default_factory=lambda: [
        # News agencies
        "reuters", "ap", "bbcbreaking", "afp",
        # Crypto
        "whale_alert", "coindesk", "cointelegraph",
        # Finance
        "wsj", "bloomberg", "ft", "cnbc",
        # Politics/Government
        "potus", "whitehouse", "federalreserve",
        # Tech influencers
        "elonmusk", "sama", "naval",
    ])
    request_timeout: int = 15
    max_retries: int = 3


@dataclass
class LegalCertaintyConfig:
    """
    Legal outcomes (rulings, verdicts) and other confirmed events: acquisitions,
    diplomatic meetings, strikes, IPOs. A market is only polled once it's within
    max_hours_to_expiry of closing.
    """
    enabled: bool = True
    sources: list[str] = field(default_factory=lambda: ["court_listener", "supreme_court", "reuters_legal"])
    max_hours_to_expiry: float = 48.0
    poll_interval_seconds: int = 30


@dataclass
class FilterConfig:
    """
    Market filters.

    subjective_patterns are regexes for questions with no objective answer
    ("best model", "most popular"); matching markets are skipped when
    skip_subjective is on. Markets whose event is more than
    max_days_before_event away go to SCHEDULED instead of being monitored, so we
    don't search for 2028 election news in 2025.
    """
    skip_subjective: bool = True
    subjective_patterns: list[str] = field(default_factory=lambda: [
        r"best .* (model|product|company|stock|crypto)",
        r"worst .* (model|product|company|stock|crypto)",
        r"most (influential|popular|important|successful)",
        r"will .* be (better|worse) than",
        r"which .* (best|worst|most)",
        r"who .* (best|worst|most)",
        r"rank .* (best|top)",
    ])
    max_days_before_event: int = 7


@dataclass
class ScannerConfig:
    """Market scanner settings. Volume and liquidity are in USD."""
    scan_interval_seconds: int = 30
    min_volume_24h: Decimal = Decimal("10000")
    min_liquidity: Decimal = Decimal("5000")
    max_markets_per_scan: int = 100


@dataclass
class LoggingConfig:
    trade_log_file: str = "logs/trades.log"
    app_log_file: str = "logs/app.log"
    log_level: str = "INFO"


@dataclass
class DeltaManagementConfig:
    """
    Delta management for hedged positions.

    drift_threshold_pct is in percent (1.0 = 1%): past that, the hedge is
    rebalanced.
    """
    enabled: bool = True
    rebalance_interval_seconds: int = 30
    drift_threshold_pct: Decimal = Decimal("1.0")
    max_rebalance_attempts: int = 3


@dataclass
class MutualExclusivityConfig:
    """
    NO orders on the other options of a question once one outcome is confirmed.

    Every NO is checked against the question structure first (see
    strategies/mutual_exclusivity.py) and uses the same fixed size as any trade.
    """
    enabled: bool = True
    auto_no_signals: bool = True


@dataclass
class RateLimitingConfig:
    """Order pacing, to stay clear of Cloudflare blocks and API rate limits."""
    order_cooldown_seconds: int = 5
    cloudflare_backoff_seconds: int = 60


@dataclass
class Config:
    polymarket: PolymarketConfig = field(default_factory=PolymarketConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)

    event_driven: EventDrivenConfig = field(default_factory=EventDrivenConfig)
    fair_value: FairValueConfig = field(default_factory=FairValueConfig)
    market_making: MarketMakingConfig = field(default_factory=MarketMakingConfig)
    sports_live_racing: SportsLiveRacingConfig = field(default_factory=SportsLiveRacingConfig)
    esports_live_racing: EsportsLiveRacingConfig = field(default_factory=EsportsLiveRacingConfig)
    earnings_calendar: EarningsCalendarConfig = field(default_factory=EarningsCalendarConfig)
    mention_count: MentionCountConfig = field(default_factory=MentionCountConfig)
    twitter: TwitterConfig = field(default_factory=TwitterConfig)
    legal_certainty: LegalCertaintyConfig = field(default_factory=LegalCertaintyConfig)

    filters: FilterConfig = field(default_factory=FilterConfig)
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    delta_management: DeltaManagementConfig = field(default_factory=DeltaManagementConfig)
    mutual_exclusivity: MutualExclusivityConfig = field(default_factory=MutualExclusivityConfig)
    rate_limiting: RateLimitingConfig = field(default_factory=RateLimitingConfig)

    fixed_trade_size_usd: Decimal = Decimal("100")
    hedge_leverage: int = 5
    # An entry order still resting after this is cancelled (a partial fill is kept)
    entry_timeout_seconds: int = 300
    youtube_api_key: str = ""


# Secrets can come from the environment (or a .env file) instead of the YAML,
# so config.yaml can be committed without keys in it
ENV_OVERRIDES = {
    "POLYMARKET_PRIVATE_KEY": ("polymarket", "private_key"),
    "POLYMARKET_FUNDER_ADDRESS": ("polymarket", "funder_address"),
    "DRIFT_PRIVATE_KEY": ("drift", "private_key"),
    "DRIFT_RPC_URL": ("drift", "rpc_url"),
    "YOUTUBE_API_KEY": (None, "youtube_api_key"),
}


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load config/config.yaml (or config_path) over the defaults, then apply
    the environment variables in ENV_OVERRIDES. A .env file in the working
    directory is read first if python-dotenv is installed.

    Raises FileNotFoundError if the YAML file is missing.
    """
    config = Config()

    if config_path is None:
        config_path = "config/config.yaml"

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        yaml_config = yaml.safe_load(f)

    if yaml_config:
        _merge_section(config, yaml_config, "")

    _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: Config) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    for env_name, (section, key) in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            setattr(getattr(config, section) if section else config, key, value)


def _merge_section(target: Any, values: dict, path: str) -> None:
    """
    Copy YAML values onto a config dataclass, in place.

    Each value is converted to the type of the field's default (Decimal for
    money and thresholds, int, float, bool...). Unknown keys are logged and
    skipped so a typo in the YAML doesn't go unnoticed.
    """
    if not isinstance(values, dict):
        raise ValueError(f"Config section '{path.rstrip('.') or 'root'}' must be a mapping")

    known = {f.name for f in fields(target)}
    for key, value in values.items():
        if key not in known:
            logger.warning(f"Unknown config key '{path}{key}', ignored")
            continue

        current = getattr(target, key)
        if is_dataclass(current):
            _merge_section(current, value or {}, f"{path}{key}.")
        else:
            setattr(target, key, _coerce(value, current, f"{path}{key}"))


def _coerce(value: Any, default: Any, name: str) -> Any:
    if value is None or default is None:
        return value
    try:
        # bool first: bool is a subclass of int
        if isinstance(default, bool):
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if isinstance(default, Decimal):
            return Decimal(str(value))
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value)
        if isinstance(default, str):
            return str(value)
        if isinstance(default, list):
            return list(value)
    except (TypeError, ValueError, ArithmeticError) as e:
        raise ValueError(f"Bad value for config key '{name}': {value!r}") from e
    return value
