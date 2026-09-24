from datetime import timedelta
from decimal import Decimal

from config.settings import FairValueConfig
from models.domain import MarketCategory, Position, utc_now
from strategies.base import StrategyContext
from strategies.fair_value import FairValueStrategy
from factories import make_market


def btc_market(question, yes, no, hours=24):
    return make_market(
        question,
        yes_price=yes,
        no_price=no,
        category=MarketCategory.CRYPTO,
        hours_to_expiry=hours,
        crypto_asset="BTCUSDT",
        price_target=Decimal("100000"),
    )


def context(market, spot):
    return StrategyContext(market=market, current_price=Decimal(spot))


async def test_buys_yes_when_it_is_cheap():
    # Spot well above the strike a day before expiry: YES is worth ~1
    market = btc_market("Will Bitcoin be above $100,000 on Friday?", "0.60", "0.40")
    signal = await FairValueStrategy(FairValueConfig()).evaluate(context(market, "110000"))
    assert signal.token_id == market.yes_token.token_id
    assert signal.requires_hedge and signal.delta_neutral_mode


async def test_below_market_compares_yes_with_yes():
    # "Below" question with spot far above the strike: YES is almost worthless,
    # so an expensive YES means buying NO
    market = btc_market("Will Bitcoin be below $100,000 on Friday?", "0.50", "0.50")
    signal = await FairValueStrategy(FairValueConfig()).evaluate(context(market, "120000"))
    assert signal.token_id == market.no_token.token_id


async def test_fairly_priced_market_is_left_alone():
    market = btc_market("Will Bitcoin be above $100,000 on Friday?", "0.47", "0.53")
    signal = await FairValueStrategy(FairValueConfig()).evaluate(context(market, "100000"))
    assert signal is None


def test_unreadable_questions_are_not_applicable():
    market = btc_market("Bitcoin $100,000 on Friday?", "0.5", "0.5")
    assert not FairValueStrategy(FairValueConfig()).is_applicable(market)


def test_exit_once_mispricing_is_gone():
    strategy = FairValueStrategy(FairValueConfig())
    market = btc_market("Will Bitcoin be above $100,000 on Friday?", "0.99", "0.01")
    position = Position(
        id="p", market_id=market.id, token_id=market.yes_token.token_id, outcome="YES",
        size=Decimal("10"), avg_entry_price=Decimal("0.6"),
    )
    should_exit, price = strategy.should_exit_position(position, context(market, "150000"))
    assert should_exit
    assert price > Decimal("0.99")


def test_volatility_uses_sample_spacing():
    strategy = FairValueStrategy(FairValueConfig())
    now = utc_now()
    # Alternating +-1% moves every minute is a lot of volatility
    prices = [(now - timedelta(minutes=100 - i), Decimal("100") * (Decimal("1.01") if i % 2 else 1)) for i in range(100)]
    assert strategy._calculate_volatility(prices, 24) == 3.0
    # Too little history falls back to the default
    assert strategy._calculate_volatility(prices[:5], 24) == 0.6


def test_exit_when_the_market_is_above_fair_value():
    strategy = FairValueStrategy(FairValueConfig())
    # Spot right at the strike, so YES is worth about 0.49, but it trades at 0.60
    market = btc_market("Will Bitcoin be above $100,000 on Friday?", "0.60", "0.40")
    position = Position(
        id="p", market_id=market.id, token_id=market.yes_token.token_id, outcome="YES",
        size=Decimal("10"), avg_entry_price=Decimal("0.4"),
    )
    should_exit, price = strategy.should_exit_position(position, context(market, "100000"))
    assert should_exit
    # Sell at the market price, not at the lower fair value
    assert price == Decimal("0.60")
