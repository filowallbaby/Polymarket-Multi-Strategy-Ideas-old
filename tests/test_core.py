import logging
from datetime import timedelta
from decimal import Decimal

import pytest

from config.settings import Config, FilterConfig, load_config
from core.classifier import MarketClassifier
from core.router import ROUTING_ORDER, StrategyRouter
from core.watchlist import Watchlist
from models.domain import MarketCategory, MonitoringType, StrategyType, utc_now
from factories import make_market


# Config

def test_shipped_config_loads_without_warnings(caplog):
    with caplog.at_level(logging.WARNING, logger="config.settings"):
        config = load_config("config/config.yaml")
    assert caplog.records == []
    assert isinstance(config.fixed_trade_size_usd, Decimal)
    assert isinstance(config.delta_management.drift_threshold_pct, Decimal)


def test_yaml_values_are_converted(tmp_path, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(
        "fixed_trade_size_usd: 25\n"
        "scanner:\n  max_markets_per_scan: '50'\n"
        "fair_value:\n  enabled: 'false'\n  min_mispricing_threshold_pct: 15\n"
        "typo_section: 1\n"
    )
    with caplog.at_level(logging.WARNING, logger="config.settings"):
        config = load_config(str(path))

    assert config.fixed_trade_size_usd == Decimal("25")
    assert config.scanner.max_markets_per_scan == 50
    assert config.fair_value.enabled is False
    assert config.fair_value.min_mispricing_threshold_pct == Decimal("15")
    assert "typo_section" in caplog.text


def test_bad_value_names_the_key(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("scanner:\n  scan_interval_seconds: soon\n")
    with pytest.raises(ValueError, match="scanner.scan_interval_seconds"):
        load_config(str(path))


# Classifier and watchlist

@pytest.fixture
def classifier():
    return MarketClassifier(FilterConfig(max_days_before_event=7))


def test_subjective_markets_are_skipped(classifier):
    market = make_market("Most popular movie of 2024?")
    assert classifier.classify(market).monitoring_type == MonitoringType.SKIP


def test_game_tomorrow_is_scheduled_until_kickoff(classifier):
    kickoff = utc_now() + timedelta(days=1)
    market = make_market("Lakers vs Celtics", category=MarketCategory.SPORTS, event_start_date=kickoff)
    result = classifier.classify(market)
    assert result.monitoring_type == MonitoringType.SCHEDULED
    assert result.monitor_from == kickoff


def test_far_future_year_gets_a_monitor_from_date(classifier):
    year = utc_now().year + 3
    market = make_market(f"Will Kanye be elected president in {year}?", category=MarketCategory.ELECTIONS,
                         hours_to_expiry=24 * 365 * 3)
    result = classifier.classify(market)
    assert result.monitoring_type == MonitoringType.SCHEDULED
    assert result.monitor_from is not None


def test_watchlist_promotes_on_monitor_from():
    watchlist = Watchlist()
    market = make_market("Will something happen?")
    watchlist.add(market, "test", monitor_from=utc_now() - timedelta(minutes=1))
    assert watchlist.get_ready_markets() == [market]


def test_watchlist_ignores_api_start_date_while_question_names_a_future_year():
    watchlist = Watchlist()
    year = utc_now().year + 2
    market = make_market(f"Who will win the {year} election?", event_start_date=utc_now() - timedelta(days=30))
    watchlist.add(market, "test")
    assert watchlist.get_ready_markets() == []


def test_watchlist_refresh_keeps_event_type():
    watchlist = Watchlist()
    market = make_market("Lakers vs Celtics")
    market.event_type = market.event_type.FIXED_DATE
    watchlist.add(market)
    fresh = make_market("Lakers vs Celtics", event_start_date=utc_now())
    watchlist.update_market(fresh)
    assert watchlist.get("m1").event_type == market.event_type.FIXED_DATE


# Router

def test_router_falls_back_to_market_making():
    router = StrategyRouter(Config())
    market = make_market("Will it rain in Paris tomorrow?")
    assert router.route(market) == StrategyType.NONE

    from models.domain import OrderBook
    market.order_book = OrderBook(
        bids=[(Decimal("0.40"), Decimal("100"))],
        asks=[(Decimal("0.45"), Decimal("100"))],
    )
    assert router.route(market) == StrategyType.MARKET_MAKING


def test_routing_order_lists_every_strategy_once():
    assert len(ROUTING_ORDER) == len(set(ROUTING_ORDER)) == len(StrategyType) - 1
