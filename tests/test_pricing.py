import math
import random

import pytest

from core.pricing import PriceCondition, condition_probability, parse_price_condition


@pytest.mark.parametrize("question, expected", [
    ("Will Bitcoin be above $100,000 on December 31?", PriceCondition.ABOVE),
    ("Will ETH close over $4,000 this week?", PriceCondition.ABOVE),
    ("Will Solana be below $150 on Friday?", PriceCondition.BELOW),
    ("Will Bitcoin reach $120,000 in December?", PriceCondition.TOUCH_UP),
    ("Will BTC hit $150k by March?", PriceCondition.TOUCH_UP),
    ("Will Bitcoin dip to $80,000 in November?", PriceCondition.TOUCH_DOWN),
    ("Will ETH fall below $2,000 this month?", PriceCondition.TOUCH_DOWN),
    ("Will the Bitcoin ETF be approved?", None),
])
def test_parse_price_condition(question, expected):
    assert parse_price_condition(question) == expected


def test_terminal_probabilities_add_up():
    above = condition_probability(PriceCondition.ABOVE, 100, 110, 0.1, 0.6)
    below = condition_probability(PriceCondition.BELOW, 100, 110, 0.1, 0.6)
    assert above + below == pytest.approx(1.0)
    assert 0 < above < 0.5


def test_at_the_money_is_just_under_half():
    # Driftless GBM: the median ends slightly below spot, N(-sigma*sqrt(T)/2)
    p = condition_probability(PriceCondition.ABOVE, 100, 100, 0.1, 0.5)
    assert p == pytest.approx(0.4685, abs=1e-3)


def test_touch_is_about_twice_terminal_for_small_volatility():
    terminal = condition_probability(PriceCondition.ABOVE, 100, 105, 0.05, 0.2)
    touch = condition_probability(PriceCondition.TOUCH_UP, 100, 105, 0.05, 0.2)
    assert touch > terminal
    assert touch == pytest.approx(2 * terminal, rel=0.1)


def test_touch_already_through_the_strike():
    assert condition_probability(PriceCondition.TOUCH_UP, 120, 100, 0.1, 0.5) == 1.0
    assert condition_probability(PriceCondition.TOUCH_DOWN, 80, 100, 0.1, 0.5) == 1.0


def test_no_time_left_uses_spot():
    assert condition_probability(PriceCondition.ABOVE, 101, 100, 0, 0.5) == 1.0
    assert condition_probability(PriceCondition.BELOW, 101, 100, 0, 0.5) == 0.0


@pytest.mark.parametrize("condition, spot, strike", [
    (PriceCondition.ABOVE, 100, 108),
    (PriceCondition.TOUCH_UP, 100, 108),
    (PriceCondition.TOUCH_DOWN, 100, 93),
])
def test_matches_monte_carlo(condition, spot, strike):
    rng = random.Random(7)
    years, vol, steps, paths = 0.05, 0.7, 250, 4000
    dt = years / steps
    hits = 0
    for _ in range(paths):
        s = spot
        hit = False
        for _ in range(steps):
            s *= math.exp(-0.5 * vol * vol * dt + vol * math.sqrt(dt) * rng.gauss(0, 1))
            if condition == PriceCondition.TOUCH_UP and s >= strike:
                hit = True
                break
            if condition == PriceCondition.TOUCH_DOWN and s <= strike:
                hit = True
                break
        if condition == PriceCondition.ABOVE:
            hit = s > strike
        hits += hit
    expected = condition_probability(condition, spot, strike, years, vol)
    # Discrete monitoring misses some touches, so allow a few points of slack
    assert hits / paths == pytest.approx(expected, abs=0.04)
