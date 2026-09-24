"""
Pricing helpers for price-target markets ("Will BTC be above $100k on Friday?").

A YES share pays $1 if the condition holds, so its fair price is the
probability of the condition. Spot is modelled as driftless GBM (risk-neutral,
zero rates), which is good enough over the days-to-weeks horizons these
markets run on.

Two kinds of question:
- terminal ("above", "below"): only the price at expiry matters
- touch ("reach", "hit", "dip to"): YES as soon as the price trades through
  the strike at any point before expiry. Using the terminal formula here
  roughly halves the probability, so these get the barrier formula.
"""
from __future__ import annotations
import math
import re
from enum import Enum
from typing import Optional

from scipy.stats import norm


class PriceCondition(Enum):
    ABOVE = "above"            # above the strike at expiry
    BELOW = "below"            # below the strike at expiry
    TOUCH_UP = "touch_up"      # trades at or above the strike before expiry
    TOUCH_DOWN = "touch_down"  # trades at or below the strike before expiry

    @property
    def is_bullish(self) -> bool:
        """YES wins when the price goes up."""
        return self in (PriceCondition.ABOVE, PriceCondition.TOUCH_UP)


# Order matters: "dip to" and "fall to" are checked before plain "below", and
# touch wording before terminal wording.
_CONDITION_PATTERNS = [
    (PriceCondition.TOUCH_DOWN, re.compile(r"\b(dips?|falls?|drops?|crash(es)?|sinks?) (to|below|under)\b", re.I)),
    (PriceCondition.TOUCH_UP, re.compile(r"\b(reach(es)?|hits?|touch(es)?)\b", re.I)),
    (PriceCondition.BELOW, re.compile(r"\b(below|under|lower than|less than)\b", re.I)),
    (PriceCondition.ABOVE, re.compile(r"\b(above|over|higher than|greater than|more than)\b", re.I)),
]


def parse_price_condition(question: str) -> Optional[PriceCondition]:
    """Read the condition from the question wording, or None if it's unclear."""
    for condition, pattern in _CONDITION_PATTERNS:
        if pattern.search(question):
            return condition
    return None


def condition_probability(
    condition: PriceCondition,
    spot: float,
    strike: float,
    years: float,
    volatility: float,
) -> float:
    """Probability that `condition` resolves YES, under driftless GBM."""
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")

    if years <= 0 or volatility <= 0:
        # Nothing left to diffuse: it's decided by where the price is now
        if condition in (PriceCondition.ABOVE, PriceCondition.TOUCH_UP):
            return 1.0 if spot >= strike else 0.0
        return 1.0 if spot <= strike else 0.0

    sigma_sqrt_t = volatility * math.sqrt(years)
    half_var = 0.5 * volatility ** 2 * years
    log_moneyness = math.log(strike / spot)

    if condition == PriceCondition.ABOVE:
        return float(norm.cdf((-log_moneyness - half_var) / sigma_sqrt_t))

    if condition == PriceCondition.BELOW:
        return float(norm.cdf((log_moneyness + half_var) / sigma_sqrt_t))

    # Barrier hit probability for a log-price with drift -sigma^2/2 (reflection
    # principle). The exp(2*mu*b/sigma^2) factor reduces to spot/strike.
    if condition == PriceCondition.TOUCH_UP:
        if spot >= strike:
            return 1.0
        p = (norm.cdf((-log_moneyness - half_var) / sigma_sqrt_t)
             + (spot / strike) * norm.cdf((-log_moneyness + half_var) / sigma_sqrt_t))
        return float(min(p, 1.0))

    if spot <= strike:
        return 1.0
    p = (norm.cdf((log_moneyness + half_var) / sigma_sqrt_t)
         + (spot / strike) * norm.cdf((log_moneyness - half_var) / sigma_sqrt_t))
    return float(min(p, 1.0))
