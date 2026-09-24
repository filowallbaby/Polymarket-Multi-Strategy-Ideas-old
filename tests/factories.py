from datetime import timedelta
from decimal import Decimal
from typing import Optional

from models.domain import Market, MarketCategory, Token, utc_now


def make_market(
    question: str,
    market_id: str = "m1",
    yes_price: str = "0.5",
    no_price: str = "0.5",
    category: MarketCategory = MarketCategory.OTHER,
    hours_to_expiry: Optional[float] = 48,
    **kwargs,
) -> Market:
    end_date = utc_now() + timedelta(hours=hours_to_expiry) if hours_to_expiry is not None else None
    return Market(
        id=market_id,
        condition_id=f"cond-{market_id}",
        question=question,
        slug=question.lower().replace(" ", "-")[:60],
        yes_token=Token(token_id=f"{market_id}-yes", outcome="Yes", price=Decimal(yes_price)),
        no_token=Token(token_id=f"{market_id}-no", outcome="No", price=Decimal(no_price)),
        category=category,
        end_date=end_date,
        **kwargs,
    )
