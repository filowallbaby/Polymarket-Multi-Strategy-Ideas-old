"""
Watchlist of SCHEDULED markets waiting for their event to start.

A market is ready to be promoted to CONTINUOUS once its monitor_from time
(worked out by the classifier) or its event start date has passed. A start
date from the API is ignored while the question still names a future year,
since it can be the market's open date rather than the event's.
"""

from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from models.domain import Market, EventType


logger = logging.getLogger(__name__)


YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")


def _names_future_year(text: str, now: datetime) -> bool:
    return any(int(year) > now.year for year in YEAR_PATTERN.findall(text or ""))


@dataclass
class ScheduledMarket:
    """A watchlist entry, with what we need to decide when to promote it."""
    market: Market
    event_start_date: Optional[datetime]
    event_type: EventType = EventType.UNKNOWN
    monitor_from: Optional[datetime] = None
    added_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    reason: str = ""  # why it was scheduled, e.g. "sports_no_event_date", "fixed_date_..."

    @property
    def is_ready(self) -> bool:
        now = datetime.now(timezone.utc)

        if self.monitor_from and self.monitor_from <= now:
            return True

        if not self.event_start_date or self.event_start_date > now:
            return False

        return not _names_future_year(self.market.question, now)


class Watchlist:
    """SCHEDULED markets waiting for their event to start."""

    def __init__(self):
        self._scheduled: dict[str, ScheduledMarket] = {}  # market_id -> ScheduledMarket

    def add(
        self,
        market: Market,
        reason: str = "",
        monitor_from: Optional[datetime] = None,
    ) -> None:
        """Add a market, or refresh its data if it's already on the list."""
        if market.id in self._scheduled:
            self.update_market(market)
            return

        scheduled_market = ScheduledMarket(
            market=market,
            event_start_date=market.event_start_date,
            event_type=market.event_type,
            monitor_from=monitor_from,
            reason=reason,
        )
        self._scheduled[market.id] = scheduled_market

        logger.debug(
            f"Added to watchlist: {market.slug} "
            f"(event_type: {market.event_type.value}, event_start: {market.event_start_date}, reason: {reason})"
        )

    def remove(self, market_id: str) -> Optional[Market]:
        """Remove a market (promoted or expired) and return it, or None if absent."""
        scheduled = self._scheduled.pop(market_id, None)
        if scheduled:
            return scheduled.market
        return None

    def get_ready_markets(self) -> list[Market]:
        """
        Markets whose event has started and can be promoted to CONTINUOUS.

        They stay on the watchlist; removing them is up to the caller.
        """
        ready = []
        for scheduled in self._scheduled.values():
            if scheduled.is_ready:
                ready.append(scheduled.market)
        return ready

    def get_markets_needing_refresh(self) -> list[str]:
        """IDs of markets with no event_start_date yet, to re-fetch from the API."""
        needs_refresh = []
        for market_id, scheduled in self._scheduled.items():
            if scheduled.event_start_date is None:
                needs_refresh.append(market_id)
        return needs_refresh

    def update_market(self, market: Market) -> bool:
        """Update a market's data after an API refresh. False if it isn't on the list."""
        if market.id not in self._scheduled:
            return False

        scheduled = self._scheduled[market.id]
        # Gamma doesn't know the event type, keep the classifier's
        market.event_type = scheduled.event_type
        market.monitoring_type = scheduled.market.monitoring_type
        scheduled.market = market
        if market.event_start_date:
            scheduled.event_start_date = market.event_start_date
        return True

    def get(self, market_id: str) -> Optional[Market]:
        """Look up a market without removing it."""
        scheduled = self._scheduled.get(market_id)
        return scheduled.market if scheduled else None

    def contains(self, market_id: str) -> bool:
        return market_id in self._scheduled

    def get_all(self) -> list[ScheduledMarket]:
        return list(self._scheduled.values())

    def get_stats(self) -> dict[str, int]:
        total = len(self._scheduled)
        with_date = sum(1 for s in self._scheduled.values() if s.event_start_date)
        ready = sum(1 for s in self._scheduled.values() if s.is_ready)

        return {
            "total": total,
            "with_event_date": with_date,
            "without_event_date": total - with_date,
            "ready_to_promote": ready,
        }

    def clear(self) -> int:
        """Empty the watchlist and return how many markets were removed."""
        count = len(self._scheduled)
        self._scheduled.clear()
        return count

    def __len__(self) -> int:
        return len(self._scheduled)

    def __contains__(self, market_id: str) -> bool:
        return market_id in self._scheduled
