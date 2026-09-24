"""
Decides when a market should be monitored: SKIP (resolved, expired or
subjective), SCHEDULED (event hasn't started, parked in the watchlist) or
CONTINUOUS (monitored now).

Examples:
    "Presidential Election 2028" -> SCHEDULED until shortly before the vote
    "Bitcoin above 100k on Friday?" -> CONTINUOUS
    "Most popular movie of 2024" -> SKIP (subjective)
"""

from __future__ import annotations
import calendar
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from models.domain import (
    Market, MarketCategory, MarketStatus, MonitoringType, EventType
)
from config.settings import FilterConfig


logger = logging.getLogger(__name__)

# OPEN_ENDED events can resolve at any moment, so they're always monitored
# instead of waiting for a date
OPEN_ENDED_PATTERNS = [
    re.compile(r"will .* (announce|release|resign|step down|fire|hire)", re.IGNORECASE),
    re.compile(r"will .* (drop|launch|reveal|disclose|unveil)", re.IGNORECASE),
    re.compile(r"will .* be (convicted|acquitted|charged|indicted|arrested)", re.IGNORECASE),
    re.compile(r"will .* (happen|occur|take place)", re.IGNORECASE),
    re.compile(r"will .* (sign|veto|pardon|commute)", re.IGNORECASE),
    re.compile(r"will .* (ban|approve|reject|block)", re.IGNORECASE),
]

# FIXED_DATE events have a known date (matchups, elections, earnings), so we
# wait for the event
FIXED_DATE_PATTERNS = [
    re.compile(r"(win|winner|beat|defeat|lose).*(game|match|series|fight|bout)", re.IGNORECASE),
    re.compile(r"vs\.?|versus", re.IGNORECASE),  # sports matchups
    re.compile(r"(election|vote|poll).*(day|night|results)", re.IGNORECASE),
    re.compile(r"(earnings|eps|revenue|quarterly|q[1-4]).*(beat|miss|report|exceed)", re.IGNORECASE),
    re.compile(r"(championship|finals?|playoff|tournament)", re.IGNORECASE),
    # Elections and nominations with a specific year ("2028 nomination", "presidential 2028")
    re.compile(r"(nomination|primary|caucus|convention).*\b20\d{2}\b", re.IGNORECASE),
    re.compile(r"\b20\d{2}\b.*(nomination|primary|caucus|convention)", re.IGNORECASE),
    re.compile(r"(presidential|president).*\b20\d{2}\b", re.IGNORECASE),
    re.compile(r"\b20\d{2}\b.*(presidential|president)", re.IGNORECASE),
    re.compile(r"election.*\b20\d{2}\b", re.IGNORECASE),
]

# A year in the question; the code checks whether it's in the future
YEAR_PATTERN = re.compile(r'\b(20\d{2})\b')

MONTHS = {
    'january': 1, 'jan': 1,
    'february': 2, 'feb': 2,
    'march': 3, 'mar': 3,
    'april': 4, 'apr': 4,
    'may': 5,
    'june': 6, 'jun': 6,
    'july': 7, 'jul': 7,
    'august': 8, 'aug': 8,
    'september': 9, 'sep': 9, 'sept': 9,
    'october': 10, 'oct': 10,
    'november': 11, 'nov': 11,
    'december': 12, 'dec': 12,
}

QUARTERS = {
    'q1': (1, 3),   # Jan-Mar
    'q2': (4, 6),   # Apr-Jun
    'q3': (7, 9),   # Jul-Sep
    'q4': (10, 12), # Oct-Dec
}


@dataclass
class Classification:
    monitoring_type: MonitoringType
    reason: str
    # SCHEDULED only: when to start monitoring, if we can tell. The watchlist
    # also promotes a market once Gamma gives it an event start date.
    monitor_from: Optional[datetime] = None


class MarketClassifier:
    """
    Classifies markets by when they should be monitored.

    The rules are conservative: SKIP only when we're sure (resolved, expired,
    clearly subjective), SCHEDULED for events with a future date (sports,
    esports, earnings, speeches), CONTINUOUS for everything else. The point is
    to avoid spending resources on markets that can't be traded yet without
    missing real opportunities, so when in doubt we monitor.
    """

    def __init__(self, filter_config: FilterConfig):
        self.filter_config = filter_config

        # Compile once; invalid patterns are logged and left out
        self._subjective_patterns: list[re.Pattern] = []
        if filter_config.skip_subjective:
            for pattern in filter_config.subjective_patterns:
                try:
                    self._subjective_patterns.append(re.compile(pattern, re.IGNORECASE))
                except re.error as e:
                    logger.warning(f"Invalid subjective pattern '{pattern}': {e}")

    def classify(self, market: Market) -> Classification:
        skip_reason = self._should_skip(market)
        if skip_reason:
            return Classification(MonitoringType.SKIP, skip_reason)

        scheduled = self._is_scheduled_event(market)
        if scheduled:
            reason, monitor_from = scheduled
            return Classification(MonitoringType.SCHEDULED, reason, monitor_from)

        # When in doubt, monitor
        return Classification(MonitoringType.CONTINUOUS, "default")

    def _should_skip(self, market: Market) -> Optional[str]:
        """
        Return a skip reason, or None.

        Only skips when it's certain the market isn't tradeable, so we don't
        throw away opportunities.
        """
        if market.status == MarketStatus.RESOLVED:
            return "market_resolved"

        if market.status == MarketStatus.CLOSED:
            return "market_closed"

        if market.end_date:
            now = datetime.now(timezone.utc)
            if market.end_date < now:
                return "market_expired"

        if self._is_subjective(market.question):
            return "subjective_question"

        return None

    def _is_subjective(self, question: str) -> bool:
        """
        Check the question against the configured subjective patterns.

        Only explicit wording like "best", "worst" or "most popular" counts. No
        inference, to keep false positives down.
        """
        if not self._subjective_patterns:
            return False

        question_lower = question.lower()
        for pattern in self._subjective_patterns:
            if pattern.search(question_lower):
                return True

        return False

    def _classify_event_type(self, market: Market) -> EventType:
        """
        Decide whether the event has a fixed date or can resolve at any time.

        FIXED_DATE (sports, esports, earnings, elections, by category or
        wording) means we wait for the event. OPEN_ENDED (always for legal, for
        politics when it reads like "will X announce/release") means we monitor
        right away. UNKNOWN falls through to the date-distance check.
        """
        question = market.question

        # Crypto is priced by FairValueStrategy, nothing to classify here
        if market.category == MarketCategory.CRYPTO:
            return EventType.UNKNOWN

        if market.category in {MarketCategory.SPORTS, MarketCategory.ESPORTS}:
            return EventType.FIXED_DATE

        if market.category == MarketCategory.EARNINGS:
            return EventType.FIXED_DATE

        # Verdicts can come at any time
        if market.category == MarketCategory.LEGAL:
            return EventType.OPEN_ENDED

        # Wait for the polls to close
        if market.category == MarketCategory.ELECTIONS:
            return EventType.FIXED_DATE

        # Politics depends on the wording
        if market.category == MarketCategory.POLITICS:
            # Future year + electoral term goes first, so that "Tim Walz 2028
            # nomination" ends up FIXED_DATE and not OPEN_ENDED
            future_year_match = YEAR_PATTERN.search(question)
            if future_year_match:
                year = int(future_year_match.group(1))
                current_year = datetime.now(timezone.utc).year
                if year > current_year:
                    electoral_terms = [
                        'nomination', 'primary', 'caucus', 'convention',
                        'election', 'presidential', 'president', 'win',
                        'governor', 'senator', 'mayor', 'congress'
                    ]
                    question_lower = question.lower()
                    if any(term in question_lower for term in electoral_terms):
                        logger.debug(
                            f"FIXED_DATE: POLITICS with future year {year} "
                            f"and electoral terms for {market.slug}"
                        )
                        return EventType.FIXED_DATE

            for pattern in OPEN_ENDED_PATTERNS:
                if pattern.search(question):
                    logger.debug(f"OPEN_ENDED pattern match for {market.slug}: {pattern.pattern}")
                    return EventType.OPEN_ENDED

            for pattern in FIXED_DATE_PATTERNS:
                if pattern.search(question):
                    logger.debug(f"FIXED_DATE pattern match for {market.slug}: {pattern.pattern}")
                    return EventType.FIXED_DATE

            # Nothing matched: better to monitor than to miss it
            return EventType.OPEN_ENDED

        # Other categories: go by the wording
        for pattern in OPEN_ENDED_PATTERNS:
            if pattern.search(question):
                return EventType.OPEN_ENDED

        for pattern in FIXED_DATE_PATTERNS:
            if pattern.search(question):
                return EventType.FIXED_DATE

        return EventType.UNKNOWN

    def _extract_target_date(self, text: str, fallback_text: str = "") -> Optional[datetime]:
        """
        Find a target date in text (the question), then in fallback_text (the slug).

        Understands full dates ("December 31, 2025", "Jan 1 2026"), month + year
        ("January 2025", "by Dec 2025"), quarters ("Q1 2025", "in Q4 2026") and
        bare years ("2028", "in 2026").
        """
        result = self._extract_date_from_text(text)
        if result:
            return result

        if fallback_text:
            return self._extract_date_from_text(fallback_text)

        return None

    def _extract_date_from_text(self, text: str) -> Optional[datetime]:
        question_lower = text.lower()

        # Full date: "December 31, 2025" or "Dec 31 2025"
        date_pattern = r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(20\d{2})'
        match = re.search(date_pattern, question_lower)
        if match:
            month_str, day_str, year_str = match.groups()
            month = MONTHS.get(month_str)
            if month:
                try:
                    return datetime(int(year_str), month, int(day_str), tzinfo=timezone.utc)
                except ValueError:
                    pass

        # Month + year: "January 2025", "by December 2025"
        month_year_pattern = r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s*(20\d{2})'
        match = re.search(month_year_pattern, question_lower)
        if match:
            month_str, year_str = match.groups()
            month = MONTHS.get(month_str)
            if month:
                # Target the last day of the month
                last_day = calendar.monthrange(int(year_str), month)[1]
                return datetime(int(year_str), month, last_day, tzinfo=timezone.utc)

        # Quarter: "Q1 2025", "in Q4 2026"
        quarter_pattern = r'(q[1-4])\s*(20\d{2})'
        match = re.search(quarter_pattern, question_lower)
        if match:
            quarter_str, year_str = match.groups()
            _, end_month = QUARTERS.get(quarter_str, (1, 3))
            # Target the last day of the quarter
            last_day = calendar.monthrange(int(year_str), end_month)[1]
            return datetime(int(year_str), end_month, last_day, tzinfo=timezone.utc)

        # Bare year: "2028", "in 2026", "election 2028". The lookarounds keep ISO
        # dates like "2025-12-31" from matching
        year_pattern = r'(?<!\d[-/])\b(20\d{2})\b(?![-/]\d)'
        matches = re.findall(year_pattern, question_lower)
        if matches:
            # The last year mentioned is usually the relevant one
            target_year = int(matches[-1])
            # Year only: target Dec 31
            return datetime(target_year, 12, 31, tzinfo=timezone.utc)

        return None

    def _is_scheduled_event(self, market: Market) -> Optional[tuple[str, Optional[datetime]]]:
        """
        Return (reason, monitor_from) if the market should wait in the
        watchlist, or None to monitor it now. Also sets market.event_type.

        FIXED_DATE markets wait until the event starts: kickoff for sports and
        esports, polls opening for elections, the report for earnings.
        OPEN_ENDED markets are monitored now unless the question names a future
        year. UNKNOWN markets wait only if the date found in the text is more
        than max_days_before_event away.
        """
        now = datetime.now(timezone.utc)
        max_days = self.filter_config.max_days_before_event

        event_type = self._classify_event_type(market)
        market.event_type = event_type

        def hours_to_expiry() -> Optional[float]:
            if market.end_date is None:
                return None
            return (market.end_date - now).total_seconds() / 3600

        # FIXED_DATE waits for the event itself, not for max_days before it
        if event_type == EventType.FIXED_DATE:
            if market.event_start_date:
                if market.event_start_date > now:
                    logger.debug(
                        f"FIXED_DATE market {market.slug}: event starts "
                        f"{market.event_start_date.isoformat()}, scheduling until then"
                    )
                    return f"fixed_date_{market.event_start_date.isoformat()}", market.event_start_date
                # Already started: monitor and watch for the result
                return None

            # No event_start_date, look for a date in the question or slug
            target_date = self._extract_target_date(market.question, market.slug)
            if target_date:
                if target_date > now:
                    logger.debug(
                        f"FIXED_DATE market {market.slug}: target date "
                        f"{target_date.isoformat()}, scheduling until then"
                    )
                    return f"fixed_date_{target_date.isoformat()}", target_date
                return None

            # No date anywhere: go by how close the market is to closing
            lead_hours = {
                MarketCategory.SPORTS: 24,
                MarketCategory.ESPORTS: 24,
                MarketCategory.EARNINGS: 48,
            }.get(market.category)
            if lead_hours is not None:
                hours = hours_to_expiry()
                if hours is not None and hours < lead_hours:
                    return None
                monitor_from = market.end_date - timedelta(hours=lead_hours) if market.end_date else None
                return f"{market.category.value}_no_event_date", monitor_from

            # Elections/politics with a future year but no date, e.g. "2028
            # nomination" without an event_start_date
            if market.category in {MarketCategory.ELECTIONS, MarketCategory.POLITICS}:
                monitor_from = market.end_date - timedelta(days=max_days) if market.end_date else None
                return "elections_no_event_date", monitor_from

        # OPEN_ENDED is monitored now, unless the question names a future year
        if event_type == EventType.OPEN_ENDED:
            year_match = YEAR_PATTERN.search(market.question)
            if year_match and int(year_match.group(1)) > now.year:
                year = int(year_match.group(1))
                start = datetime(year, 1, 1, tzinfo=timezone.utc)
                logger.debug(f"OPEN_ENDED market {market.slug}: future year {year}, scheduling until {start.date()}")
                return f"open_ended_future_{year}", start
            return None

        # UNKNOWN: only wait if the date is more than max_days_before_event away
        target_date = self._extract_target_date(market.question, market.slug)
        if target_date:
            days_until = (target_date - now).days
            if days_until > max_days:
                logger.debug(f"Far future market {market.slug}: {days_until} days away (max={max_days})")
                return (
                    f"future_target_{target_date.year}_{target_date.month:02d}",
                    target_date - timedelta(days=max_days),
                )

        return None
