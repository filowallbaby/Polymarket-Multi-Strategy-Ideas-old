"""
Earnings results from SEC EDGAR 8-K filings.

This is the fastest free earnings source we have, ~10-30s after the filing
shows up on EDGAR. We poll the Atom feeds for 8-Ks from watched tickers and
regex EPS, revenue and beat/miss wording out of Exhibit 99.1 (the press
release) or the 8-K body. US-listed companies only, and not every company
reports earnings through an 8-K.
"""
from __future__ import annotations
import logging
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional
from urllib.parse import urljoin

import httpx

from connectors.data_sources.earnings import BaseEarningsSource
from models.domain import EarningsData


logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_feed_date(text: Optional[str]) -> datetime:
    """Atom <updated> timestamp in UTC, or now if it's missing or unparseable."""
    if text:
        try:
            parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
        except ValueError:
            pass
        else:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
    return _utc_now()


# SEC wants a real contact in the User-Agent and may block requests without
# one. Set SEC_USER_AGENT to something like "Jane Doe jane@example.com".
DEFAULT_USER_AGENT = "PolymarketBot/1.0 (research@example.com)"

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def parse_company_tickers(data: dict) -> dict[str, str]:
    """{"0": {"cik_str": 320193, "ticker": "AAPL", ...}, ...} -> {"AAPL": "0000320193"}"""
    tickers = {}
    for entry in data.values():
        try:
            tickers[str(entry["ticker"]).upper()] = str(int(entry["cik_str"])).zfill(10)
        except (KeyError, TypeError, ValueError):
            continue
    return tickers


# Ticker -> CIK (Central Index Key). Common tickers are preloaded, anything
# else is looked up on EDGAR when we start watching it.
TICKER_CIK_MAP = {
    # Tech
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "GOOG": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
    "NVDA": "0001045810",
    "TSLA": "0001318605",
    "AMD": "0000002488",
    "INTC": "0000050863",
    "CRM": "0001108524",
    "ORCL": "0001341439",
    "ADBE": "0000796343",
    "NFLX": "0001065280",
    "PYPL": "0001633917",
    # Finance
    "JPM": "0000019617",
    "BAC": "0000070858",
    "WFC": "0000072971",
    "GS": "0000886982",
    "MS": "0000895421",
    "V": "0001403161",
    "MA": "0001141391",
    # Consumer
    "WMT": "0000104169",
    "HD": "0000354950",
    "NKE": "0000320187",
    "MCD": "0000063908",
    "SBUX": "0000829224",
    "KO": "0000021344",
    "PEP": "0000077476",
    # Healthcare
    "JNJ": "0000200406",
    "UNH": "0000731766",
    "PFE": "0000078003",
    "MRK": "0000310158",
    "ABBV": "0001551152",
    # Industrial
    "BA": "0000012927",
    "CAT": "0000018230",
    "GE": "0000040545",
    "MMM": "0000066740",
    # Homebuilders
    "LEN": "0000920760",
    "DHI": "0000882184",
    "PHM": "0000822416",
    # Consulting
    "ACN": "0001467373",
}


@dataclass
class SECFiling:
    """
    An 8-K filing from an EDGAR feed.

    ticker is empty when the CIK isn't in our ticker map.
    """
    cik: str
    ticker: str
    accession_number: str
    form_type: str
    filing_date: datetime
    primary_document_url: str
    title: str = ""


@dataclass
class ParsedEarnings:
    """
    Numbers pulled out of an 8-K.

    beat_miss is "beat", "miss", "inline" or None. confidence (0-1) is how
    much we trust the parse.
    """
    ticker: str
    eps_actual: Optional[Decimal] = None
    eps_expected: Optional[Decimal] = None
    revenue_actual: Optional[Decimal] = None
    beat_miss: Optional[str] = None
    confidence: float = 0.0
    source_url: str = ""


class SECEdgarSource(BaseEarningsSource):
    """
    Earnings source backed by SEC EDGAR 8-K filings (~10-30s after filing).

    Usage:
        source = SECEdgarSource()
        await source.start_monitoring(["AAPL", "MSFT", "TSLA"])
        # then, in the polling loop:
        result = await source.get_earnings_result("AAPL")
    """

    # Latest 8-Ks across all companies
    RSS_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&company=&CIK=&owner=include&count=100&output=atom"

    # 8-Ks for a single company
    COMPANY_RSS_TEMPLATE = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K&dateb=&owner=include&count=10&output=atom"

    # Only filings this recent count. Anything older is last quarter's report
    # (or not earnings at all), and skipping it saves a download per poll
    MAX_FILING_AGE = timedelta(days=2)

    # EPS regexes, tried in order against the lowercased filing text. The
    # figure needs a decimal point and can't be followed by million/billion,
    # so years and dollar totals ("earnings of $1.2 billion") don't pass as EPS
    EPS_PATTERNS = [
        # "diluted EPS of $X.XX", "earnings per share was $X.XX"
        r"(?:diluted\s+)?(?:earnings|eps)\s+(?:per\s+share\s+)?(?:of\s+|was\s+|were\s+)?\$?(\d+\.\d+)(?!\d|\.\d|\s*(?:billion|million))",
        # "$X.XX per diluted share"
        r"\$?(\d+\.\d+)\s+(?:per\s+)?(?:diluted\s+)?share",
        # "net income of $X.XX per share"
        r"(?:net\s+income|earnings)\s+of\s+\$?(\d+\.\d+)\s+per\s+share",
        # "EPS: $X.XX"
        r"eps[:\s]+\$?(\d+\.\d+)(?!\d|\.\d|\s*(?:billion|million))",
        # "earnings per share of $X.XX"
        r"earnings\s+per\s+share\s+(?:of\s+)?\$?(\d+\.\d+)(?!\d|\.\d|\s*(?:billion|million))",
        # Negative EPS: "loss of $X.XX per share"
        r"loss\s+of\s+\$?(\d+\.\d+)\s+per\s+share",
    ]

    # (regex, result) pairs, first match wins
    BEAT_MISS_PATTERNS = [
        (r"beat\s+(?:estimates?|expectations?|consensus|street)", "beat"),
        (r"exceeded?\s+(?:estimates?|expectations?)", "beat"),
        (r"topped?\s+(?:estimates?|expectations?)", "beat"),
        (r"surpassed?\s+(?:estimates?|expectations?)", "beat"),
        (r"missed?\s+(?:estimates?|expectations?|consensus)", "miss"),
        (r"fell\s+short", "miss"),
        (r"below\s+(?:estimates?|expectations?)", "miss"),
        (r"in\s+line\s+with", "inline"),
        (r"met\s+(?:estimates?|expectations?)", "inline"),
    ]

    # Revenue regexes against the lowercased text, group 2 is the unit
    REVENUE_PATTERNS = [
        r"revenue\s+(?:of\s+|was\s+|were\s+)?\$?(\d+(?:\.\d+)?)\s*(billion|million|b|m)\b",
        r"sales\s+(?:of\s+|was\s+|were\s+)?\$?(\d+(?:\.\d+)?)\s*(billion|million|b|m)\b",
        r"\$?(\d+(?:\.\d+)?)\s*(billion|million|b|m)\s+(?:in\s+)?revenue",
    ]

    def __init__(self):
        super().__init__()
        self.source_name = "sec_edgar"
        self._cache_ttl = 15  # seconds, kept short because we're racing the market

        self._watched_tickers: set[str] = set()
        self._ticker_to_cik: dict[str, str] = TICKER_CIK_MAP.copy()
        self._sec_ticker_map: Optional[dict[str, str]] = None

        # accession numbers we've already turned into a result
        self._seen_filings: set[str] = set()

        # ticker -> consensus EPS, filled in from outside via set_consensus()
        self._consensus: dict[str, Decimal] = {}

        self._client: Optional[httpx.AsyncClient] = None

        self._user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
        if not self._user_agent:
            self._user_agent = DEFAULT_USER_AGENT
            logger.warning(
                "SEC_USER_AGENT not set, using a placeholder contact. "
                "SEC may throttle or block requests without a real name and email"
            )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=30.0,
                headers={
                    "User-Agent": self._user_agent,
                    "Accept": "application/atom+xml, text/html, */*",
                }
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def set_consensus(self, ticker: str, eps_expected: Decimal) -> None:
        """Store the analyst consensus EPS, used for eps_expected and the surprise %."""
        self._consensus[ticker.upper()] = eps_expected

    async def start_monitoring(self, tickers: list[str]) -> None:
        """Add tickers to the watch list, looking up any CIK we don't have yet."""
        for ticker in tickers:
            self._watched_tickers.add(ticker.upper())
            if ticker.upper() not in self._ticker_to_cik:
                cik = await self._lookup_cik(ticker)
                if cik:
                    self._ticker_to_cik[ticker.upper()] = cik

        logger.info(f"SEC EDGAR monitoring started for: {self._watched_tickers}")

    async def _lookup_cik(self, ticker: str) -> Optional[str]:
        """
        Find the CIK for a ticker that isn't in the map, using SEC's official
        ticker list (company_tickers.json). The list is downloaded once.
        """
        if self._sec_ticker_map is None:
            try:
                client = await self._get_client()
                response = await client.get(COMPANY_TICKERS_URL)
                response.raise_for_status()
                self._sec_ticker_map = parse_company_tickers(response.json())
            except Exception as e:
                logger.error(f"Error downloading SEC ticker list: {e}")
                return None
        return self._sec_ticker_map.get(ticker.upper())

    async def get_earnings_calendar(self, days_ahead: int = 7) -> list[EarningsData]:
        """EDGAR has no earnings calendar, so this is always empty. Use another source."""
        return []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """Look for earnings in the ticker's recent 8-Ks we haven't processed yet."""
        symbol = symbol.upper()

        if self._is_cache_valid(symbol):
            return self._cache.get(symbol)

        filings = await self._fetch_recent_filings(symbol)
        cutoff = _utc_now() - self.MAX_FILING_AGE

        for filing in filings:
            if filing.accession_number in self._seen_filings:
                continue
            if filing.filing_date < cutoff:
                continue

            parsed = await self._parse_8k_filing(filing)

            if parsed and (parsed.eps_actual is not None or parsed.beat_miss is not None):
                earnings = EarningsData(
                    symbol=symbol,
                    company_name=filing.title,
                    report_date=filing.filing_date,
                    eps_actual=parsed.eps_actual,
                    eps_expected=self._consensus.get(symbol),
                    revenue_actual=parsed.revenue_actual,
                    surprise_pct=self._calculate_surprise(
                        parsed.eps_actual,
                        self._consensus.get(symbol)
                    ),
                    beat_miss=parsed.beat_miss,
                    source=f"sec_edgar:{filing.accession_number}",
                )

                self._cache[symbol] = earnings
                self._seen_filings.add(filing.accession_number)

                logger.info(
                    f"SEC EDGAR: Found earnings for {symbol}: "
                    f"EPS={parsed.eps_actual}, beat_miss={parsed.beat_miss}"
                )

                return earnings

        return None

    async def _fetch_recent_filings(self, ticker: str) -> list[SECFiling]:
        """Fetch recent 8-Ks from the ticker's own company feed."""
        ticker = ticker.upper()
        cik = self._ticker_to_cik.get(ticker)

        if not cik:
            return []

        try:
            client = await self._get_client()

            url = self.COMPANY_RSS_TEMPLATE.format(cik=cik)
            response = await client.get(url)

            if response.status_code != 200:
                logger.warning(f"SEC EDGAR returned {response.status_code} for {ticker}")
                return []

            return self._parse_rss_feed(response.text, ticker)

        except Exception as e:
            logger.error(f"Error fetching SEC filings for {ticker}: {e}")
            return []

    def _parse_rss_feed(self, xml_content: str, ticker: str) -> list[SECFiling]:
        """Parse an EDGAR Atom feed into 8-K filings for one ticker."""
        filings = []

        try:
            root = ET.fromstring(xml_content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            for entry in root.findall(".//atom:entry", ns):
                title = entry.find("atom:title", ns)
                link = entry.find("atom:link", ns)
                updated = entry.find("atom:updated", ns)

                if title is None or link is None:
                    continue

                title_text = title.text or ""

                if "8-K" not in title_text:
                    continue

                href = link.get("href", "")
                acc_match = re.search(r"/(\d{10}-\d{2}-\d{6})", href)
                if not acc_match:
                    continue

                accession = acc_match.group(1)

                filing = SECFiling(
                    cik=self._ticker_to_cik.get(ticker, ""),
                    ticker=ticker,
                    accession_number=accession,
                    form_type="8-K",
                    filing_date=_parse_feed_date(updated.text if updated is not None else None),
                    primary_document_url=href,
                    title=title_text,
                )

                filings.append(filing)

        except ET.ParseError as e:
            logger.error(f"Error parsing SEC RSS feed: {e}")

        return filings

    async def _parse_8k_filing(self, filing: SECFiling) -> Optional[ParsedEarnings]:
        """
        Fetch an 8-K and pull EPS, revenue and beat/miss wording out of it.

        If the filing links an Exhibit 99.1 (the earnings press release) we
        parse that instead of the main document.
        """
        try:
            client = await self._get_client()

            response = await client.get(filing.primary_document_url)

            if response.status_code != 200:
                return None

            html_content = response.text

            exhibit_match = re.search(
                r'href="([^"]+ex99[^"]*\.htm)"',
                html_content,
                re.IGNORECASE
            )

            text_to_parse = html_content

            if exhibit_match:
                # Index pages link documents as /Archives/..., so resolve
                # against the page URL rather than gluing strings
                exhibit_url = urljoin(filing.primary_document_url, exhibit_match.group(1))

                exhibit_response = await client.get(exhibit_url)
                if exhibit_response.status_code == 200:
                    text_to_parse = exhibit_response.text

            # strip tags and collapse whitespace
            clean_text = re.sub(r"<[^>]+>", " ", text_to_parse)
            clean_text = re.sub(r"\s+", " ", clean_text)

            eps_actual = self._extract_eps(clean_text)
            beat_miss = self._extract_beat_miss(clean_text)
            revenue = self._extract_revenue(clean_text)

            if eps_actual is None and beat_miss is None:
                return None

            return ParsedEarnings(
                ticker=filing.ticker,
                eps_actual=eps_actual,
                beat_miss=beat_miss,
                revenue_actual=revenue,
                confidence=0.8 if eps_actual else 0.6,
                source_url=filing.primary_document_url,
            )

        except Exception as e:
            logger.error(f"Error parsing 8-K filing {filing.accession_number}: {e}")
            return None

    def _extract_eps(self, text: str) -> Optional[Decimal]:
        """Return the first plausible EPS figure in the text."""
        text_lower = text.lower()

        for pattern in self.EPS_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    eps_str = match.group(1)
                    eps = Decimal(eps_str)

                    # anything outside -50..50 is probably not an EPS figure
                    if Decimal("-50") <= eps <= Decimal("50"):
                        # "loss" shortly before the number means negative EPS
                        context = text_lower[max(0, match.start() - 50):match.start()]
                        if "loss" in context:
                            eps = -eps

                        return eps
                except (ValueError, InvalidOperation):
                    continue

        return None

    def _extract_beat_miss(self, text: str) -> Optional[str]:
        text_lower = text.lower()

        for pattern, result in self.BEAT_MISS_PATTERNS:
            if re.search(pattern, text_lower):
                return result

        return None

    def _extract_revenue(self, text: str) -> Optional[Decimal]:
        """Return revenue in dollars, with billion/million expanded."""
        text_lower = text.lower()

        for pattern in self.REVENUE_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    value = Decimal(match.group(1))
                    unit = match.group(2).lower()

                    if unit in ("billion", "b"):
                        value *= Decimal("1000000000")
                    elif unit in ("million", "m"):
                        value *= Decimal("1000000")

                    return value
                except (ValueError, InvalidOperation):
                    continue

        return None

    def _calculate_surprise(
        self,
        actual: Optional[Decimal],
        expected: Optional[Decimal]
    ) -> Optional[Decimal]:
        """EPS surprise vs consensus, in percent."""
        if actual is None or expected is None or expected == 0:
            return None

        return ((actual - expected) / abs(expected)) * Decimal("100")

    async def check_new_filings(self) -> list[SECFiling]:
        """Poll the all-companies 8-K feed for unseen filings from watched tickers."""
        try:
            client = await self._get_client()
            response = await client.get(self.RSS_URL)

            if response.status_code != 200:
                return []

            all_filings = self._parse_general_rss(response.text)

            new_filings = []
            for filing in all_filings:
                if filing.accession_number not in self._seen_filings:
                    if filing.ticker in self._watched_tickers:
                        new_filings.append(filing)

            return new_filings

        except Exception as e:
            logger.error(f"Error checking new SEC filings: {e}")
            return []

    def _parse_general_rss(self, xml_content: str) -> list[SECFiling]:
        """Parse the all-companies 8-K feed, mapping CIKs back to tickers."""
        filings = []

        try:
            root = ET.fromstring(xml_content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            cik_to_ticker = {v: k for k, v in self._ticker_to_cik.items()}

            for entry in root.findall(".//atom:entry", ns):
                title = entry.find("atom:title", ns)
                link = entry.find("atom:link", ns)
                updated = entry.find("atom:updated", ns)

                if title is None or link is None:
                    continue

                title_text = title.text or ""

                if "8-K" not in title_text:
                    continue

                href = link.get("href", "")

                # the CIK is in the link path: .../data/<cik>/...
                cik_match = re.search(r"/data/(\d+)/", href)
                if not cik_match:
                    continue

                cik = cik_match.group(1).zfill(10)
                ticker = cik_to_ticker.get(cik, "")

                acc_match = re.search(r"/(\d{10}-\d{2}-\d{6})", href)
                if not acc_match:
                    continue

                filing = SECFiling(
                    cik=cik,
                    ticker=ticker,
                    accession_number=acc_match.group(1),
                    form_type="8-K",
                    filing_date=_parse_feed_date(updated.text if updated is not None else None),
                    primary_document_url=href,
                    title=title_text,
                )

                filings.append(filing)

        except ET.ParseError as e:
            logger.error(f"Error parsing general SEC RSS: {e}")

        return filings
