"""
Sources for company earnings: upcoming report dates and beat/miss results.

Google News is the fastest way to learn the result (~30-60s after release):
we match headlines like "AAPL beats expectations" before EPS numbers show up
anywhere official, so it should be the primary source when racing. Yahoo
Finance (yfinance) is free but lags by roughly 15-60 minutes.
"""

from __future__ import annotations
import asyncio
import logging
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional, Dict, List

import httpx

from models.domain import EarningsData

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class BaseEarningsSource(ABC):
    def __init__(self):
        self.source_name = "base"
        self._cache: Dict[str, EarningsData] = {}  # by symbol
        self._cache_ttl = 60  # seconds

    @abstractmethod
    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Upcoming earnings reports in the next days_ahead days."""
        pass

    @abstractmethod
    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """Latest result for a ticker (actual vs expected EPS, surprise %, or just beat_miss), or None."""
        pass

    async def close(self) -> None:
        """Release browsers and other resources. Subclasses that launch a browser override this."""
        pass

    def _is_cache_valid(self, symbol: str) -> bool:
        if symbol not in self._cache:
            return False
        cached = self._cache[symbol]
        age = (_utc_now() - cached.timestamp).total_seconds()
        return age < self._cache_ttl


class YahooFinanceSource(BaseEarningsSource):
    """Yahoo Finance through the yfinance library (no API key needed)."""

    def __init__(self):
        super().__init__()
        self.source_name = "yahoo_finance"
        self._yf = None  # imported lazily by _get_yf()

    def _get_yf(self):
        """Import yfinance on first use; None if it isn't installed."""
        if self._yf is None:
            try:
                import yfinance as yf
                self._yf = yf
            except ImportError:
                logger.warning("yfinance not installed")
                return None
        return self._yf

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Upcoming report dates, only for the hardcoded watchlist below."""
        yf = self._get_yf()
        if not yf:
            return []

        try:
            earnings_list = []
            # Most-watched names: big tech, banks, retail
            symbols = [
                "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
                "JPM", "BAC", "GS", "WMT", "TGT", "HD", "COST",
                "DIS", "NFLX", "PYPL", "AMD", "INTC", "CRM"
            ]

            loop = asyncio.get_event_loop()

            for symbol in symbols:
                try:
                    ticker = yf.Ticker(symbol)
                    # yfinance is blocking, keep it off the event loop
                    cal = await loop.run_in_executor(None, lambda t=ticker: t.calendar)

                    if cal is not None and 'Earnings Date' in cal:
                        earnings_dates = cal['Earnings Date']
                        if earnings_dates:
                            # Can be a list of dates or a single date
                            report_date = earnings_dates[0] if isinstance(earnings_dates, list) else earnings_dates
                            if isinstance(report_date, str):
                                report_date = datetime.strptime(report_date, '%Y-%m-%d')

                            if report_date and (_utc_now().date() <= report_date.date() <= (_utc_now() + timedelta(days=days_ahead)).date()):
                                # .info is only fetched for matches, to get the company name
                                info = await loop.run_in_executor(None, lambda t=ticker: t.info)
                                earnings = EarningsData(
                                    symbol=symbol,
                                    company_name=info.get('longName', symbol),
                                    report_date=report_date,
                                    report_time='unknown',
                                    source=self.source_name,
                                )
                                earnings_list.append(earnings)
                except Exception as e:
                    logger.debug(f"[YahooFinance] Error getting calendar for {symbol}: {e}")
                    continue

            return earnings_list

        except Exception as e:
            logger.error(f"[YahooFinance] Failed to get calendar: {e}")
            return []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        yf = self._get_yf()
        if not yf:
            return None

        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        try:
            loop = asyncio.get_event_loop()
            ticker = yf.Ticker(symbol)

            info = await loop.run_in_executor(None, lambda: ticker.info)
            earnings_history = await loop.run_in_executor(None, lambda: ticker.earnings_history)

            if earnings_history is not None and not earnings_history.empty:
                latest = earnings_history.iloc[-1]

                # Go through str so the Decimal doesn't pick up float noise
                eps_actual = Decimal(str(latest.get('epsActual', 0))) if 'epsActual' in latest else None
                eps_expected = Decimal(str(latest.get('epsEstimate', 0))) if 'epsEstimate' in latest else None

                surprise_pct = None
                if eps_actual and eps_expected and eps_expected != 0:
                    surprise_pct = ((eps_actual - eps_expected) / abs(eps_expected)) * 100

                earnings = EarningsData(
                    symbol=symbol,
                    company_name=info.get('longName', symbol),
                    report_date=_utc_now(),
                    report_time='unknown',
                    eps_expected=eps_expected,
                    eps_actual=eps_actual,
                    surprise_pct=surprise_pct,
                    source=self.source_name,
                )

                self._cache[symbol] = earnings
                return earnings

            return None

        except Exception as e:
            logger.error(f"[YahooFinance] Failed to get earnings for {symbol}: {e}")
            return None

    async def check_recent_earnings(self, symbol: str) -> Optional[EarningsData]:
        """Alias for get_earnings_result()."""
        return await self.get_earnings_result(symbol)


class NasdaqScraperSource(BaseEarningsSource):
    """Scrapes the NASDAQ earnings calendar with Playwright."""

    CALENDAR_URL = "https://www.nasdaq.com/market-activity/earnings"

    def __init__(self):
        super().__init__()
        self.source_name = "nasdaq_scraper"
        self._browser = None
        self._playwright = None

    async def _get_browser(self):
        """Start Playwright and a headless Chromium on first use. None if that fails."""
        if self._browser is None:
            try:
                from playwright.async_api import async_playwright
                self._playwright = await async_playwright().start()
                self._browser = await self._playwright.chromium.launch(headless=True)
            except ImportError:
                logger.warning("Playwright not installed. Run: pip install playwright && playwright install")
                return None
            except Exception as e:
                logger.error(f"Failed to launch browser: {e}")
                return None
        return self._browser

    async def close(self):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Scrape whatever the calendar page shows.

        days_ahead is ignored, it's only there for the interface.
        """
        browser = await self._get_browser()
        if not browser:
            return []

        earnings_list = []

        try:
            page = await browser.new_page()
            # Realistic UA to get past bot detection
            await page.set_extra_http_headers({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            })

            await page.goto(self.CALENDAR_URL, wait_until="networkidle", timeout=30000)
            await asyncio.sleep(2)  # the table is filled in by JS after load

            rows = await page.query_selector_all("table tbody tr")

            for row in rows:
                try:
                    cells = await row.query_selector_all("td")
                    if len(cells) >= 4:
                        # Columns: symbol, company, date, time
                        symbol = await cells[0].text_content()
                        company = await cells[1].text_content()
                        date_str = await cells[2].text_content()
                        time_str = await cells[3].text_content() if len(cells) > 3 else "unknown"

                        if symbol and date_str:
                            symbol = symbol.strip()
                            company = company.strip() if company else symbol
                            date_str = date_str.strip()

                            # Dates show up as either MM/DD/YYYY or "Mon DD, YYYY"; skip anything else
                            try:
                                report_date = datetime.strptime(date_str, '%m/%d/%Y')
                            except ValueError:
                                try:
                                    report_date = datetime.strptime(date_str, '%b %d, %Y')
                                except ValueError:
                                    continue

                            earnings = EarningsData(
                                symbol=symbol,
                                company_name=company,
                                report_date=report_date,
                                report_time=time_str.strip() if time_str else "unknown",
                                source=self.source_name,
                            )
                            earnings_list.append(earnings)

                except Exception as e:
                    logger.debug(f"[NASDAQ] Row parse error: {e}")
                    continue

            await page.close()

        except Exception as e:
            logger.error(f"[NASDAQ] Scraping failed: {e}")

        return earnings_list

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """Scrape the ticker's NASDAQ earnings page for actual and expected EPS."""
        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        browser = await self._get_browser()
        if not browser:
            return None

        try:
            page = await browser.new_page()
            await page.set_extra_http_headers({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            })

            url = f"https://www.nasdaq.com/market-activity/stocks/{symbol.lower()}/earnings"
            await page.goto(url, wait_until="networkidle", timeout=30000)
            await asyncio.sleep(2)

            content = await page.content()

            eps_actual = None
            eps_expected = None
            surprise_pct = None

            # Assumes the first two "EPS ... <number>" hits are actual, then expected
            eps_pattern = r'EPS.*?(\$?[\d.]+)'
            matches = re.findall(eps_pattern, content, re.IGNORECASE)

            if len(matches) >= 2:
                try:
                    eps_actual = Decimal(matches[0].replace('$', ''))
                    eps_expected = Decimal(matches[1].replace('$', ''))
                    if eps_expected != 0:
                        surprise_pct = ((eps_actual - eps_expected) / abs(eps_expected)) * 100
                except:
                    pass

            await page.close()

            if eps_actual is not None:
                earnings = EarningsData(
                    symbol=symbol,
                    company_name=symbol,
                    report_date=_utc_now(),
                    report_time='unknown',
                    eps_expected=eps_expected,
                    eps_actual=eps_actual,
                    surprise_pct=surprise_pct,
                    source=self.source_name,
                )
                self._cache[symbol] = earnings
                return earnings

            return None

        except Exception as e:
            logger.error(f"[NASDAQ] Failed to get earnings for {symbol}: {e}")
            return None


class MarketWatchScraperSource(BaseEarningsSource):
    """Scrapes MarketWatch earnings pages with Playwright."""

    CALENDAR_URL = "https://www.marketwatch.com/tools/earnings-calendar"

    def __init__(self):
        super().__init__()
        self.source_name = "marketwatch_scraper"
        self._browser = None
        self._playwright = None

    async def _get_browser(self):
        """Start Playwright and a headless Chromium on first use. None if that fails."""
        if self._browser is None:
            try:
                from playwright.async_api import async_playwright
                self._playwright = await async_playwright().start()
                self._browser = await self._playwright.chromium.launch(headless=True)
            except ImportError:
                logger.warning("Playwright not installed")
                return None
            except Exception as e:
                logger.error(f"Failed to launch browser: {e}")
                return None
        return self._browser

    async def close(self):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Scrape the calendar page, including EPS estimates and actuals where listed.

        days_ahead is ignored, it's only there for the interface.
        """
        browser = await self._get_browser()
        if not browser:
            return []

        earnings_list = []

        try:
            page = await browser.new_page()
            await page.set_extra_http_headers({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            })

            await page.goto(self.CALENDAR_URL, wait_until="networkidle", timeout=30000)
            await asyncio.sleep(3)  # dynamic content

            rows = await page.query_selector_all(".table--primary tbody tr")

            for row in rows:
                try:
                    cells = await row.query_selector_all("td")
                    if len(cells) >= 3:
                        # Columns: "Company (SYMBOL)", date, time, EPS est, EPS actual
                        company_cell = await cells[0].text_content()

                        symbol_match = re.search(r'\(([A-Z]+)\)', company_cell or '')
                        if not symbol_match:
                            continue

                        symbol = symbol_match.group(1)
                        company = company_cell.split('(')[0].strip() if company_cell else symbol

                        date_str = await cells[1].text_content() if len(cells) > 1 else ""
                        time_str = await cells[2].text_content() if len(cells) > 2 else "unknown"

                        eps_expected = None
                        eps_actual = None

                        if len(cells) > 3:
                            est_text = await cells[3].text_content()
                            if est_text:
                                try:
                                    eps_expected = Decimal(est_text.strip().replace('$', ''))
                                except:
                                    pass

                        if len(cells) > 4:
                            act_text = await cells[4].text_content()
                            if act_text:
                                try:
                                    eps_actual = Decimal(act_text.strip().replace('$', ''))
                                except:
                                    pass

                        # Fall back to now if the date is missing or in an unknown format
                        if date_str:
                            try:
                                report_date = datetime.strptime(date_str.strip(), '%m/%d/%Y')
                            except ValueError:
                                try:
                                    report_date = datetime.strptime(date_str.strip(), '%b %d, %Y')
                                except ValueError:
                                    report_date = _utc_now()
                        else:
                            report_date = _utc_now()

                        surprise_pct = None
                        if eps_actual and eps_expected and eps_expected != 0:
                            surprise_pct = ((eps_actual - eps_expected) / abs(eps_expected)) * 100

                        earnings = EarningsData(
                            symbol=symbol,
                            company_name=company,
                            report_date=report_date,
                            report_time=time_str.strip() if time_str else "unknown",
                            eps_expected=eps_expected,
                            eps_actual=eps_actual,
                            surprise_pct=surprise_pct,
                            source=self.source_name,
                        )
                        earnings_list.append(earnings)

                except Exception as e:
                    logger.debug(f"[MarketWatch] Row parse error: {e}")
                    continue

            await page.close()

        except Exception as e:
            logger.error(f"[MarketWatch] Scraping failed: {e}")

        return earnings_list

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """Scrape the ticker's MarketWatch quote page for EPS."""
        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        browser = await self._get_browser()
        if not browser:
            return None

        try:
            page = await browser.new_page()
            await page.set_extra_http_headers({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            })

            url = f"https://www.marketwatch.com/investing/stock/{symbol.lower()}"
            await page.goto(url, wait_until="networkidle", timeout=30000)
            await asyncio.sleep(2)

            content = await page.content()

            eps_actual = None
            eps_expected = None

            # First match is taken as actual, second (if any) as expected
            eps_pattern = r'EPS[^$]*\$?([\d.]+)'
            matches = re.findall(eps_pattern, content, re.IGNORECASE)

            if len(matches) >= 1:
                try:
                    eps_actual = Decimal(matches[0])
                    if len(matches) >= 2:
                        eps_expected = Decimal(matches[1])
                except:
                    pass

            await page.close()

            if eps_actual is not None:
                surprise_pct = None
                if eps_expected and eps_expected != 0:
                    surprise_pct = ((eps_actual - eps_expected) / abs(eps_expected)) * 100

                earnings = EarningsData(
                    symbol=symbol,
                    company_name=symbol,
                    report_date=_utc_now(),
                    report_time='unknown',
                    eps_expected=eps_expected,
                    eps_actual=eps_actual,
                    surprise_pct=surprise_pct,
                    source=self.source_name,
                )
                self._cache[symbol] = earnings
                return earnings

            return None

        except Exception as e:
            logger.error(f"[MarketWatch] Failed to get earnings for {symbol}: {e}")
            return None


class GoogleNewsEarningsSource(BaseEarningsSource):
    """
    Scrapes Google News search results for beat/miss headlines.

    Fastest earnings source we have: headlines like "AAPL beats expectations"
    appear ~30-60s after the release, before EPS numbers reach any API, and no
    API key is needed. Use it as the primary source when racing the news.

    We run a few queries ("<TICKER> earnings", "<TICKER> EPS", ...) and match
    the headlines against BEAT_PATTERNS / MISS_PATTERNS. Only a beat/miss
    verdict comes out, no EPS figures; get those from Yahoo Finance afterwards.
    """

    # Rotated on each request to avoid getting blocked
    USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    ]

    BEAT_PATTERNS = [
        r"\bbeats?\b",
        r"\bexceeds?\b",
        r"\btops?\b",
        r"\bsurpass(?:es)?\b",
        r"\babove\s+(?:expectations?|estimates?|forecast)\b",
        r"\bbetter[\s-]+than[\s-]+expected\b",
        r"\bstrong(?:er)?\s+(?:than|results?|earnings?)\b",
        r"\bblowout\b",
        r"\bcrushed\b",
    ]

    MISS_PATTERNS = [
        r"\bmiss(?:es)?\b",
        r"\bfalls?\s+short\b",
        r"\bbelow\s+(?:expectations?|estimates?|forecast)\b",
        r"\bworse[\s-]+than[\s-]+expected\b",
        r"\bweak(?:er)?\s+(?:than|results?|earnings?)\b",
        r"\bdisappoints?\b",
        r"\bshortfall\b",
    ]

    def __init__(self):
        super().__init__()
        self.source_name = "google_news"
        self._client: Optional[httpx.AsyncClient] = None
        self._cache_ttl = 15  # seconds, kept short since we're racing the news
        self._user_agent_index = 0
        # Recent verdicts, so we don't re-scrape the same symbol
        self._news_cache: Dict[str, tuple[datetime, str, float]] = {}  # symbol -> (time, outcome, confidence)

    def _get_user_agent(self) -> str:
        """Round-robin over USER_AGENTS."""
        ua = self.USER_AGENTS[self._user_agent_index % len(self.USER_AGENTS)]
        self._user_agent_index += 1
        return ua

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(15.0, connect=10.0),
                follow_redirects=True,
                headers={
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                    "Accept-Encoding": "gzip, deflate",
                    "DNT": "1",
                    "Connection": "keep-alive",
                    "Upgrade-Insecure-Requests": "1",
                }
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Google News has no earnings calendar; use Yahoo Finance or the scrapers for that."""
        return []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """
        Look for a beat/miss verdict in recent Google News headlines.

        The result only has beat_miss set, no EPS numbers. Get those from
        Yahoo Finance later if needed.
        """
        if symbol in self._news_cache:
            cache_time, outcome, _ = self._news_cache[symbol]
            if (_utc_now() - cache_time).total_seconds() < self._cache_ttl:
                return self._create_earnings_data(symbol, outcome)

        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        client = await self._get_client()

        try:
            search_queries = [
                f"{symbol} earnings",
                f"{symbol} quarterly results",
                f"{symbol} EPS",
            ]

            all_headlines = []

            for query in search_queries:
                headlines = await self._search_google_news(client, query)
                all_headlines.extend(headlines)

                if len(all_headlines) >= 10:
                    break

                # Small gap between queries to stay under Google's rate limit
                await asyncio.sleep(0.5)

            if not all_headlines:
                return None

            outcome, confidence = self._analyze_headlines(all_headlines, symbol)

            if outcome is None:
                return None

            self._news_cache[symbol] = (_utc_now(), outcome, confidence)

            earnings = self._create_earnings_data(symbol, outcome)
            self._cache[symbol] = earnings

            logger.info(
                f"[GoogleNews] {symbol}: {outcome} (confidence={confidence:.2f}) "
                f"from {len(all_headlines)} headlines"
            )

            return earnings

        except Exception as e:
            logger.error(f"[GoogleNews] Failed to get earnings for {symbol}: {e}")
            return None

    async def _search_google_news(self, client: httpx.AsyncClient, query: str) -> List[str]:
        """Run one Google News search and return up to 20 unique headlines."""
        headlines = []

        try:
            url = "https://www.google.com/search"
            params = {
                "q": query,
                "tbm": "nws",  # news tab
                "tbs": "qdr:h",  # past hour only, older hits are last quarter's results
                "hl": "en",
                "gl": "us",
            }

            headers = {
                "User-Agent": self._get_user_agent(),
            }

            response = await client.get(url, params=params, headers=headers)

            if response.status_code != 200:
                logger.debug(f"[GoogleNews] Search failed: {response.status_code}")
                return []

            html = response.text

            # Different ways headlines show up in Google's results markup
            patterns = [
                r'<h3[^>]*class="[^"]*"[^>]*>([^<]+)</h3>',
                r'<div[^>]*role="heading"[^>]*>([^<]+)</div>',
                r'aria-level="3"[^>]*>([^<]+)<',
                r'<a[^>]*href="[^"]*"[^>]*>([^<]{20,200})</a>',
            ]

            for pattern in patterns:
                matches = re.findall(pattern, html, re.IGNORECASE)
                for match in matches:
                    headline = match.strip()
                    headline = re.sub(r'<[^>]+>', '', headline)  # leftover tags
                    headline = re.sub(r'\s+', ' ', headline)

                    if len(headline) > 20 and len(headline) < 300:
                        headlines.append(headline)

            # Case-insensitive dedup, keeping the original order
            seen = set()
            unique_headlines = []
            for h in headlines:
                h_lower = h.lower()
                if h_lower not in seen:
                    seen.add(h_lower)
                    unique_headlines.append(h)

            return unique_headlines[:20]

        except Exception as e:
            logger.debug(f"[GoogleNews] Search error: {e}")
            return []

    def _analyze_headlines(self, headlines: List[str], symbol: str) -> tuple[Optional[str], float]:
        """
        Vote beat vs miss across the headlines.

        Returns (outcome, confidence) where outcome is "beat", "miss" or None
        and confidence is 0.0-1.0. Headlines matching both sides are ignored,
        and a tie gives (None, 0.0).
        """
        beat_count = 0
        miss_count = 0
        total_relevant = 0

        # Whole word, or short tickers like MA would match "market"
        symbol_pattern = rf"\b{re.escape(symbol.lower())}\b"

        for headline in headlines:
            headline_lower = headline.lower()

            # Only headlines that mention the ticker. Matching on the company
            # name ("Apple" for AAPL) would catch more but isn't done yet
            if not re.search(symbol_pattern, headline_lower):
                continue

            is_beat = False
            for pattern in self.BEAT_PATTERNS:
                if re.search(pattern, headline_lower):
                    is_beat = True
                    break

            is_miss = False
            for pattern in self.MISS_PATTERNS:
                if re.search(pattern, headline_lower):
                    is_miss = True
                    break

            # Skip ambiguous headlines that match both
            if is_beat and not is_miss:
                beat_count += 1
                total_relevant += 1
            elif is_miss and not is_beat:
                miss_count += 1
                total_relevant += 1

        if total_relevant == 0:
            return None, 0.0

        if beat_count > miss_count:
            outcome = "beat"
            confidence = beat_count / total_relevant
        elif miss_count > beat_count:
            outcome = "miss"
            confidence = miss_count / total_relevant
        else:
            return None, 0.0

        # Bump confidence when several headlines agree
        if total_relevant >= 3:
            confidence = min(confidence + 0.1, 0.99)
        if total_relevant >= 5:
            confidence = min(confidence + 0.1, 0.99)

        return outcome, confidence

    def _create_earnings_data(self, symbol: str, outcome: str) -> EarningsData:
        """Wrap a beat/miss verdict in an EarningsData."""
        # Headlines have no numbers, so EPS and surprise_pct stay None
        return EarningsData(
            symbol=symbol,
            company_name=symbol,
            report_date=_utc_now(),
            report_time="unknown",
            beat_miss=outcome,
            source=self.source_name,
        )

    async def check_recent_news(self, symbol: str, max_age_minutes: int = 30) -> Optional[str]:
        """Return "beat", "miss", or None if there's no relevant news within max_age_minutes."""
        result = await self.get_earnings_result(symbol)
        if result is None or result.beat_miss is None:
            return None
        if _utc_now() - result.timestamp > timedelta(minutes=max_age_minutes):
            return None
        return result.beat_miss


class FinnhubSource(BaseEarningsSource):
    """
    Deprecated: Finnhub needs an API key and lags ~1-5 min. Use
    GoogleNewsEarningsSource instead (~30-60s, free).

    Only kept for backward compatibility; logs a warning when instantiated.
    """

    BASE_URL = "https://finnhub.io/api/v1"

    def __init__(self, api_key: str = ""):
        super().__init__()
        self.source_name = "finnhub"
        self.api_key = api_key
        self._client: Optional[httpx.AsyncClient] = None
        self._cache_ttl = 30
        logger.warning(
            "[Finnhub] Deprecated: 1-5 min delay and needs an API key. "
            "Use GoogleNewsEarningsSource instead (~30-60s, free)"
        )

    async def _get_client(self) -> Optional[httpx.AsyncClient]:
        if self._client is None and self.api_key:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(15.0, connect=10.0),
                follow_redirects=True
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        client = await self._get_client()
        if not client or not self.api_key:
            return []

        try:
            from_date = _utc_now().strftime('%Y-%m-%d')
            to_date = (_utc_now() + timedelta(days=days_ahead)).strftime('%Y-%m-%d')

            url = f"{self.BASE_URL}/calendar/earnings"
            params = {
                "from": from_date,
                "to": to_date,
                "token": self.api_key
            }

            response = await client.get(url, params=params)

            if response.status_code == 401:
                logger.error("[Finnhub] Invalid API key")
                return []

            if response.status_code == 429:
                logger.warning("[Finnhub] Rate limited")
                return []

            response.raise_for_status()
            data = response.json()

            earnings_list = []
            for item in data.get("earningsCalendar", []):
                try:
                    date_str = item.get("date", "")
                    if date_str:
                        report_date = datetime.strptime(date_str, '%Y-%m-%d')
                    else:
                        continue

                    eps_expected = None
                    eps_actual = None
                    surprise_pct = None

                    if item.get("epsEstimate") is not None:
                        eps_expected = Decimal(str(item["epsEstimate"]))
                    if item.get("epsActual") is not None:
                        eps_actual = Decimal(str(item["epsActual"]))
                    if item.get("surprisePercent") is not None:
                        surprise_pct = Decimal(str(item["surprisePercent"]))

                    earnings = EarningsData(
                        symbol=item.get("symbol", ""),
                        company_name=item.get("symbol", ""),  # Finnhub doesn't return the company name
                        report_date=report_date,
                        report_time=item.get("hour", "unknown"),  # "bmo", "amc", or ""
                        eps_expected=eps_expected,
                        eps_actual=eps_actual,
                        surprise_pct=surprise_pct,
                        source=self.source_name,
                    )
                    earnings_list.append(earnings)

                except Exception as e:
                    logger.debug(f"[Finnhub] Parse error: {e}")
                    continue

            return earnings_list

        except Exception as e:
            logger.error(f"[Finnhub] Failed to get calendar: {e}")
            return []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        client = await self._get_client()
        if not client or not self.api_key:
            return None

        try:
            url = f"{self.BASE_URL}/stock/earnings"
            params = {
                "symbol": symbol,
                "limit": 1,  # latest report only
                "token": self.api_key
            }

            response = await client.get(url, params=params)

            if response.status_code != 200:
                return None

            data = response.json()

            if not data:
                return None

            item = data[0]  # most recent first

            eps_expected = None
            eps_actual = None
            surprise_pct = None

            if item.get("estimate") is not None:
                eps_expected = Decimal(str(item["estimate"]))
            if item.get("actual") is not None:
                eps_actual = Decimal(str(item["actual"]))
            if item.get("surprisePercent") is not None:
                surprise_pct = Decimal(str(item["surprisePercent"]))

            # Not reported yet
            if eps_actual is None:
                return None

            period = item.get("period", "")
            try:
                report_date = datetime.strptime(period, '%Y-%m-%d') if period else _utc_now()
            except ValueError:
                report_date = _utc_now()

            earnings = EarningsData(
                symbol=symbol,
                company_name=symbol,
                report_date=report_date,
                report_time='unknown',
                eps_expected=eps_expected,
                eps_actual=eps_actual,
                surprise_pct=surprise_pct,
                source=self.source_name,
            )

            self._cache[symbol] = earnings
            return earnings

        except Exception as e:
            logger.error(f"[Finnhub] Failed to get earnings for {symbol}: {e}")
            return None


class AlphaVantageSource(BaseEarningsSource):
    """
    Deprecated: Alpha Vantage needs an API key and is limited to 5 calls/min.
    Use GoogleNewsEarningsSource instead (~30-60s, free, no call limit).

    Only kept for backward compatibility; logs a warning when instantiated.
    """

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str = ""):
        super().__init__()
        self.source_name = "alphavantage"
        self.api_key = api_key
        self._client: Optional[httpx.AsyncClient] = None
        self._cache_ttl = 60
        logger.warning(
            "[AlphaVantage] Deprecated: limited to 5 calls/min and needs an API key. "
            "Use GoogleNewsEarningsSource instead (~30-60s, free)"
        )

    async def _get_client(self) -> Optional[httpx.AsyncClient]:
        if self._client is None and self.api_key:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(20.0, connect=10.0),
                follow_redirects=True
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Always empty: the earnings calendar endpoint needs a premium plan."""
        logger.debug("[AlphaVantage] Earnings calendar requires premium plan")
        return []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        if self._is_cache_valid(symbol):
            return self._cache[symbol]

        client = await self._get_client()
        if not client or not self.api_key:
            return None

        try:
            params = {
                "function": "EARNINGS",
                "symbol": symbol,
                "apikey": self.api_key
            }

            response = await client.get(self.BASE_URL, params=params)

            if response.status_code != 200:
                return None

            data = response.json()

            # Errors and rate limits come back as 200 with "Error Message" / "Note"
            if "Error Message" in data or "Note" in data:
                if "Note" in data:
                    logger.warning(f"[AlphaVantage] Rate limited: {data['Note']}")
                return None

            quarterly = data.get("quarterlyEarnings", [])
            if not quarterly:
                return None

            latest = quarterly[0]  # most recent first

            eps_expected = None
            eps_actual = None
            surprise_pct = None

            if latest.get("estimatedEPS") and latest["estimatedEPS"] != "None":
                eps_expected = Decimal(str(latest["estimatedEPS"]))
            if latest.get("reportedEPS") and latest["reportedEPS"] != "None":
                eps_actual = Decimal(str(latest["reportedEPS"]))
            if latest.get("surprisePercentage") and latest["surprisePercentage"] != "None":
                surprise_pct = Decimal(str(latest["surprisePercentage"]))

            if eps_actual is None:
                return None

            fiscal_date = latest.get("fiscalDateEnding", "")
            try:
                report_date = datetime.strptime(fiscal_date, '%Y-%m-%d') if fiscal_date else _utc_now()
            except ValueError:
                report_date = _utc_now()

            earnings = EarningsData(
                symbol=symbol,
                company_name=symbol,
                report_date=report_date,
                report_time='unknown',
                eps_expected=eps_expected,
                eps_actual=eps_actual,
                surprise_pct=surprise_pct,
                source=self.source_name,
            )

            self._cache[symbol] = earnings
            return earnings

        except Exception as e:
            logger.error(f"[AlphaVantage] Failed to get earnings for {symbol}: {e}")
            return None


class EarningsAggregator:
    """Combines calendars and results from several earnings sources."""

    def __init__(self):
        self.sources: List[BaseEarningsSource] = []
        self._calendar_cache: List[EarningsData] = []
        self._cache_time: Optional[datetime] = None
        self._cache_ttl = 300  # seconds

    def add_source(self, source: BaseEarningsSource):
        self.sources.append(source)

    async def close(self):
        for source in self.sources:
            if hasattr(source, 'close'):
                await source.close()

    async def get_earnings_calendar(self, days_ahead: int = 7) -> List[EarningsData]:
        """Merged calendar from all sources, sorted by date.

        When several sources list the same symbol, the first source added wins.
        """
        if self._cache_time and (_utc_now() - self._cache_time).total_seconds() < self._cache_ttl:
            return self._calendar_cache

        all_earnings = []
        seen_symbols = set()

        for source in self.sources:
            try:
                earnings = await source.get_earnings_calendar(days_ahead)
                for e in earnings:
                    if e.symbol not in seen_symbols:
                        all_earnings.append(e)
                        seen_symbols.add(e.symbol)
            except Exception as ex:
                logger.error(f"Failed to get calendar from {source.source_name}: {ex}")

        all_earnings.sort(key=lambda x: x.report_date)
        self._calendar_cache = all_earnings
        self._cache_time = _utc_now()

        return all_earnings

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        """First result, in source order, with an actual EPS or a beat/miss verdict.

        Google News only ever gives the verdict, so put it first when racing.
        """
        for source in self.sources:
            try:
                result = await source.get_earnings_result(symbol)
                if result and result.has_result:
                    return result
            except Exception:
                continue
        return None

    async def check_earnings_announced(self, symbol: str) -> bool:
        """True once some source reports a result for the symbol."""
        result = await self.get_earnings_result(symbol)
        return result is not None and result.has_result

    def get_upcoming_earnings(self, hours_ahead: int = 24) -> List[EarningsData]:
        """Reports due in the next hours_ahead hours, from the cached calendar only (no fetch)."""
        now = _utc_now()
        cutoff = now + timedelta(hours=hours_ahead)

        upcoming = []
        for e in self._calendar_cache:
            # Dates parsed with strptime are naive, assume UTC
            report_dt = e.report_date
            if report_dt.tzinfo is None:
                report_dt = report_dt.replace(tzinfo=timezone.utc)

            if now <= report_dt <= cutoff:
                upcoming.append(e)

        return upcoming
