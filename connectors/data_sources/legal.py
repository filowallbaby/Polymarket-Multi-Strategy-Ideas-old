"""
Sources for legal case outcomes (verdicts, appeals, SCOTUS rulings).

CourtListener covers federal courts through its free API, the Supreme Court
RSS feed is the official source for SCOTUS, and Reuters Legal is scraped with
Playwright. LegalAggregator queries the enabled ones together and builds a
consensus.
"""

from __future__ import annotations
import asyncio
import logging
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional, Dict, List
from dataclasses import dataclass

import httpx

from models.domain import NewsConsensus 

logger = logging.getLogger(__name__)

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None
    logger.warning("Playwright not installed - Reuters Legal source disabled")


# "pleaded not guilty" is an arraignment, not an acquittal
_NOT_GUILTY_PLEA = re.compile(r"\b(?:plead(?:s|ed|ing)?|pled|plea of)\s+not\s+guilty\b")


def _strip_pleas(text_lower: str) -> str:
    return _NOT_GUILTY_PLEA.sub(" ", text_lower)


def _names_case(text: str, case_query: str) -> bool:
    """True if every word of the query longer than 2 chars appears in text."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    wanted = [w for w in re.findall(r"[a-z0-9]+", case_query.lower()) if len(w) > 2]
    return bool(wanted) and all(w in words for w in wanted)


def _parse_filed_date(value: str) -> datetime:
    """
    CourtListener dates are usually plain "YYYY-MM-DD". Naive values are taken
    as UTC, missing or bad ones become now.
    """
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


@dataclass
class LegalResult:
    """Outcome of a case as reported by one source.

    outcome is a label like "GUILTY", "NOT_GUILTY", "AFFIRMED" or "REVERSED";
    confidence is 0.0-1.0.
    """
    case_name: str
    court: str
    outcome: str
    date: datetime
    source: str
    confidence: float
    url: Optional[str] = None
    summary: Optional[str] = None


class BaseLegalSource(ABC):
    def __init__(self):
        self.source_name = "base"
        self._client: Optional[httpx.AsyncClient] = None

    @abstractmethod
    async def start(self):
        """Open HTTP clients or browsers."""
        pass

    @abstractmethod
    async def stop(self):
        """Release clients and browsers."""
        pass

    @abstractmethod
    async def check_case(self, case_query: str) -> Optional[LegalResult]:
        """Look up the outcome of a case by name or free-text query. None if not found."""
        pass


class CourtListenerSource(BaseLegalSource):
    BASE_URL = "https://www.courtlistener.com"
    API_URL = "https://www.courtlistener.com/api/rest/v3"

    def __init__(self, api_token: Optional[str] = None):
        """api_token is optional but recommended."""
        super().__init__()
        self.source_name = "court_listener"
        self.api_token = api_token

    async def start(self):
        headers = {}
        if self.api_token:
            headers["Authorization"] = f"Token {self.api_token}"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers=headers,
            follow_redirects=True
        )
        logger.info("[CourtListener] Source initialized")

    async def stop(self):
        if self._client:
            await self._client.aclose()

    async def check_case(self, case_query: str) -> Optional[LegalResult]:
        """
        Search recent opinions and return the first one whose snippet has a clear outcome.

        Opinions whose case name doesn't mention the query are skipped: a
        search for a party also returns cases that only cite them.
        """
        try:
            search_url = f"{self.API_URL}/search/"
            params = {
                "q": case_query,
                "type": "o",  # opinions
                "order_by": "dateFiled desc"
            }

            if self._client is None:
                return None
            response = await self._client.get(search_url, params=params)
            if response.status_code != 200:
                logger.warning(f"[CourtListener] API returned {response.status_code}")
                return None

            data = response.json()
            results = data.get("results", [])

            if not results:
                return None

            for result in results[:5]:
                case_name = result.get("caseName", "")
                court = result.get("court", "")
                date_filed = result.get("dateFiled", "")
                snippet = result.get("snippet", "")
                absolute_url = result.get("absolute_url", "")

                if not _names_case(case_name, case_query):
                    continue

                outcome = self._extract_outcome(snippet, case_name)
                if outcome:
                    return LegalResult(
                        case_name=case_name,
                        court=court,
                        outcome=outcome,
                        date=_parse_filed_date(date_filed),
                        source=self.source_name,
                        confidence=0.95,
                        url=f"{self.BASE_URL}{absolute_url}" if absolute_url else None,
                        summary=snippet[:500] if snippet else None
                    )

            return None

        except Exception as e:
            logger.error(f"[CourtListener] Check failed: {e}")
            return None

    def _extract_outcome(self, text: str, _case_name: str) -> Optional[str]:
        """Map a search snippet to an outcome label by keyword. _case_name is unused for now."""
        text_lower = _strip_pleas(text.lower())

        guilty_patterns = ['guilty', 'convicted', 'sentenced', 'found liable']
        not_guilty_patterns = ['not guilty', 'acquitted', 'dismissed', 'exonerated']
        affirmed_patterns = ['affirmed', 'upheld', 'sustained']
        reversed_patterns = ['reversed', 'overturned', 'vacated', 'remanded']

        # Order matters: "not guilty" also contains "guilty", so it goes first
        for pattern in not_guilty_patterns:
            if pattern in text_lower:
                return "NOT_GUILTY"

        for pattern in guilty_patterns:
            if pattern in text_lower:
                return "GUILTY"

        for pattern in reversed_patterns:
            if pattern in text_lower:
                return "REVERSED"

        for pattern in affirmed_patterns:
            if pattern in text_lower:
                return "AFFIRMED"

        return None


class SupremeCourtSource(BaseLegalSource):
    RSS_URL = "https://www.supremecourt.gov/rss/cases/rss.aspx"
    OPINIONS_URL = "https://www.supremecourt.gov/opinions/slipopinion"
    
    def __init__(self):
        super().__init__()
        self.source_name = "supreme_court"
        
    async def start(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True
        )
        logger.info("[SupremeCourt] Source initialized")
        
    async def stop(self):
        if self._client:
            await self._client.aclose()
    
    async def check_case(self, case_query: str) -> Optional[LegalResult]:
        try:
            if self._client is None:
                return None
            response = await self._client.get(self.RSS_URL)
            if response.status_code != 200:
                return None
            
            import xml.etree.ElementTree as ET
            root = ET.fromstring(response.text)
            
            for item in root.findall('.//item'):
                title = item.find('title')
                description = item.find('description')
                link = item.find('link')
                # pubDate is also in the feed but we don't need it for the outcome

                if title is not None:
                    title_text = title.text or ""
                    if _names_case(title_text, case_query):
                        desc_text = description.text if description is not None else ""
                        outcome = self._extract_outcome(desc_text or "", title_text)
                        
                        if outcome:
                            return LegalResult(
                                case_name=title_text,
                                court="Supreme Court of the United States",
                                outcome=outcome,
                                date=datetime.now(timezone.utc),
                                source=self.source_name,
                                confidence=1.0,
                                url=link.text if link is not None else None,
                                summary=desc_text[:500] if desc_text else None
                            )
            
            return None
            
        except Exception as e:
            logger.error(f"[SupremeCourt] Check failed: {e}")
            return None
    
    def _extract_outcome(self, text: str, title: str) -> Optional[str]:
        text_lower = (text + " " + title).lower()
        
        if 'reversed' in text_lower:
            return "REVERSED"
        if 'affirmed' in text_lower:
            return "AFFIRMED"
        if 'remanded' in text_lower:
            return "REMANDED"
        if 'dismissed' in text_lower:
            return "DISMISSED"
        if 'granted' in text_lower and 'certiorari' in text_lower:
            return "CERT_GRANTED"
        if 'denied' in text_lower and 'certiorari' in text_lower:
            return "CERT_DENIED"
        
        return None


class ReutersLegalSource(BaseLegalSource):
    BASE_URL = "https://www.reuters.com/legal"
    
    def __init__(self):
        super().__init__()
        self.source_name = "reuters_legal"
        self._playwright = None
        self.browser = None
        self.page = None
        
    async def start(self):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.warning("[ReutersLegal] Playwright not available")
            return

        # Playwright can be installed without its browsers, so launching can fail
        try:
            self._playwright = await async_playwright().start()
            self.browser = await self._playwright.chromium.launch(headless=True)
            context = await self.browser.new_context()
            self.page = await context.new_page()
        except Exception as e:
            logger.error(f"[ReutersLegal] Browser launch failed, source disabled: {e}")
            await self.stop()
            return
        logger.info("[ReutersLegal] Source initialized")
        
    async def stop(self):
        try:
            if self.browser:
                await self.browser.close()
            if self._playwright:
                await self._playwright.stop()
            if self._client:
                await self._client.aclose()
        except Exception as e:
            logger.warning(f"[ReutersLegal] Error while stopping: {e}")
        finally:
            self.browser = None
            self.page = None
            self._playwright = None
    
    async def check_case(self, case_query: str) -> Optional[LegalResult]:
        try:
            search_url = f"https://www.reuters.com/site-search/?query={case_query.replace(' ', '+')}&section=legal"
            
            if self.page:
                await self.page.goto(search_url, wait_until="networkidle", timeout=30000)
                
                results = await self.page.query_selector_all('[class*="search-result"]')
                
                for result in results[:5]:
                    headline_el = await result.query_selector('h3, [class*="title"]')
                    if headline_el:
                        headline = await headline_el.inner_text()
                        
                        if _names_case(headline, case_query):
                            outcome = self._extract_outcome(headline)
                            if outcome:
                                return LegalResult(
                                    case_name=headline,
                                    court="Unknown",
                                    outcome=outcome,
                                    date=datetime.now(timezone.utc),
                                    source=self.source_name,
                                    confidence=0.90,
                                    summary=headline
                                )
            
            return None
            
        except Exception as e:
            logger.error(f"[ReutersLegal] Check failed: {e}")
            return None
    
    def _extract_outcome(self, text: str) -> Optional[str]:
        text_lower = _strip_pleas(text.lower())
        
        if 'guilty' in text_lower and 'not guilty' not in text_lower:
            return "GUILTY"
        if 'not guilty' in text_lower or 'acquitted' in text_lower:
            return "NOT_GUILTY"
        if 'convicted' in text_lower:
            return "GUILTY"
        if 'sentenced' in text_lower:
            return "SENTENCED"
        if 'ruling' in text_lower or 'rules' in text_lower:
            return "RULING_ISSUED"
        
        return None


class LegalAggregator:
    def __init__(self, sources: Optional[List[str]] = None):
        """sources: source_names to allow (config's legal_certainty.sources). None allows all."""
        self.sources: List[BaseLegalSource] = []
        self._enabled = set(sources) if sources is not None else None
        self._results_cache: Dict[str, List[LegalResult]] = {}
        
    def add_source(self, source: BaseLegalSource):
        if self._enabled is not None and source.source_name not in self._enabled:
            logger.debug(f"[LegalAggregator] {source.source_name} not enabled, skipping")
            return
        self.sources.append(source)

    def add_default_sources(self, court_listener_token: Optional[str] = None):
        """Add every built-in source that is enabled."""
        candidates: List[BaseLegalSource] = [
            CourtListenerSource(api_token=court_listener_token),
            SupremeCourtSource(),
            ReutersLegalSource(),
        ]
        for source in candidates:
            self.add_source(source)

        if self._enabled:
            unknown = self._enabled - {c.source_name for c in candidates}
            if unknown:
                logger.warning(f"[LegalAggregator] Unknown legal sources in config: {sorted(unknown)}")
        
    async def start_all(self):
        for source in self.sources:
            try:
                await source.start()
            except Exception as e:
                logger.error(f"[LegalAggregator] Failed to start {source.source_name}: {e}")
            
    async def stop_all(self):
        for source in self.sources:
            try:
                await source.stop()
            except Exception as e:
                logger.warning(f"[LegalAggregator] Failed to stop {source.source_name}: {e}")
    
    async def check_case_all_sources(self, case_query: str) -> List[LegalResult]:
        results = []
        
        tasks = [source.check_case(case_query) for source in self.sources]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        for response in responses:
            if isinstance(response, LegalResult):
                results.append(response)
        
        self._results_cache[case_query] = results
        return results
    
    async def check_consensus(self, case_query: str, min_sources: int = 1) -> Optional[NewsConsensus]:
        results = await self.check_case_all_sources(case_query)
        
        if not results:
            return None
        
        outcome_counts: Dict[str, int] = {}
        for result in results:
            outcome = result.outcome
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        
        if not outcome_counts:
            return None
        
        best_outcome = max(outcome_counts.keys(), key=lambda x: outcome_counts[x])
        supporting = outcome_counts[best_outcome]
        
        if supporting < min_sources:
            return None
        
        avg_confidence = sum(r.confidence for r in results if r.outcome == best_outcome) / supporting
        
        return NewsConsensus(
            outcome=best_outcome,
            confidence=avg_confidence,
            supporting_sources=supporting,
            total_sources=len(results),
            sources=[{
                'name': r.source,
                'headline': r.case_name,
                'outcome': r.outcome,
                'court': r.court
            } for r in results],
        )
    
    async def check_certainty(self, case_query: str) -> Optional[LegalResult]:
        for source in self.sources:
            if source.source_name == "supreme_court":
                try:
                    result = await source.check_case(case_query)
                    if result and result.confidence >= 0.95:
                        return result
                except Exception:
                    continue
        
        for source in self.sources:
            if source.source_name == "court_listener":
                try:
                    result = await source.check_case(case_query)
                    if result and result.confidence >= 0.95:
                        return result
                except Exception:
                    continue
        
        return None
    
    def get_cached_results(self, case_query: str) -> List[LegalResult]:
        return self._results_cache.get(case_query, [])