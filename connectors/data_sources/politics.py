"""
Sources for political and election outcomes.

AP News and Reuters are scraped for result headlines with Playwright. AP has a
plain HTTP fallback; Reuters has none and is skipped without Playwright.
Congress.gov is checked for bill status and DecisionDeskHQ for called races.
PoliticsAggregator combines them into a YES/NO consensus.
"""
from __future__ import annotations
import asyncio
import re
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

import httpx

from models.domain import NewsConsensus

logger = logging.getLogger(__name__)

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError: 
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None
    logger.warning("Playwright not installed - some politics sources disabled")



class BasePoliticsSource(ABC):
    def __init__(self):
        self.source_name = "base"
        self._client: Optional[httpx.AsyncClient] = None
        
    @abstractmethod
    async def start(self):
        pass
    
    @abstractmethod
    async def stop(self):
        pass
    
    @abstractmethod
    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        pass


class APNewsSource(BasePoliticsSource):
    BASE_URL = "https://apnews.com"
    
    def __init__(self):
        super().__init__()
        self.source_name = "ap_news"
        self.browser = None
        self.page = None
        
    async def start(self):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.warning("[APNews] Playwright not available, using HTTP client")
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True
            )
            return

        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(headless=True)
        context = await self.browser.new_context()
        self.page = await context.new_page()
        logger.info("[APNews] Source initialized")
        
    async def stop(self):
        if self.browser:
            await self.browser.close()
        if self._client:
            await self._client.aclose()
    
    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        search_url = f"{self.BASE_URL}/search?q={query.replace(' ', '+')}"
        
        try:
            if self.page:
                await self.page.goto(search_url, wait_until="networkidle", timeout=30000)
                
                results = await self.page.query_selector_all('.SearchResultsModule-results .PagePromo')
                
                for result in results[:5]:
                    headline_el = await result.query_selector('.PagePromo-title')
                    if headline_el:
                        headline = await headline_el.inner_text()
                        
                        link_el = await result.query_selector('a')
                        link = await link_el.get_attribute('href') if link_el else ""
                        
                        outcome = self._extract_outcome(headline, query)
                        if outcome:
                            return {
                                'source': self.source_name,
                                'headline': headline,
                                'url': link,
                                'outcome': outcome,
                                'confidence': 0.95,
                                'timestamp': datetime.now(timezone.utc)
                            }
            
            elif self._client:
                response = await self._client.get(search_url)
                if response.status_code == 200:
                    # Plain HTTP fallback when Playwright isn't available
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(response.text, 'html.parser')

                    for result in soup.select('.SearchResultsModule-results .PagePromo')[:5]:
                        headline_el = result.select_one('.PagePromo-title')
                        if headline_el:
                            headline = headline_el.get_text(strip=True)
                            link_el = result.select_one('a')
                            link = str(link_el.get('href', '')) if link_el else ""

                            outcome = self._extract_outcome(headline, query)
                            if outcome:
                                return {
                                    'source': self.source_name,
                                    'headline': headline,
                                    'url': link,
                                    'outcome': outcome,
                                    'confidence': 0.90,  # lower than the Playwright path
                                    'timestamp': datetime.now(timezone.utc)
                                }

            return None
            
        except Exception as e:
            logger.error(f"[APNews] Check failed: {e}")
            return None
    
    def _extract_outcome(self, headline: str, query: str) -> Optional[str]:
        headline_lower = headline.lower()
        query_lower = query.lower()

        # Skip headlines that share no significant word with the query
        query_words = [w for w in query_lower.split() if len(w) > 3]
        if not any(word in headline_lower for word in query_words):
            return None

        win_patterns = [
            r'(\w+)\s+wins',
            r'(\w+)\s+elected',
            r'(\w+)\s+defeats',
            r'(\w+)\s+victorious',
            r'(\w+)\s+clinches',
        ]
        
        for pattern in win_patterns:
            match = re.search(pattern, headline_lower)
            if match:
                winner = match.group(1)
                return f"YES:{winner}"
        
        if 'passes' in headline_lower or 'approved' in headline_lower:
            return "YES"
        if 'fails' in headline_lower or 'rejected' in headline_lower:
            return "NO"
        
        return None


class ReutersSource(BasePoliticsSource):
    BASE_URL = "https://www.reuters.com"
    
    def __init__(self):
        super().__init__()
        self.source_name = "reuters"
        self.browser = None
        self.page = None
        
    async def start(self):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.warning("[Reuters] Playwright not available, source disabled")
            return

        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(headless=True)
        context = await self.browser.new_context()
        self.page = await context.new_page()
        logger.info("[Reuters] Source initialized")
        
    async def stop(self):
        if self.browser:
            await self.browser.close()
        if self._client:
            await self._client.aclose()
    
    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        search_url = f"{self.BASE_URL}/site-search/?query={query.replace(' ', '+')}"
        
        try:
            if self.page:
                await self.page.goto(search_url, wait_until="networkidle", timeout=30000)
                
                results = await self.page.query_selector_all('[class*="search-result"]')
                
                for result in results[:5]:
                    headline_el = await result.query_selector('h3, [class*="title"]')
                    if headline_el:
                        headline = await headline_el.inner_text()
                        
                        outcome = self._extract_outcome(headline, query)
                        if outcome:
                            return {
                                'source': self.source_name,
                                'headline': headline,
                                'outcome': outcome,
                                'confidence': 0.90,
                                'timestamp': datetime.now(timezone.utc)
                            }
            
            return None
            
        except Exception as e:
            logger.error(f"[Reuters] Check failed: {e}")
            return None
    
    def _extract_outcome(self, headline: str, query: str) -> Optional[str]:
        headline_lower = headline.lower()
        query_lower = query.lower()

        # Skip headlines that share no significant word with the query
        query_words = [w for w in query_lower.split() if len(w) > 3]
        if not any(word in headline_lower for word in query_words):
            return None

        if 'wins' in headline_lower or 'elected' in headline_lower:
            return "YES"
        if 'loses' in headline_lower or 'defeated' in headline_lower:
            return "NO"
        if 'passes' in headline_lower or 'approved' in headline_lower:
            return "YES"
        if 'fails' in headline_lower or 'rejected' in headline_lower:
            return "NO"

        return None


class CongressGovSource(BasePoliticsSource):
    BASE_URL = "https://www.congress.gov"
    
    def __init__(self):
        super().__init__()
        self.source_name = "congress_gov"
        self._client: Optional[httpx.AsyncClient] = None
        
    async def start(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True
        )
        logger.info("[Congress.gov] Source initialized")
        
    async def stop(self):
        if self._client:
            await self._client.aclose()
    
    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        try:
            search_url = f"{self.BASE_URL}/search?q={query.replace(' ', '+')}"
            if self._client is None:
                return None
            response = await self._client.get(search_url)
            if response.status_code != 200:
                return None
            
            html = response.text
            
            if 'Became Public Law' in html or 'Signed by President' in html:
                return {
                    'source': self.source_name,
                    'headline': f"Bill related to '{query}' became law",
                    'outcome': "YES",
                    'confidence': 1.0,
                    'timestamp': datetime.now(timezone.utc)
                }
            
            if 'Passed House' in html and 'Passed Senate' in html:
                return {
                    'source': self.source_name,
                    'headline': f"Bill related to '{query}' passed both chambers",
                    'outcome': "YES",
                    'confidence': 0.95,
                    'timestamp': datetime.now(timezone.utc)
                }
            
            return None
            
        except Exception as e:
            logger.error(f"[Congress.gov] Check failed: {e}")
            return None


class DecisionDeskHQSource(BasePoliticsSource):
    BASE_URL = "https://results.decisiondeskhq.com"
    
    def __init__(self):
        super().__init__()
        self.source_name = "decision_desk_hq"
        self.browser = None
        self.page = None
        
    async def start(self):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.warning("[DecisionDeskHQ] Playwright required")
            return

        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(headless=True)
        context = await self.browser.new_context()
        self.page = await context.new_page()
        logger.info("[DecisionDeskHQ] Source initialized")
        
    async def stop(self):
        if self.browser:
            await self.browser.close()
    
    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        try:
            if not self.page:
                return None
            
            await self.page.goto(self.BASE_URL, wait_until="networkidle", timeout=30000)
            
            race_elements = await self.page.query_selector_all('[class*="race"], [class*="result"]')
            
            for race in race_elements:
                race_text = await race.inner_text()
                if query.lower() in race_text.lower():
                    if 'winner' in race_text.lower() or 'called' in race_text.lower():
                        return {
                            'source': self.source_name,
                            'headline': race_text[:200],
                            'outcome': "YES",
                            'confidence': 1.0,
                            'timestamp': datetime.now(timezone.utc)
                        }
            
            return None
            
        except Exception as e:
            logger.error(f"[DecisionDeskHQ] Check failed: {e}")
            return None


class PoliticsAggregator:
    def __init__(self):
        self.sources: List[BasePoliticsSource] = []
        self._results_cache: Dict[str, List[Dict[str, Any]]] = {}
        
    def add_source(self, source: BasePoliticsSource):
        self.sources.append(source)
        
    async def start_all(self):
        for source in self.sources:
            await source.start()
            
    async def stop_all(self):
        for source in self.sources:
            await source.stop()
    
    async def check_consensus(self, query: str, min_sources: int = 1) -> Optional[NewsConsensus]:
        results = []
        
        tasks = [source.check_result(query) for source in self.sources]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        for response in responses:
            if isinstance(response, dict):
                results.append(response)
        
        if not results:
            return None
        
        self._results_cache[query] = results
        
        yes_count = sum(1 for r in results if r.get('outcome', '').startswith('YES'))
        no_count = sum(1 for r in results if r.get('outcome', '').startswith('NO'))
        
        if yes_count == 0 and no_count == 0:
            return None
        
        if yes_count > no_count:
            outcome = "YES"
            supporting = yes_count
        else:
            outcome = "NO"
            supporting = no_count
        
        if supporting < min_sources:
            return None
        
        avg_confidence = sum(r.get('confidence', 0.5) for r in results) / len(results)
        
        return NewsConsensus(
            outcome=outcome,
            confidence=avg_confidence,
            supporting_sources=supporting,
            total_sources=len(results),
            sources=[{
                'name': r['source'],
                'headline': r.get('headline', ''),
                'outcome': r['outcome']
            } for r in results],
        )
    
    async def check_certainty(self, query: str) -> Optional[NewsConsensus]:
        for source in self.sources:
            try:
                result = await source.check_result(query)
                if result and result.get('confidence', 0) >= 0.95:
                    return NewsConsensus(
                        outcome=result['outcome'],
                        confidence=result['confidence'],
                        supporting_sources=1,
                        total_sources=1,
                        sources=[{
                            'name': result['source'],
                            'headline': result.get('headline', ''),
                            'outcome': result['outcome']
                        }],
                    )
            except Exception:
                continue
        
        return None
    
    def get_cached_results(self, query: str) -> List[Dict[str, Any]]:
        return self._results_cache.get(query, [])