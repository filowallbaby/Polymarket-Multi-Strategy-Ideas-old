"""
Web search by scraping DuckDuckGo's HTML endpoint, plus a regex-based YES/NO
read of the result pages. Each page is scanned for win/lose style phrases near
the query keywords and the per-page verdicts are combined into a consensus.

There is no Google backend: Google blocks requests coming through a VPN, and
we need the VPN to reach Polymarket.
"""
from __future__ import annotations
import asyncio
import logging
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Iterable
from urllib.parse import parse_qs, quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def domain_matches(host: str, domains: Iterable[str]) -> bool:
    """
    True if host is one of domains or a subdomain of one.

    "news.bbc.co.uk" matches "bbc.co.uk" and "justice.gov" matches "gov", but
    "microsoft.com" doesn't match "ft.com".
    """
    host = host.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return any(host == d or host.endswith("." + d) for d in domains)


@dataclass
class SearchResult:
    """One search hit, before the page is fetched."""
    title: str
    url: str
    snippet: str
    source_domain: str


@dataclass
class NewsResult:
    """Outcome read from a single page."""
    source: str
    url: str
    title: str
    content_snippet: str
    outcome: Optional[str]  # "YES", "NO", or None
    confidence: float
    timestamp: datetime = field(default_factory=_utc_now)
    evidence_phrases: List[str] = field(default_factory=list)


@dataclass
class AggregatedNewsResult:
    """Consensus across all analysed pages."""
    outcome: Optional[str]
    confidence: float
    supporting_sources: int
    total_sources: int
    sources: List[NewsResult]
    consensus_reason: str


class WebSearchClient:
    """DuckDuckGo search with user-agent rotation and backoff on rate limits."""

    # Rate limiting, in seconds. Fairly tight since DuckDuckGo is more lenient
    # than Google was
    MIN_DELAY_BETWEEN_SEARCHES = 2.0
    MAX_DELAY_BETWEEN_SEARCHES = 5.0  # actual delay is random between min and max
    BACKOFF_BASE = 10.0  # doubles per consecutive failure
    MAX_BACKOFF = 60.0
    MAX_RETRIES = 3  # attempts per search, only network errors are retried

    # Rotated on every request so we're less likely to get blocked
    USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
    ]

    # User-Agent is added per request. Leave Accept-Encoding out, httpx sets it
    # and decodes the body itself
    BASE_HEADERS = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    # Phrases suggesting the event happened
    YES_PATTERNS = [
        r'\b(wins?|won)\b',
        r'\b(elected|re-elected)\b',
        r'\b(passes?|passed)\b',
        r'\b(approved?|confirms?|confirmed)\b',
        r'\b(victorious|victory)\b',
        r'\b(clinch(?:es|ed)?)\b',
        r'\b(secures?|secured)\b',
        r'\b(defeats?|defeated)\s+(?!by)',  # "defeats X" not "defeated by X"
        r'\b(signs?|signed)\s+into\s+law',
        r'(?<!not\s)\b(guilty|convicted)\b',
        r'\b(yes|affirmative)\b.{0,30}\b(vote|decision)\b',
        r'\bdeclared\s+(?:the\s+)?winner\b',
        r'\bofficially\s+(?:wins?|elected|approved)\b',
    ]

    # Phrases suggesting it didn't
    NO_PATTERNS = [
        r'\b(loses?|lost)\b',
        r'\b(defeated)\s+by\b',
        r'\b(fails?|failed)\b',
        r'\b(rejected?|denies?|denied)\b',
        r'\b(acquitted|not\s+guilty)\b',
        r'\b(withdraws?|withdrew|drops?\s+out)\b',
        r'\b(concedes?|conceded)\b',
        r'\b(vetoed?)\b',
        r'\b(no|negative)\b.{0,30}\b(vote|decision)\b',
        r'\bdeclared\s+(?:the\s+)?loser\b',
        r'\bofficially\s+(?:loses?|rejected|denied)\b',
    ]

    # Sources that get a confidence boost. A bare suffix like "gov" covers the
    # whole TLD, see domain_matches()
    AUTHORITATIVE_DOMAINS = {
        'reuters.com', 'apnews.com', 'bbc.com', 'bbc.co.uk',
        'nytimes.com', 'washingtonpost.com', 'theguardian.com',
        'bloomberg.com', 'wsj.com', 'ft.com', 'economist.com',
        'cnn.com', 'foxnews.com', 'nbcnews.com', 'abcnews.go.com',
        'politico.com', 'thehill.com', 'axios.com',
        'wikipedia.org', 'gov', 'congress.gov', 'whitehouse.gov',
        'supremecourt.gov', 'justice.gov',
    }

    def __init__(
        self,
        timeout: float = 15.0,
        max_results: int = 8,
    ):
        self.timeout = timeout
        self.max_results = max_results
        self._client: Optional[httpx.AsyncClient] = None
        self._ua_index = 0  # round-robin position in USER_AGENTS

        # Rate limiting state
        self._last_search_time: float = 0.0
        self._consecutive_failures: int = 0
        self._backoff_until: float = 0.0

    def _get_headers(self) -> Dict[str, str]:
        """BASE_HEADERS plus the next User-Agent in the rotation."""
        headers = self.BASE_HEADERS.copy()
        headers["User-Agent"] = self.USER_AGENTS[self._ua_index % len(self.USER_AGENTS)]
        self._ua_index += 1
        return headers

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            follow_redirects=True,
        )
        logger.info("[WebSearch] Client initialized (DuckDuckGo - VPN compatible)")

    async def stop(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _apply_rate_limit(self) -> None:
        """Sleep out any active backoff and the minimum gap between searches."""
        now = time.time()

        # backoff from a recent 429 or network error
        if now < self._backoff_until:
            wait_time = self._backoff_until - now
            logger.info(f"[WebSearch] Backoff active, waiting {wait_time:.1f}s")
            await asyncio.sleep(wait_time)
            now = time.time()

        elapsed = now - self._last_search_time
        if elapsed < self.MIN_DELAY_BETWEEN_SEARCHES:
            # random so the timing looks less like a bot
            delay = random.uniform(
                self.MIN_DELAY_BETWEEN_SEARCHES - elapsed,
                self.MAX_DELAY_BETWEEN_SEARCHES - elapsed
            )
            logger.debug(f"[WebSearch] Rate limiting: waiting {delay:.1f}s")
            await asyncio.sleep(delay)

        self._last_search_time = time.time()

    def _handle_rate_limit_error(self) -> None:
        """Count a failure and back off exponentially, capped at MAX_BACKOFF."""
        self._consecutive_failures += 1

        backoff = min(
            self.BACKOFF_BASE * (2 ** (self._consecutive_failures - 1)),
            self.MAX_BACKOFF
        )

        self._backoff_until = time.time() + backoff
        logger.warning(
            f"[WebSearch] Rate limited! Backoff {backoff:.0f}s "
            f"(failures: {self._consecutive_failures})"
        )

    def _handle_success(self) -> None:
        if self._consecutive_failures > 0:
            logger.info("[WebSearch] Search successful, resetting backoff")
        self._consecutive_failures = 0

    async def search_and_analyze(
        self,
        query: str,
        context_keywords: Optional[List[str]] = None
    ) -> AggregatedNewsResult:
        """
        Search for query and work out a YES/NO consensus from the result pages.

        query is something like "Lula Brazil election 2026 result".
        context_keywords are extra words that make a pattern match count as
        relevant, on top of the words in the query.
        """
        if not self._client:
            await self.start()

        await self._apply_rate_limit()

        search_results = await self._search_duckduckgo(query)

        if not search_results:
            logger.warning(f"[WebSearch] No search results for: {query}")
            return AggregatedNewsResult(
                outcome=None,
                confidence=0.0,
                supporting_sources=0,
                total_sources=0,
                sources=[],
                consensus_reason="No search results found"
            )

        logger.info(f"[WebSearch] Found {len(search_results)} results for: {query}")

        news_results: List[NewsResult] = []

        # fetch pages in parallel, at most 5 at a time
        semaphore = asyncio.Semaphore(5)

        async def analyze_with_limit(result: SearchResult) -> Optional[NewsResult]:
            async with semaphore:
                return await self._analyze_search_result(result, query, context_keywords)

        tasks = [analyze_with_limit(r) for r in search_results[:self.max_results]]
        analyzed = await asyncio.gather(*tasks, return_exceptions=True)

        for result in analyzed:
            if isinstance(result, NewsResult):
                news_results.append(result)
            elif isinstance(result, Exception):
                logger.debug(f"[WebSearch] Analysis error: {result}")

        return self._aggregate_results(news_results)

    async def _search_duckduckgo(self, query: str) -> List[SearchResult]:
        """
        Scrape DuckDuckGo's HTML results page. Returns [] on any error.

        Network errors (timeouts, resets) are retried up to MAX_RETRIES times,
        waiting out the backoff between attempts. HTTP errors are not retried.
        """
        if not self._client:
            return []

        # HTML endpoint: no API key, and it works through the VPN
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"

        for attempt in range(1, self.MAX_RETRIES + 1):
            if attempt > 1:
                await self._apply_rate_limit()

            try:
                response = await self._client.get(search_url, headers=self._get_headers())
                response.raise_for_status()
            except httpx.TransportError as e:
                self._handle_rate_limit_error()
                logger.warning(
                    f"[WebSearch] DuckDuckGo network error "
                    f"(attempt {attempt}/{self.MAX_RETRIES}): {e!r}"
                )
                continue
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    self._handle_rate_limit_error()
                logger.error(f"[WebSearch] DuckDuckGo HTTP error: {e}")
                return []
            except Exception as e:
                self._handle_rate_limit_error()
                logger.error(f"[WebSearch] DuckDuckGo search error: {e}")
                return []

            results = self._parse_duckduckgo_html(response.text)
            if results:
                self._handle_success()
                logger.info(f"[WebSearch] DuckDuckGo returned {len(results)} results")
            return results

        logger.error(f"[WebSearch] DuckDuckGo search failed after {self.MAX_RETRIES} attempts")
        return []

    def _parse_duckduckgo_html(self, html: str) -> List[SearchResult]:
        soup = BeautifulSoup(html, 'html.parser')
        results: List[SearchResult] = []

        for result_div in soup.select('.result'):
            try:
                title_elem = result_div.select_one('.result__title a, .result__a')
                snippet_elem = result_div.select_one('.result__snippet')

                if not title_elem:
                    continue

                title = title_elem.get_text(strip=True)
                url = str(title_elem.get('href', '') or '')

                # protocol-relative link
                if url.startswith('//'):
                    url = 'https:' + url

                # result links go through a DuckDuckGo redirect, the real
                # target is in the uddg param
                if url and 'uddg=' in url:
                    extracted = parse_qs(urlparse(url).query).get('uddg', [''])[0]
                    if extracted:
                        url = extracted

                if not url or not url.startswith('http'):
                    continue

                # DuckDuckGo ad/tracking link
                if 'duckduckgo.com/y.js' in url:
                    continue

                snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                domain = (urlparse(url).hostname or "").lower()
                if domain.startswith('www.'):
                    domain = domain[4:]

                results.append(SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source_domain=domain
                ))

                if len(results) >= self.max_results:
                    break

            except Exception as e:
                logger.debug(f"[WebSearch] Error parsing DuckDuckGo result: {e}")
                continue

        return results

    async def _analyze_search_result(
        self,
        result: SearchResult,
        query: str,
        context_keywords: Optional[List[str]] = None
    ) -> Optional[NewsResult]:
        """Fetch the page and read an outcome from its text. None if the fetch fails."""
        if not self._client:
            return None

        try:
            response = await self._client.get(result.url, timeout=10.0)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            # drop scripts, navigation and ads before extracting the text
            for tag in soup.select('script, style, nav, footer, header, aside, .sidebar, .menu, .ad, .advertisement'):
                tag.decompose()

            # prefer the article container, fall back to the whole body
            main_content = soup.select_one('article, main, .content, .article-body, .post-content')
            if main_content:
                text = main_content.get_text(separator=' ', strip=True)
            else:
                text = soup.body.get_text(separator=' ', strip=True) if soup.body else ""

            text = text[:10000]

            full_text = f"{result.title}. {result.snippet}. {text}"

            outcome, confidence, evidence = self._determine_outcome(
                full_text,
                query,
                context_keywords or []
            )

            if domain_matches(result.source_domain, self.AUTHORITATIVE_DOMAINS):
                confidence = min(1.0, confidence * 1.2)

            return NewsResult(
                source=result.source_domain,
                url=result.url,
                title=result.title,
                content_snippet=result.snippet[:300],
                outcome=outcome,
                confidence=confidence,
                evidence_phrases=evidence
            )

        except httpx.HTTPStatusError as e:
            logger.debug(f"[WebSearch] HTTP error for {result.url}: {e.response.status_code}")
            return None
        except httpx.TimeoutException:
            logger.debug(f"[WebSearch] Timeout for {result.url}")
            return None
        except Exception as e:
            logger.debug(f"[WebSearch] Error analyzing {result.url}: {e}")
            return None

    def _determine_outcome(
        self,
        text: str,
        query: str,
        context_keywords: List[str]
    ) -> tuple[Optional[str], float, List[str]]:
        """
        Read YES/NO from text by counting outcome phrases.

        A match only counts if the 50 chars around it contain a query or
        context keyword longer than 3 chars. Returns (outcome, confidence,
        evidence); outcome is None when nothing matches or it's a tie.
        """
        text_lower = text.lower()
        query_lower = query.lower()

        query_words = set(query_lower.split())
        query_words.update(kw.lower() for kw in context_keywords)

        yes_matches: List[str] = []
        no_matches: List[str] = []

        for pattern in self.YES_PATTERNS:
            matches = re.findall(pattern, text_lower)
            if matches:
                for match in re.finditer(pattern, text_lower):
                    start = max(0, match.start() - 50)
                    end = min(len(text_lower), match.end() + 50)
                    context = text_lower[start:end]

                    if any(kw in context for kw in query_words if len(kw) > 3):
                        yes_matches.append(text[start:end].strip())

        for pattern in self.NO_PATTERNS:
            matches = re.findall(pattern, text_lower)
            if matches:
                for match in re.finditer(pattern, text_lower):
                    start = max(0, match.start() - 50)
                    end = min(len(text_lower), match.end() + 50)
                    context = text_lower[start:end]

                    if any(kw in context for kw in query_words if len(kw) > 3):
                        no_matches.append(text[start:end].strip())

        if not yes_matches and not no_matches:
            return None, 0.0, []

        yes_score = len(yes_matches)
        no_score = len(no_matches)

        if yes_score > no_score:
            outcome = "YES"
            confidence = min(0.95, 0.6 + (yes_score * 0.1) - (no_score * 0.05))
            evidence = yes_matches[:3]
        elif no_score > yes_score:
            outcome = "NO"
            confidence = min(0.95, 0.6 + (no_score * 0.1) - (yes_score * 0.05))
            evidence = no_matches[:3]
        else:
            # tie, too ambiguous to call
            return None, 0.3, []

        return outcome, confidence, evidence

    def _aggregate_results(self, results: List[NewsResult]) -> AggregatedNewsResult:
        """Combine per-page outcomes into one consensus with an overall confidence."""
        if not results:
            return AggregatedNewsResult(
                outcome=None,
                confidence=0.0,
                supporting_sources=0,
                total_sources=0,
                sources=[],
                consensus_reason="No analyzable results"
            )

        yes_sources = [r for r in results if r.outcome == "YES"]
        no_sources = [r for r in results if r.outcome == "NO"]

        total_with_outcome = len(yes_sources) + len(no_sources)

        if total_with_outcome == 0:
            return AggregatedNewsResult(
                outcome=None,
                confidence=0.0,
                supporting_sources=0,
                total_sources=len(results),
                sources=results,
                consensus_reason="No clear outcome found in any source"
            )

        if len(yes_sources) > len(no_sources):
            outcome = "YES"
            supporting = yes_sources
            opposing = no_sources
        elif len(no_sources) > len(yes_sources):
            outcome = "NO"
            supporting = no_sources
            opposing = yes_sources
        else:
            # same count on both sides, go with the higher average confidence
            yes_conf = sum(r.confidence for r in yes_sources) / len(yes_sources) if yes_sources else 0
            no_conf = sum(r.confidence for r in no_sources) / len(no_sources) if no_sources else 0

            if yes_conf > no_conf:
                outcome = "YES"
                supporting = yes_sources
                opposing = no_sources
            elif no_conf > yes_conf:
                outcome = "NO"
                supporting = no_sources
                opposing = yes_sources
            else:
                return AggregatedNewsResult(
                    outcome=None,
                    confidence=0.0,
                    supporting_sources=0,
                    total_sources=len(results),
                    sources=results,
                    consensus_reason="Sources are evenly split"
                )

        agreement_ratio = len(supporting) / total_with_outcome
        avg_confidence = sum(r.confidence for r in supporting) / len(supporting)
        disagreement_penalty = len(opposing) * 0.1
        authoritative_count = sum(
            1 for r in supporting
            if domain_matches(r.source, self.AUTHORITATIVE_DOMAINS)
        )
        authoritative_bonus = authoritative_count * 0.05

        final_confidence = min(0.98, max(0.0,
            (agreement_ratio * 0.4) +
            (avg_confidence * 0.4) +
            authoritative_bonus -
            disagreement_penalty
        ))

        sources_str = ", ".join(r.source for r in supporting[:3])
        reason = f"{len(supporting)}/{total_with_outcome} sources agree on {outcome} ({sources_str})"

        return AggregatedNewsResult(
            outcome=outcome,
            confidence=final_confidence,
            supporting_sources=len(supporting),
            total_sources=len(results),
            sources=results,
            consensus_reason=reason
        )


class WebSearchNewsSource:
    """
    WebSearchClient behind the same interface as the older news sources, so it
    can be dropped in for them.
    """

    def __init__(
        self,
        max_results: int = 8,
        timeout: float = 15.0,
    ):
        self.source_name = "web_search"
        self._client = WebSearchClient(
            timeout=timeout,
            max_results=max_results,
        )

    async def start(self) -> None:
        await self._client.start()
        logger.info("[WebSearchNewsSource] Initialized")

    async def stop(self) -> None:
        await self._client.stop()

    async def check_result(self, query: str) -> Optional[Dict[str, Any]]:
        """Search query and return an old-format news dict, or None below 0.5 confidence."""
        result = await self._client.search_and_analyze(query)

        if result.outcome is None or result.confidence < 0.5:
            return None

        return {
            'source': self.source_name,
            'headline': result.consensus_reason,
            'outcome': result.outcome,
            'confidence': result.confidence,
            'timestamp': _utc_now(),
            'supporting_sources': result.supporting_sources,
            'total_sources': result.total_sources,
            'evidence': [
                {
                    'source': s.source,
                    'url': s.url,
                    'title': s.title,
                    'snippet': s.content_snippet
                }
                for s in result.sources if s.outcome == result.outcome
            ][:5]
        }

    async def search_definitive(
        self,
        market_question: str,
        min_confidence: float = 0.7
    ) -> Optional[AggregatedNewsResult]:
        """Search for a definitive answer to a market question, None below min_confidence."""
        query = self._optimize_query(market_question)

        logger.info(f"[WebSearchNewsSource] Searching: {query}")

        result = await self._client.search_and_analyze(query)

        if result.outcome and result.confidence >= min_confidence:
            logger.info(
                f"[WebSearchNewsSource] Found: {result.outcome} "
                f"(confidence={result.confidence:.2f}, sources={result.supporting_sources})"
            )
            return result

        return None

    def _optimize_query(self, question: str) -> str:
        """Turn a market question into a short keyword query."""
        question = re.sub(r'^(will|did|has|have|is|are|was|were)\s+', '', question.lower())
        question = re.sub(r'[?!.,]', '', question)

        # We deliberately don't append "result" or "winner", it would bias the search

        stop_words = {
            'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'from', 'as', 'this', 'that', 'it', 'they', 'their',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'before', 'after', 'during', 'between'
        }

        words = question.split()
        filtered = [w for w in words if w not in stop_words and len(w) > 1]

        query = ' '.join(filtered[:8])

        return query
