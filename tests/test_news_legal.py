"""Offline tests for web search outcome parsing, the legal sources, LegalCertainty and EventDriven."""
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest

from config.settings import EventDrivenConfig, LegalCertaintyConfig
from connectors.data_sources.legal import (
    BaseLegalSource, CourtListenerSource, LegalAggregator, LegalResult,
    ReutersLegalSource, SupremeCourtSource,
)
from connectors.data_sources.web_search import (
    AggregatedNewsResult, NewsResult, WebSearchClient, WebSearchNewsSource, domain_matches,
)
from models.domain import EventType, Market, MarketCategory, NewsConsensus, Token, utc_now
from strategies.base import StrategyContext
from strategies.event_driven import EventDrivenStrategy, _question_subject
from strategies.legal_certainty import LegalCertaintyStrategy


def _market(question, category=MarketCategory.OTHER, market_id="m1", **kwargs) -> Market:
    return Market(
        id=market_id,
        condition_id=f"cond-{market_id}",
        question=question,
        slug=question.lower().replace(" ", "-")[:60],
        yes_token=Token(token_id=f"{market_id}-yes", outcome="Yes", price=Decimal("0.6")),
        no_token=Token(token_id=f"{market_id}-no", outcome="No", price=Decimal("0.4")),
        category=category,
        **kwargs,
    )


def _news(source, outcome, confidence=0.8, title="", snippet="") -> NewsResult:
    return NewsResult(
        source=source, url=f"https://{source}/a", title=title,
        content_snippet=snippet, outcome=outcome, confidence=confidence,
    )


def _consensus(outcome, confidence=0.99, sources=None) -> NewsConsensus:
    return NewsConsensus(
        outcome=outcome, confidence=confidence, supporting_sources=1,
        total_sources=1, sources=sources or [{"name": "court_listener", "outcome": outcome}],
    )


# Domain matching

@pytest.mark.parametrize("host, expected", [
    ("ft.com", True),
    ("www.ft.com", True),
    ("markets.ft.com", True),
    ("microsoft.com", False),
    ("justice.gov", True),
    ("www.congress.gov", True),
    ("govexec.com", False),
    ("abcnews.go.com", True),
    ("notreuters.com", False),
])
def test_domain_matches_on_hostname(host, expected):
    assert domain_matches(host, WebSearchClient.AUTHORITATIVE_DOMAINS) is expected


def test_web_search_source_name():
    assert WebSearchNewsSource().source_name == "web_search"


# DuckDuckGo results page

DDG_HTML = """
<div class="result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.reuters.com%2Fworld%2Fstory&rut=x">Smith wins</a>
  <a class="result__snippet">Smith won the vote on Tuesday</a>
</div>
<div class="result">
  <a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=x">Sponsored</a>
</div>
<div class="result">
  <a class="result__a" href="https://example.org:8443/page">Other page</a>
</div>
"""


def test_parse_duckduckgo_html_unwraps_redirects_and_skips_ads():
    results = WebSearchClient()._parse_duckduckgo_html(DDG_HTML)
    assert [r.url for r in results] == ["https://www.reuters.com/world/story", "https://example.org:8443/page"]
    assert [r.source_domain for r in results] == ["reuters.com", "example.org"]
    assert results[0].snippet == "Smith won the vote on Tuesday"


class _FlakyClient:
    """Fails with a network error `failures` times, then serves DDG_HTML."""

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    async def get(self, url, headers=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise httpx.ConnectError("connection reset")
        return httpx.Response(200, text=DDG_HTML, request=httpx.Request("GET", url))


def _fast_client(failures) -> WebSearchClient:
    client = WebSearchClient()
    client.BACKOFF_BASE = 0.0
    client.MIN_DELAY_BETWEEN_SEARCHES = 0.0
    client.MAX_DELAY_BETWEEN_SEARCHES = 0.0
    client._client = _FlakyClient(failures)
    return client


async def test_search_retries_network_errors():
    client = _fast_client(failures=2)
    results = await client._search_duckduckgo("smith election")
    assert client._client.calls == 3
    assert len(results) == 2
    assert client._consecutive_failures == 0


async def test_search_gives_up_after_max_retries():
    client = _fast_client(failures=10)
    assert await client._search_duckduckgo("smith election") == []
    assert client._client.calls == WebSearchClient.MAX_RETRIES


# Outcome phrases

@pytest.fixture
def web():
    return WebSearchClient()


def test_determine_outcome_yes(web):
    outcome, confidence, evidence = web._determine_outcome(
        "Smith wins the governor election, officially elected", "smith governor election", []
    )
    assert outcome == "YES"
    assert confidence > 0.6
    assert evidence


def test_not_guilty_is_not_counted_as_guilty(web):
    outcome, _, _ = web._determine_outcome(
        "The jury found Jones not guilty. Jones was acquitted of all charges.", "jones trial verdict", []
    )
    assert outcome == "NO"


def test_phrase_far_from_query_words_is_ignored(web):
    text = "Local team wins the cup. " + "filler " * 40 + "Smith is running for governor."
    assert web._determine_outcome(text, "smith governor", [])[0] is None


def test_no_and_vote_far_apart_do_not_match(web):
    text = "No comment was given by the senator. " + "Details follow. " * 10 + "The vote on the budget is next week."
    assert web._determine_outcome(text, "senator budget vote", [])[0] is None


def test_tie_is_ambiguous(web):
    outcome, _, _ = web._determine_outcome("Smith wins in Ohio but loses in Texas", "smith ohio texas", [])
    assert outcome is None


def test_aggregate_majority_and_authoritative_bonus(web):
    plain = web._aggregate_results([_news("microsoft.com", "YES"), _news("blog.net", "YES"), _news("x.org", "NO")])
    boosted = web._aggregate_results([_news("ft.com", "YES"), _news("blog.net", "YES"), _news("x.org", "NO")])
    assert plain.outcome == boosted.outcome == "YES"
    assert plain.supporting_sources == 2
    assert boosted.confidence == pytest.approx(plain.confidence + 0.05)


def test_aggregate_even_split_is_no_outcome(web):
    result = web._aggregate_results([_news("a.com", "YES", 0.7), _news("b.com", "NO", 0.7)])
    assert result.outcome is None


def test_aggregate_without_outcomes(web):
    assert web._aggregate_results([]).outcome is None
    assert web._aggregate_results([_news("a.com", None)]).outcome is None


# Legal sources

@pytest.mark.parametrize("snippet, expected", [
    ("The defendant pleaded not guilty and was convicted by a jury.", "GUILTY"),
    ("The jury acquitted the defendant on all counts.", "NOT_GUILTY"),
    ("Judgment reversed and remanded.", "REVERSED"),
    ("The decision of the district court is affirmed.", "AFFIRMED"),
    ("Oral argument was scheduled.", None),
])
def test_court_listener_outcome(snippet, expected):
    assert CourtListenerSource()._extract_outcome(snippet, "") == expected


@pytest.mark.parametrize("headline, expected", [
    ("Trump pleads not guilty to federal charges", None),
    ("Jury finds Smith guilty of fraud", "GUILTY"),
    ("Smith acquitted of all charges", "NOT_GUILTY"),
])
def test_reuters_legal_outcome(headline, expected):
    assert ReutersLegalSource()._extract_outcome(headline) == expected


def test_supreme_court_outcome():
    source = SupremeCourtSource()
    assert source._extract_outcome("Judgment reversed.", "Smith v. Jones") == "REVERSED"
    assert source._extract_outcome("Petition for certiorari denied.", "Smith v. Jones") == "CERT_DENIED"


class _JsonClient:
    def __init__(self, payload):
        self.payload = payload

    async def get(self, url, params=None):
        return httpx.Response(200, json=self.payload, request=httpx.Request("GET", url))


async def test_court_listener_skips_cases_that_do_not_name_the_party():
    source = CourtListenerSource()
    source._client = _JsonClient({"results": [
        {"caseName": "Doe v. Roe", "snippet": "Smith was convicted", "dateFiled": "2025-01-10"},
        {"caseName": "United States v. John A. Smith", "snippet": "Judgment affirmed.",
         "dateFiled": "2025-01-05", "absolute_url": "/opinion/1/"},
    ]})
    result = await source.check_case("john smith")
    assert result.case_name == "United States v. John A. Smith"
    assert result.outcome == "AFFIRMED"
    assert result.date.tzinfo is not None


async def test_court_listener_bad_json_returns_none():
    source = CourtListenerSource()
    source._client = _JsonClient(["not", "a", "dict"])
    assert await source.check_case("smith") is None


class _StubLegalSource(BaseLegalSource):
    def __init__(self, name, result=None, error=None):
        super().__init__()
        self.source_name = name
        self.result = result
        self.error = error

    async def start(self):
        if self.error:
            raise self.error

    async def stop(self):
        if self.error:
            raise self.error

    async def check_case(self, case_query):
        if self.error:
            raise self.error
        return self.result


def test_aggregator_respects_enabled_sources():
    aggregator = LegalAggregator(sources=["court_listener", "supreme_court"])
    aggregator.add_default_sources()
    assert [s.source_name for s in aggregator.sources] == ["court_listener", "supreme_court"]

    everything = LegalAggregator()
    everything.add_default_sources()
    assert {s.source_name for s in everything.sources} == {"court_listener", "supreme_court", "reuters_legal"}


async def test_aggregator_survives_failing_sources():
    good = LegalResult(case_name="Smith", court="SDNY", outcome="GUILTY", date=utc_now(),
                       source="court_listener", confidence=0.95)
    aggregator = LegalAggregator()
    aggregator.add_source(_StubLegalSource("court_listener", result=good))
    aggregator.add_source(_StubLegalSource("supreme_court", error=RuntimeError("boom")))

    await aggregator.start_all()
    consensus = await aggregator.check_consensus("smith")
    await aggregator.stop_all()

    assert consensus.outcome == "GUILTY"
    assert consensus.supporting_sources == 1


# LegalCertainty: parsing and routing

@pytest.fixture
def legal():
    return LegalCertaintyStrategy(LegalCertaintyConfig())


@pytest.mark.parametrize("question, event_type, case_type, expected, subject, option", [
    ("Will Donald Trump be found guilty?", "legal", "verdict", "guilty", "donald trump", ""),
    ("Will Harvey Weinstein be acquitted?", "legal", "verdict", "acquittal", "harvey weinstein", ""),
    ("Will the Supreme Court overturn Roe v. Wade by June 30?", "legal", "ruling", "reverse", "roe v. wade", ""),
    ("Will the tariff ruling be upheld?", "legal", "ruling", "affirm", "the tariff ruling", ""),
    ("Will Apple win the lawsuit against Epic?", "legal", "case_outcome", "win", "apple", ""),
    ("Will Oracle acquire TikTok in 2025?", "acquisition", "acquirer", "who", "oracle", "Oracle"),
    ("Will TikTok be acquired by Oracle before 2026?", "acquisition", "acquirer", "who", "tiktok", "Oracle"),
    ("Will Trump meet with Putin in 2025?", "meeting", "diplomatic", "yes_no", "trump", "Putin"),
    ("Will the US strike Iran by June 30?", "military", "strike", "target", "iran by june 30", "Iran"),
])
def test_parse_question(legal, question, event_type, case_type, expected, subject, option):
    match = legal._parse_legal_market(_market(question))
    assert (match.event_type, match.case_type, match.expected_outcome_type) == (event_type, case_type, expected)
    assert match.subject == subject
    assert match.option == option


def test_trailing_subject_is_not_cut_to_one_char(legal):
    match = legal._parse_legal_market(_market("Will the jury convict Sam Bankman-Fried in the fraud trial?"))
    assert match.subject == "sam bankman-fried"


@pytest.mark.parametrize("question, category, expected", [
    ("Will Donald Trump be found guilty?", MarketCategory.LEGAL, True),
    ("Will Oracle acquire TikTok?", MarketCategory.FINANCE, True),
    ("Will Stripe go public in 2025?", MarketCategory.FINANCE, True),
    ("Will Trump win the 2024 presidential election?", MarketCategory.POLITICS, False),
    ("Will AP call the race for Harris?", MarketCategory.POLITICS, False),
    ("Will Newsom face a recall election?", MarketCategory.POLITICS, False),
    ("Will Nvidia market cap be above $5T?", MarketCategory.FINANCE, False),
    ("Will industrial output rise in May?", MarketCategory.FINANCE, False),
    ("Will Donald Trump be found guilty?", MarketCategory.ELECTIONS, False),
    ("Will Coinbase acquire Deribit?", MarketCategory.CRYPTO, False),
])
def test_is_applicable(legal, question, category, expected):
    assert legal.is_applicable(_market(question, category)) is expected


# LegalCertainty: outcome mapping

@pytest.mark.parametrize("question, label, expected", [
    ("Will Smith be convicted?", "GUILTY", "YES"),
    ("Will Smith be convicted?", "NOT_GUILTY", "NO"),
    ("Will Smith be acquitted?", "GUILTY", "NO"),
    ("Will Smith be acquitted?", "NOT_GUILTY", "YES"),
    ("Will the Supreme Court overturn Roe v. Wade?", "REVERSED", "YES"),
    ("Will the Supreme Court overturn Roe v. Wade?", "AFFIRMED", "NO"),
    ("Will the tariff ruling be upheld?", "REVERSED", "NO"),
    ("Will the tariff ruling be upheld?", "REMANDED", None),
    ("How will the Supreme Court rule on tariffs?", "AFFIRMED", None),
    ("Will Apple win the lawsuit against Epic?", "SETTLED", "NO"),
    ("Will Apple settle the lawsuit with Epic?", "SETTLED", "YES"),
    ("Will Apple lose the case?", "WON", "NO"),
    ("Will Smith be convicted?", "RULING_ISSUED", None),
    ("Will Smith be convicted?", "CERT_DENIED", None),
    ("Will Oracle acquire TikTok?", "YES", "YES"),
    ("Will Oracle acquire TikTok?", "AFFIRMED", None),
])
def test_map_result_to_outcome(legal, question, label, expected):
    match = legal._parse_legal_market(_market(question, MarketCategory.LEGAL))
    assert legal._map_result_to_outcome(match, _consensus(label)) == expected


def test_unknown_label_at_high_confidence_does_not_trade(legal):
    match = legal._parse_legal_market(_market("Will Smith be sentenced to more than 10 years?"))
    assert legal._check_trigger(match, _consensus("SENTENCED", confidence=0.99)) is None


def test_official_source_has_to_agree_with_consensus(legal):
    match = legal._parse_legal_market(_market("Will Smith be convicted?"))
    result = NewsConsensus(
        outcome="GUILTY", confidence=0.96, supporting_sources=1, total_sources=2,
        sources=[{"name": "reuters_legal", "outcome": "GUILTY"}, {"name": "court_listener", "outcome": "NOT_GUILTY"}],
    )
    outcome, confidence, info = legal._check_trigger(match, result)
    assert outcome == "YES"
    assert "sources confirm" in info
    assert confidence == pytest.approx(0.96)


# LegalCertainty: data wiring

class _StubAggregator:
    def __init__(self, result):
        self.result = result
        self.queries = []

    async def check_consensus(self, query):
        self.queries.append(query)
        return self.result


class _StubWebSearch:
    def __init__(self, result):
        self.result = result
        self.questions = []

    async def search_definitive(self, question, min_confidence=0.7):
        self.questions.append(question)
        return self.result


async def test_legal_question_goes_to_court_sources(legal):
    legal._legal_aggregator = _StubAggregator(_consensus("NOT_GUILTY"))
    market = _market("Will Donald Trump be found guilty?", MarketCategory.LEGAL)

    signal = await legal.evaluate(StrategyContext(market=market))

    assert legal._legal_aggregator.queries == ["donald trump"]
    assert signal.token_id == market.no_token.token_id
    assert signal.confirmed_value is None
    assert signal.no_signals_for_related is False
    assert signal.outcome_is_final is True


async def test_sources_are_polled_once_per_interval(legal):
    legal._legal_aggregator = _StubAggregator(_consensus("GUILTY", confidence=0.5))
    market = _market("Will Donald Trump be found guilty?", MarketCategory.LEGAL)

    assert await legal.evaluate(StrategyContext(market=market)) is None
    assert await legal.evaluate(StrategyContext(market=market)) is None
    assert len(legal._legal_aggregator.queries) == 1


async def test_extra_data_overrides_sources(legal):
    legal._legal_aggregator = _StubAggregator(None)
    market = _market("Will Donald Trump be found guilty?", MarketCategory.LEGAL)

    signal = await legal.evaluate(StrategyContext(market=market, extra_data={"legal_result": _consensus("GUILTY")}))

    assert signal.token_id == market.yes_token.token_id
    assert legal._legal_aggregator.queries == []


async def test_acquisition_goes_to_web_search_and_names_the_option(legal):
    news = AggregatedNewsResult(
        outcome="YES", confidence=0.95, supporting_sources=3, total_sources=3,
        sources=[_news("reuters.com", "YES", title="Oracle closes TikTok deal")], consensus_reason="",
    )
    legal._web_search = _StubWebSearch(news)
    market = _market("Will Oracle acquire TikTok in 2025?", MarketCategory.FINANCE)
    other = _market("Will Microsoft acquire TikTok in 2025?", MarketCategory.FINANCE, market_id="m2")

    signal = await legal.evaluate(StrategyContext(market=market, related_markets=[market, other]))

    assert legal._web_search.questions == [market.question]
    assert signal.token_id == market.yes_token.token_id
    assert signal.confirmed_value == "Oracle"
    assert signal.related_markets == ["m2"]
    assert signal.no_signals_for_related is True
    assert signal.outcome_is_final is True


# EventDriven

@pytest.fixture
def events():
    return EventDrivenStrategy(EventDrivenConfig())


@pytest.mark.parametrize("question, expected", [
    ("Will Donald J. Trump win the election?", "Donald J. Trump"),
    ("Will the Democrats win the House?", "Democrats"),
    ("Will Trump's tariffs survive?", "Trump"),
    ("Who will win the 2028 election?", None),
])
def test_question_subject(question, expected):
    assert _question_subject(question) == expected


@pytest.mark.parametrize("text, question, expected", [
    ("BREAKING: Smith wins, declared winner", "Will Smith win?", "YES"),
    ("Trump wins Iowa caucus", "Will Donald Trump win the Iowa caucus?", "YES"),
    ("Trump defeated Biden in a landslide", "Will Trump win?", "YES"),
    ("Biden defeated by Trump", "Will Biden win?", "NO"),
    ("Trump wins. Biden lost the race", "Will Trump win?", "YES"),
    ("Measure rejected, bill failed in the Senate", "Will the bill pass?", "NO"),
    ("Polls open in Ohio", "Will Smith win?", None),
])
def test_determine_outcome_from_text(events, text, question, expected):
    assert events._determine_outcome_from_text(text, question) == expected


class _StubTwitter:
    def __init__(self, items):
        self.items = items

    async def search_news(self, keywords, category=None, max_results=10, hours_back=24):
        return self.items


def _tweet(text, username="ap"):
    tweet = SimpleNamespace(
        text=text, author_username=username, author_verified=True, tweet_id="1",
    )
    return SimpleNamespace(tweet=tweet, relevance_score=0.9)


async def test_fixed_date_market_still_checks_twitter(events):
    web_result = AggregatedNewsResult(
        outcome="YES", confidence=0.95, supporting_sources=1, total_sources=1,
        sources=[_news("reuters.com", "YES", title="Smith leads in early count")], consensus_reason="",
    )
    events._scrapers_initialized = True
    events._web_search = _StubWebSearch(web_result)
    events._twitter_news = _StubTwitter([_tweet("Smith wins the election, declared winner")])
    market = _market("Will Smith win the election?", MarketCategory.ELECTIONS, event_type=EventType.FIXED_DATE)

    sources = await events._fetch_news(market)

    assert [s.name for s in sources] == ["twitter/@ap"]
    assert sources[0].is_final is True


async def test_web_source_snippet_counts_for_resolution_keywords(events):
    web_result = AggregatedNewsResult(
        outcome="YES", confidence=0.95, supporting_sources=1, total_sources=1,
        sources=[_news("apnews.com", "YES", title="Ohio results", snippet="Smith declared winner")],
        consensus_reason="",
    )
    events._scrapers_initialized = True
    events._web_search = _StubWebSearch(web_result)
    market = _market("Will Smith win the election?", MarketCategory.ELECTIONS, event_type=EventType.FIXED_DATE)

    sources = await events._fetch_news(market)

    assert len(sources) == 1
    assert sources[0].is_authoritative and sources[0].is_final


async def test_no_signals_for_related_only_on_yes(events):
    market = _market("Will Smith win the election?", MarketCategory.ELECTIONS)
    other = _market("Will Jones win the election?", MarketCategory.ELECTIONS, market_id="m2")
    context = StrategyContext(market=market, related_markets=[other])

    events._scrapers_initialized = True
    events._web_search = _StubWebSearch(AggregatedNewsResult(
        outcome="YES", confidence=0.95, supporting_sources=1, total_sources=1,
        sources=[_news("apnews.com", "YES", title="Smith elected governor")], consensus_reason="",
    ))
    yes = await events.evaluate(context)
    assert yes.confirmed_value == "Smith"
    assert yes.no_signals_for_related is True
    assert yes.outcome_is_final is True

    events._triggered_markets.clear()
    events._last_check.clear()
    events._web_search = _StubWebSearch(AggregatedNewsResult(
        outcome="NO", confidence=0.95, supporting_sources=1, total_sources=1,
        sources=[_news("apnews.com", "NO", title="Smith concedes")], consensus_reason="",
    ))
    no = await events.evaluate(context)
    assert no.token_id == market.no_token.token_id
    assert no.confirmed_value is None
    assert no.no_signals_for_related is False
