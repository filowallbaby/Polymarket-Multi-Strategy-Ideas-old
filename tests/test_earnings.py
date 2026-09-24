"""Earnings sources (SEC EDGAR, Google News) and the earnings racing strategy. No network."""
from __future__ import annotations
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import httpx
import pytest

from config.settings import EarningsCalendarConfig
from connectors.data_sources import earnings as earnings_module
from connectors.data_sources.earnings import EarningsAggregator, GoogleNewsEarningsSource
from connectors.data_sources.sec_edgar import DEFAULT_USER_AGENT, SECEdgarSource
from factories import make_market
from models.domain import EarningsData, Market, OrderBook, utc_now
from strategies.base import StrategyContext
from strategies.earnings_calendar import EarningsCalendarStrategy


INDEX_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019324000081/"
    "0000320193-24-000081-index.htm"
)
EXHIBIT_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019324000081/"
    "a8-kex991q3202406292024.htm"
)


def company_feed(updated: str) -> str:
    return f"""<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>APPLE INC  (0000320193)</title>
  <entry>
    <category label="form type" scheme="https://www.sec.gov/" term="8-K"/>
    <link href="{INDEX_URL}" rel="alternate" type="text/html"/>
    <summary type="html"> &lt;b&gt;Filed:&lt;/b&gt; 2024-08-01 &lt;b&gt;AccNo:&lt;/b&gt; 0000320193-24-000081</summary>
    <title>8-K  - Current report</title>
    <updated>{updated}</updated>
  </entry>
  <entry>
    <category label="form type" scheme="https://www.sec.gov/" term="10-Q"/>
    <link href="https://www.sec.gov/Archives/edgar/data/320193/000032019324000080/0000320193-24-000080-index.htm" rel="alternate" type="text/html"/>
    <title>10-Q  - Quarterly report</title>
    <updated>2024-08-02T18:04:11-04:00</updated>
  </entry>
  <entry>
    <link href="https://www.sec.gov/Archives/edgar/data/320193/000032019324000070/0000320193-24-000070-index.htm" rel="alternate" type="text/html"/>
    <title>8-K  - Current report</title>
  </entry>
</feed>"""


GENERAL_FEED = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Latest Filings</title>
  <entry>
    <title>8-K - APPLE INC (0000320193) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/320193/000032019324000081/0000320193-24-000081-index.htm"/>
    <summary type="html"> &lt;b&gt;Filed:&lt;/b&gt; 2024-08-01</summary>
    <updated>2024-08-01T16:30:42-04:00</updated>
  </entry>
  <entry>
    <title>8-K - SMALL CO (0001234567) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1234567/000123456724000001/0001234567-24-000001-index.htm"/>
    <updated>2024-08-01T09:00:00Z</updated>
  </entry>
  <entry>
    <title>4 - SOMEONE (0000999999) (Reporting)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/999999/000099999924000001/0000999999-24-000001-index.htm"/>
    <updated>2024-08-01T09:00:00Z</updated>
  </entry>
</feed>"""

INDEX_PAGE = """<html><body><table class="tableFile">
<tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/320193/000032019324000081/aapl-20240801.htm">aapl-20240801.htm</a></td></tr>
<tr><td>2</td><td>EX-99.1</td><td><a href="/Archives/edgar/data/320193/000032019324000081/a8-kex991q3202406292024.htm">a8-kex991q3202406292024.htm</a></td></tr>
</table></body></html>"""

PRESS_RELEASE = """<html><body>
<p>Apple reports third quarter results</p>
<p>CUPERTINO, CALIFORNIA - Apple today announced financial results for its fiscal
2024 third quarter ended June 29, 2024. The Company posted quarterly revenue of
<b>$85.8 billion</b>, up 5 percent year over year, and quarterly diluted earnings
per share of $1.40, up 11 percent year over year. Results exceeded expectations.</p>
</body></html>"""


@pytest.fixture
def sec(monkeypatch) -> SECEdgarSource:
    monkeypatch.setenv("SEC_USER_AGENT", "Test Runner test@example.org")
    return SECEdgarSource()


def mock_client(routes: dict[str, str], seen: list[str]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        for prefix, body in routes.items():
            if url.startswith(prefix):
                return httpx.Response(200, text=body)
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# SEC EDGAR: feeds

def test_company_feed_keeps_8k_entries_with_their_date(sec):
    filings = sec._parse_rss_feed(company_feed("2024-08-01T16:30:42-04:00"), "AAPL")

    assert [f.accession_number for f in filings] == ["0000320193-24-000081", "0000320193-24-000070"]
    first = filings[0]
    assert first.ticker == "AAPL"
    assert first.cik == "0000320193"
    assert first.primary_document_url == INDEX_URL
    assert first.filing_date == datetime(2024, 8, 1, 20, 30, 42, tzinfo=timezone.utc)
    assert first.filing_date.utcoffset() == timedelta(0)


def test_company_feed_entry_without_date_falls_back_to_now(sec):
    filings = sec._parse_rss_feed(company_feed("2024-08-01T16:30:42-04:00"), "AAPL")
    assert abs(utc_now() - filings[1].filing_date) < timedelta(seconds=5)


def test_general_feed_maps_cik_to_ticker_and_parses_date(sec):
    filings = sec._parse_general_rss(GENERAL_FEED)

    assert len(filings) == 2
    apple, small = filings
    assert apple.ticker == "AAPL"
    assert apple.cik == "0000320193"
    assert apple.accession_number == "0000320193-24-000081"
    assert apple.filing_date == datetime(2024, 8, 1, 20, 30, 42, tzinfo=timezone.utc)
    assert small.ticker == ""
    assert small.cik == "0001234567"
    assert small.filing_date == datetime(2024, 8, 1, 9, 0, tzinfo=timezone.utc)


def test_bad_feed_gives_no_filings(sec):
    assert sec._parse_rss_feed("<not xml", "AAPL") == []
    assert sec._parse_general_rss("<not xml") == []


# SEC EDGAR: text extraction

@pytest.mark.parametrize("text, expected", [
    ("quarterly diluted earnings per share of $1.40, up 11 percent", Decimal("1.40")),
    ("Diluted earnings per share was $2.95 and increased 10%.", Decimal("2.95")),
    ("Adjusted EPS: $0.68 for the quarter", Decimal("0.68")),
    ("GAAP diluted EPS of $1.40.", Decimal("1.40")),
    ("Net earnings of $1.2 billion, or $0.45 per diluted share", Decimal("0.45")),
    ("Net loss of $0.12 per share compared with income a year ago", Decimal("-0.12")),
    ("Earnings 2024 highlights: dividend of 25 cents declared", None),
])
def test_extract_eps(sec, text, expected):
    assert sec._extract_eps(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("posted quarterly revenue of $85.8 billion, up 5 percent", Decimal("85800000000")),
    ("Revenue was $64.7 billion and increased 15%", Decimal("64700000000")),
    ("net sales of $512 million", Decimal("512000000")),
    ("The company brought in $3.2B in revenue", Decimal("3200000000")),
    ("revenue of $5 more than last year", None),
])
def test_extract_revenue(sec, text, expected):
    assert sec._extract_revenue(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Quarterly results exceeded expectations on strong demand", "beat"),
    ("Earnings fell short of analyst forecasts", "miss"),
    ("Revenue came in line with guidance", "inline"),
    ("The board declared a quarterly dividend", None),
])
def test_extract_beat_miss(sec, text, expected):
    assert sec._extract_beat_miss(text) == expected


# SEC EDGAR: source

def test_user_agent_from_env(monkeypatch, caplog):
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.org")
    with caplog.at_level(logging.WARNING):
        source = SECEdgarSource()
    assert source._user_agent == "Jane Doe jane@example.org"
    assert "SEC_USER_AGENT" not in caplog.text


async def test_user_agent_fallback_warns_once(monkeypatch, caplog):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with caplog.at_level(logging.WARNING):
        source = SECEdgarSource()
        client = await source._get_client()
        await source.close()
        await source._get_client()
        await source.close()

    assert client.headers["User-Agent"] == DEFAULT_USER_AGENT
    assert caplog.text.count("SEC_USER_AGENT") == 1


async def test_new_filing_gives_result_from_exhibit(sec):
    updated = (utc_now() - timedelta(hours=1)).isoformat()
    seen: list[str] = []
    sec._client = mock_client({
        "https://www.sec.gov/cgi-bin/browse-edgar": company_feed(updated),
        INDEX_URL: INDEX_PAGE,
        EXHIBIT_URL: PRESS_RELEASE,
    }, seen)
    sec.set_consensus("AAPL", Decimal("1.35"))

    result = await sec.get_earnings_result("aapl")

    assert EXHIBIT_URL in seen
    assert result is not None
    assert result.symbol == "AAPL"
    assert result.eps_actual == Decimal("1.40")
    assert result.eps_expected == Decimal("1.35")
    assert result.revenue_actual == Decimal("85800000000")
    assert result.beat_miss == "beat"
    assert result.surprise_pct is not None and result.surprise_pct > 0
    assert result.source == "sec_edgar:0000320193-24-000081"
    assert result.has_result
    await sec.close()


async def test_old_filing_is_not_downloaded(sec):
    seen: list[str] = []
    sec._client = mock_client({
        "https://www.sec.gov/cgi-bin/browse-edgar": company_feed("2024-08-01T16:30:42-04:00"),
        INDEX_URL: INDEX_PAGE,
        EXHIBIT_URL: PRESS_RELEASE,
    }, seen)

    # The dated entry is months old; the undated one falls back to now but 404s
    assert await sec.get_earnings_result("AAPL") is None
    assert INDEX_URL not in seen
    await sec.close()


# Google News

@pytest.fixture
def news() -> GoogleNewsEarningsSource:
    return GoogleNewsEarningsSource()


def test_headline_vote_majority_wins(news):
    outcome, confidence = news._analyze_headlines([
        "Apple (AAPL) beats Q3 earnings expectations",
        "AAPL tops estimates on iPhone strength",
        "AAPL misses on services revenue",
    ], "AAPL")
    assert outcome == "beat"
    assert confidence == pytest.approx(2 / 3 + 0.1)


def test_headline_vote_tie_and_ambiguous(news):
    assert news._analyze_headlines([
        "AAPL beats on EPS",
        "AAPL misses estimates",
    ], "AAPL") == (None, 0.0)
    # Matches both sides, so it doesn't count
    assert news._analyze_headlines(["AAPL beats on EPS but misses on revenue"], "AAPL") == (None, 0.0)


def test_headline_vote_needs_ticker_as_a_word(news):
    assert news._analyze_headlines(["Market beats expectations again"], "MA") == (None, 0.0)
    outcome, _ = news._analyze_headlines(["MA misses revenue estimates"], "MA")
    assert outcome == "miss"


def test_headline_verdict_goes_in_beat_miss(news):
    data = news._create_earnings_data("AAPL", "miss")
    assert data.beat_miss == "miss"
    assert data.surprise_pct is None
    assert data.eps_actual is None
    assert data.has_result


async def test_search_parses_headlines_from_recent_news(news):
    html = """
    <h3 class="n0jPhd">Apple (AAPL) beats Q3 expectations as iPhone sales jump</h3>
    <div role="heading" aria-level="3">AAPL misses revenue estimates for the quarter</div>
    <h3 class="x">short</h3>
    """
    params = {}

    def handler(request: httpx.Request) -> httpx.Response:
        params.update(request.url.params)
        return httpx.Response(200, text=html)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headlines = await news._search_google_news(client, "AAPL earnings")

    assert headlines == [
        "Apple (AAPL) beats Q3 expectations as iPhone sales jump",
        "AAPL misses revenue estimates for the quarter",
    ]
    assert params["tbm"] == "nws"
    assert params["tbs"] == "qdr:h"


async def test_google_news_result_and_recent_news(news, monkeypatch):
    async def fake_search(client, query):
        return ["AAPL beats expectations", "AAPL tops Wall Street estimates"]

    async def no_sleep(_):
        return None

    monkeypatch.setattr(news, "_search_google_news", fake_search)
    monkeypatch.setattr(earnings_module.asyncio, "sleep", no_sleep)

    result = await news.get_earnings_result("AAPL")
    assert result is not None
    assert result.beat_miss == "beat"
    assert result.surprise_pct is None
    assert await news.check_recent_news("AAPL") == "beat"
    await news.close()


# Aggregator

class StubSource:
    def __init__(self, name: str, result: Optional[EarningsData]):
        self.source_name = name
        self.result = result
        self.calls: list[str] = []

    async def get_earnings_result(self, symbol: str) -> Optional[EarningsData]:
        self.calls.append(symbol)
        return self.result

    async def get_earnings_calendar(self, days_ahead: int = 7) -> list[EarningsData]:
        return []

    async def start_monitoring(self, tickers: list[str]) -> None:
        self.calls.append(f"monitor:{','.join(tickers)}")

    async def close(self) -> None:
        pass


def result(source: str, report_date: Optional[datetime] = None, **kwargs) -> EarningsData:
    return EarningsData(
        symbol="AAPL",
        company_name="Apple",
        report_date=report_date or utc_now(),
        source=source,
        **kwargs,
    )


async def test_aggregator_accepts_verdict_without_eps():
    aggregator = EarningsAggregator()
    aggregator.add_source(StubSource("empty", result("empty")))
    aggregator.add_source(StubSource("google_news", result("google_news", beat_miss="beat")))

    found = await aggregator.get_earnings_result("AAPL")
    assert found is not None and found.source == "google_news"
    assert await aggregator.check_earnings_announced("AAPL")


# Strategy

def market(question: str, yes: str = "0.55", book: Optional[OrderBook] = None) -> Market:
    no = str(Decimal("1") - Decimal(yes))
    return make_market(question, yes_price=yes, no_price=no, order_book=book)


def make_strategy(**config) -> EarningsCalendarStrategy:
    return EarningsCalendarStrategy(EarningsCalendarConfig(**config))


@pytest.mark.parametrize("question, ticker", [
    ("Will AAPL beat quarterly earnings?", "AAPL"),
    ("Will Apple beat quarterly earnings?", "AAPL"),
    ("Will NVDA's Q3 earnings beat estimates?", "NVDA"),
    ("Will the EPS of Tesla beat estimates?", "TSLA"),
    ("Did AMD beat expectations?", "AMD"),
    ("Will Visa beat earnings?", "V"),
    ("Will artificial intelligence revenue top $1B?", None),
    ("Will U.S. GDP growth beat expectations?", None),
])
def test_extract_ticker(question, ticker):
    assert make_strategy()._extract_ticker(question) == ticker


@pytest.mark.parametrize("question, applicable", [
    ("Will Apple beat quarterly earnings?", True),
    ("Will Intel report EPS above $0.10?", True),
    ("Will NVIDIA's revenue exceed $30 billion?", True),
    ("Will Tim Cook say 'AI' during Apple's earnings call?", False),
    ("Will Tesla stock close above $250 after earnings?", False),
    ("Will the jobs report beat expectations?", False),
    ("Will Apple release a foldable iPhone in 2025?", False),
])
def test_is_applicable(question, applicable):
    assert make_strategy().is_applicable(market(question)) is applicable


def test_parse_threshold_only_from_a_bar():
    strategy = make_strategy()

    eps = strategy._parse_market_question(market("Will Tesla report EPS above $0.50 in Q3 2025?"))
    assert (eps.ticker, eps.expected_outcome, eps.threshold_type, eps.threshold_value) == (
        "TSLA", "above", "eps", Decimal("0.50"))

    beat = strategy._parse_market_question(market("Will Apple Inc. beat Q3 2025 earnings estimates?"))
    assert beat.threshold_value is None
    assert beat.expected_outcome == "beat"

    revenue = strategy._parse_market_question(market("Will Apple's revenue exceed $90B?"))
    assert revenue.threshold_type == "revenue"
    assert revenue.threshold_value == Decimal("90000000000")

    surprise = strategy._parse_market_question(market("Will MSFT beat EPS estimates by more than 5%?"))
    assert surprise.threshold_type == "surprise_pct"
    assert surprise.threshold_value == Decimal("5")


def outcome(question: str, **kwargs) -> Optional[str]:
    strategy = make_strategy()
    match = strategy._parse_market_question(market(question))
    return strategy._determine_outcome(match, result("test", **kwargs))


def test_outcome_from_eps_vs_consensus():
    q = "Will Apple beat quarterly earnings?"
    assert outcome(q, eps_actual=Decimal("1.40"), eps_expected=Decimal("1.35")) == "YES"
    assert outcome(q, eps_actual=Decimal("1.30"), eps_expected=Decimal("1.35")) == "NO"
    assert outcome(q, eps_actual=Decimal("1.35"), eps_expected=Decimal("1.35")) == "NO"
    assert outcome("Will Apple miss quarterly earnings?",
                   eps_actual=Decimal("1.30"), eps_expected=Decimal("1.35")) == "YES"


def test_outcome_numbers_win_over_wording():
    assert outcome("Will Apple beat quarterly earnings?", eps_actual=Decimal("1.30"),
                   eps_expected=Decimal("1.35"), beat_miss="beat") == "NO"


def test_outcome_from_beat_miss_without_numbers():
    q = "Will Apple beat quarterly earnings?"
    assert outcome(q, beat_miss="beat") == "YES"
    assert outcome(q, beat_miss="miss") == "NO"
    assert outcome(q, beat_miss="inline") == "NO"
    assert outcome("Will Apple miss quarterly earnings?", beat_miss="miss") == "YES"
    # EPS alone doesn't say whether it beat
    assert outcome(q, eps_actual=Decimal("1.40")) is None


def test_outcome_respects_the_market_threshold():
    q = "Will Tesla report EPS above $0.50?"
    assert outcome(q, eps_actual=Decimal("0.55")) == "YES"
    assert outcome(q, eps_actual=Decimal("0.45"), beat_miss="beat") == "NO"
    assert outcome(q, beat_miss="beat") is None
    assert outcome(q, eps_actual=Decimal("0.50")) is None
    assert outcome("Will Tesla report EPS below $0.50?", eps_actual=Decimal("0.45")) == "YES"


def test_outcome_revenue_and_surprise():
    assert outcome("Will Apple's revenue exceed $90B?", revenue_actual=Decimal("91000000000")) == "YES"
    assert outcome("Will Apple's revenue exceed $90B?", revenue_actual=Decimal("89000000000")) == "NO"
    assert outcome("Will Apple beat revenue estimates?", beat_miss="beat") is None

    q = "Will MSFT beat EPS estimates by more than 5%?"
    assert outcome(q, surprise_pct=Decimal("7")) == "YES"
    assert outcome(q, surprise_pct=Decimal("3")) == "NO"
    assert outcome(q, beat_miss="beat") is None


def book(bid: str, ask: str) -> OrderBook:
    return OrderBook(bids=[(Decimal(bid), Decimal("100"))], asks=[(Decimal(ask), Decimal("100"))])


def test_entry_price_market_crosses_the_spread():
    strategy = make_strategy(entry_type="MARKET")
    m = market("Will Apple beat quarterly earnings?", yes="0.55", book=book("0.40", "0.62"))

    assert strategy._entry_price(m, "YES") == Decimal("0.62")
    # NO ask is 1 - YES bid
    assert strategy._entry_price(m, "NO") == Decimal("0.60")


def test_entry_price_market_without_book():
    strategy = make_strategy(entry_type="market")
    assert strategy._entry_price(market("q", yes="0.55"), "YES") == Decimal("0.56")
    assert strategy._entry_price(market("q", yes="0.99"), "YES") == Decimal("0.99")


def test_entry_price_limit_uses_token_price():
    strategy = make_strategy(entry_type="LIMIT")
    m = market("Will Apple beat quarterly earnings?", yes="0.55", book=book("0.40", "0.62"))
    assert strategy._entry_price(m, "YES") == Decimal("0.55")
    assert strategy._entry_price(m, "NO") == Decimal("0.45")


def with_sources(strategy, sec=None, news=None, yahoo=None):
    strategy._sec_source = sec
    strategy._google_news_source = news
    strategy._yahoo_source = yahoo
    strategy._sources_initialized = True
    return strategy


async def test_evaluate_asks_next_source_when_first_cant_settle():
    sec = StubSource("sec_edgar", result("sec_edgar:0001", eps_actual=Decimal("1.40")))
    news = StubSource("google_news", result("google_news", beat_miss="beat"))
    strategy = with_sources(make_strategy(), sec=sec, news=news)
    m = market("Will Apple beat quarterly earnings?", book=book("0.50", "0.58"))

    signal = await strategy.evaluate(StrategyContext(market=m))

    assert signal is not None
    assert signal.token_id == "m1-yes"
    assert signal.target_price == Decimal("0.58")
    assert signal.data_sources == ["google_news"]
    assert sec.calls == ["monitor:AAPL", "AAPL"]
    assert await strategy.evaluate(StrategyContext(market=m)) is None


async def test_evaluate_skips_disabled_sources():
    sec = StubSource("sec_edgar", result("sec_edgar:0001", beat_miss="miss"))
    news = StubSource("google_news", result("google_news", beat_miss="beat"))
    yahoo = StubSource("yahoo_finance", result("yahoo_finance", eps_actual=Decimal("1.40"),
                                               eps_expected=Decimal("1.35")))
    strategy = with_sources(
        make_strategy(use_sec_edgar=False, use_google_news=False, use_yahoo_finance=True),
        sec=sec, news=news, yahoo=yahoo,
    )

    signal = await strategy.evaluate(StrategyContext(market=market("Will Apple beat quarterly earnings?")))

    assert signal is not None
    assert signal.data_sources == ["yahoo_finance"]
    assert sec.calls == [] and news.calls == []


async def test_evaluate_without_enabled_sources_does_nothing():
    news = StubSource("google_news", result("google_news", beat_miss="beat"))
    strategy = with_sources(make_strategy(use_sec_edgar=False, use_google_news=False), news=news)

    assert await strategy.evaluate(StrategyContext(market=market("Will Apple beat quarterly earnings?"))) is None
    assert news.calls == []


async def test_evaluate_ignores_old_results():
    old = utc_now() - timedelta(days=90)
    news = StubSource("google_news", result("google_news", report_date=old, beat_miss="beat"))
    strategy = with_sources(make_strategy(use_sec_edgar=False), news=news)
    strategy.update_earnings("AAPL", result("injected", report_date=old, beat_miss="beat"))

    assert await strategy.evaluate(StrategyContext(market=market("Will Apple beat quarterly earnings?"))) is None
    assert news.calls == ["AAPL"]


def test_company_tickers_json():
    from connectors.data_sources.sec_edgar import parse_company_tickers
    data = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 789019, "ticker": "msft", "title": "MICROSOFT CORP"},
        "2": {"ticker": "BROKEN"},
    }
    assert parse_company_tickers(data) == {"AAPL": "0000320193", "MSFT": "0000789019"}
