from datetime import datetime, timedelta, timezone

import pytest
from bs4 import BeautifulSoup

from connectors.data_sources import twitter
from connectors.data_sources.twitter import NitterClient, TweetMatcher, TwitterNewsSource
from models.domain import Tweet, TweetCountResult, TweetMarketMatch

UTC = timezone.utc
NOW = datetime(2025, 12, 20, 12, 0, tzinfo=UTC)


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz else NOW.replace(tzinfo=None)


@pytest.fixture
def frozen_now(monkeypatch):
    monkeypatch.setattr(twitter, "datetime", FrozenDatetime)
    return NOW


def date_title(when: datetime) -> str:
    hour = when.strftime("%I").lstrip("0")
    return f"{when:%b} {when.day}, {when.year} \u00b7 {hour}:{when:%M} {when:%p} UTC"


def tweet_item(tweet_id, when, text="hello", pinned=False, retweet=False, title=None):
    if title is None:
        title = date_title(when)
    pinned_html = (
        '<div class="pinned"><span><span class="icon-pin"></span>Pinned Tweet</span></div>'
        if pinned else ""
    )
    retweet_html = (
        '<div class="retweet-header"><span><div class="icon-container">'
        '<span class="icon-retweet"></span></div> Elon Musk retweeted</span></div>'
        if retweet else ""
    )
    return f"""
<div class="timeline-item" data-username="elonmusk">
  <a class="tweet-link" href="/elonmusk/status/{tweet_id}#m"></a>
  <div class="tweet-body"><div>
    {pinned_html}{retweet_html}
    <div class="tweet-header"><div class="tweet-name-row">
      <div class="fullname-and-username">
        <a class="fullname" href="/elonmusk" title="Elon Musk">Elon Musk<div class="verified-icon blue"></div></a>
        <a class="username" href="/elonmusk" title="@elonmusk">@elonmusk</a>
      </div>
      <span class="tweet-date"><a href="/elonmusk/status/{tweet_id}#m" title="{title}">1h</a></span>
    </div></div>
    <div class="tweet-content media-body" dir="auto">{text}</div>
    <div class="tweet-stats">
      <span class="tweet-stat"><div class="icon-container"><span class="icon-comment"></span> 1,024</div></span>
      <span class="tweet-stat"><div class="icon-container"><span class="icon-retweet"></span> 56</div></span>
      <span class="tweet-stat"><div class="icon-container"><span class="icon-heart"></span> 12,345</div></span>
    </div>
  </div></div>
</div>"""


def timeline_page(*items, cursor=None, end=False, newest_link=False):
    parts = ['<html><body><div class="timeline">']
    if newest_link:
        parts.append('<div class="timeline-item show-more"><a href="/elonmusk">Load newest</a></div>')
    parts.extend(items)
    if end:
        parts.append('<div class="timeline-footer"><h2 class="timeline-end">No more items</h2></div>')
    if cursor:
        parts.append(f'<div class="show-more"><a href="?cursor={cursor}">Load more</a></div>')
    parts.append("</div></body></html>")
    return "".join(parts)


def stub_client(pages):
    """NitterClient whose fetches are served from `pages` (path -> html, None = failure)."""
    client = NitterClient(instances=["nitter.test"])
    fetched = []

    async def fake_fetch(path):
        fetched.append(path)
        return pages.get(path)

    client._fetch_with_retry = fake_fetch
    return client, fetched


# Tweet HTML parsing

def test_parse_tweet_keeps_time_of_day():
    posted = datetime(2024, 12, 9, 15, 45, tzinfo=UTC)
    elem = BeautifulSoup(tweet_item("1866", posted, text="Mars soon"), "html.parser").select_one(".timeline-item")

    tweet = NitterClient()._parse_tweet_from_element(elem, "elonmusk")

    assert tweet.tweet_id == "1866"
    assert tweet.text == "Mars soon"
    assert tweet.author_name == "Elon Musk"
    assert tweet.author_verified
    assert tweet.created_at == posted
    assert (tweet.replies, tweet.retweets, tweet.likes) == (1024, 56, 12345)


def test_parse_tweet_morning_time():
    posted = datetime(2024, 3, 2, 9, 5, tzinfo=UTC)
    elem = BeautifulSoup(tweet_item("7", posted), "html.parser").select_one(".timeline-item")
    assert NitterClient()._parse_tweet_from_element(elem, "elonmusk").created_at == posted


def test_parse_tweet_date_only_title_falls_back_to_midnight():
    elem = BeautifulSoup(
        tweet_item("2", NOW, title="Dec 9, 2024"), "html.parser"
    ).select_one(".timeline-item")
    tweet = NitterClient()._parse_tweet_from_element(elem, "elonmusk")
    assert tweet.created_at == datetime(2024, 12, 9, tzinfo=UTC)


def test_parse_tweet_date_bad_time_part_falls_back_to_date():
    parsed = NitterClient._parse_tweet_date("Dec 9, 2024 \u00b7 sometime")
    assert parsed == datetime(2024, 12, 9, tzinfo=UTC)
    assert NitterClient._parse_tweet_date("yesterday") is None


# Timeline pagination

async def test_timeline_walks_pages_until_older_than_since():
    since = datetime(2025, 12, 10, tzinfo=UTC)
    pages = {
        "/elonmusk": timeline_page(
            # Old pinned tweet and a retweet of an old tweet must not stop the walk
            tweet_item("1", datetime(2025, 11, 1, tzinfo=UTC), pinned=True),
            tweet_item("2", datetime(2025, 12, 12, 18, 30, tzinfo=UTC)),
            tweet_item("3", datetime(2025, 11, 20, tzinfo=UTC), retweet=True),
            tweet_item("4", datetime(2025, 12, 12, 9, 0, tzinfo=UTC)),
            cursor="abc",
        ),
        "/elonmusk?cursor=abc": timeline_page(
            tweet_item("5", datetime(2025, 12, 11, 23, 0, tzinfo=UTC)),
            tweet_item("6", datetime(2025, 12, 9, 22, 0, tzinfo=UTC)),
            tweet_item("7", datetime(2025, 12, 11, 1, 0, tzinfo=UTC)),
            cursor="def",
            newest_link=True,
        ),
    }
    client, fetched = stub_client(pages)

    result = await client.get_user_tweets("elonmusk", since=since)

    assert [t.tweet_id for t in result.tweets] == ["2", "4", "5"]
    assert result.count == 3
    assert result.complete
    assert fetched == ["/elonmusk", "/elonmusk?cursor=abc"]


async def test_timeline_page_cap_marks_count_incomplete():
    since = datetime(2025, 12, 1, tzinfo=UTC)
    pages = {
        "/elonmusk": timeline_page(tweet_item("1", datetime(2025, 12, 5, tzinfo=UTC)), cursor="a"),
        "/elonmusk?cursor=a": timeline_page(tweet_item("2", datetime(2025, 12, 4, tzinfo=UTC)), cursor="b"),
        "/elonmusk?cursor=b": timeline_page(tweet_item("3", datetime(2025, 12, 3, tzinfo=UTC)), cursor="c"),
    }
    client, fetched = stub_client(pages)

    result = await client.get_user_tweets("elonmusk", since=since, max_pages=2)

    assert result.count == 2
    assert not result.complete
    assert len(fetched) == 2


async def test_timeline_fetch_failure_is_incomplete_not_zero():
    client, _ = stub_client({})
    result = await client.get_user_tweets("elonmusk", since=datetime(2025, 12, 1, tzinfo=UTC))
    assert result.count == 0
    assert not result.complete


async def test_timeline_failure_on_later_page_keeps_partial_count():
    pages = {
        "/elonmusk": timeline_page(tweet_item("1", datetime(2025, 12, 5, tzinfo=UTC)), cursor="a"),
    }
    client, _ = stub_client(pages)
    result = await client.get_user_tweets("elonmusk", since=datetime(2025, 12, 1, tzinfo=UTC))
    assert result.count == 1
    assert not result.complete


async def test_timeline_end_is_complete():
    pages = {
        "/elonmusk": timeline_page(tweet_item("1", datetime(2025, 12, 5, tzinfo=UTC)), cursor="a"),
        "/elonmusk?cursor=a": timeline_page(end=True),
    }
    client, _ = stub_client(pages)
    result = await client.get_user_tweets("elonmusk", since=datetime(2025, 12, 1, tzinfo=UTC))
    assert result.count == 1
    assert result.complete


async def test_timeline_skips_tweets_after_until_and_duplicates():
    since = datetime(2025, 12, 1, tzinfo=UTC)
    until = datetime(2025, 12, 7, 23, 59, 59, tzinfo=UTC)
    pages = {
        "/elonmusk": timeline_page(
            tweet_item("9", datetime(2025, 12, 9, tzinfo=UTC)),
            tweet_item("5", datetime(2025, 12, 5, tzinfo=UTC)),
            cursor="a",
        ),
        "/elonmusk?cursor=a": timeline_page(
            tweet_item("5", datetime(2025, 12, 5, tzinfo=UTC)),
            tweet_item("4", datetime(2025, 12, 4, tzinfo=UTC)),
            tweet_item("0", datetime(2025, 11, 30, tzinfo=UTC)),
        ),
    }
    client, _ = stub_client(pages)
    result = await client.get_user_tweets("elonmusk", since=since, until=until)
    assert [t.tweet_id for t in result.tweets] == ["5", "4"]
    assert result.complete


async def test_timeline_repeated_cursor_stops():
    pages = {
        "/elonmusk": timeline_page(tweet_item("1", datetime(2025, 12, 5, tzinfo=UTC)), cursor="a"),
        "/elonmusk?cursor=a": timeline_page(tweet_item("2", datetime(2025, 12, 4, tzinfo=UTC)), cursor="a"),
    }
    client, fetched = stub_client(pages)
    result = await client.get_user_tweets("elonmusk", since=datetime(2025, 12, 1, tzinfo=UTC))
    assert result.count == 2
    assert not result.complete
    assert len(fetched) == 2


def test_next_page_path_handles_absolute_links():
    soup = BeautifulSoup(
        '<div class="show-more"><a href="https://nitter.test/elonmusk?cursor=x%3D">Load more</a></div>',
        "html.parser",
    )
    assert NitterClient._next_page_path(soup, "elonmusk") == "/elonmusk?cursor=x%3D"


# Market question date ranges. Windows run noon ET to noon ET, which is
# 17:00 UTC in winter.

def noon_et(year, month, day):
    return datetime(year, month, day, 17, tzinfo=UTC)


def test_date_range_from_to(frozen_now):
    start, end = TweetMatcher()._parse_date_range(
        "Will Elon Musk post 240-259 tweets from December 9 to December 16?"
    )
    assert (start, end) == (noon_et(2025, 12, 9), noon_et(2025, 12, 16))


def test_date_range_year_on_one_side(frozen_now):
    start, end = TweetMatcher()._parse_date_range(
        "Will Elon Musk post 240-259 tweets from December 9 to December 16, 2024?"
    )
    assert (start, end) == (noon_et(2024, 12, 9), noon_et(2024, 12, 16))


def test_date_range_short_month_skips_count_range(frozen_now):
    # "post 240-259" matches the range pattern first and must be skipped
    start, end = TweetMatcher()._parse_date_range("Will Elon post 240-259 tweets Dec 9-16?")
    assert (start, end) == (noon_et(2025, 12, 9), noon_et(2025, 12, 16))


def test_date_range_repeated_month(frozen_now):
    start, end = TweetMatcher()._parse_date_range(
        "Elon Musk # of tweets November 28 - December 5: 240-259"
    )
    assert (start, end) == (noon_et(2025, 11, 28), noon_et(2025, 12, 5))


def test_date_range_across_new_year(frozen_now):
    start, end = TweetMatcher()._parse_date_range("Elon Musk tweets Dec 30 - Jan 5: 240-259")
    assert (start, end) == (noon_et(2025, 12, 30), noon_et(2026, 1, 5))


def test_date_range_summer_time(frozen_now):
    start, _ = TweetMatcher()._parse_date_range("Elon Musk tweets July 1 - July 8: 240-259")
    assert start == datetime(2025, 7, 1, 16, tzinfo=UTC)


def test_date_range_week_of(frozen_now):
    start, end = TweetMatcher()._parse_date_range("Elon tweets the week of December 1: 100-119")
    assert (start, end) == (noon_et(2025, 12, 1), noon_et(2025, 12, 8))


def test_date_range_missing(frozen_now):
    assert TweetMatcher()._parse_date_range("Will Elon post 240-259 tweets?") == (None, None)


def test_tweet_market_without_dates_is_rejected(frozen_now):
    assert TweetMatcher().parse_tweet_market("Will Elon Musk post 240-259 tweets?") is None


def test_tweet_market_parse(frozen_now):
    match = TweetMatcher().parse_tweet_market(
        "Will Elon Musk post 240-259 tweets from December 9 to December 16?"
    )
    assert match.username == "elonmusk"
    assert (match.count_min, match.count_max) == (240, 259)
    assert match.end_date == noon_et(2025, 12, 16)


def test_how_many_question_and_zero_bucket(frozen_now):
    match = TweetMatcher().parse_tweet_market(
        "How many tweets will Elon Musk post from December 9 to December 16: 0-19"
    )
    assert match.username == "elonmusk"
    assert (match.count_min, match.count_max) == (0, 19)


# evaluate_result

def window_match(count_min, count_max, ended=True):
    end = NOW - timedelta(hours=1) if ended else NOW + timedelta(days=2)
    return TweetMarketMatch(
        username="elonmusk",
        display_name="Elon Musk",
        count_min=count_min,
        count_max=count_max,
        start_date=end - timedelta(days=7),
        end_date=end,
    )


def count_result(count, complete=True):
    return TweetCountResult(
        username="elonmusk",
        count=count,
        start_date=NOW - timedelta(days=8),
        end_date=NOW,
        complete=complete,
    )


def test_evaluate_zero_width_range(frozen_now):
    outcome, confidence, reason = TweetMatcher().evaluate_result(window_match(250, 250), count_result(250))
    assert outcome == "YES"
    assert confidence == pytest.approx(0.95)
    assert "count=250" in reason


def test_evaluate_in_range_after_window(frozen_now):
    outcome, confidence, _ = TweetMatcher().evaluate_result(window_match(240, 259), count_result(259))
    assert outcome == "YES"
    assert 0.85 < confidence < 0.95


def test_evaluate_incomplete_count_above_max_is_no(frozen_now):
    outcome, confidence, _ = TweetMatcher().evaluate_result(
        window_match(240, 259), count_result(300, complete=False)
    )
    assert outcome == "NO"
    assert confidence >= 0.9


def test_evaluate_incomplete_count_in_range_is_uncertain(frozen_now):
    outcome, _, reason = TweetMatcher().evaluate_result(
        window_match(240, 259), count_result(250, complete=False)
    )
    assert outcome == "UNCERTAIN"
    assert "lower bound" in reason


def test_evaluate_incomplete_count_below_min_is_uncertain(frozen_now):
    outcome, _, _ = TweetMatcher().evaluate_result(
        window_match(240, 259), count_result(100, complete=False)
    )
    assert outcome == "UNCERTAIN"


def test_evaluate_open_window_can_only_say_no_above_max(frozen_now):
    matcher = TweetMatcher()
    match = window_match(240, 259, ended=False)
    assert matcher.evaluate_result(match, count_result(250))[0] == "UNCERTAIN"
    assert matcher.evaluate_result(match, count_result(100))[0] == "UNCERTAIN"
    assert matcher.evaluate_result(match, count_result(260))[0] == "NO"


def test_evaluate_below_min_after_window(frozen_now):
    matcher = TweetMatcher()
    match = window_match(240, 259)
    assert matcher.evaluate_result(match, count_result(200))[0] == "NO"
    assert matcher.evaluate_result(match, count_result(238))[0] == "UNCERTAIN"


# News search

class FakeNitter:
    def __init__(self, tweets):
        self.tweets = tweets

    async def search_tweets(self, query, verified_only=True, max_results=20):
        return self.tweets


def news_tweet(tweet_id, created_at, text):
    return Tweet(
        tweet_id=tweet_id,
        author_username="reuters",
        text=text,
        created_at=created_at,
        author_verified=True,
    )


async def test_verify_event_uses_last_12_hours():
    now = datetime.now(UTC)
    source = TwitterNewsSource(nitter_client=FakeNitter([
        news_tweet("1", now - timedelta(hours=2), "Fed cuts rates by 25bp"),
        news_tweet("2", now - timedelta(hours=20), "Fed cuts rates, markets rally"),
    ]))

    confirmed, confidence, supporting = await source.verify_event(keywords=["fed", "cuts"])

    assert confirmed
    assert confidence > 0
    assert [t.tweet_id for t in supporting] == ["1"]
