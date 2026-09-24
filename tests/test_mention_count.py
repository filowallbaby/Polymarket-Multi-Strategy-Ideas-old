from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from config.settings import MentionCountConfig, TwitterConfig
from connectors.data_sources import twitter
from connectors.data_sources.transcripts import (
    BaseTranscriptSource, VideoMatch, VideoMatcher, _new_caption_text,
)
from models.domain import Market, MentionCount, Token, TweetCountResult
from strategies import mention_count
from strategies.base import StrategyContext
from strategies.mention_count import MentionCountStrategy, MentionMarketMatch

UTC = timezone.utc
NOW = datetime(2025, 12, 20, 12, 0, tzinfo=UTC)
VIDEO_URL = "https://www.youtube.com/watch?v=fomc"


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz else NOW.replace(tzinfo=None)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock(NOW)
    monkeypatch.setattr(mention_count, "utc_now", clock)
    monkeypatch.setattr(twitter, "datetime", FrozenDatetime)
    return clock


def make_market(question, market_id="m1"):
    return Market(
        id=market_id,
        condition_id=f"c-{market_id}",
        question=question,
        slug=market_id,
        yes_token=Token(token_id=f"{market_id}-yes", outcome="Yes", price=Decimal("0.60")),
        no_token=Token(token_id=f"{market_id}-no", outcome="No", price=Decimal("0.40")),
    )


def make_strategy(trigger_distance=1, twitter_config=None, **config):
    return MentionCountStrategy(
        MentionCountConfig(trigger_distance=trigger_distance, **config),
        twitter_config=twitter_config or TwitterConfig(),
    )


# Trigger rules

def mention_match(comparison, target, keyword="inflation"):
    return MentionMarketMatch(
        market=make_market("q"),
        keyword=keyword,
        target_count=target,
        comparison=comparison,
        speech_type="fed",
    )


def mention(count, target=0):
    return MentionCount(keyword="inflation", count=count, target=target)


def test_more_than_speech_over_below_target_is_no():
    outcome, confidence, info = make_strategy()._check_trigger(
        mention_match("more_than", 5), mention(3), speech_finished=True
    )
    assert (outcome, confidence) == ("NO", 0.99)
    assert "count=3" in info


def test_more_than_needs_one_past_the_number():
    strategy = make_strategy()
    # "More than 5" is YES at 6, not at 5
    assert strategy._check_trigger(mention_match("more_than", 5), mention(6))[:2] == ("YES", 0.99)
    assert strategy._check_trigger(mention_match("more_than", 5), mention(5))[:2] == ("YES", 0.90)


def test_at_least_reached_is_yes():
    assert make_strategy()._check_trigger(mention_match("at_least", 5), mention(5))[:2] == ("YES", 0.99)


def test_at_least_one_away_is_yes():
    assert make_strategy()._check_trigger(mention_match("at_least", 5), mention(4))[:2] == ("YES", 0.90)


def test_at_least_within_trigger_distance():
    strategy = make_strategy(trigger_distance=3)
    outcome, confidence, _ = strategy._check_trigger(mention_match("at_least", 10), mention(8))
    assert outcome == "YES"
    assert confidence == pytest.approx(0.90)
    assert strategy._check_trigger(mention_match("at_least", 10), mention(6)) is None


def test_more_than_confidence_capped():
    strategy = make_strategy(trigger_distance=10)
    _, confidence, _ = strategy._check_trigger(mention_match("more_than", 10), mention(8))
    assert confidence == 0.99


def test_more_than_far_from_target_waits():
    assert make_strategy()._check_trigger(mention_match("more_than", 10), mention(2)) is None


def test_less_than_only_trades_certain_outcomes():
    strategy = make_strategy(trigger_distance=1)
    match = mention_match("less_than", 5)
    assert strategy._check_trigger(match, mention(3), speech_finished=True)[:2] == ("YES", 0.99)
    assert strategy._check_trigger(match, mention(5))[:2] == ("NO", 0.99)
    # Still live and below the line: the count can still get there
    assert strategy._check_trigger(match, mention(0)) is None
    assert strategy._check_trigger(match, mention(3)) is None


def test_target_falls_back_to_mention_target():
    strategy = make_strategy()
    assert strategy._check_trigger(mention_match("at_least", 0), mention(4, target=4))[0] == "YES"
    assert strategy._check_trigger(mention_match("more_than", 0), mention(4)) is None


def test_count_comparison_never_triggers():
    assert make_strategy()._check_trigger(mention_match("count", 5), mention(9)) is None


# is_applicable

TWEET_QUESTION = "Will Elon Musk post 240-259 tweets from December 9 to December 16?"
SPEECH_QUESTION = "Will Powell say 'inflation' more than 3 times during the FOMC press conference?"


def test_applicable_to_tweet_and_speech_markets(clock):
    strategy = make_strategy()
    assert strategy.is_applicable(make_market(TWEET_QUESTION))
    assert strategy.is_applicable(make_market(SPEECH_QUESTION))
    assert strategy.is_applicable(make_market("Will Powell say inflation 5 times at the FOMC press conference?"))
    # parsing only, the Nitter client isn't created
    assert strategy._tweet_matcher._client is None


@pytest.mark.parametrize("question", [
    "Will the Fed cut rates in December?",
    "Will China invade Taiwan in 2025?",
    "Will the chair of the SEC resign?",
    "Will Elon Musk post 240-259 tweets?",
])
def test_not_applicable_to_plain_event_markets(clock, question):
    assert not make_strategy().is_applicable(make_market(question))


def test_tweet_markets_skipped_when_twitter_disabled(clock):
    strategy = make_strategy(twitter_config=TwitterConfig(enabled=False))
    assert not strategy.is_applicable(make_market(TWEET_QUESTION))


# Tweet-count markets

class FakeTweetClient:
    """Stands in for TweetMatcher's Nitter side: records start() and serves counts."""

    def __init__(self, strategy, results):
        self.results = list(results)
        self.calls = []
        self.started_with = None
        matcher = strategy._tweet_matcher
        matcher.start = self.start
        matcher.count_tweets = self.count_tweets

    async def start(self, config=None):
        self.started_with = config

    async def count_tweets(self, match):
        assert self.started_with is not None, "counted before start()"
        self.calls.append(match)
        return self.results.pop(0)


def tweet_result(count, complete=True):
    return TweetCountResult(
        username="elonmusk",
        count=count,
        start_date=datetime(2025, 12, 9, tzinfo=UTC),
        end_date=datetime(2025, 12, 16, 23, 59, 59, tzinfo=UTC),
        complete=complete,
    )


async def test_tweet_market_starts_matcher_with_twitter_config(clock):
    twitter_config = TwitterConfig(max_retries=1)
    strategy = make_strategy(twitter_config=twitter_config)
    fake = FakeTweetClient(strategy, [tweet_result(300)])

    signal = await strategy.evaluate(StrategyContext(market=make_market(TWEET_QUESTION)))

    assert fake.started_with is twitter_config
    assert signal.token_id == "m1-no"
    assert signal.confirmed_value == 300
    assert signal.outcome_is_final
    assert "count=300" in signal.reason


async def test_tweet_market_lower_bound_is_not_final(clock):
    strategy = make_strategy()
    FakeTweetClient(strategy, [tweet_result(300, complete=False)])

    signal = await strategy.evaluate(StrategyContext(market=make_market(TWEET_QUESTION)))

    assert signal.token_id == "m1-no"
    assert signal.confirmed_value == 300
    assert not signal.outcome_is_final


async def test_tweet_count_cache_expires(clock):
    strategy = make_strategy()
    fake = FakeTweetClient(strategy, [tweet_result(250, complete=False), tweet_result(250)])
    market = make_market(TWEET_QUESTION)

    assert await strategy.evaluate(StrategyContext(market=market)) is None
    clock.now = NOW + timedelta(seconds=10)
    assert await strategy.evaluate(StrategyContext(market=market)) is None
    assert len(fake.calls) == 1

    clock.now = NOW + timedelta(seconds=strategy.TWEET_COUNT_TTL + 1)
    signal = await strategy.evaluate(StrategyContext(market=market))
    assert len(fake.calls) == 2
    assert signal.token_id == "m1-yes"
    assert signal.outcome_is_final


async def test_tweet_count_shared_by_range_buckets(clock):
    strategy = make_strategy()
    fake = FakeTweetClient(strategy, [tweet_result(250, complete=False)])
    other = "Will Elon Musk post 260-279 tweets from December 9 to December 16?"

    await strategy.evaluate(StrategyContext(market=make_market(TWEET_QUESTION, "m1")))
    await strategy.evaluate(StrategyContext(market=make_market(other, "m2")))

    assert len(fake.calls) == 1


# Speech markets fed by transcript sources

class FakeSource(BaseTranscriptSource):
    """Transcript source that reads the next text from a script on each poll."""

    def __init__(self, on_update=None):
        super().__init__(on_update)
        self.source_name = "fake_captions"
        self.script = []
        self.polls = 0
        self.ends_on_next_poll = False
        self.finished = False
        self.stopped = False

    async def start(self, url=None):
        self.running = True

    async def stop(self):
        self.stopped = True

    def can_read(self, url):
        return "youtube.com" in url

    async def poll(self, url):
        self.polls += 1
        if self.script:
            self._current_transcript = self.script.pop(0)
        if self.ends_on_next_poll:
            self.finished = True
        return self._current_transcript

    def is_finished(self):
        return self.finished


class PageOnlySource(FakeSource):
    def can_read(self, url):
        return "federalreserve.gov" in url


@pytest.fixture
def speech_setup(clock, monkeypatch):
    sources = []

    def make_fake():
        source = FakeSource()
        sources.append(source)
        return source

    monkeypatch.setattr(mention_count, "TRANSCRIPT_SOURCES", {
        "youtube_captions": make_fake,
        "fed_transcript": PageOnlySource,
    })
    strategy = make_strategy(
        speech_sources=["fed_transcript", "youtube_captions"], poll_interval_seconds=3
    )
    video = VideoMatch(
        video_url=VIDEO_URL,
        video_title="FOMC Press Conference",
        channel_name="Federal Reserve",
        confidence=0.9,
        match_reason="test",
    )

    async def find_video(market):
        return video

    strategy._find_and_validate_video = find_video
    return strategy, sources


async def test_speech_count_from_transcript_source(speech_setup, clock):
    strategy, sources = speech_setup
    market = make_market(SPEECH_QUESTION)

    assert await strategy.evaluate(StrategyContext(market=market)) is None  # nothing said yet
    assert len(sources) == 1  # the Fed source can't read a YouTube URL

    sources[0].script = ["inflation is high, inflation is sticky, and inflation expectations"]
    clock.now = NOW + timedelta(seconds=3)
    signal = await strategy.evaluate(StrategyContext(market=market))

    assert signal.token_id == "m1-yes"
    assert signal.confirmed_value == 3
    assert not signal.outcome_is_final
    assert "count=3" in signal.reason


async def test_speech_finished_below_target_is_final_no(speech_setup, clock):
    strategy, sources = speech_setup
    market = make_market(SPEECH_QUESTION)
    await strategy.evaluate(StrategyContext(market=market))
    sources[0].script = ["inflation came down"]
    sources[0].ends_on_next_poll = True
    clock.now = NOW + timedelta(seconds=3)

    signal = await strategy.evaluate(StrategyContext(market=market))

    assert signal.token_id == "m1-no"
    assert signal.confirmed_value == 1
    assert signal.outcome_is_final
    assert sources[0].stopped
    assert sources[0].polls == 2


async def test_speech_sources_polled_once_per_interval(speech_setup, clock):
    strategy, sources = speech_setup
    market = make_market(SPEECH_QUESTION)
    other = make_market(
        "Will Powell say 'recession' more than 3 times during the FOMC press conference?", "m2"
    )

    await strategy.evaluate(StrategyContext(market=market))
    sources[0].script = ["no mention yet"]
    clock.now = NOW + timedelta(seconds=1)
    await strategy.evaluate(StrategyContext(market=market))
    await strategy.evaluate(StrategyContext(market=other))
    assert sources[0].polls == 1

    clock.now = NOW + timedelta(seconds=3)
    await strategy.evaluate(StrategyContext(market=other))
    assert sources[0].polls == 2
    assert len(sources) == 1  # both markets share the video's source


async def test_empty_transcript_is_not_a_zero_count(speech_setup):
    strategy, sources = speech_setup
    market = make_market(
        "Will Powell say 'inflation' less than 10 times during the FOMC press conference?"
    )
    assert await strategy.evaluate(StrategyContext(market=market)) is None
    assert sources[0].polls == 1


async def test_extra_data_overrides_sources(speech_setup):
    strategy, sources = speech_setup
    context = StrategyContext(
        market=make_market(SPEECH_QUESTION),
        extra_data={
            "mention_count": MentionCount(keyword="inflation", count=1, target=3, source="feed"),
            "speech_finished": True,
        },
    )

    signal = await strategy.evaluate(context)

    assert signal.token_id == "m1-no"
    assert signal.data_sources == ["feed"]
    assert signal.outcome_is_final
    assert sources == []


async def test_failing_source_is_dropped(speech_setup, clock):
    strategy, sources = speech_setup
    market = make_market(SPEECH_QUESTION)
    await strategy.evaluate(StrategyContext(market=market))

    async def broken_poll(url):
        raise RuntimeError("browser crashed")

    sources[0].poll = broken_poll
    clock.now = NOW + timedelta(seconds=3)
    assert await strategy.evaluate(StrategyContext(market=market)) is None
    assert strategy._transcript_sources[VIDEO_URL] == []
    assert sources[0].stopped


# Transcript source helpers

def test_new_caption_text_drops_overlap():
    assert _new_caption_text("", "we see inflation") == "we see inflation"
    assert _new_caption_text("we see inflation", "we see inflation") == ""
    assert _new_caption_text("we see inflation", "see inflation coming down") == "coming down"
    assert _new_caption_text("we see inflation", "rates stay high") == "rates stay high"


def video(confidence, url=VIDEO_URL):
    return VideoMatch(
        video_url=url,
        video_title="FOMC Press Conference",
        channel_name="Federal Reserve",
        confidence=confidence,
        match_reason="test",
    )


async def test_validate_video_enforces_confidence():
    matcher = VideoMatcher()
    ok, _ = await matcher.validate_video_for_market(video(0.8), SPEECH_QUESTION)
    assert ok
    ok, reason = await matcher.validate_video_for_market(video(0.4), SPEECH_QUESTION)
    assert not ok
    assert "0.40" in reason


def test_ranked_video_has_published_date():
    matcher = VideoMatcher()
    parsed = matcher.parse_market_question(SPEECH_QUESTION)
    best = matcher._rank_results([{
        "title": "Powell FOMC press conference",
        "url": VIDEO_URL,
        "channel": "Federal Reserve",
        "description": "",
        "published": "2025-01-29T19:30:00Z",
        "is_live": False,
    }], parsed)
    assert best.published_date == datetime(2025, 1, 29, 19, 30, tzinfo=UTC)
