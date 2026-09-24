from decimal import Decimal

import pytest

from models.domain import OrderSide, StrategySignal, StrategyType
from strategies.mutual_exclusivity import MutualExclusivityEngine, QuestionType
from factories import make_market


WEEK = "from December 9 to December 16, 2025?"


@pytest.fixture
def engine():
    return MutualExclusivityEngine()


def option(market_id, question, group="grp", no_price="0.8"):
    return make_market(question, market_id=market_id, no_price=no_price,
                       neg_risk=True, neg_risk_market_id=group)


def bucket(market_id, text, group="week", no_price="0.8"):
    return option(market_id, f"Will Elon Musk post {text} tweets {WEEK}", group, no_price)


def signal_for(market, confirmed_value, final=False):
    return StrategySignal(
        market=market,
        strategy=StrategyType.MENTION_COUNT,
        side=OrderSide.BUY,
        token_id=market.yes_token.token_id,
        target_price=Decimal("0.5"),
        target_size=Decimal("0"),
        confirmed_value=confirmed_value,
        outcome_is_final=final,
        no_signals_for_related=True,
    )


@pytest.mark.parametrize("question, qtype, values", [
    (f"Will Elon Musk post 240-259 tweets {WEEK}", QuestionType.RANGE, [240, 259]),
    (f"Will Elon Musk post 400+ tweets {WEEK}", QuestionType.THRESHOLD_GTE, [400]),
    (f"Will Elon Musk post less than 200 tweets {WEEK}", QuestionType.THRESHOLD_LTE, [200]),
    ("Will Oracle acquire TikTok?", QuestionType.ENUM, ["oracle"]),
    ("Will Gavin Newsom win the 2028 Democratic presidential nomination?", QuestionType.ENUM, ["gavin newsom"]),
    ("Lakers vs. Celtics", QuestionType.TEAM_MATCHUP, ["lakers", "celtics"]),
    ("Will the Lakers beat the Celtics?", QuestionType.TEAM_MATCHUP, ["lakers", "celtics"]),
    ("Will Bitcoin reach $120,000 in December?", QuestionType.BINARY, []),
])
def test_parse_question_structure(engine, question, qtype, values):
    structure = engine.parse_question_structure(question)
    assert structure.question_type == qtype
    assert structure.values == values


def test_date_ranges_are_not_mistaken_for_buckets(engine):
    structure = engine.parse_question_structure("Elon Musk # of tweets Dec 9-16: 240-259 tweets?")
    assert structure.values == [240, 259]


def test_only_options_of_the_same_neg_risk_event_are_related(engine):
    this_week = bucket("a", "240-259")
    same_week = bucket("b", "260-279")
    other_event = bucket("c", "280-299", group="other-week")
    not_neg_risk = make_market(f"Will Elon Musk post 300-319 tweets {WEEK}", market_id="d")

    group = engine.find_related_markets(this_week, [this_week, same_week, other_event, not_neg_risk])
    assert [m.id for m in group.related_markets] == ["b"]
    assert engine.find_related_markets(not_neg_risk, [this_week, not_neg_risk]) is None


def test_other_markets_on_the_same_game_are_not_options(engine):
    moneyline = option("a", "Lakers vs. Celtics", group="nba")
    totals = option("b", "Lakers vs. Celtics: O/U 220.5", group="nba")
    assert engine.find_related_markets(moneyline, [moneyline, totals]) is None


@pytest.mark.parametrize("text, count, final, safe", [
    ("200-239", 250, False, True),    # already past the bucket
    ("260-279", 250, False, False),   # count can still get there
    ("260-279", 250, True, True),
    ("240-259", 250, True, False),    # that's the winning bucket
    ("400+", 250, False, False),
    ("400+", 250, True, True),
    ("200+", 250, True, False),       # resolves YES
    ("less than 200", 250, False, True),
    ("less than 300", 250, False, False),
])
def test_count_rules(engine, text, count, final, safe):
    assert engine.validate_no_signal_safe(bucket("x", text), count, final) is safe


def test_options_need_a_final_outcome(engine):
    microsoft = make_market("Will Microsoft acquire TikTok?")
    oracle = make_market("Will Oracle acquire TikTok?")
    assert engine.validate_no_signal_safe(microsoft, "Oracle", is_final=True)
    assert not engine.validate_no_signal_safe(microsoft, "Oracle", is_final=False)
    assert not engine.validate_no_signal_safe(oracle, "Oracle", is_final=True)
    assert not engine.validate_no_signal_safe(microsoft, 3, is_final=True)


def test_matchup_rules(engine):
    game = make_market("Lakers vs Celtics")
    assert engine.validate_no_signal_safe(game, "Celtics", is_final=True)
    assert not engine.validate_no_signal_safe(game, "Celtics", is_final=False)
    assert not engine.validate_no_signal_safe(game, "Lakers", is_final=True)
    assert not engine.validate_no_signal_safe(game, "Heat", is_final=True)


def test_generates_only_safe_no_signals(engine):
    primary = bucket("a", "240-259")
    past = bucket("b", "200-239", no_price="0.7")
    ahead = bucket("c", "260-279")
    worthless = bucket("d", "180-199", no_price="0.995")

    group = engine.find_related_markets(primary, [primary, past, ahead, worthless])
    signals = engine.generate_complementary_signals(signal_for(primary, 250), group)

    assert [s.market.id for s in signals] == ["b"]
    assert signals[0].token_id == past.no_token.token_id
    assert signals[0].target_price == Decimal("0.7")


def test_winner_rules_out_the_other_candidates(engine):
    vance = option("a", "Will JD Vance win the 2028 Republican nomination?")
    rubio = option("b", "Will Marco Rubio win the 2028 Republican nomination?")
    group = engine.find_related_markets(vance, [vance, rubio])

    signals = engine.generate_complementary_signals(signal_for(vance, "J.D. Vance", final=True), group)
    assert [s.market.id for s in signals] == ["b"]


def test_ambiguous_winner_gives_no_signals(engine):
    trump = option("a", "Will Trump win the election?")
    trump_jr = option("b", "Will Donald Trump Jr. win the election?")
    group = engine.find_related_markets(trump, [trump, trump_jr])
    # "Trump" matches both options, so we can't tell which one lost
    assert engine.generate_complementary_signals(signal_for(trump, "Trump", final=True), group) == []


def test_confirmed_value_must_fit_the_primary(engine):
    vance = option("a", "Will JD Vance win the 2028 Republican nomination?")
    rubio = option("b", "Will Marco Rubio win the 2028 Republican nomination?")
    group = engine.find_related_markets(vance, [vance, rubio])
    assert engine.generate_complementary_signals(signal_for(vance, "Marco Rubio", final=True), group) == []


def test_no_confirmed_value_means_no_signals(engine):
    primary = bucket("a", "240-259")
    group = engine.find_related_markets(primary, [primary, bucket("b", "200-239")])
    assert engine.generate_complementary_signals(signal_for(primary, None), group) == []


def test_confirmed_value_falls_back_to_reason(engine):
    s = signal_for(bucket("a", "240-259"), None)
    s.reason = "Mention count: [REACHED] count=250 >= target=240"
    assert engine.extract_confirmed_value(s) == 250
