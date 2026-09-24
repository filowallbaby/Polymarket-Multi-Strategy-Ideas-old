from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone

import pytest

from config.settings import EsportsLiveRacingConfig, SportsLiveRacingConfig
from connectors.data_sources import lolesports
from connectors.data_sources.live_scores import (
    FlashScoreSource, LiveScoreAggregator, team_names_match,
)
from models.domain import LiveScore, LoLMatchState, MarketCategory, SportType
from strategies.base import StrategyContext
from strategies.esports_live_racing import EsportsLiveRacingStrategy, LoLWinProbabilityModel
from strategies.sports_live_racing import SPORT_TRIGGERS, SportsLiveRacingStrategy
from factories import make_market

UTC = timezone.utc
SEP = "\u00ac"  # FlashScore field separator
KV = "\u00f7"   # FlashScore key/value separator


def flashscore_record(**fields_) -> str:
    return "".join(f"{key}{KV}{value}{SEP}" for key, value in fields_.items())


def score(home, away, home_score, away_score, sport=SportType.NBA, period=4, time_remaining=120,
          status="live", **kwargs):
    return LiveScore(
        match_id=f"{home}-{away}", sport=sport, home_team=home, away_team=away,
        home_score=home_score, away_score=away_score, period=period,
        time_remaining=time_remaining, status=status, source="test", **kwargs,
    )


# FlashScore parsing

def test_flashscore_parses_real_separators():
    payload = "~".join([
        flashscore_record(SA="3", ZA="USA: NBA"),
        flashscore_record(AA="g8x1", AE="Los Angeles Lakers", AF="Boston Celtics",
                          AG="101", AH="80", AB="2", AC="4:30", BA="4"),
        flashscore_record(AA="g8x2", AE="Miami Heat", AF="Chicago Bulls", AG="50", AH="52", AB="2"),
    ])

    scores = FlashScoreSource()._parse_feed(payload)

    assert [s.match_id for s in scores] == ["g8x1", "g8x2"]
    lakers = scores[0]
    assert lakers.sport == SportType.NBA  # sport id from the header record
    assert (lakers.home_team, lakers.away_team) == ("Los Angeles Lakers", "Boston Celtics")
    assert (lakers.home_score, lakers.away_score) == (101, 80)
    assert lakers.period == 4
    assert lakers.time_remaining == 270
    assert lakers.status == "live"


def test_flashscore_single_record_defaults_to_soccer():
    record = flashscore_record(AA="abc", AE="Arsenal", AF="Chelsea", AG="2", AH="0", AB="2")
    parsed = FlashScoreSource()._parse_message(record)
    assert parsed is not None
    assert parsed.sport == SportType.SOCCER
    assert (parsed.home_score, parsed.away_score) == (2, 0)


def test_flashscore_ignores_mojibake_and_junk():
    source = FlashScoreSource()
    assert source._parse_feed("AA\u00c3\u00b7abc\u00c2\u00acAE\u00c3\u00b7Arsenal\u00c2\u00ac") == []
    assert source._parse_feed("") == []
    assert source._parse_message(flashscore_record(ZA="ENGLAND: Premier League")) is None


def test_flashscore_updates_reach_the_callback():
    received = []
    source = FlashScoreSource(on_update=received.append)
    source._on_message(flashscore_record(AA="abc", AE="Arsenal", AF="Chelsea", AG="1", AH="0"))
    source._on_message(flashscore_record(AA="abc", AE="Arsenal", AF="Chelsea", AG="1", AH="0"))
    source._on_message(flashscore_record(AA="abc", AE="Arsenal", AF="Chelsea", AG="2", AH="0"))
    assert [s.home_score for s in received] == [1, 2]


# Team matching

@pytest.mark.parametrize("a, b", [
    ("Lakers", "Los Angeles Lakers"),
    ("Arsenal FC", "Arsenal"),
    ("Bayern M\u00fcnchen", "Bayern Munchen"),
    ("Tottenham", "Tottenham Hotspur"),
    ("Boston Celtics", "Boston Celtic"),
])
def test_team_names_match(a, b):
    assert team_names_match(a, b)
    assert team_names_match(b, a)


@pytest.mark.parametrize("a, b", [
    ("Manchester United", "Manchester City"),
    ("Los Angeles Lakers", "Los Angeles Clippers"),
    ("Nets", "Charlotte Hornets"),
    ("Arsenal", "Arsenal W"),
    ("Chelsea", "Chelsea U21"),
    ("", "Arsenal"),
])
def test_team_names_dont_match(a, b):
    assert not team_names_match(a, b)


def test_find_score_matches_either_order_and_filters_sport():
    feed = LiveScoreAggregator()
    feed._on_source_update(score("Los Angeles Lakers", "Boston Celtics", 100, 80))
    feed._on_source_update(score("New York Giants", "Arizona Cardinals", 3, 0, sport=SportType.MLB, period=9))
    feed._on_source_update(score("Arsenal W", "Chelsea W", 1, 0, sport=SportType.SOCCER))

    found = feed.find_score(["Celtics"], ["lakers", "los angeles lakers"], sport=SportType.NBA)
    assert found is not None and found.home_team == "Los Angeles Lakers"

    assert feed.find_score(["Giants"], ["Cardinals"], sport=SportType.NFL) is None
    assert feed.find_score(["Giants"], ["Cardinals"], sport=SportType.MLB) is not None
    assert feed.find_score(["Arsenal"], ["Chelsea"], sport=SportType.SOCCER) is None
    assert feed.find_score(["Lakers"], ["Heat"]) is None


def test_find_score_prefers_latest_update():
    feed = LiveScoreAggregator()
    old = score("Lakers", "Celtics", 90, 80, timestamp=datetime(2025, 1, 1, 20, 0, tzinfo=UTC))
    new = replace(old, source="other", home_score=95, timestamp=old.timestamp + timedelta(seconds=5))
    feed._on_source_update(old)
    feed._on_source_update(new)
    assert feed.find_score(["Lakers"], ["Celtics"]).home_score == 95


def test_aggregator_from_names_skips_unknown_sources():
    feed = LiveScoreAggregator.from_names(["flashscore", "espn", "sofascore"])
    assert [s.source_name for s in feed.sources] == ["flashscore", "sofascore"]


# Sports triggers

@pytest.fixture
def sports():
    return SportsLiveRacingStrategy(SportsLiveRacingConfig())


@pytest.mark.parametrize("live, fires", [
    # NBA: 20+ lead, Q4, 5 minutes or less
    (score("Lakers", "Celtics", 110, 90, SportType.NBA, period=4, time_remaining=300), True),
    (score("Lakers", "Celtics", 109, 90, SportType.NBA, period=4, time_remaining=120), False),
    (score("Lakers", "Celtics", 110, 80, SportType.NBA, period=4, time_remaining=301), False),
    (score("Lakers", "Celtics", 110, 80, SportType.NBA, period=3, time_remaining=60), False),
    # NFL: 21+ lead in Q4 with 5 minutes or less
    (score("Chiefs", "Bills", 31, 10, SportType.NFL, period=4, time_remaining=240), True),
    (score("Chiefs", "Bills", 30, 10, SportType.NFL, period=4, time_remaining=240), False),
    # NHL: 3+ goals in P3 with 5 minutes or less
    (score("Bruins", "Rangers", 1, 4, SportType.NHL, period=3, time_remaining=200), True),
    (score("Bruins", "Rangers", 2, 4, SportType.NHL, period=3, time_remaining=200), False),
    # MLB: 5+ runs from the 9th inning, no clock
    (score("Yankees", "Red Sox", 8, 2, SportType.MLB, period=9, time_remaining=0), True),
    (score("Yankees", "Red Sox", 8, 2, SportType.MLB, period=8, time_remaining=0), False),
    # Soccer: 2+ goals after 75' (time_remaining counts down the second half)
    (score("Arsenal", "Chelsea", 2, 0, SportType.SOCCER, period=2, time_remaining=900), True),
    (score("Arsenal", "Chelsea", 3, 1, SportType.SOCCER, period=2, time_remaining=780), True),
    (score("Arsenal", "Chelsea", 2, 0, SportType.SOCCER, period=2, time_remaining=960), False),
    (score("Arsenal", "Chelsea", 1, 0, SportType.SOCCER, period=2, time_remaining=60), False),
    (score("Arsenal", "Chelsea", 3, 0, SportType.SOCCER, period=1, time_remaining=60), False),
])
def test_sport_triggers(sports, live, fires):
    result = sports._check_trigger(make_market("x"), live)
    assert (result is not None) == fires
    if fires:
        leader = live.home_team if live.home_score > live.away_score else live.away_team
        assert result[0] == leader
        assert 0.9 <= result[1] <= 0.99


def test_config_overrides_stay_per_instance():
    strict = SportsLiveRacingStrategy(SportsLiveRacingConfig(min_lead_nba=30, min_lead_soccer=3))
    default = SportsLiveRacingStrategy(SportsLiveRacingConfig())

    assert strict._triggers[SportType.NBA].lead_threshold == 30
    assert default._triggers[SportType.NBA].lead_threshold == 20
    assert SPORT_TRIGGERS[SportType.NBA].lead_threshold == 20
    assert SPORT_TRIGGERS[SportType.SOCCER].lead_threshold == 2


@pytest.mark.parametrize("question, winner, expected", [
    ("Lakers vs. Celtics", "Los Angeles Lakers", ("YES", "Lakers")),
    ("Lakers vs. Celtics", "Boston Celtics", ("NO", "Celtics")),
    ("NBA: Lakers vs. Celtics (Game 7)", "Boston Celtics", ("NO", "Celtics")),
    ("Will the Lakers beat the Celtics?", "Los Angeles Lakers", ("YES", "Lakers")),
    ("Will the Lakers beat the Celtics on Jan 5?", "Boston Celtics", ("NO", "Celtics")),
    ("Charlotte Hornets vs. Brooklyn Nets", "Charlotte Hornets", ("YES", "Charlotte Hornets")),
    ("Will Man Utd win on 2025-10-04?", "Manchester United", ("YES", "Man Utd")),
    # Only one team named and it isn't the leader: could be a draw or a future
    ("Will the Celtics win against the Lakers?", "Los Angeles Lakers", None),
])
def test_sports_outcome_mapping(sports, question, winner, expected):
    assert sports._determine_market_outcome(make_market(question), winner) == expected


async def test_sports_evaluate_looks_up_the_feed(sports):
    feed = LiveScoreAggregator()
    feed._on_source_update(score("Los Angeles Lakers", "Boston Celtics", 80, 105, period=4, time_remaining=200))
    sports._feed = feed
    market = make_market("NBA: Lakers vs. Celtics", category=MarketCategory.SPORTS)

    signal = await sports.evaluate(StrategyContext(market=market))

    assert signal is not None
    assert signal.token_id == market.no_token.token_id
    assert signal.confirmed_value == "Celtics"
    assert signal.outcome_is_final is False
    assert signal.data_sources == ["test"]


async def test_sports_lookup_is_rate_limited(sports):
    feed = LiveScoreAggregator()
    sports._feed = feed
    market = make_market("Lakers vs. Celtics", category=MarketCategory.SPORTS)

    assert await sports._poll_live_score(market) is None
    feed._on_source_update(score("Los Angeles Lakers", "Boston Celtics", 100, 70))
    # still inside poll_interval_seconds, the previous (empty) result is reused
    assert await sports._poll_live_score(market) is None

    sports._polled_scores[market.id] = (0.0, None)
    assert await sports._poll_live_score(market) is not None


async def test_sports_close_stops_the_feed(sports):
    stopped = []

    class FakeFeed:
        async def stop_all(self):
            stopped.append(True)

    sports._feed = FakeFeed()
    await sports.close()
    await sports.close()
    assert stopped == [True]
    assert sports._feed is None


# LoL win probability model

def lol_state(**overrides) -> LoLMatchState:
    base = dict(
        match_id="m", team1="T1", team2="Gen.G", team1_side="blue", game_time_minutes=28,
        gold_difference=12000, xp_difference=6000, team1_kills=18, team2_kills=6,
        team1_towers=8, team2_towers=2, team1_inhibitors=1, team1_dragons=3, team2_dragons=1,
        team1_barons=1, first_tower_team="team1", first_dragon_team="team1",
    )
    base.update(overrides)
    return LoLMatchState(**base)


def mirror(state: LoLMatchState) -> LoLMatchState:
    """Same game seen from the other team."""
    swapped = {}
    for f in fields(state):
        name = f.name
        if name == "team1_side":
            swapped[name] = "red" if state.team1_side == "blue" else "blue"
        elif name.startswith("team1"):
            swapped[name] = getattr(state, "team2" + name[5:])
        elif name.startswith("team2"):
            swapped[name] = getattr(state, "team1" + name[5:])
        elif name.startswith("first_"):
            value = getattr(state, name)
            swapped[name] = {"team1": "team2", "team2": "team1"}.get(value, value)
        elif name in ("gold_difference", "xp_difference"):
            swapped[name] = -getattr(state, name)
        else:
            swapped[name] = getattr(state, name)
    return LoLMatchState(**swapped)


def test_big_lead_gives_high_probability():
    result = LoLWinProbabilityModel().calculate(lol_state())
    assert result.team1_probability >= 0.95
    assert result.leading_team == "T1"
    assert result.confidence_level in ("safe", "near_certain")


def test_even_game_is_close_to_coin_flip():
    result = LoLWinProbabilityModel().calculate(lol_state(
        gold_difference=0, xp_difference=0, team1_kills=5, team2_kills=5, team1_towers=2,
        team2_towers=2, team1_inhibitors=0, team1_dragons=1, team2_dragons=1, team1_barons=0,
        first_tower_team=None, first_dragon_team=None,
    ))
    assert abs(result.team1_probability - 0.5) <= 0.02
    assert result.confidence_level == "no_bet"


@pytest.mark.parametrize("state", [
    lol_state(),
    lol_state(game_time_minutes=12, gold_difference=4000, team1_towers=3),
    lol_state(game_time_minutes=38, team2_elder_dragon=True, team2_dragon_soul=True),
])
def test_model_is_symmetric(state):
    model = LoLWinProbabilityModel()
    result = model.calculate(state)
    mirrored = model.calculate(mirror(state))
    assert mirrored.team2_probability == pytest.approx(result.team1_probability)
    assert mirrored.leading_team == result.leading_team
    assert sorted(mirrored.red_flags) == sorted(result.red_flags)


def test_late_game_elder_flag_is_symmetric():
    model = LoLWinProbabilityModel()
    late = lol_state(game_time_minutes=36)
    assert "Elder Drake up - comeback potential" in model.calculate(late).red_flags
    assert "Elder Drake up - comeback potential" in model.calculate(mirror(late)).red_flags

    trailing_soul = lol_state(game_time_minutes=36, team2_dragon_soul=True)
    assert "Elder Drake up - comeback potential" not in model.calculate(trailing_soul).red_flags
    assert "Elder Drake up - comeback potential" not in model.calculate(mirror(trailing_soul)).red_flags


# Esports market detection and outcome mapping

@pytest.fixture
def esports():
    return EsportsLiveRacingStrategy(EsportsLiveRacingConfig())


@pytest.mark.parametrize("question, category", [
    ("Will it rain in Paris tomorrow?", MarketCategory.OTHER),
    ("Will Trump win the election?", MarketCategory.POLITICS),
    ("Will the Lakers beat the Celtics?", MarketCategory.SPORTS),
    ("Will the United States total votes exceed 150M?", MarketCategory.POLITICS),
    ("Will SpaceX fly Starship again this year?", MarketCategory.SCIENCE),
    ("Will PSG win Ligue 1?", MarketCategory.SPORTS),
    ("Counter-Strike: G2 vs Vitality (BO3)", MarketCategory.ESPORTS),
    ("Will it rain in Paris tomorrow?", MarketCategory.ESPORTS),
])
def test_non_lol_markets_are_not_applicable(esports, question, category):
    assert not esports.is_applicable(make_market(question, category=category))


@pytest.mark.parametrize("question, category", [
    ("LoL: T1 vs Gen.G (BO5) - LCK Finals", MarketCategory.OTHER),
    ("Will T1 win Worlds 2025?", MarketCategory.OTHER),
    ("Will T1 beat Gen.G?", MarketCategory.OTHER),
    ("G2 Esports vs Fnatic", MarketCategory.OTHER),
    ("Will T1 win?", MarketCategory.ESPORTS),
])
def test_lol_markets_are_applicable(esports, question, category):
    assert esports.is_applicable(make_market(question, category=category))


@pytest.mark.parametrize("question, winner, expected", [
    ("T1 vs Gen.G?", "T1", ("YES", "T1")),
    ("T1 vs Gen.G?", "Gen.G", ("NO", "Gen.G")),
    ("LoL: T1 vs Gen.G (BO5) - LCK Finals", "T1", ("YES", "T1")),
    ("LoL: T1 vs Gen.G (BO5) - LCK Finals", "Gen.G", ("NO", "Gen.G")),
    ("LoL: Hanwha Life Esports vs Dplus KIA", "HLE", ("YES", "Hanwha Life Esports")),
    ("Will T1 beat Gen.G?", "Gen.G", ("NO", "Gen.G")),
    ("Will T1 win Worlds 2025?", "T1", ("YES", "T1")),
    ("Will T1 win against Gen.G?", "Gen.G", None),
    # "al" (Anyone's Legend) must not match inside "Team Whale"
    ("Team Whale vs Anyone's Legend", "al", ("NO", "Anyone's Legend")),
])
def test_esports_outcome_mapping(esports, question, winner, expected):
    assert esports._determine_market_outcome(make_market(question), winner) == expected


class FakeLoLClient:
    def __init__(self, game):
        self.game = game
        self.calls = []
        self.closed = False

    async def get_live_game(self, names_a, names_b):
        self.calls.append((list(names_a), list(names_b)))
        return self.game

    async def close(self):
        self.closed = True


# Gen.G far ahead in game 3; lolesports returns team A (T1) first, under its own name
GENG_STOMP = lol_state(
    team1="T1", team2="Gen.G Esports", gold_difference=-15000, xp_difference=-8000,
    team1_kills=4, team2_kills=20, team1_towers=1, team2_towers=9, team1_inhibitors=0,
    team2_inhibitors=2, team1_dragons=0, team2_dragons=4, team2_dragon_soul=True,
    team1_barons=0, team2_barons=1, first_tower_team="team2", first_dragon_team="team2",
)


def live_game(best_of=5, t1_wins=0, geng_wins=2, game_number=3, state=GENG_STOMP):
    match = lolesports.LiveMatch(
        event_id="ev", match_id="m", team1_id="t1", team1_name="T1", team2_id="geng",
        team2_name="Gen.G Esports", best_of=best_of, team1_wins=t1_wins, team2_wins=geng_wins,
    )
    return lolesports.LiveGame(match=match, game_number=game_number, state=state)


async def test_esports_evaluate_fetches_state(esports):
    client = FakeLoLClient(live_game())
    esports._client = client
    market = make_market("LoL: T1 vs Gen.G (BO5) - LCK Finals")

    signal = await esports.evaluate(StrategyContext(market=market))

    assert signal is not None
    assert signal.token_id == market.no_token.token_id
    assert signal.confirmed_value == "Gen.G"
    assert signal.outcome_is_final is False
    names_a, names_b = client.calls[0]
    assert "T1" in names_a and "gen.g" in names_b


@pytest.mark.parametrize("question, game, fires", [
    # series market: only when the leader is on match point
    ("LoL: T1 vs Gen.G (BO5)", live_game(geng_wins=2), True),
    ("LoL: T1 vs Gen.G (BO5)", live_game(geng_wins=1), False),
    ("LoL: T1 vs Gen.G (BO3)", live_game(best_of=3, geng_wins=1, game_number=2), True),
    ("LoL: T1 vs Gen.G (BO1)", live_game(best_of=1, geng_wins=0, game_number=1), True),
    ("LoL: T1 vs Gen.G", live_game(best_of=0, geng_wins=2), False),
    # single game market
    ("LoL: T1 vs Gen.G - Game 3 Winner", live_game(geng_wins=0), True),
    ("LoL: T1 vs Gen.G - Game 2 Winner", live_game(geng_wins=0), False),
])
async def test_esports_trades_only_games_that_settle_the_market(esports, question, game, fires):
    esports._client = FakeLoLClient(game)
    signal = await esports.evaluate(StrategyContext(market=make_market(question)))
    assert (signal is not None) == fires


async def test_esports_fetch_is_rate_limited(esports):
    client = FakeLoLClient(None)
    esports._client = client
    market = make_market("LoL: T1 vs Gen.G")

    await esports._poll_live_game(market)
    await esports._poll_live_game(market)
    assert len(client.calls) == 1

    esports._polled_games[market.id] = (0.0, None)
    await esports._poll_live_game(market)
    assert len(client.calls) == 2


async def test_esports_close_closes_client(esports):
    client = FakeLoLClient(None)
    esports._client = client
    await esports.close()
    assert client.closed and esports._client is None


# lolesports parsing

T1_ID = "98767991853197861"
GENG_ID = "100725845018863243"

LIVE = {"data": {"schedule": {"events": [
    {
        "id": "ev-other", "state": "inProgress", "type": "match",
        "league": {"name": "LCK Challengers", "slug": "lck_challengers_league"},
        "match": {"id": "m-academy", "teams": [
            {"id": "a1", "name": "T1 Esports Academy", "code": "T1A", "slug": "t1-esports-academy"},
            {"id": "a2", "name": "Gen.G Global Academy", "code": "GGA", "slug": "gen-g-global-academy"},
        ]},
    },
    {
        "id": "ev-lck", "state": "inProgress", "type": "match",
        "league": {"name": "LCK", "slug": "lck"},
        "match": {
            "id": "m-lck",
            "strategy": {"type": "bestOf", "count": 5},
            "teams": [
                {"id": GENG_ID, "name": "Gen.G", "code": "GEN", "slug": "gen-g",
                 "result": {"gameWins": 1}},
                {"id": T1_ID, "name": "T1", "code": "T1", "slug": "t1", "result": {"gameWins": 0}},
            ],
            "games": [
                {"number": 1, "id": "g1", "state": "completed"},
                {"number": 2, "id": "g2", "state": "inProgress",
                 "teams": [{"id": T1_ID, "side": "blue"}, {"id": GENG_ID, "side": "red"}]},
                {"number": 3, "id": "g3", "state": "unstarted"},
            ],
        },
    },
]}}}


def team_frame(gold, kills, towers, inhibs, barons, dragons, health):
    return {
        "totalGold": gold, "totalKills": kills, "towers": towers, "inhibitors": inhibs,
        "barons": barons, "dragons": dragons,
        "participants": [{"participantId": i, "currentHealth": h, "maxHealth": 2000}
                         for i, h in enumerate(health, 1)],
    }


FIRST_WINDOW = {
    "esportsGameId": "g2",
    "frames": [
        {"rfc460Timestamp": "2025-06-01T10:00:00.000Z", "gameState": "in_game",
         "blueTeam": team_frame(2500, 0, 0, 0, 0, [], [600] * 5),
         "redTeam": team_frame(2500, 0, 0, 0, 0, [], [600] * 5)},
    ],
}

LATEST_WINDOW = {
    "esportsGameId": "g2",
    "gameMetadata": {
        "blueTeamMetadata": {"esportsTeamId": T1_ID},
        "redTeamMetadata": {"esportsTeamId": GENG_ID},
    },
    "frames": [
        {"rfc460Timestamp": "2025-06-01T10:31:59.000Z", "gameState": "in_game",
         "blueTeam": team_frame(50000, 9, 3, 0, 0, ["ocean"], [1000] * 5),
         "redTeam": team_frame(60000, 20, 8, 1, 1, ["infernal"], [1000] * 5)},
        {"rfc460Timestamp": "2025-06-01T10:32:00.000Z", "gameState": "in_game",
         "blueTeam": team_frame(50500, 10, 3, 0, 0, ["ocean"], [0, 0, 900, 1200, 1500]),
         "redTeam": team_frame(62000, 21, 9, 2, 1,
                               ["infernal", "mountain", "cloud", "hextech", "elder"],
                               [800, 0, 1000, 1000, 1000])},
    ],
}


def test_find_live_match_orients_teams_and_skips_academy():
    match = lolesports.find_live_match(LIVE, ["T1"], ["Gen.G"])
    assert match is not None
    assert match.match_id == "m-lck"
    assert (match.team1_id, match.team1_name) == (T1_ID, "T1")
    assert (match.team2_id, match.team2_name) == (GENG_ID, "Gen.G")
    assert (match.best_of, match.team1_wins, match.team2_wins) == (5, 0, 1)
    assert lolesports.current_game(match.games)["id"] == "g2"

    flipped = lolesports.find_live_match(LIVE, ["geng", "gen.g"], ["t1"])
    assert flipped.team1_id == GENG_ID

    assert lolesports.find_live_match(LIVE, ["T1"], ["Hanwha Life Esports"]) is None
    assert lolesports.find_live_match({}, ["T1"], ["Gen.G"]) is None


def test_team_matches_name_code_and_slug():
    geng = {"id": "1", "name": "Gen.G", "code": "GEN", "slug": "gen-g"}
    hle = {"id": "2", "name": "Hanwha Life Esports", "code": "HLE", "slug": "hanwha-life-esports"}
    assert lolesports.team_matches("gen.g", geng)
    assert lolesports.team_matches("GEN", geng)
    assert lolesports.team_matches("Hanwha Life", hle)
    assert lolesports.team_matches("hle", hle)
    assert not lolesports.team_matches("T1", {"name": "T1 Esports Academy", "code": "T1A"})
    assert not lolesports.team_matches("", geng)


def test_game_start_needs_start_of_game_frame():
    assert lolesports.game_start_from_window(FIRST_WINDOW) == datetime(2025, 6, 1, 10, 0, tzinfo=UTC)
    assert lolesports.game_start_from_window(LATEST_WINDOW) is None
    assert lolesports.game_start_from_window({}) is None


def test_parse_window_into_match_state():
    match = lolesports.find_live_match(LIVE, ["T1"], ["Gen.G"])
    start = lolesports.game_start_from_window(FIRST_WINDOW)

    state = lolesports.parse_window(LATEST_WINDOW, match, start)

    assert state.team1 == "T1" and state.team2 == "Gen.G"
    assert state.team1_side == "blue"
    assert state.status == "live"
    assert state.source == "lolesports"
    assert state.game_time_minutes == pytest.approx(32.0)
    assert state.gold_difference == 50500 - 62000
    assert (state.team1_kills, state.team2_kills) == (10, 21)
    assert (state.team1_towers, state.team2_towers) == (3, 9)
    assert (state.team1_inhibitors, state.team2_inhibitors) == (0, 2)
    assert (state.team1_barons, state.team2_barons) == (0, 1)
    assert (state.team1_dragons, state.team2_dragons) == (1, 4)
    assert not state.team1_dragon_soul and state.team2_dragon_soul
    assert (state.team1_alive, state.team2_alive) == (3, 4)
    assert state.timestamp == datetime(2025, 6, 1, 10, 32, tzinfo=UTC)


def test_parse_window_from_red_side_and_finished():
    match = lolesports.find_live_match(LIVE, ["Gen.G"], ["T1"])
    start = lolesports.game_start_from_window(FIRST_WINDOW)
    window = {**LATEST_WINDOW, "frames": [{**LATEST_WINDOW["frames"][-1], "gameState": "finished"}]}

    state = lolesports.parse_window(window, match, start)

    assert state.team1 == "Gen.G" and state.team1_side == "red"
    assert state.gold_difference == 62000 - 50500
    assert state.team1_dragon_soul
    assert state.status == "finished"


def test_parse_window_falls_back_to_game_sides():
    match = lolesports.find_live_match(LIVE, ["T1"], ["Gen.G"])
    start = lolesports.game_start_from_window(FIRST_WINDOW)
    game = lolesports.current_game(match.games)
    window = {key: value for key, value in LATEST_WINDOW.items() if key != "gameMetadata"}

    assert lolesports.parse_window(window, match, start) is None
    state = lolesports.parse_window(window, match, start, lolesports.blue_team_from_game(game))
    assert state.team1_side == "blue"


def test_parse_event_games():
    details = {"data": {"event": {"match": {"games": [{"id": "g1", "state": "inProgress"}]}}}}
    assert lolesports.current_game(lolesports.parse_event_games(details))["id"] == "g1"
    assert lolesports.parse_event_games({}) == []


def test_window_start_is_rounded_to_ten_seconds():
    now = datetime(2025, 6, 1, 10, 32, 47, 500000, tzinfo=UTC)
    assert lolesports.window_start(now, 20) == "2025-06-01T10:32:20.000Z"
    assert lolesports.window_start(now, 60) == "2025-06-01T10:31:40.000Z"


async def test_client_get_match_state_offline(monkeypatch):
    client = lolesports.LoLEsportsClient()
    requests = []

    async def fake_get_json(url, params=None, api=False):
        requests.append((url, params, api))
        if url.endswith("/getLive"):
            return LIVE
        if url.endswith("/window/g2") and not params:
            return FIRST_WINDOW
        if url.endswith("/window/g2"):
            return LATEST_WINDOW
        return None

    monkeypatch.setattr(client, "_get_json", fake_get_json)

    state = await client.get_match_state(["T1"], ["Gen.G"])
    assert state is not None and state.team1 == "T1"
    assert requests[0][2] is True  # getLive carries the API key

    game = await client.get_live_game(["T1"], ["Gen.G"])
    assert game.game_number == 2 and game.match.best_of == 5

    # the game start is fetched once per game
    await client.get_match_state(["T1"], ["Gen.G"])
    first_windows = [r for r in requests if r[0].endswith("/window/g2") and not r[1]]
    assert len(first_windows) == 1

    assert await client.get_match_state(["T1"], ["Hanwha Life Esports"]) is None
    await client.close()
