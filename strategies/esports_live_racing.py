"""
Live betting on League of Legends matches using a win-probability model.

The model turns live game state (gold, towers, dragons, baron, kills, XP,
players alive) into a win probability. Entry thresholds are deliberately
conservative: by default we need 95%+ win probability, a 10k gold lead and a
5 tower lead before buying.

Match data comes from the free LoL Esports API (Riot, ~5-15s delay).
PandaScore is too slow for this at 20-30s.
"""
from __future__ import annotations
import logging
import re
import time
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Optional

from models.domain import (
    Market, Position, StrategySignal, StrategyType,
    OrderSide, MarketCategory, LoLMatchState, SignalStrength
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import EsportsLiveRacingConfig
from connectors.data_sources.lolesports import LiveGame, LoLEsportsClient


logger = logging.getLogger(__name__)


# Gold lead multiplier by game phase (minutes). An early lead snowballs, a late
# one can be thrown in a single fight.
GOLD_TIME_COEFFICIENTS = {
    (0, 15): 1.5,      # early game
    (15, 20): 1.2,     # mid-early
    (20, 25): 1.0,     # mid game, baseline
    (25, 30): 0.85,    # mid-late
    (30, 35): 0.7,     # late game
    (35, 40): 0.6,     # very late
    (40, 999): 0.5,    # ultra late, very volatile
}

# Win-rate shift per 1k gold lead at 20-25 min, from Oracle's Elixir data
GOLD_PER_K_WIN_RATE_DELTA = 0.03

# Dragons
DRAGON_BASE_WEIGHT = 0.02         # per stacked dragon (first 3 only)
DRAGON_SOUL_WEIGHT = 0.15
ELDER_DRAGON_WEIGHT = 0.25        # elder buff active

# Baron
BARON_KILL_WEIGHT = 0.04          # per baron taken, buff or not
BARON_BUFF_WEIGHT = 0.18          # buff currently active on the team
BARON_BUFF_PER_PLAYER = 0.03      # extra per player holding the buff

# Towers, per structure
OUTER_TOWER_WEIGHT = 0.02
INNER_TOWER_WEIGHT = 0.03
INHIB_TOWER_WEIGHT = 0.04
INHIBITOR_WEIGHT = 0.05

HERALD_WEIGHT = 0.02

# Per kill of difference
KILL_WEIGHT = 0.005

# Per 1000 XP of difference
XP_PER_K_WEIGHT = 0.01

# Blue side historically wins ~51%
BLUE_SIDE_ADVANTAGE = 0.01

# First-objective win rates, stored as the delta from 50%
FIRST_OBJECTIVES_DELTA = {
    "first_blood": 0.02,    # 52% -> +2%
    "first_tower": 0.08,    # 58% -> +8%
    "first_dragon": 0.06,   # 56% -> +6%
    "first_herald": 0.04,   # 54% -> +4%
    "first_baron": 0.24,    # 74% -> +24%
}

# Per extra player alive, e.g. during a teamfight
ALIVE_PLAYER_WEIGHT = 0.04


@dataclass
class WinProbabilityResult:
    team1_probability: float
    team2_probability: float
    confidence_level: str  # "consider", "strong", "safe", "near_certain"
    leading_team: str
    factors: dict[str, float]
    red_flags: list[str]


class LoLWinProbabilityModel:
    """
    Additive win-probability model for pro LoL games.

    Weights come from stats on professional matches (Oracle's Elixir, Riot
    API, Leaguepedia). Each factor shifts team1's probability away from 50%.
    """

    def calculate(self, state: LoLMatchState) -> WinProbabilityResult:
        """Win probability for both teams, plus the per-factor breakdown."""

        factors: dict[str, float] = {}
        red_flags: list[str] = []

        team1_prob = 0.5

        gold_delta = self._calculate_gold_factor(
            state.gold_difference,
            state.game_time_minutes
        )
        factors["gold_difference"] = gold_delta
        team1_prob += gold_delta

        tower_delta = self._calculate_tower_factor(state)
        factors["towers"] = tower_delta
        team1_prob += tower_delta

        dragon_delta = self._calculate_dragon_factor(state)
        factors["dragons"] = dragon_delta
        team1_prob += dragon_delta

        baron_delta = self._calculate_baron_factor(state)
        factors["baron"] = baron_delta
        team1_prob += baron_delta

        herald_delta = (state.team1_heralds - state.team2_heralds) * HERALD_WEIGHT
        factors["heralds"] = herald_delta
        team1_prob += herald_delta

        kills_diff = state.team1_kills - state.team2_kills
        kills_delta = kills_diff * KILL_WEIGHT
        factors["kills"] = kills_delta
        team1_prob += kills_delta

        xp_delta = (state.xp_difference / 1000) * XP_PER_K_WEIGHT
        factors["xp"] = xp_delta
        team1_prob += xp_delta

        # Players alive, only differs while a teamfight is going on
        alive_diff = state.team1_alive - state.team2_alive
        if alive_diff != 0:
            alive_delta = alive_diff * ALIVE_PLAYER_WEIGHT
            factors["alive_players"] = alive_delta
            team1_prob += alive_delta

        if state.team1_side.lower() == "blue":
            factors["map_side"] = BLUE_SIDE_ADVANTAGE
            team1_prob += BLUE_SIDE_ADVANTAGE
        else:
            factors["map_side"] = -BLUE_SIDE_ADVANTAGE
            team1_prob -= BLUE_SIDE_ADVANTAGE

        first_obj_delta = self._calculate_first_objectives_factor(state)
        factors["first_objectives"] = first_obj_delta
        team1_prob += first_obj_delta

        red_flags = self._detect_red_flags(state, team1_prob)

        team1_prob = max(0.01, min(0.99, team1_prob))
        team2_prob = 1.0 - team1_prob

        if team1_prob >= team2_prob:
            leading_team = state.team1
            lead_prob = team1_prob
        else:
            leading_team = state.team2
            lead_prob = team2_prob

        confidence_level = self._determine_confidence_level(lead_prob)

        return WinProbabilityResult(
            team1_probability=team1_prob,
            team2_probability=team2_prob,
            confidence_level=confidence_level,
            leading_team=leading_team,
            factors=factors,
            red_flags=red_flags,
        )

    def _calculate_gold_factor(self, gold_diff: int, game_time: float) -> float:
        """
        Gold lead contribution, scaled by game phase.

        An early lead matters more because it snowballs; late in the game a
        single teamfight can flip it.
        """
        time_coeff = 1.0
        for (t_min, t_max), coeff in GOLD_TIME_COEFFICIENTS.items():
            if t_min <= game_time < t_max:
                time_coeff = coeff
                break

        # +3% per 1k gold at baseline, times the phase multiplier
        gold_k = gold_diff / 1000
        base_delta = gold_k * GOLD_PER_K_WIN_RATE_DELTA

        return base_delta * time_coeff

    def _calculate_tower_factor(self, state: LoLMatchState) -> float:
        """
        Tower and inhibitor contribution.

        We only get a tower count, not which towers fell, so each one gets the
        average of the outer/inner/inhib weights (3 of each per side).
        """
        tower_diff = state.team1_towers - state.team2_towers

        avg_tower_weight = (OUTER_TOWER_WEIGHT + INNER_TOWER_WEIGHT + INHIB_TOWER_WEIGHT) / 3
        tower_delta = tower_diff * avg_tower_weight

        inhib_diff = state.team1_inhibitors - state.team2_inhibitors
        inhib_delta = inhib_diff * INHIBITOR_WEIGHT

        return tower_delta + inhib_delta

    def _calculate_dragon_factor(self, state: LoLMatchState) -> float:
        """
        Dragon contribution: small bonus per stack, a big one for soul and a
        bigger one for an active Elder buff, which usually ends the game.
        """
        delta = 0.0

        # Only the first 3 dragons count as stacks
        t1_stacks = min(state.team1_dragons, 3)
        t2_stacks = min(state.team2_dragons, 3)
        delta += (t1_stacks - t2_stacks) * DRAGON_BASE_WEIGHT

        if state.team1_dragon_soul:
            delta += DRAGON_SOUL_WEIGHT
        if state.team2_dragon_soul:
            delta -= DRAGON_SOUL_WEIGHT

        if state.team1_elder_dragon:
            delta += ELDER_DRAGON_WEIGHT
        if state.team2_elder_dragon:
            delta -= ELDER_DRAGON_WEIGHT

        return delta

    def _calculate_baron_factor(self, state: LoLMatchState) -> float:
        """
        Baron contribution: a small bonus per baron taken, plus a larger one
        while the buff is active, scaled by how many players hold it.
        """
        delta = 0.0

        baron_diff = state.team1_barons - state.team2_barons
        delta += baron_diff * BARON_KILL_WEIGHT

        if state.team1_baron_buff:
            delta += BARON_BUFF_WEIGHT
            delta += state.team1_baron_buff_players * BARON_BUFF_PER_PLAYER
        if state.team2_baron_buff:
            delta -= BARON_BUFF_WEIGHT
            delta -= state.team2_baron_buff_players * BARON_BUFF_PER_PLAYER

        return delta

    def _calculate_first_objectives_factor(self, state: LoLMatchState) -> float:
        """Bonus for first blood, tower, dragon, herald and baron."""
        delta = 0.0

        if state.first_blood_team == "team1":
            delta += FIRST_OBJECTIVES_DELTA["first_blood"]
        elif state.first_blood_team == "team2":
            delta -= FIRST_OBJECTIVES_DELTA["first_blood"]

        if state.first_tower_team == "team1":
            delta += FIRST_OBJECTIVES_DELTA["first_tower"]
        elif state.first_tower_team == "team2":
            delta -= FIRST_OBJECTIVES_DELTA["first_tower"]

        if state.first_dragon_team == "team1":
            delta += FIRST_OBJECTIVES_DELTA["first_dragon"]
        elif state.first_dragon_team == "team2":
            delta -= FIRST_OBJECTIVES_DELTA["first_dragon"]

        if state.first_herald_team == "team1":
            delta += FIRST_OBJECTIVES_DELTA["first_herald"]
        elif state.first_herald_team == "team2":
            delta -= FIRST_OBJECTIVES_DELTA["first_herald"]

        if state.first_baron_team == "team1":
            delta += FIRST_OBJECTIVES_DELTA["first_baron"]
        elif state.first_baron_team == "team2":
            delta -= FIRST_OBJECTIVES_DELTA["first_baron"]

        return delta

    def _detect_red_flags(self, state: LoLMatchState, team1_prob: float) -> list[str]:
        """Spot game states where a comeback is realistic, which lowers our confidence."""
        flags = []

        team1_leading = team1_prob > 0.5
        team1_behind = not team1_leading

        if team1_behind:
            trailing_soul, leading_soul = state.team1_dragon_soul, state.team2_dragon_soul
        else:
            trailing_soul, leading_soul = state.team2_dragon_soul, state.team1_dragon_soul

        # Elder is about to spawn and the trailing team could take it
        if state.game_time_minutes >= 35:
            if trailing_soul:
                pass  # has soul, Elder could be decisive
            elif not leading_soul:
                flags.append("Elder Drake up - comeback potential")

        # Baron is up and the trailing team has more players alive
        if state.game_time_minutes >= 20:
            if team1_behind and state.team1_alive > state.team2_alive:
                flags.append("Numbers advantage for losing team near Baron")
            if (not team1_behind) and state.team2_alive > state.team1_alive:
                flags.append("Numbers advantage for losing team near Baron")

        # A lead under 3k gold after 30 min is easy to lose
        if state.game_time_minutes >= 30:
            gold_k = abs(state.gold_difference) / 1000
            if gold_k < 3:
                flags.append("Small gold lead in late game - volatile")

        if team1_behind and state.team1_elder_dragon:
            flags.append("Losing team has Elder - high comeback chance")
        if (not team1_behind) and state.team2_elder_dragon:
            flags.append("Losing team has Elder - high comeback chance")

        if team1_behind and state.team1_baron_buff:
            flags.append("Losing team has Baron buff - siege incoming")
        if (not team1_behind) and state.team2_baron_buff:
            flags.append("Losing team has Baron buff - siege incoming")

        return flags

    def _determine_confidence_level(self, lead_prob: float) -> str:
        """
        Map the leader's win probability to a confidence bucket.

        70%+ is "consider" (reduced size), 85%+ "strong" (normal size), 93%+
        "safe" (full size) and 98%+ "near_certain".
        """
        if lead_prob >= 0.98:
            return "near_certain"
        elif lead_prob >= 0.93:
            return "safe"
        elif lead_prob >= 0.85:
            return "strong"
        elif lead_prob >= 0.70:
            return "consider"
        else:
            return "no_bet"


# Short key -> names as they show up in market questions
LOL_TEAM_ALIASES = {
    # LCK (Korea)
    "t1": ["sk telecom t1", "skt", "skt t1"],
    "geng": ["gen.g", "gen g", "samsung galaxy"],
    "drx": ["drx", "dragon x"],
    "kt": ["kt rolster", "kt"],
    "dk": ["damwon", "damwon kia", "dwg", "dplus kia"],
    "hle": ["hanwha life esports", "hanwha"],
    "kdf": ["kwangdong freecs", "freecs"],
    "ns": ["nongshim redforce", "nongshim"],
    "bro": ["fredit brion", "brion"],
    "lsb": ["liiv sandbox", "sandbox"],

    # LPL (China)
    "jdg": ["jd gaming", "jingdong"],
    "blg": ["bilibili gaming", "bilibili"],
    "weibo": ["weibo gaming", "suning"],
    "tes": ["top esports", "topsports"],
    "edg": ["edward gaming", "edg"],
    "rng": ["royal never give up", "royal"],
    "lng": ["lng esports", "lng"],
    "wbg": ["weibo gaming"],
    "omg": ["oh my god", "omg"],
    "ig": ["invictus gaming"],
    "fpx": ["funplus phoenix"],
    "ra": ["rare atom"],
    "al": ["anyone's legend"],

    # LEC (Europe)
    "fnatic": ["fnc", "fnatic"],
    "g2": ["g2 esports"],
    "mad": ["mad lions"],
    "rge": ["rogue"],
    "vit": ["team vitality", "vitality"],
    "bds": ["team bds"],
    "sk": ["sk gaming"],
    "ast": ["astralis"],
    "xl": ["excel esports", "excel"],
    "koi": ["koi"],

    # LCS (North America)
    "c9": ["cloud9", "cloud 9"],
    "tl": ["team liquid", "liquid"],
    "100t": ["100 thieves"],
    "eg": ["evil geniuses"],
    "fly": ["flyquest"],
    "tsm": ["tsm"],
    "dig": ["dignitas"],
    "imt": ["immortals"],
    "gg": ["golden guardians"],
    "clg": ["counter logic gaming"],

    # LJL (Japan)
    "dfm": ["detonation focusme", "detonation"],

    # PCS (Pacific)
    "psg": ["psg talon"],
    "cfp": ["cfp"],

    # VCS (Vietnam)
    "gam": ["gam esports"],

    # CBLOL (Brazil)
    "loud": ["loud"],
    "pn": ["pain gaming", "pain"],
}

# League/event names that mark a LoL market on their own
LOL_PATTERNS = [
    r"\blol\b",
    r"league of legends",
    r"\bworlds\s*\d{4}\b",
    r"\blck\b",
    r"\blec\b",
    r"\blpl\b",
    r"\blcs\b",
    r"\bmsi\b",
    r"mid-?season\s+invitational",
]

# Other games played by the same orgs (T1, G2, Fnatic, Team Liquid...), so a
# team name alone doesn't make a market LoL
OTHER_GAME_PATTERNS = [
    r"counter[\s-]?strike",
    r"\bcs2\b",
    r"\bcs:?go\b",
    r"valorant",
    r"\bdota\b",
    r"overwatch",
    r"rocket league",
    r"call of duty",
    r"rainbow six",
    r"\bpubg\b",
    r"fortnite",
    r"apex legends",
    r"mobile legends",
    r"starcraft",
    r"\biem\b",
    r"\bvct\b",
]


def _clean_team_name(name: str, first: bool) -> str:
    """
    Trim a team name cut out of a question.

    The first team can carry a game prefix ("LoL: T1"), the last one a tail
    ("Gen.G (BO5) - LCK Finals", "Gen.G: who wins?").
    """
    if first:
        name = name.rsplit(":", 1)[-1]
    name = re.split(r":|\s\(|\s-\s|\s(?:on|in|at)\s", name, maxsplit=1, flags=re.IGNORECASE)[0]
    return name.strip(" ?")


class EsportsLiveRacingStrategy(BaseStrategy):
    """
    Live LoL strategy that only enters when the result is close to certain.

    All three thresholds must hold (configurable): 95%+ win probability, a 10k
    gold lead and a 5 tower lead.

    Matchup markets are mutually exclusive: if T1 is winning we buy YES on T1
    and NO on Gen.G, with the same size on both.
    """

    APPLICABLE_CATEGORIES = {MarketCategory.ESPORTS, MarketCategory.OTHER}

    def __init__(self, config: EsportsLiveRacingConfig):
        super().__init__("EsportsLiveRacing", StrategyType.ESPORTS_LIVE_RACING)
        self.config = config

        self._win_prob_model = LoLWinProbabilityModel()
        self._match_states: dict[str, LoLMatchState] = {}
        self._triggered_markets: set[str] = set()

        # Created on the first lookup
        self._client: Optional[LoLEsportsClient] = None
        # market_id -> (monotonic time of the lookup, game found)
        self._polled_games: dict[str, tuple[float, Optional[LiveGame]]] = {}

        self._min_confidence = float(config.min_confidence)  # default 0.95
        self._min_gold_lead = config.min_gold_lead_lol  # default 10000
        self._min_towers_lead = config.min_towers_lead_lol  # default 5

        logger.info(
            f"Esports triggers initialized: min_confidence={self._min_confidence:.0%}, "
            f"min_gold={self._min_gold_lead}, min_towers={self._min_towers_lead}"
        )

    def is_applicable(self, market: Market) -> bool:
        """Only LoL markets, and only if "lol" is in config.games (the only game supported)."""
        if "lol" not in self.config.games:
            return False
        return self._is_lol_market(market.question, market.tags, market.category)

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        match_state: Optional[LoLMatchState] = context.extra_data.get("lol_match_state")
        if not match_state:
            match_state = self._match_states.get(market.id)
        live_game: Optional[LiveGame] = None
        if not match_state:
            live_game = await self._poll_live_game(market)
            match_state = live_game.state if live_game else None

        if not match_state:
            return None

        if match_state.status != "live":
            return None

        result = self._win_prob_model.calculate(match_state)

        win_prob = max(result.team1_probability, result.team2_probability)
        if win_prob < self._min_confidence:
            logger.debug(
                f"LoL {market.slug}: prob={win_prob:.1%} < threshold {self._min_confidence:.0%}"
            )
            return None

        gold_lead = abs(match_state.gold_difference)
        if gold_lead < self._min_gold_lead:
            logger.debug(
                f"LoL {market.slug}: gold_lead={gold_lead} < threshold {self._min_gold_lead}"
            )
            return None

        tower_diff = abs(match_state.team1_towers - match_state.team2_towers)
        if tower_diff < self._min_towers_lead:
            logger.debug(
                f"LoL {market.slug}: tower_diff={tower_diff} < threshold {self._min_towers_lead}"
            )
            return None

        # One red flag is tolerated, two or more means a comeback is plausible
        if len(result.red_flags) >= 2:
            logger.info(
                f"LoL {market.slug}: multiple red flags detected: {result.red_flags}, skipping"
            )
            return None

        mapped = self._determine_market_outcome(market, result.leading_team)
        if mapped is None:
            logger.debug(f"Cannot map winner {result.leading_team} to market outcome")
            return None
        outcome, winner_in_question = mapped

        if live_game is not None and not self._game_settles_market(
            market.question, live_game, result.leading_team == match_state.team1
        ):
            logger.debug(
                f"LoL {market.slug}: game {live_game.game_number} doesn't decide this market "
                f"(best of {live_game.match.best_of}, "
                f"{live_game.match.team1_wins}-{live_game.match.team2_wins}), skipping"
            )
            return None

        confidence = Decimal(str(min(win_prob, 0.99)))

        # Anything past the thresholds above is already very strong
        signal_strength = SignalStrength.VERY_STRONG

        if outcome == "YES":
            token_id = market.yes_token.token_id
            target_price = market.yes_price
        else:
            token_id = market.no_token.token_id
            target_price = market.no_price

        self._triggered_markets.add(market.id)

        # Other markets on the same matchup get the opposite side
        related_market_ids: list[str] = []
        enable_no_signals = False

        if self.config.use_mutual_exclusivity and context.related_markets:
            related_market_ids = [m.id for m in context.related_markets if m.id != market.id]
            if related_market_ids:
                enable_no_signals = True
                logger.info(
                    f"Esports mutual exclusivity: {len(related_market_ids)} related markets for {market.slug}"
                )

        factors_str = ", ".join(f"{k}={v:+.2f}" for k, v in result.factors.items() if abs(v) > 0.01)
        logger.info(
            f"LoL signal: {market.slug} -> {outcome} "
            f"(prob={win_prob:.1%}, gold={gold_lead/1000:+.1f}k, towers={tower_diff}, "
            f"factors: {factors_str})"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=OrderSide.BUY,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=confidence,
            signal_strength=signal_strength,
            reason=(
                f"LoL Win Prob: {win_prob:.1%} (threshold: {self._min_confidence:.0%}), "
                f"Gold: {match_state.gold_difference/1000:+.1f}k (threshold: {self._min_gold_lead/1000:.0f}k), "
                f"Towers: {tower_diff} (threshold: {self._min_towers_lead})"
            ),
            data_sources=[match_state.source],
            source_agreement=1,
            requires_hedge=False,
            related_markets=related_market_ids,
            no_signals_for_related=enable_no_signals,
            confirmed_value=winner_in_question,
            outcome_is_final=False,  # the game is still being played
        )

    async def _poll_live_game(self, market: Market) -> Optional[LiveGame]:
        """
        Fetch the live game between the two teams in the question from lolesports.

        At most one fetch per market every poll_interval_seconds; in between the
        last result is reused.
        """
        now = time.monotonic()
        cached = self._polled_games.get(market.id)
        if cached and now - cached[0] < self.config.poll_interval_seconds:
            return cached[1]
        self._polled_games[market.id] = (now, None)

        teams = self._extract_matchup(market.question)
        if teams is None or "lolesports" not in self.config.data_sources:
            return None

        if self._client is None:
            self._client = LoLEsportsClient()

        team_a, team_b = teams
        game = await self._client.get_live_game(
            self._team_name_variants(team_a), self._team_name_variants(team_b)
        )
        if game is not None:
            # The client puts team A first. Use the names as the question writes
            # them so _determine_market_outcome maps the leader without guessing.
            game = replace(game, state=replace(game.state, team1=team_a, team2=team_b))

        self._polled_games[market.id] = (now, game)
        return game

    def _game_settles_market(self, question: str, game: LiveGame, leader_is_team1: bool) -> bool:
        """
        Whether winning the current game also wins this market.

        The model scores a single game. A "Game N" market is settled by game N
        only; a series market (BO3, BO5) only when the leader is on match point.
        """
        game_in_question = re.search(r"\bgame\s*(\d+)\b", question, re.IGNORECASE)
        if game_in_question:
            return int(game_in_question.group(1)) == game.game_number

        match = game.match
        if match.best_of <= 0:
            return False
        leader_wins = match.team1_wins if leader_is_team1 else match.team2_wins
        return leader_wins + 1 >= match.best_of // 2 + 1

    def _team_name_variants(self, team: str) -> list[str]:
        """The name as written plus its known aliases ("gen.g" -> "geng", "gen g", ...)."""
        key = self._normalize_team_name(team)
        return [team, key] + LOL_TEAM_ALIASES.get(key, [])

    async def close(self) -> None:
        """Close the lolesports HTTP client. Call on shutdown."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    def _is_lol_market(
        self, question: str, tags: list[str], category: Optional[MarketCategory] = None
    ) -> bool:
        """
        Match LoL leagues/events in the question and tags, a matchup between two
        known LoL teams, or a known team in a market already tagged ESPORTS.

        A single team name isn't enough on its own: many aliases are common
        words ("fly", "royal", "loud") or other clubs ("psg"), and the big orgs
        also field CS2 and Valorant teams.
        """
        q_lower = question.lower()
        tags_lower = " ".join(tags).lower()
        combined = q_lower + " " + tags_lower

        for pattern in OTHER_GAME_PATTERNS:
            if re.search(pattern, combined, re.IGNORECASE):
                return False

        for pattern in LOL_PATTERNS:
            if re.search(pattern, combined, re.IGNORECASE):
                return True

        teams = self._extract_matchup(question)
        if teams is not None and all(self._mentions_lol_team(team) for team in teams):
            return True

        return category == MarketCategory.ESPORTS and self._mentions_lol_team(question)

    def _mentions_lol_team(self, text: str) -> bool:
        """True if a known LoL team name appears in text as whole words."""
        text = text.lower()
        for team_key, aliases in LOL_TEAM_ALIASES.items():
            for name in [team_key] + aliases:
                if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
                    return True
        return False

    def _extract_teams_from_question(self, question: str) -> list[tuple[str, bool]]:
        """
        Teams named in the question, as (name, is_yes_side).

        The first team is the YES side. For "A vs B" markets YES is team A,
        the first listed outcome, and team B is the NO side.
        """
        patterns = [
            r"will (.+?) beat (.+?)(?:\?|$)",
            r"will (.+?) win",
            r"(.+?) to win",
            r"(.+?) vs\.? (.+?)(?:\?|$)",
        ]

        for pattern in patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if not match:
                continue
            teams = [(_clean_team_name(match.group(1), first=True), True)]
            if match.lastindex is not None and match.lastindex >= 2:
                teams.append((_clean_team_name(match.group(2), first=False), False))
            return [(team, is_yes) for team, is_yes in teams if team]

        return []

    def _extract_matchup(self, question: str) -> Optional[tuple[str, str]]:
        """(team A, team B) if the question names two teams, else None."""
        teams = self._extract_teams_from_question(question)
        if len(teams) != 2:
            return None
        return teams[0][0], teams[1][0]

    def _determine_market_outcome(self, market: Market, winner_team: str) -> Optional[tuple[str, str]]:
        """
        Map the leading team to ("YES" or "NO", the team as written in the question).

        None if the question doesn't name the leader or it matches both teams.
        """
        question = market.question
        winner_lower = winner_team.lower()

        winner_normalized = self._normalize_team_name(winner_lower)
        teams_in_question = self._extract_teams_from_question(question)

        if teams_in_question:
            matches = [
                (team, is_yes) for team, is_yes in teams_in_question
                if self._teams_match(winner_normalized, self._normalize_team_name(team))
            ]
            if len(matches) != 1:
                return None
            team, is_yes = matches[0]
            return ("YES" if is_yes else "NO"), team

        # Wording we don't parse: fall back to spotting the winner's aliases.
        # Only when no team was parsed, otherwise "Will T1 win against Gen.G?"
        # would map a Gen.G lead to YES.
        for team_key, aliases in LOL_TEAM_ALIASES.items():
            if winner_normalized != team_key:
                continue
            for alias in [team_key] + aliases:
                found = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", question, re.IGNORECASE)
                if found:
                    return "YES", found.group(0)

        return None

    def _normalize_team_name(self, name: str) -> str:
        """Map a team name to its alias key, or return it lowercased if unknown."""
        name = name.lower().strip()
        for key, aliases in LOL_TEAM_ALIASES.items():
            if name in aliases or name == key:
                return key
        return name

    def _teams_match(self, team1: str, team2: str) -> bool:
        """Exact match or one name contains the other as whole words ("al" is not in "team whale")."""
        if team1 == team2:
            return True
        shorter, longer = sorted((team1, team2), key=len)
        if shorter and re.search(rf"(?<!\w){re.escape(shorter)}(?!\w)", longer):
            return True
        return False

    def update_match_state(self, market_id: str, state: LoLMatchState) -> None:
        self._match_states[market_id] = state

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"LoL live racing position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        self._match_states.pop(position.market_id, None)
        self._polled_games.pop(position.market_id, None)
        logger.info(f"LoL live racing position closed: {position.id}")
