"""
Live racing strategy for sports markets: buy the leader once the lead is near-safe.

Triggers and their historical win rates: NBA 20+ points in the last 5 minutes of
Q4 (98%), NFL 21+ points (3 TDs) in Q4 (98%), soccer 2+ goals after 75' (97%),
NHL 3+ goals with under 5 minutes left in P3 (96%), MLB 5+ runs in the 9th (94%).
Live scores come from FlashScore over WebSocket, free, with ~1-3s delay.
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
    OrderSide, MarketCategory, LiveScore, SportType, SignalStrength
)
from strategies.base import BaseStrategy, StrategyContext
from config.settings import SportsLiveRacingConfig
from connectors.data_sources.live_scores import LiveScoreAggregator, PLAYWRIGHT_AVAILABLE


logger = logging.getLogger(__name__)


@dataclass
class SportsTrigger:
    sport: SportType
    lead_threshold: int
    time_threshold: int
    period_threshold: int
    win_rate: float
    description: str


# Conservative on purpose: we only enter when the result is close to certain
SPORT_TRIGGERS = {
    SportType.NBA: SportsTrigger(
        sport=SportType.NBA,
        lead_threshold=20,  # was 15
        time_threshold=300,  # seconds, was 180
        period_threshold=4,
        win_rate=0.98,
        description="20+ lead with <5min in Q4"
    ),
    SportType.NFL: SportsTrigger(
        sport=SportType.NFL,
        lead_threshold=21,  # 3 TDs, was 17
        time_threshold=300,  # seconds
        period_threshold=4,
        win_rate=0.98,
        description="21+ lead (3 TD) with <5min in Q4"
    ),
    SportType.SOCCER: SportsTrigger(
        sport=SportType.SOCCER,
        lead_threshold=2,
        time_threshold=900,  # last 15 minutes, i.e. after 75' (was 80')
        period_threshold=2,
        win_rate=0.97,
        description="2+ goal lead after 75'"
    ),
    SportType.NHL: SportsTrigger(
        sport=SportType.NHL,
        lead_threshold=3,
        time_threshold=300,
        period_threshold=3,
        win_rate=0.96,
        description="3+ lead with <5min in P3"
    ),
    SportType.MLB: SportsTrigger(
        sport=SportType.MLB,
        lead_threshold=5,
        time_threshold=0,
        period_threshold=9,
        win_rate=0.94,
        description="5+ lead in 9th inning"
    ),
}

TEAM_ALIASES = {
    "lakers": ["los angeles lakers", "la lakers", "lal"],
    "celtics": ["boston celtics", "bos"],
    "warriors": ["golden state warriors", "gsw", "golden state"],
    "bulls": ["chicago bulls", "chi"],
    "heat": ["miami heat", "mia"],
    "nets": ["brooklyn nets", "bkn"],
    "knicks": ["new york knicks", "nyk"],
    "76ers": ["philadelphia 76ers", "phi", "sixers"],
    "bucks": ["milwaukee bucks", "mil"],
    "suns": ["phoenix suns", "phx"],
    "mavericks": ["dallas mavericks", "dal", "mavs"],
    "nuggets": ["denver nuggets", "den"],
    "clippers": ["los angeles clippers", "la clippers", "lac"],
    "chiefs": ["kansas city chiefs", "kc"],
    "eagles": ["philadelphia eagles", "phi eagles"],
    "bills": ["buffalo bills", "buf"],
    "cowboys": ["dallas cowboys", "dal cowboys"],
    "49ers": ["san francisco 49ers", "sf"],
    "ravens": ["baltimore ravens", "bal"],
    "lions": ["detroit lions", "det"],
    "man utd": ["manchester united", "man united", "mufc"],
    "man city": ["manchester city", "mcfc"],
    "liverpool": ["liverpool fc", "lfc"],
    "arsenal": ["arsenal fc", "afc"],
    "chelsea": ["chelsea fc", "cfc"],
    "real madrid": ["real madrid cf", "rma"],
    "barcelona": ["fc barcelona", "barca", "fcb"],
    "bayern": ["bayern munich", "bayern munchen", "fcb munich"],
    "psg": ["paris saint-germain", "paris sg"],
}


def _clean_team_name(name: str, first: bool) -> str:
    """
    Trim a team name cut out of a question.

    The first team can carry a league prefix ("NBA: Lakers"), the last one a
    tail ("Celtics (Game 7)", "Celtics on Jan 5", "Celtics: who wins?").
    """
    if first:
        name = name.rsplit(":", 1)[-1]
    name = re.split(r":|\s\(|\s-\s|\s(?:on|in|by)\s", name, maxsplit=1, flags=re.IGNORECASE)[0]
    name = re.sub(r"^the\s+", "", name.strip(" ?"), flags=re.IGNORECASE)
    return name.strip(" ?")


class SportsLiveRacingStrategy(BaseStrategy):
    """
    Live racing on sports markets with conservative triggers (see SPORT_TRIGGERS).

    Matchups are mutually exclusive: if the Lakers win we go YES on Lakers and
    NO on Celtics, with the same size on both sides.
    """

    APPLICABLE_CATEGORIES = {MarketCategory.SPORTS}

    def __init__(self, config: SportsLiveRacingConfig):
        super().__init__("SportsLiveRacing", StrategyType.SPORTS_LIVE_RACING)
        self.config = config

        self._monitored_markets: dict[str, Market] = {}
        self._live_scores: dict[str, LiveScore] = {}
        self._triggered_markets: set[str] = set()

        # Started on the first lookup, see _get_feed()
        self._feed: Optional[LiveScoreAggregator] = None
        # market_id -> (monotonic time of the lookup, score found)
        self._polled_scores: dict[str, tuple[float, Optional[LiveScore]]] = {}

        # Per-instance copy, so config overrides don't leak into SPORT_TRIGGERS
        self._triggers = {sport: replace(trigger) for sport, trigger in SPORT_TRIGGERS.items()}

        # Lead thresholds can be overridden from config
        if hasattr(config, 'min_lead_nba'):
            self._triggers[SportType.NBA].lead_threshold = config.min_lead_nba
        if hasattr(config, 'min_lead_nfl'):
            self._triggers[SportType.NFL].lead_threshold = config.min_lead_nfl
        if hasattr(config, 'min_lead_soccer'):
            self._triggers[SportType.SOCCER].lead_threshold = config.min_lead_soccer

        logger.info(
            f"Sports triggers initialized: NBA={self._triggers[SportType.NBA].lead_threshold}, "
            f"NFL={self._triggers[SportType.NFL].lead_threshold}, "
            f"Soccer={self._triggers[SportType.SOCCER].lead_threshold}"
        )

    def is_applicable(self, market: Market) -> bool:
        if market.category != MarketCategory.SPORTS:
            return False

        sport = self._detect_sport(market.question, market.tags)
        if sport == SportType.OTHER:
            return False

        if sport.value not in self.config.sports:
            return False

        return True

    async def evaluate(self, context: StrategyContext) -> Optional[StrategySignal]:
        market = context.market

        if not self.is_applicable(market):
            return None

        if market.id in self._triggered_markets:
            return None

        live_score = context.extra_data.get("live_score")
        if not live_score:
            live_score = self._live_scores.get(market.id)
        if not live_score:
            live_score = await self._poll_live_score(market)

        if not live_score:
            return None

        if live_score.status != "live":
            return None

        trigger_result = self._check_trigger(market, live_score)
        if not trigger_result:
            return None

        winner_team, confidence, trigger_info = trigger_result
        if confidence < float(self.config.min_confidence):
            logger.debug(
                f"{market.slug}: trigger confidence {confidence:.2%} under "
                f"min_confidence {self.config.min_confidence}, skipping"
            )
            return None

        mapped = self._determine_market_outcome(market, winner_team)
        if mapped is None:
            return None
        outcome, winner_in_question = mapped

        if outcome == "YES":
            side = OrderSide.BUY
            token_id = market.yes_token.token_id
            target_price = market.yes_price
        else:
            side = OrderSide.BUY
            token_id = market.no_token.token_id
            target_price = market.no_price

        signal_strength = SignalStrength.VERY_STRONG if confidence >= 0.95 else SignalStrength.STRONG

        self._triggered_markets.add(market.id)

        # Other markets in the same matchup can get NO signals
        related_market_ids: list[str] = []
        enable_no_signals = False

        if self.config.use_mutual_exclusivity and context.related_markets:
            related_market_ids = [m.id for m in context.related_markets if m.id != market.id]
            if related_market_ids:
                enable_no_signals = True
                logger.info(
                    f"Sports mutual exclusivity: {len(related_market_ids)} related markets for {market.slug}"
                )

        logger.info(
            f"Sports signal: {market.slug} -> {outcome} "
            f"(trigger={trigger_info}, confidence={confidence:.2%})"
        )

        return StrategySignal(
            market=market,
            strategy=self.strategy_type,
            side=side,
            token_id=token_id,
            target_price=target_price,
            target_size=Decimal("0"),  # set later from fixed_trade_size
            confidence=Decimal(str(confidence)),
            signal_strength=signal_strength,
            reason=f"Live racing trigger: {trigger_info}",
            data_sources=[live_score.source],
            source_agreement=1,
            requires_hedge=False,
            # Mutual exclusivity for team matchups
            related_markets=related_market_ids,
            no_signals_for_related=enable_no_signals,
            confirmed_value=winner_in_question,
            outcome_is_final=False,  # a safe lead, the game is still being played
        )

    async def _poll_live_score(self, market: Market) -> Optional[LiveScore]:
        """
        Look the game up in the live score feed by the two teams in the question.

        At most one lookup per market every poll_interval_seconds; in between
        the last result is reused.
        """
        now = time.monotonic()
        cached = self._polled_scores.get(market.id)
        if cached and now - cached[0] < self.config.poll_interval_seconds:
            return cached[1]

        score = None
        teams = self._extract_teams_from_question(market.question)
        feed = await self._get_feed() if len(teams) == 2 else None
        if feed is not None:
            sport = self._detect_sport(market.question, market.tags)
            score = feed.find_score(
                self._team_name_variants(teams[0][0]),
                self._team_name_variants(teams[1][0]),
                sport=sport,
            )

        self._polled_scores[market.id] = (now, score)
        return score

    async def _get_feed(self) -> Optional[LiveScoreAggregator]:
        """Live score sources from config, started in the background on first use."""
        if self._feed is not None:
            return self._feed
        if not PLAYWRIGHT_AVAILABLE:
            return None

        self._feed = LiveScoreAggregator.from_names(self.config.data_sources)
        if not self._feed.sources:
            logger.warning(f"No usable live score source in {self.config.data_sources}")
        await self._feed.start_all()
        return self._feed

    def _team_name_variants(self, team: str) -> list[str]:
        """The name as written plus its known aliases ("man utd" -> "manchester united", ...)."""
        key = self._normalize_team_name(team)
        return [team, key] + TEAM_ALIASES.get(key, [])

    async def close(self) -> None:
        """Stop the live score sources (headless browsers). Call on shutdown."""
        if self._feed is not None:
            await self._feed.stop_all()
            self._feed = None

    def _detect_sport(self, question: str, tags: list[str]) -> SportType:
        q_lower = question.lower()
        tags_lower = " ".join(tags).lower()
        combined = q_lower + " " + tags_lower

        sport_patterns = {
            SportType.NBA: [r"\bnba\b", r"basketball", r"lakers", r"celtics", r"warriors", r"nets", r"bucks"],
            SportType.NFL: [r"\bnfl\b", r"football", r"super bowl", r"chiefs", r"eagles", r"cowboys", r"touchdown"],
            SportType.NHL: [r"\bnhl\b", r"hockey", r"stanley cup", r"bruins", r"rangers", r"maple leafs"],
            SportType.MLB: [r"\bmlb\b", r"baseball", r"world series", r"yankees", r"dodgers", r"red sox"],
            SportType.SOCCER: [r"\bsoccer\b", r"premier league", r"champions league", r"la liga", r"bundesliga",
                              r"serie a", r"man utd", r"liverpool", r"arsenal", r"barcelona", r"real madrid"],
        }

        for sport, patterns in sport_patterns.items():
            for pattern in patterns:
                if re.search(pattern, combined, re.IGNORECASE):
                    return sport

        return SportType.OTHER

    def _check_trigger(
        self, market: Market, score: LiveScore
    ) -> Optional[tuple[str, float, str]]:
        """
        Return (leading_team, confidence, trigger_info) if the game state is a safe win.

        Confidence starts at the sport's historical win rate and gets small bumps
        when the lead or the clock is well past the threshold, capped at 0.99.
        """
        trigger = self._triggers.get(score.sport)
        if not trigger:
            return None

        lead = abs(score.home_score - score.away_score)
        leading_team = score.home_team if score.home_score > score.away_score else score.away_team

        if lead < trigger.lead_threshold:
            return None

        # Final period: Q4 for NBA/NFL, P3 for NHL, 9th inning for MLB
        if score.period < trigger.period_threshold:
            return None

        if score.sport == SportType.SOCCER:
            # time_remaining counts down the second half and stays at 0 in
            # stoppage time
            if score.time_remaining > trigger.time_threshold:
                return None
            minutes_played = 90 - (score.time_remaining // 60)
            trigger_info = f"{score.home_score}-{score.away_score} at {minutes_played}'"
        elif score.sport == SportType.MLB:
            # No clock in baseball, go by inning
            if score.period < 9:
                return None
            trigger_info = f"{lead} run lead in inning {score.period}"
        else:
            # NBA, NFL and NHL go by time remaining
            if score.time_remaining > trigger.time_threshold:
                return None
            minutes_left = score.time_remaining // 60
            seconds_left = score.time_remaining % 60
            trigger_info = f"{lead} pt lead with {minutes_left}:{seconds_left:02d} left in P{score.period}"

        confidence = trigger.win_rate

        if lead > trigger.lead_threshold * 1.5:
            # Lead more than 1.5x the threshold
            confidence = min(confidence + 0.02, 0.99)

        if score.time_remaining < trigger.time_threshold // 2:
            # Under half the time window left, even less room for a comeback
            confidence = min(confidence + 0.01, 0.99)

        return leading_team, confidence, trigger_info

    def _determine_market_outcome(self, market: Market, winner_team: str) -> Optional[tuple[str, str]]:
        """
        Map the leading team to ("YES" or "NO", the team as written in the question).

        None when the question doesn't name the leader, or names it ambiguously.
        """
        question = market.question
        winner_lower = winner_team.lower()

        winner_normalized = self._normalize_team_name(winner_lower)
        teams_in_question = self._extract_teams_from_question(question)

        if teams_in_question:
            matches = [
                (team, is_yes_outcome) for team, is_yes_outcome in teams_in_question
                if self._teams_match(winner_normalized, self._normalize_team_name(team))
            ]
            if len(matches) != 1:
                return None
            team, is_yes_outcome = matches[0]
            return ("YES" if is_yes_outcome else "NO"), team

        # Wording we don't parse: fall back to spotting the winner's aliases.
        # Only when no team was parsed, otherwise "Will the Celtics win against
        # the Lakers?" would map a Lakers lead to YES.
        if "win" in question.lower():
            for team_key, aliases in TEAM_ALIASES.items():
                names = [team_key] + aliases
                if not any(self._teams_match(alias, winner_lower) for alias in names):
                    continue
                for alias in names:
                    found = re.search(rf"\b{re.escape(alias)}\b", question, re.IGNORECASE)
                    if found:
                        return "YES", found.group(0)

        return None

    def _normalize_team_name(self, name: str) -> str:
        name = name.lower().strip()
        for key, aliases in TEAM_ALIASES.items():
            if name in aliases or name == key:
                return key
        return name

    def _teams_match(self, team1: str, team2: str) -> bool:
        """Same name, or one contains the other as whole words ("nets" is not in "hornets")."""
        if team1 == team2:
            return True

        shorter, longer = sorted((team1, team2), key=len)
        if shorter and re.search(rf"\b{re.escape(shorter)}\b", longer):
            return True

        return False

    def _extract_teams_from_question(self, question: str) -> list[tuple[str, bool]]:
        """
        Teams named in the question, as (name, is_yes_side).

        The first team is the YES side. For "A vs B" markets YES is team A,
        the first listed outcome, and team B is the NO side.
        """
        teams = []

        patterns = [
            r"will (.+?) beat (.+?)(?:\?|$)",
            r"will (.+?) win",
            r"(.+?) to win",
            r"(.+?) vs\.? (.+?)(?:\?|$)",
        ]

        for pattern in patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                two_teams = match.lastindex is not None and match.lastindex >= 2
                teams.append((_clean_team_name(match.group(1), first=True), True))
                if two_teams:
                    teams.append((_clean_team_name(match.group(2), first=False), False))
                break

        return [(team, is_yes) for team, is_yes in teams if team]

    def update_live_score(self, market_id: str, score: LiveScore) -> None:
        self._live_scores[market_id] = score

    async def on_position_opened(self, position: Position) -> None:
        logger.info(f"Sports live racing position opened: {position.id}")

    async def on_position_closed(self, position: Position) -> None:
        self._triggered_markets.discard(position.market_id)
        self._live_scores.pop(position.market_id, None)
        self._polled_scores.pop(position.market_id, None)
        logger.info(f"Sports live racing position closed: {position.id}")