"""
Live League of Legends game state from the public LoL Esports API.

getLive lists the matches in progress and their games. The livestats feed
serves 10-second windows of per-second frames for a game: team gold, kills,
towers, inhibitors, barons, dragons and player health. The API key is the
public one the lolesports.com site ships with.

Parsing is kept in plain functions so it can be tested on saved JSON.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

import httpx

from models.domain import LoLMatchState, utc_now


logger = logging.getLogger(__name__)

API_URL = "https://esports-api.lolesports.com/persisted/gw"
FEED_URL = "https://feed.lolesports.com/livestats/v1"
API_KEY = "0TvQnueqKa5mxJntVWt0w4LpLfEkrV1Ta8rQBb9Z"
SOURCE_NAME = "lolesports"

# How far back the latest window starts, tried in order. The newest frames
# take a while to reach the feed, and a window that starts too recently
# comes back empty.
WINDOW_LAGS_SECONDS = (20, 60)

# Teams start with 500 gold per player. A first frame with more than this
# isn't the start of the game.
GAME_START_MAX_TEAM_GOLD = 5000

# Four elemental drakes give the soul; Elder doesn't count towards it
DRAGONS_FOR_SOUL = 4

# Words that mark an academy or second roster of the same org
_SQUAD_WORDS = {"academy", "challengers", "youth", "rookies", "ii"}


@dataclass
class LiveMatch:
    """A match from getLive, with team1 being the team the caller asked for first."""
    event_id: str
    match_id: str
    team1_id: str
    team1_name: str
    team2_id: str
    team2_name: str
    best_of: int = 0  # 0 if getLive doesn't say
    team1_wins: int = 0
    team2_wins: int = 0
    games: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LiveGame:
    """The game in progress in a match, with its state seen from match.team1."""
    match: LiveMatch
    game_number: int
    state: LoLMatchState


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def team_matches(name: str, team: dict[str, Any]) -> bool:
    """
    Compare a team name from a market question with a getLive team (name, code, slug).

    Containment counts ("Hanwha Life" in "Hanwha Life Esports") unless the
    longer name is an academy roster ("T1" vs "T1 Esports Academy").
    """
    wanted = _normalize(name)
    if not wanted:
        return False
    for value in (team.get("name"), team.get("code"), team.get("slug")):
        candidate = _normalize(value or "")
        if not candidate:
            continue
        if wanted == candidate:
            return True
        short, long = sorted((wanted, candidate), key=len)
        extra_words = set(long.split()) - set(short.split())
        if f" {short} " in f" {long} " and not extra_words & _SQUAD_WORDS:
            return True
    return False


def find_live_match(
    live: dict[str, Any], names_a: Iterable[str], names_b: Iterable[str]
) -> Optional[LiveMatch]:
    """Find the match between team A and team B in a getLive response."""
    names_a, names_b = list(names_a), list(names_b)
    events = (((live or {}).get("data") or {}).get("schedule") or {}).get("events") or []

    for event in events:
        if event.get("state") in ("completed", "unstarted"):
            continue
        match = event.get("match") or {}
        teams = match.get("teams") or []
        if len(teams) != 2:
            continue

        first, second = teams
        if any(team_matches(n, first) for n in names_a) and any(team_matches(n, second) for n in names_b):
            team1, team2 = first, second
        elif any(team_matches(n, second) for n in names_a) and any(team_matches(n, first) for n in names_b):
            team1, team2 = second, first
        else:
            continue

        series = match.get("strategy") or {}
        best_of = int(series.get("count") or 0) if series.get("type") == "bestOf" else 0
        return LiveMatch(
            event_id=str(event.get("id", "")),
            match_id=str(match.get("id", "")),
            team1_id=str(team1.get("id", "")),
            team1_name=team1.get("name") or team1.get("code") or "",
            team2_id=str(team2.get("id", "")),
            team2_name=team2.get("name") or team2.get("code") or "",
            best_of=best_of,
            team1_wins=int((team1.get("result") or {}).get("gameWins") or 0),
            team2_wins=int((team2.get("result") or {}).get("gameWins") or 0),
            games=match.get("games") or [],
        )
    return None


def parse_event_games(details: dict[str, Any]) -> list[dict[str, Any]]:
    """Games of the match in a getEventDetails response."""
    event = ((details or {}).get("data") or {}).get("event") or {}
    return (event.get("match") or {}).get("games") or []


def current_game(games: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The game being played right now, None between games."""
    for game in games:
        if game.get("state") == "inProgress":
            return game
    return None


def blue_team_from_game(game: dict[str, Any]) -> Optional[str]:
    """Team id on blue side according to the game's teams list, if it has sides."""
    for team in game.get("teams") or []:
        if team.get("side") == "blue":
            return str(team.get("id", ""))
    return None


def parse_frame_time(frame: dict[str, Any]) -> Optional[datetime]:
    text = frame.get("rfc460Timestamp")
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def game_start_from_window(window: dict[str, Any]) -> Optional[datetime]:
    """
    Start time of a game, from the window fetched without startingTime.

    None if its first frame doesn't look like the start of the game.
    """
    frames = (window or {}).get("frames") or []
    if not frames:
        return None
    first = frames[0]
    team_gold = [(first.get(side) or {}).get("totalGold", 0) for side in ("blueTeam", "redTeam")]
    if max(team_gold) > GAME_START_MAX_TEAM_GOLD:
        return None
    return parse_frame_time(first)


def _alive(team: dict[str, Any]) -> int:
    participants = team.get("participants") or []
    if not participants:
        return 5
    return sum(1 for p in participants if p.get("currentHealth", 1) > 0)


def _elemental_dragons(team: dict[str, Any]) -> int:
    return sum(1 for d in team.get("dragons") or [] if d != "elder")


def parse_window(
    window: dict[str, Any],
    match: LiveMatch,
    game_start: datetime,
    blue_team_id: Optional[str] = None,
) -> Optional[LoLMatchState]:
    """
    Turn the latest frame of a livestats window into a LoLMatchState seen from match.team1.

    Sides come from gameMetadata, or blue_team_id when the metadata is missing.
    Game time is wall time since game_start, so pauses count. Heralds, XP,
    buffs and first objectives aren't in the window feed and keep their
    defaults.
    """
    frames = (window or {}).get("frames") or []
    if not frames:
        return None
    frame = frames[-1]

    metadata = window.get("gameMetadata") or {}
    blue_id = str((metadata.get("blueTeamMetadata") or {}).get("esportsTeamId") or blue_team_id or "")
    red_id = str((metadata.get("redTeamMetadata") or {}).get("esportsTeamId") or "")
    if blue_id and blue_id == match.team1_id:
        team1_side = "blue"
    elif (blue_id and blue_id == match.team2_id) or (red_id and red_id == match.team1_id):
        team1_side = "red"
    else:
        logger.warning(
            f"[lolesports] Can't tell sides for {match.team1_name} vs {match.team2_name} "
            f"(blue={blue_id or '?'}, red={red_id or '?'})"
        )
        return None

    blue = frame.get("blueTeam") or {}
    red = frame.get("redTeam") or {}
    team1, team2 = (blue, red) if team1_side == "blue" else (red, blue)

    frame_time = parse_frame_time(frame) or utc_now()
    game_minutes = max(0.0, (frame_time - game_start).total_seconds() / 60)

    team1_dragons = _elemental_dragons(team1)
    team2_dragons = _elemental_dragons(team2)

    return LoLMatchState(
        match_id=match.match_id,
        team1=match.team1_name,
        team2=match.team2_name,
        team1_side=team1_side,
        status="finished" if frame.get("gameState") == "finished" else "live",
        source=SOURCE_NAME,
        game_time_minutes=game_minutes,
        gold_difference=int(team1.get("totalGold", 0)) - int(team2.get("totalGold", 0)),
        team1_kills=int(team1.get("totalKills", 0)),
        team2_kills=int(team2.get("totalKills", 0)),
        team1_towers=int(team1.get("towers", 0)),
        team2_towers=int(team2.get("towers", 0)),
        team1_inhibitors=int(team1.get("inhibitors", 0)),
        team2_inhibitors=int(team2.get("inhibitors", 0)),
        team1_dragons=team1_dragons,
        team2_dragons=team2_dragons,
        team1_dragon_soul=team1_dragons >= DRAGONS_FOR_SOUL,
        team2_dragon_soul=team2_dragons >= DRAGONS_FOR_SOUL,
        team1_barons=int(team1.get("barons", 0)),
        team2_barons=int(team2.get("barons", 0)),
        team1_alive=_alive(team1),
        team2_alive=_alive(team2),
        timestamp=frame_time,
    )


def window_start(now: datetime, lag_seconds: int) -> str:
    """startingTime for the window endpoint: lag_seconds before now, rounded down to 10s."""
    start = now.astimezone(timezone.utc) - timedelta(seconds=lag_seconds)
    start = start.replace(second=start.second - start.second % 10, microsecond=0)
    return start.strftime("%Y-%m-%dT%H:%M:%S.000Z")


class LoLEsportsClient:
    """Async client for getLive and the livestats window feed."""

    def __init__(self, timeout: float = 10.0):
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        # game id -> start time, fetched once per game
        self._game_starts: dict[str, datetime] = {}

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self._timeout, connect=5.0))
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def _get_json(
        self, url: str, params: Optional[dict[str, str]] = None, api: bool = False
    ) -> Optional[dict[str, Any]]:
        """GET a JSON body. None on any error, or on 204 (no frames in that window)."""
        client = await self._get_client()
        headers = {"x-api-key": API_KEY} if api else None
        try:
            response = await client.get(url, params=params, headers=headers)
        except httpx.HTTPError as e:
            logger.warning(f"[lolesports] Request to {url} failed: {e}")
            return None
        if response.status_code != 200:
            logger.debug(f"[lolesports] {url} returned HTTP {response.status_code}")
            return None
        try:
            return response.json()
        except ValueError as e:
            logger.warning(f"[lolesports] Bad JSON from {url}: {e}")
            return None

    async def get_match_state(
        self, names_a: Iterable[str], names_b: Iterable[str]
    ) -> Optional[LoLMatchState]:
        """
        State of the live game between team A and team B, None if they aren't playing right now.

        names_a and names_b are alternative spellings of each team. Team A
        comes back as team1.
        """
        game = await self.get_live_game(names_a, names_b)
        return game.state if game else None

    async def get_live_game(
        self, names_a: Iterable[str], names_b: Iterable[str]
    ) -> Optional[LiveGame]:
        """Like get_match_state, plus the series score and which game of the series it is."""
        live = await self._get_json(f"{API_URL}/getLive", params={"hl": "en-US"}, api=True)
        if live is None:
            logger.warning("[lolesports] Could not fetch live events")
            return None

        match = find_live_match(live, names_a, names_b)
        if match is None:
            return None

        games = match.games
        if not games:
            details = await self._get_json(
                f"{API_URL}/getEventDetails", params={"hl": "en-US", "id": match.event_id}, api=True
            )
            games = parse_event_games(details or {})

        game = current_game(games)
        if game is None:
            logger.debug(f"[lolesports] {match.team1_name} vs {match.team2_name}: no game in progress")
            return None
        game_id = str(game.get("id", ""))

        game_start = await self._get_game_start(game_id)
        if game_start is None:
            logger.debug(f"[lolesports] No start time for game {game_id}, skipping")
            return None

        window = await self._get_latest_window(game_id)
        if window is None:
            logger.debug(f"[lolesports] No recent frames for game {game_id}")
            return None

        state = parse_window(window, match, game_start, blue_team_from_game(game))
        if state is None:
            return None
        return LiveGame(match=match, game_number=int(game.get("number") or 0), state=state)

    async def _get_game_start(self, game_id: str) -> Optional[datetime]:
        if game_id in self._game_starts:
            return self._game_starts[game_id]
        # Without startingTime the feed returns the first frames of the game
        window = await self._get_json(f"{FEED_URL}/window/{game_id}")
        start = game_start_from_window(window or {})
        if start is not None:
            self._game_starts[game_id] = start
        return start

    async def _get_latest_window(self, game_id: str) -> Optional[dict[str, Any]]:
        for lag in WINDOW_LAGS_SECONDS:
            params = {"startingTime": window_start(utc_now(), lag)}
            window = await self._get_json(f"{FEED_URL}/window/{game_id}", params=params)
            if window and window.get("frames"):
                return window
        return None
