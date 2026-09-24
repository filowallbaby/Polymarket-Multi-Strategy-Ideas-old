"""
Live sports scores, scraped with a headless Playwright browser.

FlashScore is read by intercepting its WebSocket feed (~1-3s behind live) and
is the only source fast enough for live racing. SofaScore intercepts the site's
API calls while reloading the page (~5-10s) and serves as a fallback. ESPN
(30s+ delay) is disabled and TheOddsAPI (500 requests/month) was removed.

LiveScoreAggregator runs the sources in the background and find_score() looks
up a game by its two team names.
"""

from __future__ import annotations
import asyncio
import re
import logging
import unicodedata
from abc import ABC, abstractmethod
from difflib import SequenceMatcher
from typing import Callable, Optional, Dict, List, Any, Iterable

from models.domain import LiveScore, SportType, utc_now

logger = logging.getLogger(__name__)

try:
    from playwright.async_api import async_playwright, WebSocket
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None
    WebSocket = None
    logger.warning("Playwright not installed - live score sources disabled")

# Period length in seconds for the sports whose game clock stops, see
# SofaScoreSource._calc_remaining
SOFASCORE_PERIOD_SECONDS = {
    SportType.NBA: 12 * 60,
    SportType.NFL: 15 * 60,
    SportType.NHL: 20 * 60,
}


class BaseLiveScoreSource(ABC):
    def __init__(self, on_update: Optional[Callable[[LiveScore], None]] = None):
        self.on_update = on_update
        self._playwright: Optional[Any] = None
        self.browser: Optional[Any] = None
        self.context: Optional[Any] = None
        self.page: Optional[Any] = None
        self.running = False
        self.scores: Dict[str, LiveScore] = {}
        self.source_name = "base"
        
    @abstractmethod
    async def start(self, url: Optional[str] = None):
        pass
    
    @abstractmethod
    async def stop(self):
        pass
    
    def _notify_update(self, score: LiveScore):
        old_score = self.scores.get(score.match_id)
        if old_score is None or self._has_changed(old_score, score):
            self.scores[score.match_id] = score
            if self.on_update is None:
                return
            try:
                self.on_update(score)
            except Exception as e:
                logger.error(f"Error in callback: {e}")
                
    def _has_changed(self, old: LiveScore, new: LiveScore) -> bool:
        return (
            old.home_score != new.home_score or
            old.away_score != new.away_score or
            old.period != new.period or
            old.status != new.status or
            abs(old.time_remaining - new.time_remaining) > 5
        )

    async def _close_browser(self):
        if self.browser:
            await self.browser.close()
            self.browser = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None


class FlashScoreSource(BaseLiveScoreSource):
    WS_PATTERN = re.compile(r"wss?://.*(?:flashscore|livescore-api|lsm).*")

    # Feed format: records separated by '~', fields by U+00AC (not sign) and
    # key from value by U+00F7 (division sign)
    RECORD_SEP = "~"
    FIELD_SEP = "\u00ac"
    VALUE_SEP = "\u00f7"

    KEY_MAP = {
        'AA': 'match_id',
        'AE': 'home_team',
        'AF': 'away_team',
        'AG': 'home_score',
        'AH': 'away_score',
        'AB': 'status_code',
        'AC': 'time',
        'BA': 'period',
        'DC': 'sport_id',
        'SA': 'sport_id',
    }

    # FlashScore sport ids (the SA field on tournament header records)
    SPORT_MAP = {
        '1': SportType.SOCCER,
        '2': SportType.TENNIS,
        '3': SportType.NBA,
        '4': SportType.NHL,
        '5': SportType.NFL,
        '6': SportType.MLB,
    }
    
    def __init__(self, on_update: Optional[Callable[[LiveScore], None]] = None):
        super().__init__(on_update)
        self.source_name = "flashscore"
    
    async def start(self, url: Optional[str] = "https://www.flashscore.com/"):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.error("Playwright not available")
            return

        self._playwright = await async_playwright().start()
        self.browser = await self._playwright.chromium.launch(
            headless=True,
            args=[
                '--disable-blink-features=AutomationControlled',
                '--disable-dev-shm-usage',
                '--no-sandbox',
            ]
        )
        self.context = await self.browser.new_context(
            viewport={'width': 1920, 'height': 1080},
            user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        )
        if self.context is None:
            logger.error("Failed to create browser context")
            return
        self.page = await self.context.new_page()
        if self.page is None:
            logger.error("Failed to create page")
            return

        await self.page.route("**/*.{png,jpg,jpeg,gif,svg,ico,woff,woff2}", lambda r: r.abort())
        await self.page.route("**/ads/**", lambda r: r.abort())

        self.page.on("websocket", self._on_websocket)

        await self.page.goto(url or "https://www.flashscore.com/", wait_until="networkidle", timeout=60000)
        logger.info(f"[FlashScore] Connected to {url}")
        
        self.running = True
        while self.running:
            await asyncio.sleep(1)
            
    def _on_websocket(self, ws: Any):
        if self.WS_PATTERN.match(ws.url):
            logger.info("[FlashScore] WebSocket connected")
            ws.on("framereceived", lambda payload: self._on_message(payload))
            
    def _on_message(self, payload: str):
        try:
            for score in self._parse_feed(payload):
                self._notify_update(score)
        except Exception:
            pass

    def _parse_feed(self, data: str) -> List[LiveScore]:
        """
        Parse every match record in one feed message.

        The sport id sits on the tournament header record, so it carries over to
        the match records that follow it.
        """
        if not data or self.FIELD_SEP not in data:
            return []

        scores = []
        sport_id = None
        for record in data.split(self.RECORD_SEP):
            score = self._parse_message(record, sport_id)
            if score:
                scores.append(score)
            elif self.VALUE_SEP in record:
                header = self._parse_fields(record)
                sport_id = header.get('sport_id', sport_id)
        return scores

    def _parse_fields(self, record: str) -> Dict[str, str]:
        parsed = {}
        for part in record.split(self.FIELD_SEP):
            if self.VALUE_SEP in part:
                key, value = part.split(self.VALUE_SEP, 1)
                if key in self.KEY_MAP:
                    parsed[self.KEY_MAP[key]] = value
        return parsed

    def _parse_message(self, data: str, default_sport_id: Optional[str] = None) -> Optional[LiveScore]:
        """Parse a single match record, None if it isn't one."""
        if not data or self.FIELD_SEP not in data:
            return None

        parsed = self._parse_fields(data)

        if 'match_id' not in parsed or 'home_team' not in parsed:
            return None

        sport_id = parsed.get('sport_id') or default_sport_id or '1'
        sport = self.SPORT_MAP.get(sport_id, SportType.OTHER)
        
        try:
            return LiveScore(
                match_id=parsed.get('match_id', ''),
                sport=sport,
                home_team=parsed.get('home_team', ''),
                away_team=parsed.get('away_team', ''),
                home_score=int(parsed.get('home_score', 0) or 0),
                away_score=int(parsed.get('away_score', 0) or 0),
                period=int(parsed.get('period', 1) or 1),
                time_remaining=self._parse_time(parsed.get('time', '0')),
                status=self._parse_status(parsed.get('status_code', '')),
                source=self.source_name
            )
        except Exception:
            return None
            
    def _parse_time(self, time_str: str) -> int:
        try:
            if ':' in time_str:
                parts = time_str.split(':')
                return int(parts[0]) * 60 + int(parts[1])
            return int(time_str) * 60
        except Exception:
            return 0
            
    def _parse_status(self, code: str) -> str:
        status_map = {
            '1': 'not_started',
            '2': 'live',
            '3': 'finished',
            '4': 'postponed',
            '5': 'cancelled',
            '6': 'halftime',
        }
        return status_map.get(code, 'live')
    
    async def stop(self):
        self.running = False
        await self._close_browser()


class SofaScoreSource(BaseLiveScoreSource):
    API_PATTERN = re.compile(r".*api\.sofascore\.com.*")
    
    def __init__(self, on_update: Optional[Callable[[LiveScore], None]] = None):
        super().__init__(on_update)
        self.source_name = "sofascore"
    
    async def start(self, url: Optional[str] = "https://www.sofascore.com/"):
        if not PLAYWRIGHT_AVAILABLE or async_playwright is None:
            logger.error("Playwright not available")
            return

        self._playwright = await async_playwright().start()
        self.browser = await self._playwright.chromium.launch(headless=True)
        self.context = await self.browser.new_context()
        if self.context is None:
            logger.error("Failed to create browser context")
            return
        self.page = await self.context.new_page()
        if self.page is None:
            logger.error("Failed to create page")
            return

        await self.page.route("**/*api.sofascore.com**/event/**", self._intercept_api)

        target_url = url or "https://www.sofascore.com/"
        await self.page.goto(target_url, wait_until="networkidle", timeout=60000)
        logger.info(f"[SofaScore] Connected to {target_url}")

        self.running = True
        # Seconds between page reloads, down from 30 for fresher data. Don't go
        # below 10 or we risk getting rate limited
        refresh_interval = 10

        while self.running:
            await asyncio.sleep(refresh_interval)
            if self.page:
                try:
                    await self.page.reload(wait_until="networkidle", timeout=30000)
                except Exception:
                    pass
                
    async def _intercept_api(self, route):
        try:
            response = await route.fetch()
            if "/event/" in route.request.url and "incidents" not in route.request.url:
                try:
                    data = await response.json()
                    if 'event' in data:
                        score = self._parse_event(data['event'])
                        if score:
                            self._notify_update(score)
                except Exception:
                    pass
            await route.fulfill(response=response)
        except Exception:
            await route.continue_()
    
    def _parse_event(self, event: dict) -> Optional[LiveScore]:
        try:
            home = event.get('homeTeam', {})
            away = event.get('awayTeam', {})
            status = event.get('status', {})
            
            sport_name = event.get('tournament', {}).get('category', {}).get('sport', {}).get('name', 'Football')
            sport = self._map_sport(sport_name)
            
            home_score_data = event.get('homeScore', {})
            away_score_data = event.get('awayScore', {})
            
            return LiveScore(
                match_id=str(event.get('id', '')),
                sport=sport,
                home_team=home.get('name', ''),
                away_team=away.get('name', ''),
                home_score=home_score_data.get('current', 0) or 0,
                away_score=away_score_data.get('current', 0) or 0,
                period=status.get('period', 1) or 1,
                time_remaining=self._calc_remaining(event, sport),
                status=self._map_status(status),
                source=self.source_name,
            )
        except Exception as e:
            logger.debug(f"[SofaScore] Parse error: {e}")
            return None
            
    def _map_sport(self, name: str) -> SportType:
        name_lower = name.lower()
        # "American Football" before the plain "football" check
        if 'american' in name_lower:
            return SportType.NFL
        elif 'football' in name_lower or 'soccer' in name_lower:
            return SportType.SOCCER
        elif 'basketball' in name_lower:
            return SportType.NBA
        elif 'hockey' in name_lower:
            return SportType.NHL
        elif 'baseball' in name_lower:
            return SportType.MLB
        return SportType.SOCCER
        
    def _calc_remaining(self, event: dict, sport: SportType) -> int:
        """
        Seconds left in the current period.

        Only soccer's clock keeps running, so wall time since the period started
        works there. For the other clocked sports we can't tell, and report a
        full period so the time-based triggers never fire on SofaScore data.
        """
        if sport in SOFASCORE_PERIOD_SECONDS:
            return SOFASCORE_PERIOD_SECONDS[sport]

        time_data = event.get('time', {})
        current_period_start = time_data.get('currentPeriodStartTimestamp', 0)
        if current_period_start and sport == SportType.SOCCER:
            elapsed = int(utc_now().timestamp()) - current_period_start
            return max(0, 45 * 60 - elapsed)
        return 0
        
    def _map_status(self, status: dict) -> str:
        code = status.get('code', 0)
        status_map = {
            0: 'not_started',
            6: 'live',
            7: 'live',
            100: 'finished',
            31: 'halftime',
        }
        return status_map.get(code, 'live')
    
    async def stop(self):
        self.running = False
        await self._close_browser()


class ESPNSource(BaseLiveScoreSource):
    """
    Deprecated: ESPN runs 30+ seconds behind, use FlashScore instead.

    Only kept for backwards compatibility. It logs a warning when created and
    start() does nothing.
    """

    def __init__(self, on_update: Optional[Callable[[LiveScore], None]] = None, sport: SportType = SportType.NBA):
        super().__init__(on_update)
        self.sport = sport
        self.source_name = "espn"
        logger.warning(
            "[ESPN] Deprecated: ESPN runs 30+ seconds behind. "
            "Use FlashScore for live racing."
        )

    async def start(self, url: Optional[str] = None):
        """Disabled on purpose: only logs an error."""
        logger.error(
            "[ESPN] ESPN source is disabled, its delay is too high (30+ seconds). "
            "Set 'flashscore' in config.yaml instead."
        )
        self.running = False

    async def stop(self):
        self.running = False
        await self._close_browser()


# Sources that can be named in the config's data_sources
SOURCE_CLASSES = {
    "flashscore": FlashScoreSource,
    "sofascore": SofaScoreSource,
}

# Dropped before comparing names: "Arsenal FC" and "Arsenal" are the same team
_TEAM_NAME_NOISE = {"fc", "cf", "afc", "sc", "the"}

# Words that mark a different squad of the same club. "Arsenal" must not
# match "Arsenal W" or "Arsenal U21".
_SQUAD_WORDS = {"w", "women", "u17", "u18", "u19", "u20", "u21", "u23", "ii", "b", "reserves", "youth"}

# SequenceMatcher ratio needed when neither name contains the other
_FUZZY_MATCH_RATIO = 0.88


def normalize_team_name(name: str) -> str:
    """Lowercase, drop accents, punctuation and filler words like "FC"."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(w for w in text.split() if w not in _TEAM_NAME_NOISE)


def team_names_match(a: str, b: str) -> bool:
    """
    Fuzzy team name comparison.

    Matches when the names are equal after normalizing, when one is contained
    in the other as whole words ("Lakers" in "Los Angeles Lakers"), or when
    they're nearly identical spellings. Names for different squads of a club
    never match.
    """
    na, nb = normalize_team_name(a), normalize_team_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True

    words_a, words_b = set(na.split()), set(nb.split())
    if (words_a & _SQUAD_WORDS) != (words_b & _SQUAD_WORDS):
        return False

    short, long = sorted((na, nb), key=len)
    if f" {short} " in f" {long} ":
        return True

    # the quick upper bounds skip most of the full comparisons
    matcher = SequenceMatcher(None, na, nb)
    return (
        matcher.real_quick_ratio() >= _FUZZY_MATCH_RATIO
        and matcher.quick_ratio() >= _FUZZY_MATCH_RATIO
        and matcher.ratio() >= _FUZZY_MATCH_RATIO
    )


def score_matches_teams(score: LiveScore, names_a: Iterable[str], names_b: Iterable[str]) -> bool:
    """True if the game is between team A and team B, in either home/away order."""
    names_a, names_b = list(names_a), list(names_b)

    def any_match(names: List[str], team: str) -> bool:
        return any(team_names_match(name, team) for name in names)

    return (
        (any_match(names_a, score.home_team) and any_match(names_b, score.away_team))
        or (any_match(names_a, score.away_team) and any_match(names_b, score.home_team))
    )


class LiveScoreAggregator:
    def __init__(self, on_validated_update: Optional[Callable[[LiveScore, int], None]] = None):
        self.on_validated_update = on_validated_update
        self.scores_by_match: Dict[str, Dict[str, LiveScore]] = {}
        self.sources: List[BaseLiveScoreSource] = []
        self._tasks: List[asyncio.Task] = []

    @classmethod
    def from_names(
        cls,
        names: Iterable[str],
        on_validated_update: Optional[Callable[[LiveScore, int], None]] = None,
    ) -> "LiveScoreAggregator":
        """Build an aggregator with the sources named in the config ("flashscore", "sofascore")."""
        aggregator = cls(on_validated_update)
        for name in names:
            source_cls = SOURCE_CLASSES.get(name.lower())
            if source_cls is None:
                logger.warning(f"Unknown or disabled live score source '{name}', skipping")
                continue
            aggregator.add_source(source_cls())
        return aggregator
        
    def add_source(self, source: BaseLiveScoreSource):
        original_callback = source.on_update
        
        def wrapped_callback(score: LiveScore):
            self._on_source_update(score)
            if original_callback:
                original_callback(score)
                
        source.on_update = wrapped_callback
        self.sources.append(source)
        
    def _on_source_update(self, score: LiveScore):
        match_key = self._get_match_key(score)
        
        if match_key not in self.scores_by_match:
            self.scores_by_match[match_key] = {}
            
        self.scores_by_match[match_key][score.source] = score
        
        sources = self.scores_by_match[match_key]
        validated_score = self._validate_and_merge(sources)
        if validated_score and self.on_validated_update:
            self.on_validated_update(validated_score, len(sources))
            
    def _get_match_key(self, score: LiveScore) -> str:
        home_normalized = score.home_team.lower().replace(' ', '')[:10]
        away_normalized = score.away_team.lower().replace(' ', '')[:10]
        return f"{score.sport.value}:{home_normalized}:{away_normalized}"
        
    def _validate_and_merge(self, sources: Dict[str, LiveScore]) -> Optional[LiveScore]:
        if not sources:
            return None
        scores_list = list(sources.values())
        return max(scores_list, key=lambda s: s.timestamp)
        
    async def start_all(self):
        """Start every source in a background task and return right away. Safe to call twice."""
        if self._tasks:
            return
        for source in self.sources:
            self._tasks.append(asyncio.create_task(self._run_source(source)))

    async def _run_source(self, source: BaseLiveScoreSource):
        try:
            await source.start()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[{source.source_name}] Live score source stopped: {e}")

    async def stop_all(self):
        for source in self.sources:
            try:
                await source.stop()
            except Exception as e:
                logger.debug(f"[{source.source_name}] Error stopping source: {e}")
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
    
    def get_score(self, match_key: str) -> Optional[LiveScore]:
        sources = self.scores_by_match.get(match_key, {})
        if sources:
            return max(sources.values(), key=lambda s: s.timestamp)
        return None
    
    def find_score(
        self,
        names_a: Iterable[str],
        names_b: Iterable[str],
        sport: Optional[SportType] = None,
    ) -> Optional[LiveScore]:
        """
        Latest score for the game between team A and team B, None if no source has it.

        names_a and names_b are alternative spellings of each team ("Man Utd",
        "Manchester United"). With a sport, games from other sports are ignored:
        "Giants vs Cardinals" exists in both the NFL and MLB.
        """
        names_a, names_b = list(names_a), list(names_b)
        best: Optional[LiveScore] = None
        for sources in self.scores_by_match.values():
            if not sources:
                continue
            score = max(sources.values(), key=lambda s: s.timestamp)
            if sport is not None and score.sport != sport:
                continue
            if not score_matches_teams(score, names_a, names_b):
                continue
            if best is None or score.timestamp > best.timestamp:
                best = score
        return best

    def get_all_live_scores(self) -> List[LiveScore]:
        all_scores = []
        for sources in self.scores_by_match.values():
            if sources:
                all_scores.append(max(sources.values(), key=lambda s: s.timestamp))
        return [s for s in all_scores if s.status == 'live']