"""
Mutual exclusivity between the options of one question.

Polymarket splits a question into one YES/NO market per option ("Will X win
the 2028 nomination?", "240-259 tweets") and groups them in a negative-risk
event, where exactly one option resolves YES. Once one outcome is confirmed,
some of the other options are certain to resolve NO and can be bought cheaply.

Getting this backwards loses money, so the rules are strict:
- only markets of the same negative-risk event are grouped, and their
  questions must match once the option or number is taken out
- counts can only go up: a live count of 250 rules out "200-239" and
  "under 240", but "260-279" only once the count is final
- options and matchups need a final outcome, and the confirmed value has to
  match the primary option and none of the others
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

from models.domain import Market, StrategySignal, OrderSide, SignalStrength
from config.settings import MutualExclusivityConfig


logger = logging.getLogger(__name__)


class QuestionType:
    THRESHOLD_GTE = "threshold_gte"  # "100+ tweets", "more than 100"
    THRESHOLD_LTE = "threshold_lte"  # "under 100", "100 or fewer"
    RANGE = "range"                  # "240-259 tweets", inclusive
    ENUM = "enum"                    # one of several options ("Will Oracle acquire TikTok?")
    TEAM_MATCHUP = "team_matchup"    # "Lakers vs Celtics"
    BINARY = "binary"                # no structure we can use


COUNT_TYPES = {QuestionType.THRESHOLD_GTE, QuestionType.THRESHOLD_LTE, QuestionType.RANGE}


@dataclass
class QuestionStructure:
    """
    A parsed market question.

    `values` holds the threshold, the range bounds, the option (ENUM) or the
    two teams (TEAM_MATCHUP, YES side first). `group_key` is the question
    with that part blanked out: markets with the same key are options of the
    same underlying question.
    """
    question_type: str
    values: list[Any] = field(default_factory=list)
    group_key: str = ""
    raw_question: str = ""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s{}$%.,+-]", " ", text.lower())).strip(" .?")


def _option_words(text: str) -> str:
    # "J.D. Vance" and "JD Vance" should compare equal
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _same_option(a: str, b: str) -> bool:
    """'Trump' and 'Donald Trump' are the same option, 'Trump' and 'Harris' aren't."""
    a, b = _option_words(a), _option_words(b)
    if not a or not b:
        return False
    return a == b or re.search(rf"\b{re.escape(a)}\b", b) is not None or re.search(rf"\b{re.escape(b)}\b", a) is not None


_COUNT_NOUN = re.compile(r"\s*(tweets?|posts?|times|mentions?)\b")


def _pick_count_match(matches, text: str) -> Optional[re.Match]:
    """
    Pick the count out of several numeric matches. "December 9-16" is a date,
    "240-259 tweets" is the count: prefer a match followed by a count noun,
    else the last one (buckets usually close the question).
    """
    matches = list(matches)
    if not matches:
        return None
    for m in matches:
        if _COUNT_NOUN.match(text, m.end()):
            return m
    return matches[-1]


class MutualExclusivityEngine:
    """Groups the options of one question and builds the NO signals a confirmed outcome makes safe."""

    # Tried in order; the first match wins. Each pattern has a group per value.
    THRESHOLD_GTE_PATTERNS = [
        r"(\d[\d,]*)\s*\+",
        r"(\d[\d,]*)\s+or\s+more\b",
        r"\bmore\s+than\s+(\d[\d,]*)",
        r"\bat\s+least\s+(\d[\d,]*)",
        r"\bover\s+(\d[\d,]*)",
    ]
    THRESHOLD_LTE_PATTERNS = [
        r"\bunder\s+(\d[\d,]*)",
        r"\bless\s+than\s+(\d[\d,]*)",
        r"\bfewer\s+than\s+(\d[\d,]*)",
        r"(\d[\d,]*)\s+or\s+(?:fewer|less)\b",
    ]
    RANGE_PATTERNS = [
        r"(\d[\d,]*)\s*[-–]\s*(\d[\d,]*)",
        r"\bbetween\s+(\d[\d,]*)\s+and\s+(\d[\d,]*)",
    ]
    TEAM_MATCHUP_PATTERNS = [
        r"^(?:will\s+)?(?P<a>.+?)\s+(?:vs\.?|v\.?)\s+(?P<b>.+?)(?:\s*[:?(]|$)",
        r"^will\s+(?P<a>.+?)\s+(?:beat|defeat)\s+(?P<b>.+?)(?:\s*[?(]|$)",
    ]
    ENUM_PATTERNS = [
        r"^will\s+(?P<option>.+?)\s+acquire\s+.+$",
        r"^will\s+.+?\s+be\s+acquired\s+by\s+(?P<option>.+?)(?:\s+(?:by|in|before)\s+.+)?$",
        r"^will\s+(?P<option>.+?)\s+win\s+.+$",
    ]

    def __init__(self, config: Optional[MutualExclusivityConfig] = None):
        self.config = config or MutualExclusivityConfig()
        self._structure_cache: dict[str, QuestionStructure] = {}

    def parse_question_structure(self, question: str) -> QuestionStructure:
        cache_key = question.lower().strip()
        cached = self._structure_cache.get(cache_key)
        if cached:
            return cached

        structure = self._parse(question)
        self._structure_cache[cache_key] = structure
        return structure

    def _parse(self, question: str) -> QuestionStructure:
        q = question.strip()
        q_lower = q.lower()

        def blank(match: re.Match) -> str:
            return _normalize(q_lower[:match.start()] + " {} " + q_lower[match.end():])

        # Matchups first: "Lakers vs Celtics" has no numbers to confuse it with
        for pattern in self.TEAM_MATCHUP_PATTERNS:
            m = re.search(pattern, q_lower)
            if m:
                teams = [re.sub(r"^the\s+", "", _normalize(m.group(g))) for g in ("a", "b")]
                # Whatever follows the teams ("O/U 220.5", "1H moneyline") is a
                # different market on the same game
                rest = _normalize(q_lower[m.end():])
                key = " vs ".join(sorted(teams)) + (f" | {rest}" if rest else "")
                return QuestionStructure(QuestionType.TEAM_MATCHUP, teams, key, question)

        for question_type, patterns in (
            (QuestionType.RANGE, self.RANGE_PATTERNS),
            (QuestionType.THRESHOLD_GTE, self.THRESHOLD_GTE_PATTERNS),
            (QuestionType.THRESHOLD_LTE, self.THRESHOLD_LTE_PATTERNS),
        ):
            for pattern in patterns:
                m = _pick_count_match(re.finditer(pattern, q_lower), q_lower)
                if m:
                    values = [int(g.replace(",", "")) for g in m.groups()]
                    return QuestionStructure(question_type, values, blank(m), question)

        q_stripped = q_lower.rstrip(" ?")
        for pattern in self.ENUM_PATTERNS:
            m = re.search(pattern, q_stripped)
            if m:
                option = _normalize(m.group("option"))
                key = _normalize(q_stripped[:m.start("option")] + " {} " + q_stripped[m.end("option"):])
                return QuestionStructure(QuestionType.ENUM, [option], key, question)

        return QuestionStructure(QuestionType.BINARY, [], "", question)

    def find_related_markets(self, market: Market, all_markets: list[Market]) -> Optional[MarketGroup]:
        """The other options of the same negative-risk event among `all_markets`, or None."""
        if not market.neg_risk_market_id:
            return None

        structure = self.parse_question_structure(market.question)
        if structure.question_type == QuestionType.BINARY:
            return None

        related = []
        for other in all_markets:
            if other.id == market.id or other.neg_risk_market_id != market.neg_risk_market_id:
                continue
            other_structure = self.parse_question_structure(other.question)
            if self._same_group(structure, other_structure):
                related.append(other)

        if not related:
            return None

        return MarketGroup(
            primary_market=market,
            related_markets=related,
            group_type=structure.question_type,
            group_id=market.neg_risk_market_id,
        )

    @staticmethod
    def _same_group(a: QuestionStructure, b: QuestionStructure) -> bool:
        if not a.group_key or a.group_key != b.group_key:
            return False
        if a.question_type in COUNT_TYPES:
            return b.question_type in COUNT_TYPES
        return a.question_type == b.question_type

    def generate_complementary_signals(
        self,
        primary_signal: StrategySignal,
        market_group: Optional[MarketGroup],
    ) -> list[StrategySignal]:
        """
        NO signals for the related markets the primary signal's outcome rules out.

        Uses primary_signal.confirmed_value / outcome_is_final (falling back to
        the reason text). Nothing is generated if the confirmed value doesn't
        fit the primary market, or fits one of the other options too. Markets
        that don't pass validate_no_signal_safe() are skipped. Sizes are left
        at 0 for the caller to fill in.
        """
        if not market_group or not self.config.auto_no_signals:
            return []

        confirmed_value = self.extract_confirmed_value(primary_signal)
        if confirmed_value is None:
            logger.debug(f"No confirmed value on signal for {primary_signal.market.slug}, no NO signals")
            return []

        if not self._fits_only_primary(primary_signal.market, market_group.related_markets, confirmed_value):
            logger.info(
                f"Confirmed value {confirmed_value!r} doesn't single out {primary_signal.market.slug}, "
                f"no NO signals"
            )
            return []

        is_final = primary_signal.outcome_is_final
        signals = []
        for related in market_group.related_markets:
            if not self.validate_no_signal_safe(related, confirmed_value, is_final):
                logger.debug(f"Skipping NO on {related.slug}: not safe with confirmed value {confirmed_value}")
                continue

            no_price = related.no_price
            if no_price <= 0 or no_price >= Decimal("0.99"):
                logger.debug(f"Skipping NO on {related.slug}: nothing to gain at {no_price}")
                continue

            signals.append(StrategySignal(
                market=related,
                strategy=primary_signal.strategy,
                side=OrderSide.BUY,
                token_id=related.no_token.token_id,
                target_price=no_price,
                target_size=Decimal("0"),
                confidence=primary_signal.confidence,
                signal_strength=SignalStrength.STRONG,
                reason=f"Mutual exclusivity: {primary_signal.market.question} confirmed with {confirmed_value}",
                data_sources=list(primary_signal.data_sources),
                confirmed_value=confirmed_value,
                outcome_is_final=is_final,
            ))
            logger.info(f"NO signal for {related.slug} (ruled out by {confirmed_value})")

        return signals

    def _fits_only_primary(self, primary: Market, related: list[Market], confirmed_value: Any) -> bool:
        structure = self.parse_question_structure(primary.question)
        if structure.question_type in COUNT_TYPES:
            # A count settles buckets on its own; the per-market rules handle it
            return isinstance(confirmed_value, int) and not isinstance(confirmed_value, bool)

        if not isinstance(confirmed_value, str):
            return False
        options = [structure] + [self.parse_question_structure(m.question) for m in related]
        if structure.question_type == QuestionType.ENUM:
            matches = [o for o in options if o.question_type == QuestionType.ENUM and _same_option(confirmed_value, o.values[0])]
            return len(matches) == 1 and matches[0] is structure
        if structure.question_type == QuestionType.TEAM_MATCHUP:
            return any(_same_option(confirmed_value, team) for team in structure.values)
        return False

    def validate_no_signal_safe(self, market: Market, confirmed_value: Any, is_final: bool = False) -> bool:
        """
        True only if `market` is certain to resolve NO given the confirmed value.

        With a live count of 250: "200-239" and "under 240" -> True (counts
        only go up), "260-279" and "300+" -> False until the count is final,
        "200+" -> False (that one is YES). With "Oracle" confirmed as final,
        "Will Microsoft acquire TikTok?" -> True.
        """
        structure = self.parse_question_structure(market.question)
        qt = structure.question_type

        if qt in COUNT_TYPES:
            if not isinstance(confirmed_value, int) or isinstance(confirmed_value, bool):
                return False
            count = confirmed_value
            if qt == QuestionType.RANGE:
                low, high = structure.values
                return count > high or (is_final and count < low)
            if qt == QuestionType.THRESHOLD_GTE:
                return is_final and count < structure.values[0]
            return count > structure.values[0]

        if not is_final or not isinstance(confirmed_value, str) or not confirmed_value.strip():
            return False

        if qt == QuestionType.ENUM:
            return not _same_option(confirmed_value, structure.values[0])

        if qt == QuestionType.TEAM_MATCHUP:
            yes_team, no_team = structure.values
            # NO on a matchup market means backing the second team, so the
            # winner has to be that team, and clearly not the first one
            return _same_option(confirmed_value, no_team) and not _same_option(confirmed_value, yes_team)

        return False

    @staticmethod
    def extract_confirmed_value(signal: StrategySignal) -> Optional[Any]:
        """signal.confirmed_value, or a "count=120" / "winner=t1" parsed from the reason."""
        if signal.confirmed_value is not None:
            return signal.confirmed_value

        reason = signal.reason.lower()
        count_match = re.search(r"count[=:]\s*(\d+)", reason)
        if count_match:
            return int(count_match.group(1))

        winner_match = re.search(r"winner[=:]\s*([\w .'-]+?)(?:[,;)]|$)", reason)
        if winner_match:
            return winner_match.group(1).strip()

        return None

    def clear_cache(self) -> None:
        self._structure_cache.clear()


@dataclass
class MarketGroup:
    """A market plus the other options of the same question."""
    primary_market: Market
    related_markets: list[Market] = field(default_factory=list)
    group_type: str = ""
    group_id: str = ""
