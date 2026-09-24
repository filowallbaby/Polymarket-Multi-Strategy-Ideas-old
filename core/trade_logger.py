"""
Structured trade log for later analysis and the dashboard.

Every event (trade opened/closed, trade error, rejected signal, skipped
market, daily summary) is appended as one JSON object per line to
config.trade_log_file. Daily stats (PnL, win rate, trade counts) are kept in
memory and flushed as a DAILY_SUMMARY entry when the UTC date changes or on
close().
"""

from __future__ import annotations
import json
import logging
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from config.settings import LoggingConfig

if TYPE_CHECKING:
    from models.domain import Position, StrategySignal


logger = logging.getLogger(__name__)


class DecimalEncoder(json.JSONEncoder):
    """JSON encoder for Decimal (as float), datetime (ISO 8601) and enums (value, else name)."""
    def default(self, o):
        if isinstance(o, Decimal):
            return float(o)
        if isinstance(o, datetime):
            return o.isoformat()
        # Enums; this also catches any other object with .value or .name
        if hasattr(o, 'value'):
            return o.value
        if hasattr(o, 'name'):
            return o.name
        return super().default(o)


class TradeLogger:
    """Writes trade events to a JSON Lines file and tracks daily stats."""
    def __init__(self, config: LoggingConfig):
        self.config = config
        self._trade_log_path = Path(config.trade_log_file)
        self._ensure_log_dir()

        # Totals for the current UTC day
        self._daily_stats = {
            'trades_opened': 0,
            'trades_closed': 0,
            'total_pnl': Decimal("0"),
            'wins': 0,
            'losses': 0,
            'date': datetime.now(timezone.utc).date().isoformat()
        }
    
    def _ensure_log_dir(self) -> None:
        self._trade_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _reset_daily_stats_if_needed(self) -> None:
        """On a new UTC day, write yesterday's summary and start fresh counters."""
        today = datetime.now(timezone.utc).date().isoformat()
        if self._daily_stats['date'] != today:
            self._write_daily_summary()
            self._daily_stats = {
                'trades_opened': 0,
                'trades_closed': 0,
                'total_pnl': Decimal("0"),
                'wins': 0,
                'losses': 0,
                'date': today
            }
    
    def log_trade_opened(
        self,
        position: Position,
        signal: StrategySignal,
        market_question: str
    ) -> None:
        """Record a new position along with the signal that opened it (reason, sources, hedge)."""
        self._reset_daily_stats_if_needed()
        self._daily_stats['trades_opened'] += 1

        log_entry = {
            'event': 'TRADE_OPENED',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'trade_id': position.id,
            'market_id': position.market_id,
            'market_question': market_question,
            'strategy': signal.strategy.name,
            'side': signal.side.value,
            'outcome': position.outcome,
            'entry_price': float(position.avg_entry_price),
            'size': float(position.size),
            'confidence': float(signal.confidence),
            'signal_strength': signal.signal_strength.name,
            'entry_reason': signal.reason,
            'data_sources': signal.data_sources,
            'source_agreement': signal.source_agreement,
            'requires_hedge': signal.requires_hedge,
            'hedge_exchange': signal.hedge_exchange,
            'hedge_symbol': signal.hedge_symbol,
        }

        self._write_log_entry(log_entry)

        logger.info(
            f"[TRADE OPENED] {position.id} | {signal.strategy.name} | "
            f"{signal.side.value} {position.outcome} @ {position.avg_entry_price:.4f} | "
            f"Reason: {signal.reason[:50]}..."
        )
    
    def log_trade_closed(
        self,
        position: Position,
        exit_reason: str,
        market_question: str = ""
    ) -> None:
        """
        Record a closed position with its PnL, exit price and holding time.

        Also adds the PnL to today's totals. A trade with exactly zero PnL counts
        as neither a win nor a loss.
        """
        self._reset_daily_stats_if_needed()
        self._daily_stats['trades_closed'] += 1

        pnl = position.realized_pnl
        pnl_pct = position.realized_pnl_pct

        self._daily_stats['total_pnl'] += pnl
        if pnl > 0:
            self._daily_stats['wins'] += 1
        elif pnl < 0:
            self._daily_stats['losses'] += 1

        log_entry = {
            'event': 'TRADE_CLOSED',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'trade_id': position.id,
            'market_id': position.market_id,
            'market_question': market_question,
            'strategy': position.strategy.name,
            'outcome': position.outcome,
            'entry_price': float(position.avg_entry_price),
            'exit_price': float(position.exit_price if position.exit_price is not None else position.current_price),
            'size': float(position.size),
            'pnl': float(pnl),
            'pnl_pct': float(pnl_pct),
            'entry_reason': position.entry_reason,
            'exit_reason': exit_reason,
            'duration_seconds': (datetime.now(timezone.utc) - position.opened_at).total_seconds(),
            'hedge_exchange': position.hedge_exchange,
            'hedge_symbol': position.hedge_symbol,
        }

        self._write_log_entry(log_entry)

        pnl_sign = "+" if pnl >= 0 else ""
        logger.info(
            f"[TRADE CLOSED] {position.id} | {position.strategy.name} | "
            f"PnL: {pnl_sign}${pnl:.2f} ({pnl_sign}{pnl_pct:.2f}%) | "
            f"Exit: {exit_reason}"
        )
    
    def log_trade_error(
        self,
        signal: StrategySignal,
        error_message: str,
        market_question: str = ""
    ) -> None:
        """Record a failed execution (insufficient balance, API error, rejected order...) with the signal we tried."""
        log_entry = {
            'event': 'TRADE_ERROR',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'market_id': signal.market.id,
            'market_question': market_question,
            'strategy': signal.strategy.name,
            'side': signal.side.value,
            'target_price': float(signal.target_price),
            'target_size': float(signal.target_size),
            'error_message': error_message,
            'reason': signal.reason,
        }

        self._write_log_entry(log_entry)

        logger.error(
            f"[TRADE ERROR] {signal.strategy.name} | "
            f"Market: {signal.market.id[:16]}... | Error: {error_message}"
        )
    
    def log_signal_rejected(
        self,
        signal: StrategySignal,
        rejection_reason: str,
        market_question: str = ""
    ) -> None:
        """
        Record a valid signal that risk checks or filters turned down.

        Useful for seeing how many opportunities we pass on and for tuning risk
        limits.
        """
        log_entry = {
            'event': 'SIGNAL_REJECTED',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'market_id': signal.market.id,
            'market_question': market_question,
            'strategy': signal.strategy.name,
            'side': signal.side.value,
            'target_price': float(signal.target_price),
            'target_size': float(signal.target_size),
            'confidence': float(signal.confidence),
            'signal_reason': signal.reason,
            'rejection_reason': rejection_reason,
        }

        self._write_log_entry(log_entry)

        logger.info(
            f"[SIGNAL REJECTED] {signal.strategy.name} | "
            f"Reason: {rejection_reason}"
        )
    
    def log_market_skipped(
        self,
        market_id: str,
        market_question: str,
        skip_reason: str
    ) -> None:
        """Record a market skipped during the scan (no strategy, low liquidity, filtered category...)."""
        log_entry = {
            'event': 'MARKET_SKIPPED',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'market_id': market_id,
            'market_question': market_question,
            'skip_reason': skip_reason,
        }

        self._write_log_entry(log_entry)

        logger.debug(
            f"[MARKET SKIPPED] {market_id[:16]}... | Reason: {skip_reason}"
        )
    
    def _write_log_entry(self, entry: dict) -> None:
        """Append one JSON line to the trade log. I/O errors are logged, never raised."""
        try:
            with open(self._trade_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, cls=DecimalEncoder) + '\n')
        except Exception as e:
            # A logging failure must never take the bot down
            logger.error(f"Failed to write trade log: {e}")

    def _write_daily_summary(self) -> None:
        """Write a DAILY_SUMMARY entry for the current stats. Skipped if nothing was closed today."""
        if self._daily_stats['trades_closed'] == 0:
            return

        win_rate = (
            self._daily_stats['wins'] / self._daily_stats['trades_closed'] * 100
            if self._daily_stats['trades_closed'] > 0 else 0
        )

        summary = {
            'event': 'DAILY_SUMMARY',
            'date': self._daily_stats['date'],
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'trades_opened': self._daily_stats['trades_opened'],
            'trades_closed': self._daily_stats['trades_closed'],
            'total_pnl': float(self._daily_stats['total_pnl']),
            'wins': self._daily_stats['wins'],
            'losses': self._daily_stats['losses'],
            'win_rate_pct': win_rate,
        }

        self._write_log_entry(summary)

        pnl_sign = "+" if self._daily_stats['total_pnl'] >= 0 else ""
        logger.info(
            f"[DAILY SUMMARY] Date: {self._daily_stats['date']} | "
            f"Trades: {self._daily_stats['trades_closed']} | "
            f"PnL: {pnl_sign}${self._daily_stats['total_pnl']:.2f} | "
            f"Win Rate: {win_rate:.1f}%"
        )
    
    def get_daily_stats(self) -> dict:
        """Copy of today's stats (rolls over to a new day first if needed)."""
        self._reset_daily_stats_if_needed()
        return dict(self._daily_stats)

    def get_recent_trades(self, limit: int = 50) -> list[dict]:
        """
        Most recent TRADE_OPENED / TRADE_CLOSED entries, newest first.

        Only the last limit*2 lines of the file are scanned, so if the tail is
        mostly skips and errors this can return fewer than `limit` trades.
        Malformed lines are skipped.
        """
        trades = []
        try:
            if self._trade_log_path.exists():
                with open(self._trade_log_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    # Newest first; limit*2 leaves room for non-trade events
                    for line in reversed(lines[-limit*2:]):
                        try:
                            entry = json.loads(line.strip())
                            if entry.get('event') in ('TRADE_OPENED', 'TRADE_CLOSED'):
                                trades.append(entry)
                                if len(trades) >= limit:
                                    break
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.error(f"Failed to read trade log: {e}")

        return trades
    
    def get_performance_summary(self, days: int = 7) -> dict:
        """
        PnL, win rate, best/worst trade and a per-strategy breakdown for trades
        closed in the last `days` days.

        Returns all-zero stats if there are no trades, and {} if the log can't
        be read.
        """
        from datetime import timedelta

        trades = []
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)

        try:
            if self._trade_log_path.exists():
                with open(self._trade_log_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            entry = json.loads(line.strip())
                            if entry.get('event') == 'TRADE_CLOSED':
                                timestamp_str = entry.get('timestamp', '')
                                if timestamp_str:
                                    trade_time = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                                    if trade_time >= cutoff_date:
                                        trades.append(entry)
                                else:
                                    # No timestamp: include it anyway
                                    trades.append(entry)
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.error(f"Failed to read trade log: {e}")
            return {}

        if not trades:
            return {
                'total_trades': 0,
                'total_pnl': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0,
                'avg_pnl_per_trade': 0,
                'best_trade': 0,
                'worst_trade': 0,
                'by_strategy': {}
            }

        total_pnl = sum(t.get('pnl', 0) for t in trades)
        wins = sum(1 for t in trades if t.get('pnl', 0) > 0)
        losses = sum(1 for t in trades if t.get('pnl', 0) < 0)
        pnls = [t.get('pnl', 0) for t in trades]

        by_strategy = {}
        for t in trades:
            strat = t.get('strategy', 'UNKNOWN')
            if strat not in by_strategy:
                by_strategy[strat] = {'trades': 0, 'pnl': 0, 'wins': 0}
            by_strategy[strat]['trades'] += 1
            by_strategy[strat]['pnl'] += t.get('pnl', 0)
            if t.get('pnl', 0) > 0:
                by_strategy[strat]['wins'] += 1

        return {
            'total_trades': len(trades),
            'total_pnl': total_pnl,
            'wins': wins,
            'losses': losses,
            'win_rate': wins / len(trades) * 100 if trades else 0,
            'avg_pnl_per_trade': total_pnl / len(trades) if trades else 0,
            'best_trade': max(pnls) if pnls else 0,
            'worst_trade': min(pnls) if pnls else 0,
            'by_strategy': by_strategy
        }

    def close(self) -> None:
        """Write the summary for the current day so it isn't lost on shutdown."""
        self._write_daily_summary()