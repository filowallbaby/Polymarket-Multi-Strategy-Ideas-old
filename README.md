# Polymarket Multi Strategy Ideas

An async Python bot that trades [Polymarket](https://polymarket.com) prediction
markets. It scans the active markets, hands each one to a strategy that knows
how to price it, places limit orders on the Polymarket CLOB, and follows the
positions until they close. Crypto price markets can be hedged with perps on
[Drift](https://www.drift.trade) (Solana).

This is a personal project and it trades real money when you give it keys.
Run it read-only first (no keys) and read the logs before you let it trade.

## How it works

1. **Scan**: every 30s the scanner pulls the most active markets from the
   Gamma API and sorts new ones into SKIP (resolved, expired, subjective
   questions), SCHEDULED (the event is days away, check back later) or
   CONTINUOUS (watch it now).
2. **Route**: each CONTINUOUS market goes to the first strategy that accepts
   it, in this order: sports, esports, earnings, mention counts, legal/events,
   event-driven news, fair value, market making.
3. **Evaluate**: every few seconds the strategy looks at fresh prices and its
   own data source and may return a signal.
4. **Execute**: a signal becomes a limit order for a fixed USD amount
   (`fixed_trade_size_usd`). Nothing else happens until it fills: then the
   Drift hedge (if the signal needs one) and the take-profit order go on. An
   entry that hasn't filled after `entry_timeout_seconds` is cancelled and
   any partial fill is kept. If the outcome rules out other options of the
   same question (another candidate, another tweet-count bucket), the bot
   also buys NO on those, but only when that NO is certain.
5. **Follow**: positions are checked every 15s for entry fills, take-profit
   fills, fair value exits and market resolution. Hedges are closed at
   expiry. Positions are saved to disk after every change.

## Strategies

| Strategy | Markets | Data | Enters when |
|---|---|---|---|
| Sports live racing | NBA, NFL, NHL, MLB, soccer games | FlashScore live scores (~1-3s) | A lead is historically near-safe (e.g. NBA 20+ points in the last 5 min) |
| Esports live racing | League of Legends matches | LoL Esports live stats (~5-15s) | Win-probability model says 95%+ with a big gold and tower lead |
| Earnings calendar | "Will X beat earnings?" | SEC EDGAR 8-K filings, Google News headlines | The result is out and clearly beats or misses |
| Mention count | Tweet-count buckets, "Will Powell say X N times?" | Nitter, YouTube live captions, Fed transcripts | The count makes the outcome certain or one mention away |
| Legal certainty | Verdicts, rulings, acquisitions, diplomatic meetings, strikes, IPOs | CourtListener, Supreme Court RSS, Reuters, web search | A court source at 95%+, or news consensus at 90%+ |
| Event driven | Elections, politics | DuckDuckGo news search, Twitter via Nitter | An authoritative outlet (AP, Reuters, BBC...) reports the result |
| Fair value | "Will BTC be above $X on Friday?" | Drift oracle prices | Market price is 20%+ below the GBM fair value; hedged on Drift |
| Market making | Anything with a spread of 2+ ticks | Order book | Quotes one tick above the best bid with a take-profit under the ask |

Most strategies hold until the market resolves. Market making exits on its
take-profit and fair value exits once the mispricing is gone.

## Setup

Python 3.10 or newer.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

`driftpy` pins older versions of a few packages, so pip may print a dependency
warning about `cffi`; it doesn't affect the bot.

## Configuration

Settings live in `config/config.yaml`. Anything missing falls back to the
defaults in `config/settings.py`, and unknown keys are reported in the log.

Keys don't go in the YAML. Put them in a `.env` file next to `main.py` (it's
in `.gitignore`) or set them as environment variables:

```
POLYMARKET_PRIVATE_KEY=0x...
POLYMARKET_FUNDER_ADDRESS=0x...
DRIFT_PRIVATE_KEY=...
YOUTUBE_API_KEY=...
SEC_USER_AGENT=Your Name you@example.com
```

- Without `POLYMARKET_PRIVATE_KEY` the bot is read-only: it scans and
  evaluates, and logs the orders it would have sent.
- Without `DRIFT_PRIVATE_KEY` signals that need a hedge are skipped.
- `SEC_USER_AGENT` is required by SEC for EDGAR requests. Use a real contact.
- `YOUTUBE_API_KEY` is only needed for speech mention markets.

The main knobs:

- `fixed_trade_size_usd`: size of every trade.
- `hedge_leverage`: the Drift hedge notional is the trade size times this.
- `entry_timeout_seconds`: how long an entry order may rest before it's cancelled.
- `scanner.*`: how often to scan and the volume/liquidity floor.
- one section per strategy, with `enabled` to switch it off.

## Running

```
python main.py
```

Stop it with Ctrl+C. Positions, including entry orders still waiting to
fill, are kept in `data/positions.json` and picked up again on the next start.

- `logs/app.log`: the application log (also printed to the console)
- `logs/trades.log`: one JSON object per line for every trade opened, closed
  or rejected, plus a daily summary

## Tests

```
python -m pytest
```

The tests don't touch the network: parsers are fed saved HTML/JSON samples
and the APIs are faked.

## Project layout

```
main.py                   entry point and the three loops
config/                   config.yaml and the settings dataclasses
models/domain.py          markets, orders, positions, signals
core/                     scanner, classifier, watchlist, router, pricing, trade log
strategies/               one module per strategy, plus mutual exclusivity
execution/                order execution and Drift hedge rebalancing
connectors/polymarket/    Gamma (market data) and CLOB (trading) clients
connectors/drift/         Drift prices and order execution
connectors/data_sources/  scrapers and APIs for news, scores, filings, tweets...
connectors/ib/            Interactive Brokers market data (not used by a strategy yet)
tests/
```

## Known limitations

- Most data sources are scrapers (FlashScore, Nitter, Google News, Reuters).
  They break when the sites change, and public Nitter instances come and go.
- Tweet-count windows assume Polymarket's usual noon-to-noon ET window.
- The fair value model is driftless GBM with volatility from recent Drift
  prices. It ignores fees and jumps.
- Drift and Polymarket both need a VPN from some countries; Google search
  doesn't work through most VPNs, which is why web search uses DuckDuckGo.

## Disclaimer

This software is provided as is. Prediction markets and perps can lose money
fast. Check the laws that apply where you live before trading.
