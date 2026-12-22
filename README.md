# Polymarket Multi Strategy Ideas

This is a Python bot for trying out different ways to price a [Polymarket](https://polymarket.com) market. Give it a basketball game and it looks at the live score. Give it a question about Bitcoin and it compares the market price with an estimate based on prices from [Drift](https://www.drift.trade).

**On a fresh checkout with no wallet keys, it watches markets and logs the orders it would send. With trading credentials configured, the same command can send real orders.** Read-only logs don't simulate fills or tell you what a strategy would have earned.

## Try it without a wallet

Use Python 3.10 or newer. From the repo root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux, then run:

```sh
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m pytest
```

The tests use fixtures and fake clients. To watch current markets, leave the wallet fields in [config/config.yaml](config/config.yaml) empty, and make sure `POLYMARKET_PRIVATE_KEY` and `DRIFT_PRIVATE_KEY` aren't set in your environment or a local `.env`. Then run:

```sh
python main.py
```

Look in `logs/app.log` for the read-only startup message. When a strategy finds an entry, the log shows what it would buy or sell. `logs/trades.log` records trade events and rejected signals as JSON lines. Stop with Ctrl+C.

## What gets a look

The scanner pulls markets from the Gamma API every 30 seconds by default. It skips closed markets, puts distant events aside and passes the ones worth watching to the [router](core/router.py). The first enabled strategy that accepts a market gets it. Here's the order:

| Strategy | What it looks at |
| --- | --- |
| Sports | The score, the lead and how much time is left, from FlashScore. |
| Esports | Gold, towers and the state of a League of Legends match. |
| Earnings | SEC filings and news headlines for an earnings beat or miss. |
| Mention counts | Posts, captions or transcripts, depending on whether the question is about a post count or words spoken. |
| Legal events | Court records and reporting about a ruling or other named outcome. |
| Event-driven news | Reporting that an election or political event has happened. |
| Fair value | A crypto price threshold, time to expiry and recent Drift prices. |
| Market making | The gap between the best bid and ask when none of the earlier strategies takes the market. |

The [strategy implementations](strategies) have the entry and exit rules. For example, counting posts assumes a noon-to-noon Eastern time window; check the wording of the market before treating the count as an answer. Scores, headlines and public Nitter instances can disappear or lag. The fair-value estimate doesn't account for fees or price jumps.

## When orders are enabled

The bot reads wallet settings from its environment or a local `.env` beside `main.py`. Polymarket uses `POLYMARKET_PRIVATE_KEY` and, for a funded proxy account, `POLYMARKET_FUNDER_ADDRESS`. A Drift hedge needs `DRIFT_PRIVATE_KEY`; signals that require a hedge are skipped if Drift trading isn't available. Check the platform rules and the trading restrictions where you live before using real funds.

The [execution code](execution/engine.py) sizes an entry using `fixed_trade_size_usd`. If the limit order times out, it cancels the unfilled part and keeps track of any shares that did fill. Hedges and take-profit orders depend on the filled position. Some strategies also signal NO on other outcomes of the same event when their rules treat those outcomes as ruled out. Positions and pending entries are saved in `data/positions.json` for the next start.

To change what runs, edit [config/config.yaml](config/config.yaml). Each strategy has an `enabled` switch. The same file sets the scanner filters, entry timeout and hedge leverage; [config/settings.py](config/settings.py) has the defaults. For EDGAR, set `SEC_USER_AGENT` to a real contact. `YOUTUBE_API_KEY` is used to find videos for speech markets.
