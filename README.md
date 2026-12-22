# Polymarket Multi Strategy Ideas

This Python bot watches [Polymarket](https://polymarket.com) for trades. Say one of its strategies wants to buy at 40 cents a share. With the default $10 stake, that's 25 shares. Leave the wallet keys empty and the bot writes the idea to `logs/app.log`. Give it trading credentials and it can send a real order at that price. The log alone can't tell you whether anyone would have sold you those shares.

## Running it without a wallet

Use Python 3.10 or newer. From the repo root, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the dependencies and run the tests:

```sh
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m pytest
```

The tests use saved data and fake clients. To watch current markets, start from a fresh checkout with the wallet fields in [config/config.yaml](config/config.yaml) empty. Check your local `.env` and shell environment too: neither should set `POLYMARKET_PRIVATE_KEY` or `DRIFT_PRIVATE_KEY`. Start the bot with `python main.py` and look for the read-only message in the app log. Ctrl+C stops it. If you want the individual signals, `logs/trades.log` has one JSON record per event, including signals skipped in read-only mode.

## How it picks a strategy

Every 30 seconds by default, the scanner asks the Gamma API for active markets. It skips closed markets and sets aside events that are still too far out. For the rest, the [router](core/router.py) goes down this list until an enabled strategy accepts the market:

| Market | What the strategy reads |
| --- | --- |
| Sports | Live scores from FlashScore. A lead with a minute left is a different bet from the same lead at half time. |
| Esports | Gold, towers and the state of the game in League of Legends. |
| Earnings | SEC filings and headlines reporting whether a company beat or missed earnings. |
| Mention counts | Posts, captions or transcripts, depending on what's being counted. |
| Legal events | Court records and news about a ruling or another named outcome. |
| Political events | News reports that the event in the question has happened. |
| Crypto price thresholds | The price on Drift, recent volatility and time left until expiry. |
| Market making | The best bid and ask, if none of the earlier strategies takes the market. |

Each [strategy](strategies) has its own rules. For example, the tweet counter assumes a noon-to-noon Eastern time window. If the market uses another cutoff, even a perfectly counted feed answers the wrong question. The feeds have limits too: scores and headlines can arrive late, public Nitter instances come and go, and the crypto pricing model leaves out jumps and fees.

## If you connect a trading wallet

The command is still `python main.py`. Polymarket reads `POLYMARKET_PRIVATE_KEY` and, for a funded proxy account, `POLYMARKET_FUNDER_ADDRESS`. Put credentials in your environment or a local `.env` beside `main.py`. A signal that needs a hedge on [Drift](https://www.drift.trade) also needs a working Drift trading connection and `DRIFT_PRIVATE_KEY`; otherwise the bot skips it.

If only 10 of those 25 shares fill before the entry times out, the [execution code](execution/engine.py) cancels the rest and tracks the 10 that filled. It uses the filled position for a hedge or take-profit order when the strategy calls for one. Positions and pending entries go in `data/positions.json` so the bot can pick them up after a restart. Some strategies can also buy NO on other outcomes of the same event if their rules say those outcomes are ruled out.

In [config/config.yaml](config/config.yaml), `fixed_trade_size_usd` sets the stake and `entry_timeout_seconds` sets how long an entry can sit on the book. The scanner filters, hedge leverage and each strategy's `enabled` switch live there too. [config/settings.py](config/settings.py) has the defaults. If you use EDGAR, set `SEC_USER_AGENT` to a real contact; the speech strategy uses `YOUTUBE_API_KEY` to find videos. Before putting money in either venue, check the trading restrictions where you live.
