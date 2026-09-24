"""
Map crypto symbols like "BTC" to Drift Protocol perp market indexes.

Drift identifies perp markets by a numeric index. Indexes on mainnet-beta,
as of Dec 2024:
    - 0: SOL-PERP
    - 1: BTC-PERP
    - 2: ETH-PERP
    - 3: APT-PERP
    - 4: MATIC-PERP (now POL)
    - 5: ARB-PERP
    - 6: DOGE-PERP
    - 7: BNB-PERP
    - 8: SUI-PERP
    - 9: 1MPEPE-PERP
    - 10: OP-PERP
    - 11: RENDER-PERP
    - 12: XRP-PERP
    - 13: HNT-PERP
    - 14: INJ-PERP
    - 15: LINK-PERP
    - 16: RLB-PERP (deprecated)
    - 17: PYTH-PERP
    - 18: TIA-PERP
    - 19: JTO-PERP
    - 20: SEI-PERP
    - 21: AVAX-PERP
    - 22: WIF-PERP
    - 23: JUP-PERP
    - 24: DYM-PERP
    - 25: TAO-PERP
    - 26: W-PERP
    - 27: KMNO-PERP
    - 28: TNSR-PERP
    - 29: DRIFT-PERP
    - 30: IO-PERP

Reference: https://drift-labs.github.io/v2-teacher/
"""
from typing import Optional


# Asset symbol -> Drift perp market index (mainnet-beta)
DRIFT_PERP_MARKETS: dict[str, int] = {
    # Major crypto
    "SOL": 0,
    "BTC": 1,
    "ETH": 2,

    # Layer 1/2
    "APT": 3,
    "MATIC": 4,
    "POL": 4,  # MATIC was renamed to POL
    "ARB": 5,
    "AVAX": 21,
    "SUI": 8,
    "SEI": 20,
    "TIA": 18,
    "DYM": 24,

    # DeFi / Infrastructure
    "OP": 10,
    "INJ": 14,
    "LINK": 15,
    "PYTH": 17,
    "JTO": 19,
    "JUP": 23,
    "DRIFT": 29,

    # Meme / Speculative
    "DOGE": 6,
    "PEPE": 9,  # 1MPEPE-PERP
    "WIF": 22,

    # Others
    "BNB": 7,
    "RENDER": 11,
    "XRP": 12,
    "HNT": 13,
    "TAO": 25,
    "W": 26,
    "KMNO": 27,
    "TNSR": 28,
    "IO": 30,
}

# Reverse lookup: market index -> symbol
DRIFT_INDEX_TO_SYMBOL: dict[int, str] = {
    0: "SOL",
    1: "BTC",
    2: "ETH",
    3: "APT",
    4: "MATIC",
    5: "ARB",
    6: "DOGE",
    7: "BNB",
    8: "SUI",
    9: "PEPE",
    10: "OP",
    11: "RENDER",
    12: "XRP",
    13: "HNT",
    14: "INJ",
    15: "LINK",
    17: "PYTH",
    18: "TIA",
    19: "JTO",
    20: "SEI",
    21: "AVAX",
    22: "WIF",
    23: "JUP",
    24: "DYM",
    25: "TAO",
    26: "W",
    27: "KMNO",
    28: "TNSR",
    29: "DRIFT",
    30: "IO",
}

# Polymarket symbols come as "BTCUSDT" or "BTC", Drift only uses "BTC"
SYMBOL_ALIASES: dict[str, str] = {
    "BTCUSDT": "BTC",
    "ETHUSDT": "ETH",
    "SOLUSDT": "SOL",
    "BNBUSDT": "BNB",
    "DOGEUSDT": "DOGE",
    "XRPUSDT": "XRP",
    "AVAXUSDT": "AVAX",
    "LINKUSDT": "LINK",
    "MATICUSDT": "MATIC",
    "ARBUSDT": "ARB",
    "OPUSDT": "OP",
    "SUIUSDT": "SUI",
    "APTUSDT": "APT",
    "INJUSDT": "INJ",
    "TAOUSDT": "TAO",
    "TIAUSDT": "TIA",
    "SEIUSDT": "SEI",
    "JUPUSDT": "JUP",
    "WIFUSDT": "WIF",
    "PYTHUSDT": "PYTH",
    "RENDERUSDT": "RENDER",
    # Drift lists PEPE as 1MPEPE-PERP, priced per million tokens
    "1MPEPE": "PEPE",
}

# Quote suffixes glued to the base, as in "BTCUSDT" or "SOLPERP"
_QUOTE_SUFFIXES = ("PERP", "USDT", "USDC", "USD")


def get_drift_market_index(symbol: str) -> Optional[int]:
    """Drift market index for a symbol like "BTC" or "BTCUSDT", or None if Drift doesn't list it."""
    return DRIFT_PERP_MARKETS.get(normalize_symbol(symbol))


def get_drift_symbol(market_index: int) -> Optional[str]:
    return DRIFT_INDEX_TO_SYMBOL.get(market_index)


def is_supported_symbol(symbol: str) -> bool:
    """True if the asset has a Drift perp market we can hedge on."""
    return get_drift_market_index(symbol) is not None


def normalize_symbol(symbol: str) -> str:
    """
    Convert a symbol to the bare asset name Drift uses.

    Handles "btcusdt", "ETHUSD", "BTC-PERP", "BTC-USD", "BTC/USDT" and
    "1MPEPE-PERP" ("BTC", "ETH", "PEPE"...).
    """
    symbol = symbol.upper().strip()

    if symbol in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[symbol]

    # With a separator the base is whatever comes before it
    for sep in ("-", "/", "_"):
        symbol = symbol.split(sep, 1)[0]

    for suffix in _QUOTE_SUFFIXES:
        if symbol.endswith(suffix) and len(symbol) > len(suffix):
            symbol = symbol[:-len(suffix)]
            break

    return SYMBOL_ALIASES.get(symbol, symbol)
