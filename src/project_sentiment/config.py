"""Configuration, Top 20 US-listed equity universe, and shared constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Project directories (all persisted state records use relative basenames only)
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_CACHE_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
STATE_DIR = DATA_DIR / "state"
DIST_DIR = REPO_ROOT / "dist"
TEMPLATES_DIR = PACKAGE_DIR / "templates"

PAYLOAD_PATH = PROCESSED_DIR / "dashboard_payload.json"
DIST_PAYLOAD_PATH = DIST_DIR / "dashboard_payload.json"
DIST_HTML_PATH = DIST_DIR / "project_sentiment_dashboard.html"
DIST_INDEX_PATH = DIST_DIR / "index.html"
REDDIT_HISTORY_PATH = STATE_DIR / "reddit_mentions_history.json"

BENCHMARK_SYMBOL = "SPY"
CACHE_TTL_SECONDS = 6 * 3600  # 6 hours unless --refresh is passed
MIN_TRADING_DAYS_3Y = 750
DISPLAY_TRADING_DAYS_3Y = 756  # ~3 trading years (252 * 3)
FULL_CYCLE_WARMUP_START_DAYS = 126  # minimum causal warmup for Z-score metrics
TRANSACTION_COST_BPS = 5.0  # 5 bps one-way institutional cost

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class StockConfig:
    """Single stock entry in the Top 20 US-listed universe."""

    rank: int
    ticker: str
    yf_symbol: str
    st_symbol: str
    name: str
    sector: str
    fallback_mcap_bn: float


# Top 20 largest US-listed stocks (NYSE/NASDAQ) with >= 3Y continuous history.
# Dual share classes are deduplicated (GOOGL retained over GOOG due to ~1.8x
# higher Stocktwits message volume). Recent 2026 IPOs (< 3Y bars) are excluded.
TOP_20_UNIVERSE: tuple[StockConfig, ...] = (
    StockConfig(1, "AAPL", "AAPL", "AAPL", "Apple Inc.", "Information Technology", 5023.3),
    StockConfig(2, "GOOGL", "GOOGL", "GOOGL", "Alphabet Inc.", "Communication Services", 3555.4),
    StockConfig(3, "MSFT", "MSFT", "MSFT", "Microsoft Corp.", "Information Technology", 3465.3),
    StockConfig(4, "NVDA", "NVDA", "NVDA", "NVIDIA Corp.", "Information Technology", 3403.9),
    StockConfig(5, "AMZN", "AMZN", "AMZN", "Amazon.com Inc.", "Consumer Discretionary", 2965.1),
    StockConfig(6, "AVGO", "AVGO", "AVGO", "Broadcom Inc.", "Information Technology", 1905.8),
    StockConfig(7, "META", "META", "META", "Meta Platforms Inc.", "Communication Services", 1883.7),
    StockConfig(8, "TSM", "TSM", "TSM", "Taiwan Semiconductor (ADR)", "Information Technology", 1805.5),
    StockConfig(9, "TSLA", "TSLA", "TSLA", "Tesla Inc.", "Consumer Discretionary", 1555.5),
    StockConfig(10, "BRK.B", "BRK-B", "BRK.B", "Berkshire Hathaway Inc.", "Financials", 1248.9),
    StockConfig(11, "LLY", "LLY", "LLY", "Eli Lilly & Co.", "Health Care", 1202.3),
    StockConfig(12, "WMT", "WMT", "WMT", "Walmart Inc.", "Consumer Staples", 987.5),
    StockConfig(13, "MU", "MU", "MU", "Micron Technology Inc.", "Information Technology", 859.5),
    StockConfig(14, "V", "V", "V", "Visa Inc.", "Financials", 834.1),
    StockConfig(15, "JPM", "JPM", "JPM", "JPMorgan Chase & Co.", "Financials", 827.2),
    StockConfig(16, "AMD", "AMD", "AMD", "Advanced Micro Devices", "Information Technology", 796.3),
    StockConfig(17, "XOM", "XOM", "XOM", "Exxon Mobil Corp.", "Energy", 653.3),
    StockConfig(18, "JNJ", "JNJ", "JNJ", "Johnson & Johnson", "Health Care", 620.5),
    StockConfig(19, "MA", "MA", "MA", "Mastercard Inc.", "Financials", 597.2),
    StockConfig(20, "CSCO", "CSCO", "CSCO", "Cisco Systems Inc.", "Information Technology", 525.3),
)

EXCLUDED_CANDIDATES: list[dict[str, Any]] = [
    {
        "ticker": "SPCX",
        "name": "SpaceX",
        "reason": "Recent 2026 IPO (< 3Y trading & sentiment history: ~136 trading bars).",
    },
    {
        "ticker": "ANT",
        "name": "Anthropic",
        "reason": "Recent 2026 IPO (< 3Y trading & sentiment history: ~25 trading bars).",
    },
    {
        "ticker": "GOOG",
        "name": "Alphabet Inc. Class C",
        "reason": "Duplicate share class of Alphabet; GOOGL retained (~1.8x higher Stocktwits message volume).",
    },
]

# 5-tier Sentiment Regime Contract (on causal 252D Z-score of 5D EMA sentiment)
REGIME_TIERS: tuple[dict[str, Any], ...] = (
    {"key": "extreme_greed", "label": "Extreme Greed", "tone": "caution", "min_z": 1.50, "max_z": 99.0},
    {"key": "bullish", "label": "Bullish", "tone": "bullish", "min_z": 0.75, "max_z": 1.50},
    {"key": "neutral", "label": "Neutral", "tone": "neutral", "min_z": -0.75, "max_z": 0.75},
    {"key": "bearish", "label": "Bearish", "tone": "caution", "min_z": -1.50, "max_z": -0.75},
    {"key": "extreme_fear", "label": "Extreme Fear", "tone": "bearish", "min_z": -99.0, "max_z": -1.50},
)


def classify_regime(z_score: float | None) -> tuple[str, str, str]:
    """Return (regime_key, regime_label, regime_tone) for a causal Z-score."""
    if z_score is None or z_score != z_score:  # NaN check
        return ("neutral", "Neutral", "neutral")
    if z_score >= 1.50:
        return ("extreme_greed", "Extreme Greed", "caution")
    if z_score >= 0.75:
        return ("bullish", "Bullish", "bullish")
    if z_score > -0.75:
        return ("neutral", "Neutral", "neutral")
    if z_score > -1.50:
        return ("bearish", "Bearish", "caution")
    return ("extreme_fear", "Extreme Fear", "bearish")


LEAD_LAGS: tuple[int, ...] = (-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 21)
FORWARD_HORIZONS: tuple[int, ...] = (5, 10, 21, 63)
GRANGER_MAX_LAG: int = 5
EVENT_COOLDOWN_DAYS: int = 10
