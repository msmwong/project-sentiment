# Project Sentiment — Quantitative Specification & Data Contract

## 1. Universe & Scope
Tracks the **Top 20 largest US-listed stocks** (NYSE / NASDAQ) with continuous `>= 3Y` (`>= 750` trading days) price and social sentiment history:
`AAPL`, `GOOGL`, `MSFT`, `NVDA`, `AMZN`, `AVGO`, `META`, `TSM`, `TSLA`, `BRK.B`, `LLY`, `WMT`, `MU`, `V`, `JPM`, `AMD`, `XOM`, `JNJ`, `MA`, `CSCO`.

- Dual share classes are deduplicated (`GOOGL` retained over `GOOG` due to ~1.8x higher Stocktwits message volume).
- Recent 2026 IPOs (`SPCX`, `ANT`) are excluded because they lack 3Y price and sentiment history.
- Benchmark: `SPY` (S&P 500 ETF) for market-adjusted excess returns.

## 2. Public Zero-API-Key Data Feeds
1. **Stocktwits Historical Sentiment API v2** (`/sentiment-api/v2/{sym}/chart?zoom=5Y`): ~1,828 daily rows (`2021-12` to present) providing >500 days of burn-in so the 3Y window (`3M`–`3Y`) is 100% warmed up.
2. **Stocktwits Live Detail, 61D `% Bullish / % Bearish`, and Social Stream**: Real-time snapshot, watchlist count, and latest tagged posts.
3. **Yahoo Finance Chart API v8**: 5Y daily adjusted close prices (`SPY` + 20 stocks) with overnight `NaN` close recovery using `meta.regularMarketPrice` + `meta.regularMarketTime` in `America/New_York`.
4. **ApeWisdom Reddit Buzz API**: Live Reddit ranks, 24H mentions, velocity, and upvotes (persisted chronologically in `data/state/reddit_mentions_history.json`).
5. **CompaniesMarketCap**: Live USD market caps (billions) with fallback to curated Dec 2026 values.

## 3. Strictly Causal Metrics (Zero Look-Ahead <= 1e-12)
- `raw_sent`: Clipped to `[-1.0, +1.0]` to handle historical ticker-change spikes (e.g., `META` 2022).
- **Inter-Session Calendar Rollup `(t_{k-1}, t_k]`**: Trading day $t_k$ aggregates all calendar-day Stocktwits entries strictly after the prior trading session $t_{k-1}$ up through $t_k$ (capturing weekends and market holidays such as Christmas). Sentiment & participation ratio use message-volume-weighted means; `msg_volume` uses the **daily mean** across the interval to prevent mechanical 3x–4x post-holiday volume spikes.
- **Provisional Off-Hours / Holiday Pulse**: Any Stocktwits calendar days strictly after `last_market_price_date` are aggregated via the same volume-weighted rule to compute a provisional live EMA5, `live_sent_z_252`, `live_sent_index`, and `offhours_delta_z` displayed alongside the last market-close reading (without mutating the price-aligned backtest panel).
- **Dual Date Reporting**: Both `last_market_price_date` (latest equity close) and `last_social_date` (+ newest stream post UTC/HKT timestamp) are explicitly reported across header, hero, screener, charts, and audit cards.
- `sent_ema5`: Causal 5D EMA (`span=5, adjust=False`).
- `sent_ema21`: Causal 21D EMA (`span=21, adjust=False`).
- `sent_z_252`: Causal 252D rolling z-score (`min_periods=63, ddof=1`, clipped `[-3.5, +3.5]`) of `sent_ema5`.
- `sent_z_63`: Causal 63D rolling z-score (`min_periods=21, ddof=1`, clipped `[-3.5, +3.5]`) of `sent_ema5`.
- `sent_index`: `100.0 * norm.cdf(sent_z_252 / 1.25)` (`0–100`).
- `sent_pct_252`: Causal 252D rolling percentile rank (`0–100%`).
- `sent_mom_5d`: `sent_z_252[t] - sent_z_252[t-5]`.
- `vol_z_252`: Causal 252D rolling z-score of `log1p(messageVolume)`.
- `part_z_252`: Causal 252D rolling z-score of `participationRatio`.

End-truncation invariance is audited at `T - 21` and `T - 63` trading days and must satisfy `max_abs_diff <= 1e-12`.

## 4. Regime Thresholds
| `sent_z_252` | Label | Tone |
|---|---|---|
| `>= +1.50` | Extreme Greed | `caution` |
| `+0.75 to +1.50` | Bullish | `bullish` |
| `-0.75 to +0.75` | Neutral | `neutral` |
| `-1.50 to -0.75` | Bearish | `caution` |
| `<= -1.50` | Extreme Fear | `bearish` |

## 5. Backtesting & Econometric Tests
All modules run on both **3Y Window (`last 756 trading days`)** and **Full Causal Cycle (`~4.5Y`)**:
- **Module A — Lead-Lag Cross-Correlation**: Level-to-return `corr(sent_z_252[t], daily_ret[t + L])` across `L ∈ [-10, -5, -3, -2, -1, 0, +1, +2, +3, +5, +10, +21]` plus cumulative past/forward windows. Avoids mechanical first-difference smoothing artifacts.
- **Module B — VAR(5) Granger Causality F-Tests**: Exact OLS restricted vs. unrestricted F-tests for both `Sent → Ret` and `Ret → Sent` (`α = 0.05`).
- **Module C — Contrarian Extremes Event Study**: 7 buckets (`<= -2.0`, `<= -1.5`, Capitulation+Vol, Neutral, `>= +1.5`, `>= +2.0`, Euphoria+Vol) across `5D / 10D / 21D / 63D`, Raw & SPY-Excess, All-Days & De-Overlapped `10D` cooldown events, Welch's t-tests vs Neutral, and `T+1` vs `T+2` execution lag check.
- **Module D — Strategy Backtests (`T+1`, `5 bps` one-way cost, `70/30` IS/OOS)**:
  - Weekly cross-sectional rotation (`Contrarian Bottom-5`, `Momentum Top-5`, `Contrarian L/S 50/50`) vs `Equal-Weight Top 20` & `SPY`.
  - Single-stock unlevered tactical overlay (`55%–100%` weight schedule).
