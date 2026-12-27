# Project Sentiment — Top 20 US Stocks Social Media Sentiment Dashboard

A strictly causal, zero-API-key quantitative social media sentiment tracker and backtesting suite covering the **Top 20 largest US-listed stocks** (`3M–3Y` interactive charts), featuring formal **VAR(5) Granger lead-lag tests**, **contrarian extremes event studies**, and **T+1 tradable strategy backtests**.

- **Live Dashboard:** [https://msmwong.github.io/project-sentiment/](https://msmwong.github.io/project-sentiment/)

## Key Features

1. **Top 20 Market Overview** — Dual **Market Price Date** & **Social Posts Date** header pills, cap-weighted & equal-weighted live sentiment Z-score (`0–100` index, including weekend/holiday off-hours ΔZ vs. last close), regime breadth bar, extremes callouts, sortable screener table with 63D inline SVG sparklines, and synchronized **20-stock small-multiples chart grid** (`3M | 6M | 1Y | 2Y | 3Y`).
2. **Single-Stock Deep-Dive (All 20 Stocks, 3M–3Y)** — Interactive ticker pill strip (`← / →` keyboard navigation), **`3M | 6M | 1Y | 2Y | 3Y`** timeframe toggle, metric toggle (`Z-Score 252D`, `0–100 Index`, `Raw Sentiment`), dual-axis price overlay, extreme `±1.5σ` shading & de-overlapped signal markers, dotted **Off-Hours / Holiday Extension** with daily rollup tooltip breakdown (while Price stops accurately at the last market close), synchronized message volume + participation ratio sub-panel, 61D `% Bullish / % Bearish` split, ApeWisdom Reddit buzz, and live Stocktwits social stream.
3. **Lead-Lag & VAR(5) Granger Causality** — Dual-window (`3Y` vs `Full ~4.5Y`) level-to-return lag cross-correlation (`-10d` to `+21d`) with `±95%` confidence bounds, optional per-stock overlay, and exact OLS F-tests for both `Sent → Ret` and `Ret → Sent`.
4. **Contrarian Extremes & Strategy Backtest** — Conditional forward returns (`5D`, `10D`, `21D`, `63D`) with toggles for `3Y vs Full`, `SPY-Excess vs Raw`, and `De-Overlapped 10D Cooldown Events vs All Signal Days`, Welch's t-tests vs Neutral, `T+1 vs T+2` execution-lag robustness, weekly cross-sectional rotation (`Contrarian Bottom-5`, `Momentum Top-5`, `Contrarian L/S`), unlevered single-stock tactical overlay (`55%–100%`), `70/30` IS/OOS splits, and causality/provenance audit.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 1. Fetch all free public feeds, run causal analytics + backtests, build dist/
sentiment-dash -v run --refresh

# 2. Run zero-look-ahead causality (<= 1e-12) and 20/20 3Y completeness audit
sentiment-dash audit

# 3. Rebuild standalone HTML from cached payload
sentiment-dash dashboard

# 4. Serve locally with one-click live POST /api/refresh
sentiment-dash serve --host 127.0.0.1 --port 8765

# 5. Run unit & econometric tests
pytest -v
```

## Automation

- **Daily Refresh** (`.github/workflows/daily_refresh.yml`): Mon–Sat `06:00 AM HKT` (`0 22 * * 0-5` UTC) — refreshes Stocktwits, Yahoo Finance, ApeWisdom Reddit, and market caps, runs causality audits, commits updated `data/state/` and `dist/`, and publishes to GitHub Pages.
- **Push-to-Deploy Pages** (`.github/workflows/deploy_pages.yml`): Automatically deploys `dist/` to GitHub Pages whenever `dist/**` is updated on `main`.

*Disclaimer: Independent quantitative research built strictly from free public data feeds. Informational purposes only — not investment advice.*
