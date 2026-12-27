"""End-to-end payload assembly pipeline for Project Sentiment."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from project_sentiment.analytics import (
    compute_all_panels,
    run_causality_audit,
    summarize_latest_stock,
)
from project_sentiment.backtest import run_all_backtests
from project_sentiment.config import (
    DISPLAY_TRADING_DAYS_3Y,
    DIST_DIR,
    DIST_PAYLOAD_PATH,
    EXCLUDED_CANDIDATES,
    MIN_TRADING_DAYS_3Y,
    PAYLOAD_PATH,
    PROCESSED_DIR,
    classify_regime,
)
from project_sentiment.data_loader import load_all_datasets

logger = logging.getLogger(__name__)


def _rlist(series: pd.Series, digits: int = 3, as_int: bool = False) -> list[float | int | None]:
    out: list[float | int | None] = []
    for v in series.to_list():
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            out.append(None)
        elif as_int:
            out.append(int(round(float(v))))
        else:
            out.append(round(float(v), digits))
    return out


def build_dashboard_payload(
    datasets: dict[str, Any],
    panels: dict[str, pd.DataFrame],
    agg: pd.DataFrame,
    backtests: dict[str, Any],
    causality_audit: dict[str, Any],
) -> dict[str, Any]:
    """Assemble compact, JSON-safe dashboard payload sharing a single 3Y date index."""
    valid_dates = agg.dropna(subset=["ew_sent_z"]).index.sort_values()
    display_dates = valid_dates[-DISPLAY_TRADING_DAYS_3Y:] if len(valid_dates) > DISPLAY_TRADING_DAYS_3Y else valid_dates
    date_strs = [d.strftime("%Y-%m-%d") for d in display_dates]

    # Latest aggregate snapshot
    last_agg = agg.loc[valid_dates[-1]]
    prev5_agg = agg.loc[valid_dates[-6]] if len(valid_dates) >= 6 else last_agg
    prev21_agg = agg.loc[valid_dates[-22]] if len(valid_dates) >= 22 else last_agg
    cap_z = float(last_agg["cap_sent_z"])
    ew_z = float(last_agg["ew_sent_z"])
    r_key, r_label, r_tone = classify_regime(cap_z)

    summaries: list[dict[str, Any]] = []
    series_by_ticker: dict[str, dict[str, Any]] = {}
    live_by_ticker: dict[str, dict[str, Any]] = {}
    completeness_audit: list[dict[str, Any]] = []

    for ticker, item in datasets["stocks"].items():
        panel = panels[ticker]
        summaries.append(summarize_latest_stock(ticker, panel, item))

        sub = panel.reindex(display_dates)
        series_by_ticker[ticker] = {
            "close": _rlist(sub["close"], 2),
            "raw_sent": _rlist(sub["raw_sent"], 3),
            "sent_ema5": _rlist(sub["sent_ema5"], 3),
            "sent_ema21": _rlist(sub["sent_ema21"], 3),
            "sent_z_252": _rlist(sub["sent_z_252"], 3),
            "sent_z_63": _rlist(sub["sent_z_63"], 3),
            "sent_index": _rlist(sub["sent_index"], 1),
            "msg_vol": _rlist(sub["msg_volume"], as_int=True),
            "vol_z_252": _rlist(sub["vol_z_252"], 2),
            "part_ratio": _rlist(sub["participation_ratio"], 3),
        }

        st_live = item.get("st_live") or {}
        live_by_ticker[ticker] = {
            "detail": st_live.get("detail") or {},
            "sentiment_61d": st_live.get("sentiment_61d") or [],
            "watchlist_count": st_live.get("watchlist_count"),
            "messages": st_live.get("messages") or [],
            "reddit": item.get("reddit") or {},
        }

        st_audit = item.get("st_audit") or {}
        n_3y_valid = int(sub["sent_z_252"].notna().sum())
        completeness_audit.append(
            {
                "ticker": ticker,
                "yf_bars_5y": int(len(item["prices"])),
                "st_calendar_days_5y": int(st_audit.get("n_calendar_days", 0)),
                "aligned_3y_days": n_3y_valid,
                "raw_sent_min": st_audit.get("raw_sent_min"),
                "raw_sent_max": st_audit.get("raw_sent_max"),
                "n_clipped_outliers": int(st_audit.get("n_clipped_outliers", 0)),
                "n_zero_vol_5y": int(st_audit.get("n_zero_volume_days", 0)),
                "complete_3y": bool(n_3y_valid >= MIN_TRADING_DAYS_3Y),
            }
        )

    # Sort extremes
    sorted_by_z = sorted(summaries, key=lambda s: s["sent_z_252"], reverse=True)
    most_euphoric = sorted_by_z[0]
    most_fearful = sorted_by_z[-1]

    # Headline backtest takeaways for top KPI summary card
    bt3 = backtests["3y"]
    btf = backtests["full"]
    g3 = bt3["lead_lag"]["granger_summary"]
    gf = btf["lead_lag"]["granger_summary"]
    fear3_63 = bt3["extremes"]["buckets"]["excess_events_t1"]["fear_zone"]["horizons"]["63"]
    fearf_63 = btf["extremes"]["buckets"]["excess_events_t1"]["fear_zone"]["horizons"]["63"]

    now_utc = datetime.now(timezone.utc)
    now_hkt = now_utc + timedelta(hours=8)

    agg_sub = agg.reindex(display_dates)
    payload: dict[str, Any] = {
        "meta": {
            "project": "Project Sentiment — Top 20 US Stocks",
            "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
            "as_of_date": valid_dates[-1].strftime("%Y-%m-%d"),
            "history_3y_start": date_strs[0],
            "history_full_start": valid_dates[0].strftime("%Y-%m-%d"),
            "n_display_days_3y": len(date_strs),
            "n_full_causal_days": len(valid_dates),
            "n_stocks": len(summaries),
            "mcap_source": datasets.get("mcap_source", "curated"),
            "repo_slug": "msmwong/project-sentiment",
            "workflow_file": "daily_refresh.yml",
            "sources": [
                {"name": "Stocktwits Historical Sentiment API v2", "coverage": "5Y Daily (2021-2026)", "fields": "Sentiment, Message Volume, Participation Ratio"},
                {"name": "Stocktwits Live Detail & 61D Streams", "coverage": "Real-time / 61D", "fields": "% Bullish/% Bearish, Watchlist Count, Latest Tagged Posts"},
                {"name": "Yahoo Finance Chart API v8", "coverage": "5Y Daily OHLC / Adj Close", "fields": "20 US Stocks + SPY Benchmark (with overnight NaN recovery)"},
                {"name": "ApeWisdom Reddit Buzz API", "coverage": "Live 24H Snapshot (Persisted Daily)", "fields": "Reddit Rank, Mentions, 24H Velocity, Upvotes"},
                {"name": "CompaniesMarketCap", "coverage": "Live Snapshot", "fields": "Top 20 US-Listed Market Caps (USD Bn)"},
            ],
        },
        "overview": {
            "cap_sent_z": round(cap_z, 3),
            "cap_sent_index": round(float(last_agg["cap_sent_index"]), 1),
            "cap_delta_5d": round(cap_z - float(prev5_agg["cap_sent_z"]), 3),
            "cap_delta_21d": round(cap_z - float(prev21_agg["cap_sent_z"]), 3),
            "ew_sent_z": round(ew_z, 3),
            "ew_sent_index": round(float(last_agg["ew_sent_index"]), 1),
            "total_msg_vol": int(round(float(last_agg["total_msg_vol"]))),
            "regime_key": r_key,
            "regime_label": r_label,
            "regime_tone": r_tone,
            "breadth": {
                "extreme_greed": int(last_agg["n_extreme_greed"]),
                "bullish": int(last_agg["n_bullish"]),
                "neutral": int(last_agg["n_neutral"]),
                "bearish": int(last_agg["n_bearish"]),
                "extreme_fear": int(last_agg["n_extreme_fear"]),
            },
            "most_euphoric": {
                "ticker": most_euphoric["ticker"],
                "name": most_euphoric["name"],
                "sent_z_252": most_euphoric["sent_z_252"],
                "sent_index": most_euphoric["sent_index"],
                "regime_label": most_euphoric["regime_label"],
            },
            "most_fearful": {
                "ticker": most_fearful["ticker"],
                "name": most_fearful["name"],
                "sent_z_252": most_fearful["sent_z_252"],
                "sent_index": most_fearful["sent_index"],
                "regime_label": most_fearful["regime_label"],
            },
            "headline_backtest": {
                "r2s_sig_3y": g3["n_total_r2s_sig"],
                "s2r_sig_3y": g3["n_total_s2r_sig"],
                "r2s_sig_full": gf["n_total_r2s_sig"],
                "s2r_sig_full": gf["n_total_s2r_sig"],
                "fear_63d_ex_3y": fear3_63["mean"],
                "fear_63d_hit_3y": fear3_63["hit_rate"],
                "fear_63d_n_3y": fear3_63["n"],
                "fear_63d_ex_full": fearf_63["mean"],
                "fear_63d_hit_full": fearf_63["hit_rate"],
                "fear_63d_n_full": fearf_63["n"],
            },
        },
        "stocks": summaries,
        "dates": date_strs,
        "agg_series": {
            "cap_sent_z": _rlist(agg_sub["cap_sent_z"], 3),
            "ew_sent_z": _rlist(agg_sub["ew_sent_z"], 3),
            "spy_close": _rlist(agg_sub["spy_close"], 2),
            "total_msg_vol": _rlist(agg_sub["total_msg_vol"], as_int=True),
        },
        "series": series_by_ticker,
        "live": live_by_ticker,
        "backtests": backtests,
        "audit": {
            "causality": causality_audit,
            "completeness": completeness_audit,
            "excluded_candidates": EXCLUDED_CANDIDATES,
        },
    }
    return payload


def save_payload(payload: dict[str, Any]) -> None:
    """Persist compact JSON payload to data/processed/ and dist/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    PAYLOAD_PATH.write_text(blob, encoding="utf-8")
    DIST_PAYLOAD_PATH.write_text(blob, encoding="utf-8")
    logger.info("Saved dashboard payload: %s (%.1f KB)", DIST_PAYLOAD_PATH, len(blob.encode("utf-8")) / 1024.0)


def run_pipeline(refresh: bool = False) -> dict[str, Any]:
    """Execute full data load -> causal analytics -> backtest -> payload -> HTML build."""
    from project_sentiment.dashboard_builder import build_dashboard_html

    datasets = load_all_datasets(refresh=refresh)
    panels, agg = compute_all_panels(datasets)
    causality_audit = run_causality_audit(datasets)
    if not causality_audit["passed"]:
        raise RuntimeError(f"Zero-look-ahead causality audit FAILED: {causality_audit}")
    logger.info(
        "Causality audit PASSED: max_abs_diff=%.2e across %d stocks",
        causality_audit["max_abs_diff"],
        causality_audit["n_stocks_checked"],
    )
    backtests = run_all_backtests(panels, agg)
    payload = build_dashboard_payload(datasets, panels, agg, backtests, causality_audit)
    save_payload(payload)
    build_dashboard_html(payload)
    return payload
