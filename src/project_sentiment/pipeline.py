"""End-to-end payload assembly pipeline for Project Sentiment."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from scipy.stats import norm

from project_sentiment.analytics import (
    compute_all_panels,
    compute_offhours_pulse,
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

    # Latest market-close aggregate snapshot
    last_agg = agg.loc[valid_dates[-1]]
    prev5_agg = agg.loc[valid_dates[-6]] if len(valid_dates) >= 6 else last_agg
    prev21_agg = agg.loc[valid_dates[-22]] if len(valid_dates) >= 22 else last_agg
    close_cap_z = float(last_agg["cap_sent_z"])
    close_cap_idx = float(last_agg["cap_sent_index"])
    close_ew_z = float(last_agg["ew_sent_z"])
    _, close_r_label, _ = classify_regime(close_cap_z)

    summaries: list[dict[str, Any]] = []
    series_by_ticker: dict[str, dict[str, Any]] = {}
    live_by_ticker: dict[str, dict[str, Any]] = {}
    completeness_audit: list[dict[str, Any]] = []
    offhours_by_ticker: dict[str, dict[str, Any]] = {}
    offhours_map: dict[str, dict[str, Any]] = {}

    last_market_price_date = valid_dates[-1].strftime("%Y-%m-%d")
    social_dates: list[str] = []
    post_timestamps: list[str] = []
    max_offhours_days = 0
    cap_weights: list[float] = []
    live_z_list: list[float] = []
    live_idx_list: list[float] = []
    live_vol_list: list[float] = []

    for ticker, item in datasets["stocks"].items():
        panel = panels[ticker]
        pulse = compute_offhours_pulse(panel, item["st_chart"])
        offhours_map[ticker] = pulse
        summary = summarize_latest_stock(ticker, panel, item, offhours_pulse=pulse)
        summaries.append(summary)

        social_dates.append(pulse["last_social_date"])
        if summary.get("last_social_post_utc"):
            post_timestamps.append(str(summary["last_social_post_utc"]))
        if pulse["n_offhours_days"] > max_offhours_days:
            max_offhours_days = int(pulse["n_offhours_days"])

        mcap = float(item.get("mcap_bn") or item["config"].fallback_mcap_bn)
        cap_weights.append(mcap)
        live_z_list.append(float(pulse["live_sent_z_252"]))
        live_idx_list.append(float(pulse["live_sent_index"]))
        live_vol_list.append(float(pulse["offhours_msg_vol"]))

        if pulse["has_offhours"]:
            offhours_by_ticker[ticker] = {
                "sent_z_252": round(float(pulse["live_sent_z_252"]), 3),
                "sent_index": round(float(pulse["live_sent_index"]), 1),
                "raw_sent": round(float(pulse["offhours_raw_sent"]), 3),
                "latest_day_raw_sent": round(float(pulse["latest_day_raw_sent"]), 3),
                "msg_vol": int(round(float(pulse["offhours_msg_vol"]))),
                "total_msg_vol": int(round(float(pulse["offhours_total_msg_vol"]))),
                "part_ratio": round(float(pulse["offhours_part_ratio"]), 3),
                "delta_z": round(float(pulse["offhours_delta_z"]), 3),
                "n_days": int(pulse["n_offhours_days"]),
                "daily": pulse["offhours_daily"],
            }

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

    w_sum = sum(cap_weights) or 1.0
    cap_z = sum(w * z for w, z in zip(cap_weights, live_z_list)) / w_sum
    cap_idx = float(100.0 * norm.cdf(cap_z / 1.25))
    ew_z = sum(live_z_list) / max(1, len(live_z_list))
    ew_idx = sum(live_idx_list) / max(1, len(live_idx_list))
    live_total_msg_vol = int(round(sum(live_vol_list)))
    r_key, r_label, r_tone = classify_regime(cap_z)

    live_breadth = {
        "extreme_greed": sum(1 for z in live_z_list if z >= 1.50),
        "bullish": sum(1 for z in live_z_list if 0.75 <= z < 1.50),
        "neutral": sum(1 for z in live_z_list if -0.75 < z < 0.75),
        "bearish": sum(1 for z in live_z_list if -1.50 < z <= -0.75),
        "extreme_fear": sum(1 for z in live_z_list if z <= -1.50),
    }

    last_social_date = max(social_dates) if social_dates else last_market_price_date
    has_offhours_update = bool(last_social_date > last_market_price_date and offhours_by_ticker)

    last_social_post_utc = max(post_timestamps) if post_timestamps else None
    last_social_post_hkt: str | None = None
    if last_social_post_utc:
        try:
            dt_post = datetime.fromisoformat(last_social_post_utc.replace("Z", "+00:00"))
            last_social_post_hkt = (dt_post + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M HKT")
        except Exception:
            last_social_post_hkt = None

    # Sort extremes (by live sentiment Z-score)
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
            "as_of_date": last_market_price_date,
            "last_market_price_date": last_market_price_date,
            "last_social_date": last_social_date,
            "last_social_post_utc": last_social_post_utc,
            "last_social_post_hkt": last_social_post_hkt,
            "has_offhours_update": has_offhours_update,
            "n_offhours_days": max_offhours_days,
            "calendar_method": "Inter-session volume-weighted rollup (t_{k-1}, t_k] + provisional off-hours/holiday pulse",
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
        "offhours": {
            "active": has_offhours_update,
            "market_date": last_market_price_date,
            "social_date": last_social_date,
            "n_days": max_offhours_days,
            "by_ticker": offhours_by_ticker,
        },
        "overview": {
            "cap_sent_z": round(cap_z, 3),
            "cap_sent_index": round(cap_idx, 1),
            "cap_delta_5d": round(cap_z - float(prev5_agg["cap_sent_z"]), 3),
            "cap_delta_21d": round(cap_z - float(prev21_agg["cap_sent_z"]), 3),
            "offhours_cap_delta_z": round(cap_z - close_cap_z, 3),
            "close_cap_sent_z": round(close_cap_z, 3),
            "close_cap_sent_index": round(close_cap_idx, 1),
            "close_ew_sent_z": round(close_ew_z, 3),
            "close_regime_label": close_r_label,
            "ew_sent_z": round(ew_z, 3),
            "ew_sent_index": round(ew_idx, 1),
            "total_msg_vol": live_total_msg_vol,
            "regime_key": r_key,
            "regime_label": r_label,
            "regime_tone": r_tone,
            "breadth": live_breadth,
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
