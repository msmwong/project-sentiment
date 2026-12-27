"""Strictly causal social sentiment analytics engine (zero look-ahead)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from project_sentiment.config import classify_regime


def _causal_rolling_z(
    series: pd.Series,
    window: int,
    min_periods: int,
    clip: float = 3.5,
) -> pd.Series:
    """Strictly causal rolling z-score using observations <= t only."""
    mean = series.rolling(window=window, min_periods=min_periods).mean()
    std = series.rolling(window=window, min_periods=min_periods).std(ddof=1)
    z = (series - mean) / std.replace(0.0, np.nan)
    z = z.where(std > 1e-9, 0.0)
    z = z.where(mean.notna(), np.nan)
    return z.clip(-clip, clip)


def _causal_rolling_percentile(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Strictly causal rolling percentile rank (0-100) using observations <= t only."""
    values = series.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        start = max(0, i - window + 1)
        w = values[start : i + 1]
        valid = w[~np.isnan(w)]
        if len(valid) < min_periods or np.isnan(values[i]):
            continue
        cur = values[i]
        less = np.sum(valid < cur)
        eq = np.sum(valid == cur)
        out[i] = 100.0 * (less + 0.5 * eq) / len(valid)
    return pd.Series(out, index=series.index, dtype=float)


def _clean_st_calendar(st_chart_df: pd.DataFrame) -> pd.DataFrame:
    """Sort and clip Stocktwits daily calendar DataFrame to valid physical bounds."""
    st = st_chart_df[["raw_sent", "msg_volume", "participation_ratio"]].copy()
    st.index = pd.to_datetime(st.index)
    st = st.sort_index()
    st = st[~st.index.duplicated(keep="last")]
    st["raw_sent"] = pd.to_numeric(st["raw_sent"], errors="coerce").clip(-1.0, 1.0)
    st["msg_volume"] = pd.to_numeric(st["msg_volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    st["participation_ratio"] = pd.to_numeric(st["participation_ratio"], errors="coerce").clip(0.0, 1.0)
    return st


def _aggregate_st_interval(slice_df: pd.DataFrame) -> tuple[float | None, float, float | None]:
    """Aggregate one or more calendar-day Stocktwits rows into (vol_wtd_sent, mean_daily_vol, vol_wtd_part)."""
    vols = slice_df["msg_volume"].to_numpy(dtype=float)
    sents = slice_df["raw_sent"].to_numpy(dtype=float)
    parts = slice_df["participation_ratio"].to_numpy(dtype=float)

    mean_vol = float(np.mean(vols)) if len(vols) else 0.0

    sent_mask = np.isfinite(sents)
    if sent_mask.any():
        w_s = vols[sent_mask]
        if np.sum(w_s) > 0:
            agg_sent: float | None = float(np.sum(sents[sent_mask] * w_s) / np.sum(w_s))
        else:
            agg_sent = float(np.mean(sents[sent_mask]))
    else:
        agg_sent = None

    part_mask = np.isfinite(parts)
    if part_mask.any():
        w_p = vols[part_mask]
        if np.sum(w_p) > 0:
            agg_part: float | None = float(np.sum(parts[part_mask] * w_p) / np.sum(w_p))
        else:
            agg_part = float(np.mean(parts[part_mask]))
    else:
        agg_part = None

    return agg_sent, mean_vol, agg_part


def compute_stock_panel(
    prices_df: pd.DataFrame,
    st_chart_df: pd.DataFrame,
    spy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align a single stock's price + Stocktwits history onto SPY trading dates with causal inter-session rollup."""
    # Common trading calendar = SPY dates intersected with stock Yahoo dates
    common_dates = spy_df.index.intersection(prices_df.index).sort_values()
    if common_dates.empty:
        raise ValueError("No overlapping trading dates between stock prices and SPY benchmark.")

    df = pd.DataFrame(index=common_dates)
    df["close"] = prices_df.loc[common_dates, "adj_close"].astype(float)
    df["spy_close"] = spy_df.loc[common_dates, "adj_close"].astype(float)
    df["daily_ret"] = df["close"].pct_change()
    df["spy_ret"] = df["spy_close"].pct_change()
    df["excess_ret_1d"] = df["daily_ret"] - df["spy_ret"]

    # Strictly causal inter-session rollup:
    # k == 0 uses the latest Stocktwits row <= t_0; k > 0 aggregates all rows in (t_{k-1}, t_k].
    st_clean = _clean_st_calendar(st_chart_df)
    st_dates = st_clean.index.to_numpy()
    t_dates = common_dates.to_numpy()

    rolled_sent = np.full(len(t_dates), np.nan, dtype=float)
    rolled_vol = np.full(len(t_dates), np.nan, dtype=float)
    rolled_part = np.full(len(t_dates), np.nan, dtype=float)

    for k, tk in enumerate(t_dates):
        if k == 0:
            right = int(np.searchsorted(st_dates, tk, side="right"))
            if right > 0:
                row = st_clean.iloc[right - 1]
                rolled_sent[k] = row["raw_sent"]
                rolled_vol[k] = row["msg_volume"]
                rolled_part[k] = row["participation_ratio"]
        else:
            left = int(np.searchsorted(st_dates, t_dates[k - 1], side="right"))
            right = int(np.searchsorted(st_dates, tk, side="right"))
            if right > left:
                agg_s, mean_v, agg_p = _aggregate_st_interval(st_clean.iloc[left:right])
                if agg_s is not None:
                    rolled_sent[k] = agg_s
                rolled_vol[k] = mean_v
                if agg_p is not None:
                    rolled_part[k] = agg_p

    # Forward-fill any trading date whose interval had no Stocktwits calendar entries
    df["raw_sent"] = pd.Series(rolled_sent, index=common_dates).ffill().clip(-1.0, 1.0)
    df["msg_volume"] = pd.Series(rolled_vol, index=common_dates).ffill().fillna(0.0).clip(lower=0.0)
    df["participation_ratio"] = pd.Series(rolled_part, index=common_dates).ffill().clip(0.0, 1.0)

    # Causal EMAs
    df["sent_ema5"] = df["raw_sent"].ewm(span=5, adjust=False, min_periods=1).mean()
    df["sent_ema21"] = df["raw_sent"].ewm(span=21, adjust=False, min_periods=1).mean()

    # Causal Z-scores (252D primary, 63D tactical)
    df["sent_z_252"] = _causal_rolling_z(df["sent_ema5"], window=252, min_periods=63, clip=3.5)
    df["sent_z_63"] = _causal_rolling_z(df["sent_ema5"], window=63, min_periods=21, clip=3.5)

    # 0-100 Sentiment Index via smooth normal CDF mapping
    df["sent_index"] = df["sent_z_252"].apply(
        lambda z: float(100.0 * norm.cdf(z / 1.25)) if pd.notna(z) else np.nan
    )

    # Causal 252D percentile rank & 5D momentum
    df["sent_pct_252"] = _causal_rolling_percentile(df["sent_ema5"], window=252, min_periods=63)
    df["sent_mom_5d"] = df["sent_z_252"] - df["sent_z_252"].shift(5)

    # Message volume & participation ratio causal Z-scores
    df["log_msg_vol"] = np.log1p(df["msg_volume"])
    df["vol_z_252"] = _causal_rolling_z(df["log_msg_vol"], window=252, min_periods=63, clip=3.5)
    df["part_z_252"] = _causal_rolling_z(df["participation_ratio"], window=252, min_periods=63, clip=3.5)

    return df


def compute_all_panels(datasets: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compute causal panels for all 20 stocks plus Top-20 aggregate composite DataFrame."""
    spy_df = datasets["spy"]
    stocks_raw = datasets["stocks"]

    panels: dict[str, pd.DataFrame] = {}
    weights: dict[str, float] = {}
    for ticker, item in stocks_raw.items():
        panels[ticker] = compute_stock_panel(item["prices"], item["st_chart"], spy_df)
        weights[ticker] = float(item.get("mcap_bn") or item["config"].fallback_mcap_bn)

    # Common trading date index across all 20 panels
    common_idx = None
    for df in panels.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    common_idx = common_idx.sort_values()

    tickers = list(panels.keys())
    z_mat = pd.DataFrame({t: panels[t].loc[common_idx, "sent_z_252"] for t in tickers}, index=common_idx)
    idx_mat = pd.DataFrame({t: panels[t].loc[common_idx, "sent_index"] for t in tickers}, index=common_idx)
    vz_mat = pd.DataFrame({t: panels[t].loc[common_idx, "vol_z_252"] for t in tickers}, index=common_idx)
    vol_mat = pd.DataFrame({t: panels[t].loc[common_idx, "msg_volume"] for t in tickers}, index=common_idx)

    w_vec = np.array([weights[t] for t in tickers], dtype=float)
    w_vec = w_vec / w_vec.sum()

    agg = pd.DataFrame(index=common_idx)
    agg["spy_close"] = spy_df.loc[common_idx, "adj_close"].astype(float)
    agg["spy_ret"] = agg["spy_close"].pct_change()
    agg["ew_sent_z"] = z_mat.mean(axis=1)
    agg["ew_sent_index"] = idx_mat.mean(axis=1)
    agg["ew_vol_z"] = vz_mat.mean(axis=1)
    agg["total_msg_vol"] = vol_mat.sum(axis=1)

    # Market-cap weighted composite (renormalized dynamically if any ticker has NaN early in warmup)
    z_arr = z_mat.to_numpy(dtype=float)
    valid_mask = ~np.isnan(z_arr)
    w_mat = valid_mask * w_vec[None, :]
    w_sum = w_mat.sum(axis=1)
    cap_z = np.where(w_sum > 0, np.nansum(np.where(valid_mask, z_arr, 0.0) * w_vec[None, :], axis=1) / np.where(w_sum > 0, w_sum, 1.0), np.nan)
    agg["cap_sent_z"] = cap_z
    agg["cap_sent_index"] = [float(100.0 * norm.cdf(v / 1.25)) if not math.isnan(v) else np.nan for v in cap_z]

    # Daily breadth counts across 5 regime tiers
    agg["n_extreme_greed"] = (z_mat >= 1.50).sum(axis=1).astype(int)
    agg["n_bullish"] = ((z_mat >= 0.75) & (z_mat < 1.50)).sum(axis=1).astype(int)
    agg["n_neutral"] = ((z_mat > -0.75) & (z_mat < 0.75)).sum(axis=1).astype(int)
    agg["n_bearish"] = ((z_mat <= -0.75) & (z_mat > -1.50)).sum(axis=1).astype(int)
    agg["n_extreme_fear"] = (z_mat <= -1.50).sum(axis=1).astype(int)

    return panels, agg


def run_causality_audit(datasets: dict[str, Any], cutoffs: tuple[int, ...] = (21, 63)) -> dict[str, Any]:
    """Verify strict end-truncation invariance (<= 1e-12) across all 20 stocks."""
    spy_full = datasets["spy"]
    check_cols = ("sent_ema5", "sent_ema21", "sent_z_252", "sent_z_63", "sent_index", "sent_pct_252", "sent_mom_5d", "vol_z_252", "part_z_252")
    max_diff = 0.0
    worst_ticker = ""
    worst_col = ""
    details: dict[str, dict[str, float]] = {}

    for ticker, item in datasets["stocks"].items():
        full_panel = compute_stock_panel(item["prices"], item["st_chart"], spy_full)
        ticker_max = 0.0
        for k in cutoffs:
            if len(full_panel) <= k + 100:
                continue
            cutoff_date = full_panel.index[-k - 1]
            p_trunc = item["prices"].loc[item["prices"].index <= cutoff_date]
            s_trunc = item["st_chart"].loc[item["st_chart"].index <= cutoff_date]
            spy_trunc = spy_full.loc[spy_full.index <= cutoff_date]
            trunc_panel = compute_stock_panel(p_trunc, s_trunc, spy_trunc)
            for col in check_cols:
                a = full_panel.loc[trunc_panel.index, col].to_numpy(dtype=float)
                b = trunc_panel[col].to_numpy(dtype=float)
                mask = ~np.isnan(a) & ~np.isnan(b)
                if not mask.any():
                    # Check mismatch in NaN positions
                    if not np.array_equal(np.isnan(a), np.isnan(b)):
                        diff = float("inf")
                    else:
                        diff = 0.0
                else:
                    if not np.array_equal(np.isnan(a), np.isnan(b)):
                        diff = float("inf")
                    else:
                        diff = float(np.max(np.abs(a[mask] - b[mask])))
                if diff > ticker_max:
                    ticker_max = diff
                if diff > max_diff:
                    max_diff = diff
                    worst_ticker = ticker
                    worst_col = col
        details[ticker] = {"max_abs_diff": ticker_max}

    passed = max_diff <= 1e-12
    return {
        "passed": passed,
        "threshold": 1e-12,
        "max_abs_diff": max_diff,
        "worst_ticker": worst_ticker,
        "worst_column": worst_col,
        "cutoffs_tested_days": list(cutoffs),
        "n_stocks_checked": len(details),
    }


def compute_offhours_pulse(
    panel: pd.DataFrame,
    st_chart_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute provisional causal sentiment pulse for Stocktwits calendar days after the last market close."""
    valid = panel.dropna(subset=["sent_z_252"])
    last_row = valid.iloc[-1]
    last_market_date = panel.index[-1]
    close_z = float(last_row["sent_z_252"])
    close_z63 = float(last_row["sent_z_63"]) if pd.notna(last_row["sent_z_63"]) else 0.0
    close_idx = float(last_row["sent_index"])
    close_raw = float(last_row["raw_sent"])
    close_ema5 = float(last_row["sent_ema5"])
    close_vol = float(last_row["msg_volume"])
    close_vol_z = float(last_row["vol_z_252"]) if pd.notna(last_row["vol_z_252"]) else 0.0
    close_part = float(last_row["participation_ratio"]) if pd.notna(last_row["participation_ratio"]) else 0.0
    c_key, c_label, c_tone = classify_regime(close_z)

    st_clean = _clean_st_calendar(st_chart_df)
    after_df = st_clean.loc[st_clean.index > last_market_date]

    if after_df.empty:
        last_social_str = (
            st_clean.index[-1].strftime("%Y-%m-%d")
            if not st_clean.empty
            else last_market_date.strftime("%Y-%m-%d")
        )
        return {
            "has_offhours": False,
            "n_offhours_days": 0,
            "last_market_price_date": last_market_date.strftime("%Y-%m-%d"),
            "last_social_date": last_social_str,
            "offhours_raw_sent": close_raw,
            "latest_day_raw_sent": close_raw,
            "offhours_msg_vol": close_vol,
            "offhours_total_msg_vol": 0.0,
            "offhours_part_ratio": close_part,
            "live_ema5": close_ema5,
            "live_sent_z_252": close_z,
            "live_sent_z_63": close_z63,
            "live_sent_index": close_idx,
            "live_vol_z_252": close_vol_z,
            "live_regime_key": c_key,
            "live_regime_label": c_label,
            "live_regime_tone": c_tone,
            "close_sent_z_252": close_z,
            "close_sent_index": close_idx,
            "close_regime_label": c_label,
            "offhours_delta_z": 0.0,
            "offhours_daily": [],
        }

    agg_sent, mean_vol, agg_part = _aggregate_st_interval(after_df)
    off_raw = agg_sent if agg_sent is not None else close_raw
    off_part = agg_part if agg_part is not None else close_part
    total_vol = float(after_df["msg_volume"].sum())
    latest_day_raw = float(after_df["raw_sent"].dropna().iloc[-1]) if after_df["raw_sent"].notna().any() else off_raw

    # Provisional next-step causal EMA5 & rolling Z-scores (panel itself is never mutated)
    alpha5 = 2.0 / 6.0
    prev_ema5 = float(panel["sent_ema5"].dropna().iloc[-1])
    live_ema5 = alpha5 * off_raw + (1.0 - alpha5) * prev_ema5

    ema_hist = panel["sent_ema5"].dropna().to_numpy(dtype=float)
    w_ema252 = np.append(ema_hist[-251:], live_ema5)
    sd252 = float(np.std(w_ema252, ddof=1)) if len(w_ema252) > 1 else 0.0
    live_z252 = float(np.clip((live_ema5 - float(np.mean(w_ema252))) / sd252, -3.5, 3.5)) if sd252 > 1e-9 else 0.0

    w_ema63 = np.append(ema_hist[-62:], live_ema5)
    sd63 = float(np.std(w_ema63, ddof=1)) if len(w_ema63) > 1 else 0.0
    live_z63 = float(np.clip((live_ema5 - float(np.mean(w_ema63))) / sd63, -3.5, 3.5)) if sd63 > 1e-9 else 0.0

    live_idx = float(100.0 * norm.cdf(live_z252 / 1.25))

    vol_hist = panel["log_msg_vol"].dropna().to_numpy(dtype=float)
    w_vol = np.append(vol_hist[-251:], math.log1p(mean_vol))
    sd_vol = float(np.std(w_vol, ddof=1)) if len(w_vol) > 1 else 0.0
    live_vol_z = float(np.clip((math.log1p(mean_vol) - float(np.mean(w_vol))) / sd_vol, -3.5, 3.5)) if sd_vol > 1e-9 else 0.0

    l_key, l_label, l_tone = classify_regime(live_z252)

    daily_rows: list[dict[str, Any]] = []
    for dt_idx, row in after_df.iterrows():
        daily_rows.append(
            {
                "date": dt_idx.strftime("%Y-%m-%d"),
                "raw_sent": round(float(row["raw_sent"]), 3) if pd.notna(row["raw_sent"]) else None,
                "msg_volume": int(round(float(row["msg_volume"]))),
                "participation_ratio": round(float(row["participation_ratio"]), 3) if pd.notna(row["participation_ratio"]) else None,
            }
        )

    return {
        "has_offhours": True,
        "n_offhours_days": int(len(after_df)),
        "last_market_price_date": last_market_date.strftime("%Y-%m-%d"),
        "last_social_date": after_df.index[-1].strftime("%Y-%m-%d"),
        "offhours_raw_sent": off_raw,
        "latest_day_raw_sent": latest_day_raw,
        "offhours_msg_vol": mean_vol,
        "offhours_total_msg_vol": total_vol,
        "offhours_part_ratio": off_part,
        "live_ema5": live_ema5,
        "live_sent_z_252": live_z252,
        "live_sent_z_63": live_z63,
        "live_sent_index": live_idx,
        "live_vol_z_252": live_vol_z,
        "live_regime_key": l_key,
        "live_regime_label": l_label,
        "live_regime_tone": l_tone,
        "close_sent_z_252": close_z,
        "close_sent_index": close_idx,
        "close_regime_label": c_label,
        "offhours_delta_z": live_z252 - close_z,
        "offhours_daily": daily_rows,
    }


def summarize_latest_stock(
    ticker: str,
    panel: pd.DataFrame,
    item: dict[str, Any],
    offhours_pulse: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract clean summary snapshot metrics, reflecting live off-hours/holiday posts when present."""
    cfg = item["config"]
    valid = panel.dropna(subset=["sent_z_252"])
    last = valid.iloc[-1]
    prev_5 = valid.iloc[-6] if len(valid) >= 6 else valid.iloc[0]
    prev_21 = valid.iloc[-22] if len(valid) >= 22 else valid.iloc[0]
    prev_63 = valid.iloc[-64] if len(valid) >= 64 else valid.iloc[0]
    prev_252 = valid.iloc[-253] if len(valid) >= 253 else valid.iloc[0]

    pulse = offhours_pulse or compute_offhours_pulse(panel, item["st_chart"])
    has_off = bool(pulse["has_offhours"])

    z_live = float(pulse["live_sent_z_252"])
    z63_live = float(pulse["live_sent_z_63"])
    idx_live = float(pulse["live_sent_index"])
    r_key = pulse["live_regime_key"]
    r_label = pulse["live_regime_label"]
    r_tone = pulse["live_regime_tone"]

    close_now = float(last["close"])
    ret_1d = float(last["daily_ret"] * 100.0) if pd.notna(last["daily_ret"]) else 0.0
    ret_5d = (close_now / float(prev_5["close"]) - 1.0) * 100.0
    ret_1m = (close_now / float(prev_21["close"]) - 1.0) * 100.0
    ret_3m = (close_now / float(prev_63["close"]) - 1.0) * 100.0
    ret_1y = (close_now / float(prev_252["close"]) - 1.0) * 100.0

    # Last 63D sparkline of sent_z_252 (+ provisional off-hours point when active)
    spark = [round(float(x), 3) for x in valid["sent_z_252"].tail(63).to_list()]
    if has_off:
        spark.append(round(z_live, 3))

    st_live = item.get("st_live") or {}
    det = st_live.get("detail") or {}
    s61 = st_live.get("sentiment_61d") or []
    latest_bull = s61[-1]["bullish_pct"] if s61 else None
    latest_bear = s61[-1]["bearish_pct"] if s61 else None
    msgs = st_live.get("messages") or []
    msg_times = [str(m.get("created_at") or "") for m in msgs if m.get("created_at")]
    last_post_utc = max(msg_times) if msg_times else None

    reddit = item.get("reddit") or {}
    return {
        "rank": cfg.rank,
        "ticker": ticker,
        "yf_symbol": cfg.yf_symbol,
        "st_symbol": cfg.st_symbol,
        "name": cfg.name,
        "sector": cfg.sector,
        "mcap_bn": round(float(item.get("mcap_bn") or cfg.fallback_mcap_bn), 1),
        "as_of_date": valid.index[-1].strftime("%Y-%m-%d"),
        "last_market_price_date": pulse["last_market_price_date"],
        "last_social_date": pulse["last_social_date"],
        "last_social_post_utc": last_post_utc,
        "has_offhours_update": has_off,
        "n_offhours_days": int(pulse["n_offhours_days"]),
        "offhours_delta_z": round(float(pulse["offhours_delta_z"]), 3),
        "offhours_total_msg_vol": int(round(float(pulse["offhours_total_msg_vol"]))),
        "close_sent_z_252": round(float(pulse["close_sent_z_252"]), 3),
        "close_sent_index": round(float(pulse["close_sent_index"]), 1),
        "close_regime_label": pulse["close_regime_label"],
        "close": round(close_now, 2),
        "ret_1d_pct": round(ret_1d, 2),
        "ret_5d_pct": round(ret_5d, 2),
        "ret_1m_pct": round(ret_1m, 2),
        "ret_3m_pct": round(ret_3m, 2),
        "ret_1y_pct": round(ret_1y, 2),
        "raw_sent": round(float(pulse["offhours_raw_sent"]), 3),
        "sent_ema5": round(float(pulse["live_ema5"]), 3),
        "sent_z_252": round(z_live, 3),
        "sent_z_63": round(z63_live, 3),
        "sent_index": round(idx_live, 1),
        "sent_pct_252": round(float(last["sent_pct_252"]), 1) if pd.notna(last["sent_pct_252"]) else 50.0,
        "sent_delta_5d": round(z_live - float(prev_5["sent_z_252"]), 3),
        "sent_delta_21d": round(z_live - float(prev_21["sent_z_252"]), 3),
        "regime_key": r_key,
        "regime_label": r_label,
        "regime_tone": r_tone,
        "msg_volume": int(round(float(pulse["offhours_msg_vol"]))),
        "vol_z_252": round(float(pulse["live_vol_z_252"]), 2),
        "participation_ratio": round(float(pulse["offhours_part_ratio"]), 3),
        "watchlist_count": st_live.get("watchlist_count"),
        "bullish_pct_61d_latest": latest_bull,
        "bearish_pct_61d_latest": latest_bear,
        "live_sent_24h": round(float(det["sent_24h"]), 3) if det.get("sent_24h") is not None else None,
        "live_vol_24h": int(round(float(det["vol_24h"]))) if det.get("vol_24h") is not None else None,
        "live_vol_change_24h": round(float(det["vol_change_24h"]), 2) if det.get("vol_change_24h") is not None else None,
        "reddit_rank": reddit.get("rank"),
        "reddit_mentions": int(reddit.get("mentions") or 0),
        "reddit_velocity_24h_pct": reddit.get("velocity_24h_pct"),
        "reddit_upvotes": int(reddit.get("upvotes") or 0),
        "sparkline_z_63d": spark,
    }
