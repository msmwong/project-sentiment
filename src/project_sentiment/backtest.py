"""Lead-lag cross-correlation, VAR(p) Granger causality, contrarian event study & strategy backtests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import ttest_ind

from project_sentiment.config import (
    DISPLAY_TRADING_DAYS_3Y,
    EVENT_COOLDOWN_DAYS,
    FORWARD_HORIZONS,
    GRANGER_MAX_LAG,
    LEAD_LAGS,
    TRANSACTION_COST_BPS,
)


def _clean_num(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 20:
        return float("nan")
    xm = xv - xv.mean()
    ym = yv - yv.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(xm, ym) / denom)


def compute_granger_test(
    y: np.ndarray,
    x: np.ndarray,
    max_lag: int = GRANGER_MAX_LAG,
) -> dict[str, Any]:
    """Exact OLS bivariate VAR Granger causality F-test: H0: lags of x do not help predict y."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n_total = len(y)
    if n_total < max_lag * 6 + 15:
        return {"f_stat": None, "p_value": None, "coef_sum": None, "n_obs": 0, "significant": False}

    # Build aligned lagged design matrices
    rows_y = y[max_lag:]
    cols_r = [np.ones(len(rows_y), dtype=float)]
    for k in range(1, max_lag + 1):
        cols_r.append(y[max_lag - k : n_total - k])
    cols_x = [x[max_lag - k : n_total - k] for k in range(1, max_lag + 1)]

    X_r = np.column_stack(cols_r)
    X_u = np.column_stack(cols_r + cols_x)

    valid = np.isfinite(rows_y) & np.all(np.isfinite(X_u), axis=1)
    yv = rows_y[valid]
    Xr = X_r[valid]
    Xu = X_u[valid]
    n_obs = len(yv)
    df2 = n_obs - (2 * max_lag + 1)
    if df2 <= 5:
        return {"f_stat": None, "p_value": None, "coef_sum": None, "n_obs": int(n_obs), "significant": False}

    beta_r, _, _, _ = np.linalg.lstsq(Xr, yv, rcond=None)
    resid_r = yv - Xr @ beta_r
    rss_r = float(np.dot(resid_r, resid_r))

    beta_u, _, _, _ = np.linalg.lstsq(Xu, yv, rcond=None)
    resid_u = yv - Xu @ beta_u
    rss_u = float(np.dot(resid_u, resid_u))

    if rss_u <= 1e-18 or rss_r < rss_u:
        f_stat = 0.0
        p_val = 1.0
    else:
        f_stat = ((rss_r - rss_u) / max_lag) / (rss_u / df2)
        p_val = float(f_dist.sf(f_stat, max_lag, df2))

    coef_sum = float(np.sum(beta_u[1 + max_lag :]))
    return {
        "f_stat": round(float(f_stat), 3),
        "p_value": float(round(p_val, 6)) if p_val >= 1e-6 else float(f"{p_val:.2e}"),
        "coef_sum": round(coef_sum, 5),
        "n_obs": int(n_obs),
        "significant": bool(p_val < 0.05),
    }


def _apply_cooldown(mask: np.ndarray, cooldown: int) -> np.ndarray:
    """Keep only triggers separated by at least `cooldown` trading days."""
    out = np.zeros(len(mask), dtype=bool)
    last_idx = -10**9
    for i, flag in enumerate(mask):
        if flag and (i - last_idx) >= cooldown:
            out[i] = True
            last_idx = i
    return out


def _compute_forward_stats(
    closes: np.ndarray,
    spy_closes: np.ndarray,
    indices: np.ndarray,
    horizon: int,
    exec_lag: int = 1,
    excess: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays of (forward_return_pct, max_drawdown_pct) starting at t + exec_lag - 1.

    exec_lag=1 => entry at close[t], exit at close[t + horizon] (same-close signal).
    Wait: for strictly causal delayed entry check:
      - signal observed at close[t] (20:00Z):
        * entry_idx = t (exec_lag=0, close[t] -> close[t+h])
        * entry_idx = t + 1 (exec_lag=1, strictly next-day close[t+1] -> close[t+1+h])
        * entry_idx = t + 2 (exec_lag=2, delayed close[t+2] -> close[t+2+h])
    """
    n = len(closes)
    rets = []
    dds = []
    for idx in indices:
        start = idx + exec_lag
        end = start + horizon
        if end >= n or start < 0:
            continue
        p0 = closes[start]
        if not math.isfinite(p0) or p0 <= 0:
            continue
        path = closes[start : end + 1]
        if not np.all(np.isfinite(path)):
            continue
        stock_ret = (closes[end] / p0) - 1.0
        if excess:
            s0 = spy_closes[start]
            s1 = spy_closes[end]
            if not math.isfinite(s0) or s0 <= 0 or not math.isfinite(s1):
                continue
            ret_val = (stock_ret - ((s1 / s0) - 1.0)) * 100.0
        else:
            ret_val = stock_ret * 100.0
        peaks = np.maximum.accumulate(path)
        dd = float(np.min((path / peaks) - 1.0)) * 100.0
        rets.append(ret_val)
        dds.append(dd)
    return np.asarray(rets, dtype=float), np.asarray(dds, dtype=float)


def _summarize_distribution(arr: np.ndarray, dds: np.ndarray, neutral_arr: np.ndarray | None = None) -> dict[str, Any]:
    if len(arr) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "hit_rate": None,
            "avg_max_dd": None,
            "t_stat": None,
            "p_value": None,
        }
    t_stat = None
    p_val = None
    if neutral_arr is not None and len(arr) >= 5 and len(neutral_arr) >= 10:
        res = ttest_ind(arr, neutral_arr, equal_var=False)
        if math.isfinite(float(res.statistic)) and math.isfinite(float(res.pvalue)):
            t_stat = round(float(res.statistic), 2)
            p_val = round(float(res.pvalue), 4)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "hit_rate": round(float(np.mean(arr > 0.0) * 100.0), 1),
        "avg_max_dd": round(float(np.mean(dds)), 2) if len(dds) > 0 else None,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def _perf_metrics(rets: np.ndarray, turnover: np.ndarray | None = None) -> dict[str, Any]:
    """Compute annualized portfolio stats from daily return array (decimal)."""
    mask = np.isfinite(rets)
    r = rets[mask]
    if len(r) < 20:
        return {"cagr_pct": None, "ann_vol_pct": None, "sharpe": None, "max_dd_pct": None, "calmar": None, "total_ret_pct": None, "ann_turnover_x": None}
    nav = np.cumprod(1.0 + r)
    n_years = len(r) / 252.0
    total_ret = float(nav[-1] - 1.0)
    cagr = (float(nav[-1]) ** (1.0 / n_years) - 1.0) if nav[-1] > 0 and n_years > 0 else -1.0
    ann_vol = float(np.std(r, ddof=1) * math.sqrt(252.0))
    sharpe = (float(np.mean(r)) * 252.0 / ann_vol) if ann_vol > 1e-12 else 0.0
    peaks = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    dd = (nav / peaks) - 1.0
    max_dd = float(np.min(dd))
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else None
    ann_turn = float(np.mean(turnover[mask]) * 252.0) if turnover is not None else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2) if calmar is not None else None,
        "total_ret_pct": round(total_ret * 100.0, 2),
        "ann_turnover_x": round(ann_turn, 2),
    }


def _single_stock_tactical_weights(sent_z: np.ndarray, mom_5d: np.ndarray) -> np.ndarray:
    """Strictly causal unlevered weight schedule in [0.55, 1.00]."""
    n = len(sent_z)
    w = np.full(n, 0.85, dtype=float)
    prev = 0.85
    for i in range(n):
        z = sent_z[i]
        m = mom_5d[i]
        if not math.isfinite(z):
            w[i] = 0.85
            prev = 0.85
            continue
        m_val = m if math.isfinite(m) else 0.0
        if z <= -1.50 or (z <= -1.00 and m_val > 0.0):
            cur = 1.00  # contrarian buy / add
        elif z >= 1.50 and m_val < 0.0:
            cur = 0.55  # trim crowded euphoria rolling over
        elif prev == 0.55 and z >= 1.00 and m_val <= 0.0:
            cur = 0.55  # hold trim until sentiment cools
        else:
            cur = 0.85
        w[i] = cur
        prev = cur
    return w


def _run_window_backtest(
    panels: dict[str, pd.DataFrame],
    common_dates: pd.DatetimeIndex,
    window_label: str,
) -> dict[str, Any]:
    """Execute Lead-Lag, Granger, Contrarian Event Study, and Strategy Backtests for a given date slice."""
    tickers = list(panels.keys())
    n_days = len(common_dates)
    cost_rate = TRANSACTION_COST_BPS / 10000.0

    # --- Module A: Lead-Lag Cross-Correlation (Level-to-Return, artifact-free) ---
    lag_rows_by_ticker: dict[str, list[float | None]] = {}
    pooled_lag_vals: dict[int, list[float]] = {L: [] for L in LEAD_LAGS}
    multiday_pool = {"past_21d": [], "past_5d": [], "same_day": [], "fwd_5d": [], "fwd_21d": [], "fwd_63d": []}
    granger_rows: list[dict[str, Any]] = []

    n_price_leads = 0
    n_sent_leads_mom = 0
    n_sent_leads_con = 0
    n_bidir = 0
    n_none = 0

    for t in tickers:
        sub = panels[t].loc[common_dates]
        z = sub["sent_z_252"].to_numpy(dtype=float)
        r = sub["daily_ret"].to_numpy(dtype=float)
        c = sub["close"].to_numpy(dtype=float)

        lag_list: list[float | None] = []
        for L in LEAD_LAGS:
            if L == 0:
                corr = _pearson(z, r)
            elif L > 0:
                corr = _pearson(z[:-L], r[L:])
            else:
                k = -L
                corr = _pearson(z[k:], r[:-k])
            lag_list.append(_clean_num(corr, 4))
            if math.isfinite(corr):
                pooled_lag_vals[L].append(corr)
        lag_rows_by_ticker[t] = lag_list

        # Cumulative return correlations (level vs past/future multi-day returns)
        past5 = np.full(n_days, np.nan)
        past21 = np.full(n_days, np.nan)
        fwd5 = np.full(n_days, np.nan)
        fwd21 = np.full(n_days, np.nan)
        fwd63 = np.full(n_days, np.nan)
        if n_days > 6:
            past5[5:] = (c[5:] / c[:-5]) - 1.0
            fwd5[:-5] = (c[5:] / c[:-5]) - 1.0
        if n_days > 22:
            past21[21:] = (c[21:] / c[:-21]) - 1.0
            fwd21[:-21] = (c[21:] / c[:-21]) - 1.0
        if n_days > 64:
            fwd63[:-63] = (c[63:] / c[:-63]) - 1.0

        r_p21 = _pearson(z, past21)
        r_p5 = _pearson(z, past5)
        r_0 = _pearson(z, r)
        r_f5 = _pearson(z, fwd5)
        r_f21 = _pearson(z, fwd21)
        r_f63 = _pearson(z, fwd63)
        for k, val in [("past_21d", r_p21), ("past_5d", r_p5), ("same_day", r_0), ("fwd_5d", r_f5), ("fwd_21d", r_f21), ("fwd_63d", r_f63)]:
            if math.isfinite(val):
                multiday_pool[k].append(val)

        # --- Module B: Bivariate VAR(5) Granger Causality F-Tests ---
        g_s2r = compute_granger_test(y=r, x=z, max_lag=GRANGER_MAX_LAG)
        g_r2s = compute_granger_test(y=z, x=r, max_lag=GRANGER_MAX_LAG)

        if g_s2r["significant"] and g_r2s["significant"]:
            verdict = "Bidirectional"
            n_bidir += 1
        elif g_r2s["significant"]:
            verdict = "Price Leads Sentiment"
            n_price_leads += 1
        elif g_s2r["significant"]:
            if (g_s2r["coef_sum"] or 0.0) >= 0:
                verdict = "Sentiment Leads (Momentum)"
                n_sent_leads_mom += 1
            else:
                verdict = "Sentiment Leads (Contrarian)"
                n_sent_leads_con += 1
        else:
            verdict = "No Stat. Lead-Lag"
            n_none += 1

        granger_rows.append(
            {
                "ticker": t,
                "corr_past_21d": _clean_num(r_p21, 3),
                "corr_past_5d": _clean_num(r_p5, 3),
                "corr_same_day": _clean_num(r_0, 3),
                "corr_fwd_5d": _clean_num(r_f5, 3),
                "corr_fwd_21d": _clean_num(r_f21, 3),
                "corr_fwd_63d": _clean_num(r_f63, 3),
                "s2r_f": g_s2r["f_stat"],
                "s2r_p": g_s2r["p_value"],
                "s2r_coef_sum": g_s2r["coef_sum"],
                "s2r_sig": g_s2r["significant"],
                "r2s_f": g_r2s["f_stat"],
                "r2s_p": g_r2s["p_value"],
                "r2s_coef_sum": g_r2s["coef_sum"],
                "r2s_sig": g_r2s["significant"],
                "verdict": verdict,
            }
        )

    pooled_lag_mean = [
        round(float(np.mean(pooled_lag_vals[L])), 4) if pooled_lag_vals[L] else 0.0
        for L in LEAD_LAGS
    ]
    pooled_lag_std = [
        round(float(np.std(pooled_lag_vals[L], ddof=1)), 4) if len(pooled_lag_vals[L]) > 1 else 0.0
        for L in LEAD_LAGS
    ]
    ci_95_single = round(1.96 / math.sqrt(max(n_days, 1)), 4)
    ci_95_pooled = round(1.96 / math.sqrt(max(n_days * len(tickers), 1)), 4)

    multiday_summary = {
        k: round(float(np.mean(v)), 3) if v else None
        for k, v in multiday_pool.items()
    }

    # --- Module C: Contrarian Extremes Conditional Forward Returns & Event Study ---
    bucket_defs: list[tuple[str, str, Any]] = [
        ("extreme_fear", "Extreme Fear (Z <= -2.0)", lambda z, vz: z <= -2.0),
        ("fear_zone", "Fear Zone (Z <= -1.5)", lambda z, vz: z <= -1.5),
        ("cap_vol", "Vol-Confirmed Capitulation (Z<=-1.5 & VolZ>=+0.75)", lambda z, vz: (z <= -1.5) & (vz >= 0.75)),
        ("neutral", "Neutral (-0.75 < Z < +0.75)", lambda z, vz: (z > -0.75) & (z < 0.75)),
        ("greed_zone", "Greed Zone (Z >= +1.5)", lambda z, vz: z >= 1.5),
        ("extreme_greed", "Extreme Greed (Z >= +2.0)", lambda z, vz: z >= 2.0),
        ("euph_vol", "Vol-Confirmed Euphoria (Z>=+1.5 & VolZ>=+0.75)", lambda z, vz: (z >= 1.5) & (vz >= 0.75)),
    ]

    extremes_out: dict[str, dict[str, dict[str, Any]]] = {}
    for mode_key, excess_flag, deoverlap_flag, exec_lag in [
        ("excess_events_t1", True, True, 1),
        ("raw_events_t1", False, True, 1),
        ("excess_all_t1", True, False, 1),
        ("raw_all_t1", False, False, 1),
        ("excess_events_t2", True, True, 2),  # execution-lag robustness check
    ]:
        pooled_rets: dict[str, dict[str, list[float]]] = {
            bk: {str(h): [] for h in FORWARD_HORIZONS} for bk, _, _ in bucket_defs
        }
        pooled_dds: dict[str, dict[str, list[float]]] = {
            bk: {str(h): [] for h in FORWARD_HORIZONS} for bk, _, _ in bucket_defs
        }
        for t in tickers:
            sub = panels[t].loc[common_dates]
            z = sub["sent_z_252"].to_numpy(dtype=float)
            vz = sub["vol_z_252"].to_numpy(dtype=float)
            c = sub["close"].to_numpy(dtype=float)
            sc = sub["spy_close"].to_numpy(dtype=float)
            for bk, _, fn in bucket_defs:
                raw_mask = np.isfinite(z) & np.isfinite(vz) & fn(z, vz)
                if deoverlap_flag and bk != "neutral":
                    mask = _apply_cooldown(raw_mask, EVENT_COOLDOWN_DAYS)
                else:
                    mask = raw_mask
                idxs = np.flatnonzero(mask)
                for h in FORWARD_HORIZONS:
                    r_arr, d_arr = _compute_forward_stats(c, sc, idxs, h, exec_lag=exec_lag, excess=excess_flag)
                    if len(r_arr):
                        pooled_rets[bk][str(h)].extend(r_arr.tolist())
                        pooled_dds[bk][str(h)].extend(d_arr.tolist())

        # Summarize relative to Neutral baseline
        mode_res: dict[str, dict[str, Any]] = {}
        for bk, blabel, _ in bucket_defs:
            horizons_res: dict[str, Any] = {}
            for h in FORWARD_HORIZONS:
                hk = str(h)
                arr = np.asarray(pooled_rets[bk][hk], dtype=float)
                dds = np.asarray(pooled_dds[bk][hk], dtype=float)
                neutral_ref = np.asarray(pooled_rets["neutral"][hk], dtype=float) if bk != "neutral" else None
                horizons_res[hk] = _summarize_distribution(arr, dds, neutral_arr=neutral_ref)
            mode_res[bk] = {"label": blabel, "horizons": horizons_res}
        extremes_out[mode_key] = mode_res

    # Per-stock Contrarian Scorecard & Single-Stock Unlevered Tactical Overlay
    per_stock_scorecard: list[dict[str, Any]] = []
    overlay_daily_rets = np.zeros(n_days, dtype=float)
    overlay_daily_turn = np.zeros(n_days, dtype=float)
    bh_daily_rets = np.zeros(n_days, dtype=float)

    for t in tickers:
        sub = panels[t].loc[common_dates]
        z = sub["sent_z_252"].to_numpy(dtype=float)
        m5 = sub["sent_mom_5d"].to_numpy(dtype=float)
        r = np.nan_to_num(sub["daily_ret"].to_numpy(dtype=float), nan=0.0)
        c = sub["close"].to_numpy(dtype=float)
        sc = sub["spy_close"].to_numpy(dtype=float)

        fear_idx = np.flatnonzero(_apply_cooldown(np.isfinite(z) & (z <= -1.5), EVENT_COOLDOWN_DAYS))
        greed_idx = np.flatnonzero(_apply_cooldown(np.isfinite(z) & (z >= 1.5), EVENT_COOLDOWN_DAYS))

        f21, _ = _compute_forward_stats(c, sc, fear_idx, 21, exec_lag=1, excess=True)
        f63, _ = _compute_forward_stats(c, sc, fear_idx, 63, exec_lag=1, excess=True)
        g5, _ = _compute_forward_stats(c, sc, greed_idx, 5, exec_lag=1, excess=True)
        g21, _ = _compute_forward_stats(c, sc, greed_idx, 21, exec_lag=1, excess=True)

        f21_m = float(np.mean(f21)) if len(f21) else None
        f63_m = float(np.mean(f63)) if len(f63) else None
        g5_m = float(np.mean(g5)) if len(g5) else None
        g21_m = float(np.mean(g21)) if len(g21) else None
        spread_21 = round(f21_m - g21_m, 2) if (f21_m is not None and g21_m is not None) else None

        # Single-stock strictly causal T+1 tactical overlay
        w_sig = _single_stock_tactical_weights(z, m5)
        w_exec = np.empty_like(w_sig)
        w_exec[0] = 0.85
        w_exec[1:] = w_sig[:-1]  # strictly T+1 execution!
        turn = np.abs(np.diff(w_exec, prepend=w_exec[0]))
        strat_r = w_exec * r - turn * cost_rate
        overlay_daily_rets += strat_r / len(tickers)
        overlay_daily_turn += turn / len(tickers)
        bh_daily_rets += r / len(tickers)

        ov_metrics = _perf_metrics(strat_r, turn)
        bh_metrics = _perf_metrics(r, np.zeros_like(r))

        if spread_21 is not None and spread_21 > 2.0:
            c_verdict = "Strong Contrarian"
        elif spread_21 is not None and spread_21 > 0.0:
            c_verdict = "Mild Contrarian"
        elif spread_21 is not None and spread_21 < -2.0:
            c_verdict = "Momentum-Driven"
        else:
            c_verdict = "Mixed / Neutral"

        per_stock_scorecard.append(
            {
                "ticker": t,
                "n_fear_events": int(len(fear_idx)),
                "fear_21d_ex": round(f21_m, 2) if f21_m is not None else None,
                "fear_63d_ex": round(f63_m, 2) if f63_m is not None else None,
                "n_greed_events": int(len(greed_idx)),
                "greed_5d_ex": round(g5_m, 2) if g5_m is not None else None,
                "greed_21d_ex": round(g21_m, 2) if g21_m is not None else None,
                "spread_21d_ex": spread_21,
                "overlay_cagr_pct": ov_metrics["cagr_pct"],
                "overlay_sharpe": ov_metrics["sharpe"],
                "overlay_max_dd_pct": ov_metrics["max_dd_pct"],
                "bh_cagr_pct": bh_metrics["cagr_pct"],
                "bh_sharpe": bh_metrics["sharpe"],
                "bh_max_dd_pct": bh_metrics["max_dd_pct"],
                "verdict": c_verdict,
            }
        )

    # --- Module D: Cross-Sectional Weekly Rotation Backtest (Top 20 Universe, T+1 Execution) ---
    ret_mat = np.column_stack([np.nan_to_num(panels[t].loc[common_dates, "daily_ret"].to_numpy(dtype=float), nan=0.0) for t in tickers])
    z_mat = np.column_stack([panels[t].loc[common_dates, "sent_z_252"].to_numpy(dtype=float) for t in tickers])
    spy_r = np.nan_to_num(panels[tickers[0]].loc[common_dates, "spy_ret"].to_numpy(dtype=float), nan=0.0)
    k_pick = 5

    # Rebalance signal evaluated at week's last trading day (Fri close / holiday Thu), executed next trading day (T+1)
    weekdays = common_dates.dayofweek.to_numpy()
    rebal_signal_days = np.zeros(n_days, dtype=bool)
    for i in range(n_days - 1):
        if weekdays[i + 1] < weekdays[i]:  # new calendar week starts at i+1
            rebal_signal_days[i] = True

    w_con_l = np.zeros((n_days, len(tickers)), dtype=float)
    w_mom_l = np.zeros((n_days, len(tickers)), dtype=float)
    w_con_ls = np.zeros((n_days, len(tickers)), dtype=float)
    w_ew = np.full((n_days, len(tickers)), 1.0 / len(tickers), dtype=float)

    cur_con_l = w_ew[0].copy()
    cur_mom_l = w_ew[0].copy()
    cur_con_ls = np.zeros(len(tickers), dtype=float)

    for i in range(n_days):
        # Strictly T+1 execution: signal observed at i-1 updates portfolio held during day i
        if i > 0 and rebal_signal_days[i - 1]:
            zs = z_mat[i - 1]
            if np.sum(np.isfinite(zs)) >= k_pick * 2:
                order = np.argsort(np.where(np.isfinite(zs), zs, 0.0))
                bot_idx = order[:k_pick]
                top_idx = order[-k_pick:]
                cur_con_l = np.zeros(len(tickers), dtype=float)
                cur_con_l[bot_idx] = 1.0 / k_pick
                cur_mom_l = np.zeros(len(tickers), dtype=float)
                cur_mom_l[top_idx] = 1.0 / k_pick
                cur_con_ls = np.zeros(len(tickers), dtype=float)
                cur_con_ls[bot_idx] = 0.5 / k_pick   # 50% long
                cur_con_ls[top_idx] = -0.5 / k_pick  # 50% short => 100% gross market-neutral
        w_con_l[i] = cur_con_l
        w_mom_l[i] = cur_mom_l
        w_con_ls[i] = cur_con_ls

    def _run_port(w_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        turn = np.sum(np.abs(np.diff(w_mat, axis=0, prepend=w_mat[:1])), axis=1)
        port_r = np.sum(w_mat * ret_mat, axis=1) - turn * cost_rate
        return port_r, turn

    r_con_l, t_con_l = _run_port(w_con_l)
    r_mom_l, t_mom_l = _run_port(w_mom_l)
    r_con_ls, t_con_ls = _run_port(w_con_ls)
    r_ew, t_ew = _run_port(w_ew)
    r_ov, t_ov = overlay_daily_rets, overlay_daily_turn

    # 70% IS / 30% OOS split
    split_idx = int(round(n_days * 0.70))
    split_date = common_dates[split_idx].strftime("%Y-%m-%d")

    def _build_strat_summary(rets: np.ndarray, turn: np.ndarray, label: str, desc: str) -> dict[str, Any]:
        return {
            "label": label,
            "description": desc,
            "full": _perf_metrics(rets, turn),
            "is": _perf_metrics(rets[:split_idx], turn[:split_idx]),
            "oos": _perf_metrics(rets[split_idx:], turn[split_idx:]),
        }

    def _nav_series(rets: np.ndarray) -> list[float]:
        nav = np.cumprod(1.0 + np.nan_to_num(rets, nan=0.0)) * 100.0
        return [round(float(x), 2) for x in nav]

    def _dd_series(rets: np.ndarray) -> list[float]:
        nav = np.cumprod(1.0 + np.nan_to_num(rets, nan=0.0))
        peaks = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
        return [round(float(((nav / peaks) - 1.0)[i] * 100.0), 2) for i in range(len(nav))]

    strategies = {
        "contrarian_bot5": _build_strat_summary(r_con_l, t_con_l, "Contrarian Bottom-5 (Long)", "Weekly rebalance: long 5 lowest Sentiment-Z stocks (T+1, 5 bps)"),
        "momentum_top5": _build_strat_summary(r_mom_l, t_mom_l, "Momentum Top-5 (Long)", "Weekly rebalance: long 5 highest Sentiment-Z stocks (T+1, 5 bps)"),
        "contrarian_ls": _build_strat_summary(r_con_ls, t_con_ls, "Contrarian L/S (50/50)", "Market-neutral: long 5 most fearful / short 5 most euphoric (100% gross)"),
        "tactical_overlay": _build_strat_summary(r_ov, t_ov, "Avg Single-Stock Overlay", "Unlevered 55%-100% contrarian timing averaged across Top 20"),
        "ew_top20": _build_strat_summary(r_ew, t_ew, "Equal-Weight Top 20", "Static equal-weight Top 20 US mega-caps benchmark"),
        "spy": _build_strat_summary(spy_r, np.zeros_like(spy_r), "SPY (S&P 500)", "Passive S&P 500 ETF benchmark"),
    }

    # Note: Keep equity curve series downsampled only if > 1300 pts (ours is <= 1150 pts — exact daily!)
    return {
        "window_label": window_label,
        "start_date": common_dates[0].strftime("%Y-%m-%d"),
        "end_date": common_dates[-1].strftime("%Y-%m-%d"),
        "n_days": int(n_days),
        "split_date_is_oos": split_date,
        "transaction_cost_bps": TRANSACTION_COST_BPS,
        "lead_lag": {
            "lags": list(LEAD_LAGS),
            "pooled_mean": pooled_lag_mean,
            "pooled_std": pooled_lag_std,
            "ci_95_single": ci_95_single,
            "ci_95_pooled": ci_95_pooled,
            "by_ticker": lag_rows_by_ticker,
            "multiday_pooled": multiday_summary,
            "granger_summary": {
                "max_lag": GRANGER_MAX_LAG,
                "alpha": 0.05,
                "n_price_leads_sent": n_price_leads,
                "n_sent_leads_price_mom": n_sent_leads_mom,
                "n_sent_leads_price_con": n_sent_leads_con,
                "n_bidirectional": n_bidir,
                "n_no_stat_lead_lag": n_none,
                "n_total_r2s_sig": n_price_leads + n_bidir,
                "n_total_s2r_sig": n_sent_leads_mom + n_sent_leads_con + n_bidir,
            },
            "granger_table": granger_rows,
        },
        "extremes": {
            "horizons": [str(h) for h in FORWARD_HORIZONS],
            "cooldown_days": EVENT_COOLDOWN_DAYS,
            "buckets": extremes_out,
            "per_stock": per_stock_scorecard,
        },
        "portfolio_backtest": {
            "dates": [d.strftime("%Y-%m-%d") for d in common_dates],
            "strategies": strategies,
            "nav": {
                "contrarian_bot5": _nav_series(r_con_l),
                "momentum_top5": _nav_series(r_mom_l),
                "contrarian_ls": _nav_series(r_con_ls),
                "tactical_overlay": _nav_series(r_ov),
                "ew_top20": _nav_series(r_ew),
                "spy": _nav_series(spy_r),
            },
            "drawdown": {
                "contrarian_bot5": _dd_series(r_con_l),
                "momentum_top5": _dd_series(r_mom_l),
                "contrarian_ls": _dd_series(r_con_ls),
                "tactical_overlay": _dd_series(r_ov),
                "ew_top20": _dd_series(r_ew),
                "spy": _dd_series(spy_r),
            },
        },
    }


def run_all_backtests(panels: dict[str, pd.DataFrame], agg: pd.DataFrame) -> dict[str, Any]:
    """Run full empirical suite across both Primary 3Y Window and Full Causal ~4.5Y Cycle."""
    valid_dates = agg.dropna(subset=["ew_sent_z"]).index.sort_values()
    dates_3y = valid_dates[-DISPLAY_TRADING_DAYS_3Y:] if len(valid_dates) > DISPLAY_TRADING_DAYS_3Y else valid_dates

    return {
        "3y": _run_window_backtest(panels, dates_3y, "3-Year Window (Latest 756 Trading Days)"),
        "full": _run_window_backtest(panels, valid_dates, f"Full Causal Cycle ({valid_dates[0].strftime('%Y-%m')} to {valid_dates[-1].strftime('%Y-%m')})"),
    }
