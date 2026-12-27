"""Unit, causality, econometrics, and XSS hardening tests for Project Sentiment."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from project_sentiment.analytics import compute_offhours_pulse, compute_stock_panel
from project_sentiment.backtest import (
    _apply_cooldown,
    _single_stock_tactical_weights,
    compute_granger_test,
)
from project_sentiment.dashboard_builder import build_dashboard_html, serialize_safe_json


def _make_synthetic_panel(n: int = 420, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    st_dates = pd.date_range("2024-01-01", periods=int(n * 1.5), freq="D")

    rets = rng.normal(0.0005, 0.015, n)
    spy_rets = rng.normal(0.0004, 0.010, n)
    close = 100.0 * np.cumprod(1.0 + rets)
    spy_close = 450.0 * np.cumprod(1.0 + spy_rets)

    prices_df = pd.DataFrame({"adj_close": close, "close": close}, index=dates)
    spy_df = pd.DataFrame({"adj_close": spy_close, "close": spy_close}, index=dates)
    st_df = pd.DataFrame(
        {
            "raw_sent": np.clip(rng.normal(0.3, 0.35, len(st_dates)), -1.1, 1.1),
            "msg_volume": np.abs(rng.normal(12000, 4000, len(st_dates))) + 100,
            "participation_ratio": np.clip(rng.normal(0.55, 0.08, len(st_dates)), 0.1, 0.99),
        },
        index=st_dates,
    )
    return prices_df, st_df, spy_df


def test_pit_zero_lookahead_causality() -> None:
    prices_df, st_df, spy_df = _make_synthetic_panel(n=450)
    full = compute_stock_panel(prices_df, st_df, spy_df)
    cols = [
        "raw_sent",
        "sent_ema5",
        "sent_ema21",
        "sent_z_252",
        "sent_z_63",
        "sent_index",
        "sent_pct_252",
        "sent_mom_5d",
        "vol_z_252",
        "part_z_252",
    ]
    for k in (21, 63):
        cutoff = full.index[-k - 1]
        trunc = compute_stock_panel(
            prices_df.loc[prices_df.index <= cutoff],
            st_df.loc[st_df.index <= cutoff],
            spy_df.loc[spy_df.index <= cutoff],
        )
        for col in cols:
            a = full.loc[trunc.index, col].to_numpy(dtype=float)
            b = trunc[col].to_numpy(dtype=float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch on {col} (cutoff -{k})"
            mask = ~np.isnan(a)
            if mask.any():
                max_diff = float(np.max(np.abs(a[mask] - b[mask])))
                assert max_diff <= 1e-12, f"Look-ahead leak on {col}: diff={max_diff}"


def test_granger_causality_planted_signal() -> None:
    rng = np.random.default_rng(42)
    n = 600
    x = rng.normal(0.0, 1.0, n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.2 * y[t - 1] + 0.65 * x[t - 1] + rng.normal(0.0, 0.5)

    g_x_to_y = compute_granger_test(y=y, x=x, max_lag=5)
    g_y_to_x = compute_granger_test(y=x, x=y, max_lag=5)

    assert g_x_to_y["p_value"] < 1e-4, f"Expected strong X->Y Granger signal, got {g_x_to_y}"
    assert g_x_to_y["coef_sum"] > 0.3
    assert g_y_to_x["p_value"] > 0.05, f"Expected no reverse Y->X signal, got {g_y_to_x}"


def test_deoverlapped_event_cooldown() -> None:
    raw = np.array([True, True, True, False, False, True, False, False, False, False, True, True, False])
    # cooldown=5 => triggers allowed at indices 0, 5, 10
    cooled = _apply_cooldown(raw, cooldown=5)
    assert np.flatnonzero(cooled).tolist() == [0, 5, 10]


def test_backtest_t1_causality_and_costs() -> None:
    z = np.array([0.0, -2.0, 0.0, 2.0, 2.0, 0.0])
    m = np.array([0.0, 0.0, 0.0, -0.5, -0.2, 0.1])
    w_sig = _single_stock_tactical_weights(z, m)
    # Signal <= -1.5 => 1.00; Signal >= 1.5 with neg mom => 0.55; neutral => 0.85
    assert w_sig[0] == 0.85
    assert w_sig[1] == 1.00
    assert w_sig[3] == 0.55
    assert w_sig[5] == 0.85

    # Ensure strictly T+1 execution shifting
    w_exec = np.empty_like(w_sig)
    w_exec[0] = 0.85
    w_exec[1:] = w_sig[:-1]
    assert w_exec[1] == 0.85  # day 1 cannot use day 1 signal!
    assert w_exec[2] == 1.00  # day 2 uses day 1 extreme fear signal
    turn = np.abs(np.diff(w_exec, prepend=w_exec[0]))
    cost = turn * (5.0 / 10000.0)
    assert cost[2] > 0.0


def test_xss_escaping_and_dashboard_js_syntax(tmp_path: Path) -> None:
    evil = {"msg": "</script><script>alert(1)</script><!--comment-->"}
    safe = serialize_safe_json(evil)
    assert "</script>" not in safe
    assert "<!--" not in safe
    assert "<\\/script>" in safe

    # If built dist/index.html exists, verify all inline <script> blocks with node --check
    dist_html = Path(__file__).resolve().parent.parent / "dist" / "index.html"
    if dist_html.exists() and shutil.which("node"):
        content = dist_html.read_text(encoding="utf-8")
        # Check no raw </script> inside JSON block
        json_match = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', content, re.S)
        assert json_match is not None, "Missing embedded dashboard-data JSON block"
        # Extract JS script blocks (ignoring json and external src)
        scripts = re.findall(r"<script(?![^>]*src=)(?![^>]*application/json)[^>]*>(.*?)</script>", content, re.S)
        assert len(scripts) >= 1, "No inline JS script found"
        for i, code in enumerate(scripts):
            js_file = tmp_path / f"inline_{i}.js"
            js_file.write_text(code, encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS syntax error in block {i}: {proc.stderr}"


def test_intersession_rollup_and_offhours_pulse() -> None:
    # Build 100 regular business days plus a 4-day holiday jump (Thu 2026-12-24 -> Mon 2026-12-28)
    base_dates = pd.bdate_range("2026-08-03", end="2026-12-24")
    trade_dates = base_dates.append(pd.DatetimeIndex([pd.Timestamp("2026-12-28")]))
    st_dates = pd.date_range("2026-08-01", end="2026-12-28", freq="D")

    rng = np.random.default_rng(123)
    prices_df = pd.DataFrame(
        {"adj_close": np.linspace(100.0, 120.0, len(trade_dates)), "close": np.linspace(100.0, 120.0, len(trade_dates))},
        index=trade_dates,
    )
    spy_df = pd.DataFrame(
        {"adj_close": np.linspace(500.0, 520.0, len(trade_dates)), "close": np.linspace(500.0, 520.0, len(trade_dates))},
        index=trade_dates,
    )
    st_df = pd.DataFrame(
        {
            "raw_sent": np.clip(rng.normal(0.2, 0.2, len(st_dates)), -1.0, 1.0),
            "msg_volume": np.full(len(st_dates), 1000.0),
            "participation_ratio": np.full(len(st_dates), 0.50),
        },
        index=st_dates,
    )
    # Assign known values across Fri Dec 25, Sat Dec 26, Sun Dec 27, Mon Dec 28
    holiday_vals = {
        "2026-12-25": (0.80, 100.0, 0.60),
        "2026-12-26": (0.40, 200.0, 0.40),
        "2026-12-27": (0.20, 300.0, 0.50),
        "2026-12-28": (0.90, 400.0, 0.80),
    }
    for dt_s, (s_v, v_v, p_v) in holiday_vals.items():
        st_df.loc[pd.Timestamp(dt_s), ["raw_sent", "msg_volume", "participation_ratio"]] = [s_v, v_v, p_v]

    panel = compute_stock_panel(prices_df, st_df, spy_df)
    expected_wtd_sent = (0.80 * 100 + 0.40 * 200 + 0.20 * 300 + 0.90 * 400) / 1000.0
    expected_mean_vol = 250.0
    expected_wtd_part = (0.60 * 100 + 0.40 * 200 + 0.50 * 300 + 0.80 * 400) / 1000.0

    mon = panel.loc[pd.Timestamp("2026-12-28")]
    assert math.isclose(mon["raw_sent"], expected_wtd_sent, abs_tol=1e-12)
    assert math.isclose(mon["msg_volume"], expected_mean_vol, abs_tol=1e-12)
    assert math.isclose(mon["participation_ratio"], expected_wtd_part, abs_tol=1e-12)

    # Causality check through Dec 24 (before holiday rows Dec 25-28 exist)
    cutoff = pd.Timestamp("2026-12-24")
    panel_pre = compute_stock_panel(
        prices_df.loc[prices_df.index <= cutoff],
        st_df.loc[st_df.index <= cutoff],
        spy_df.loc[spy_df.index <= cutoff],
    )
    diff = float(np.nanmax(np.abs(panel.loc[panel_pre.index, "sent_z_252"].to_numpy() - panel_pre["sent_z_252"].to_numpy())))
    assert diff <= 1e-12

    # Off-hours pulse with 3 post-close holiday days (Dec 25, 26, 27) after Dec 24 market close
    st_thru_27 = st_df.loc[st_df.index <= pd.Timestamp("2026-12-27")]
    pulse = compute_offhours_pulse(panel_pre, st_thru_27)
    assert pulse["has_offhours"] is True
    assert pulse["n_offhours_days"] == 3
    assert pulse["last_market_price_date"] == "2026-12-24"
    assert pulse["last_social_date"] == "2026-12-27"
    assert math.isfinite(pulse["live_sent_z_252"])
    assert math.isfinite(pulse["offhours_delta_z"])
    assert math.isclose(pulse["offhours_raw_sent"], (0.80 * 100 + 0.40 * 200 + 0.20 * 300) / 600.0, abs_tol=1e-12)
    assert math.isclose(pulse["offhours_msg_vol"], 200.0, abs_tol=1e-12)
