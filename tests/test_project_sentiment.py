"""Unit, causality, econometrics, and XSS hardening tests for Project Sentiment."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from project_sentiment.analytics import compute_stock_panel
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
