"""Command-line interface (`sentiment-dash`) for Project Sentiment."""

from __future__ import annotations

import argparse
import logging
import sys

from project_sentiment.analytics import run_causality_audit
from project_sentiment.config import MIN_TRADING_DAYS_3Y, PAYLOAD_PATH
from project_sentiment.dashboard_builder import build_dashboard_html
from project_sentiment.data_loader import load_all_datasets
from project_sentiment.pipeline import run_pipeline


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> int:
    payload = run_pipeline(refresh=bool(args.refresh))
    meta = payload["meta"]
    ov = payload["overview"]
    hb = ov["headline_backtest"]
    print(
        f"DONE | As of {meta['as_of_date']} | {meta['n_stocks']} stocks | "
        f"Display={meta['n_display_days_3y']}d (Full={meta['n_full_causal_days']}d)"
    )
    print(
        f"Top-20 Cap-Wtd Sentiment: Z={ov['cap_sent_z']:+.2f} ({ov['cap_sent_index']:.1f}/100, {ov['regime_label']}) | "
        f"Most Euphoric: {ov['most_euphoric']['ticker']} ({ov['most_euphoric']['sent_z_252']:+.2f}) | "
        f"Most Fearful: {ov['most_fearful']['ticker']} ({ov['most_fearful']['sent_z_252']:+.2f})"
    )
    print(
        f"Headline Backtest (3Y): Granger Ret->Sent={hb['r2s_sig_3y']}/20, Sent->Ret={hb['s2r_sig_3y']}/20 | "
        f"Fear 63D Excess={hb['fear_63d_ex_3y']}% (hit={hb['fear_63d_hit_3y']}%, n={hb['fear_63d_n_3y']})"
    )
    return 0


def cmd_dashboard(_: argparse.Namespace) -> int:
    if not PAYLOAD_PATH.exists():
        print(f"ERROR: Payload missing at {PAYLOAD_PATH}. Run `sentiment-dash run` first.", file=sys.stderr)
        return 1
    out = build_dashboard_html()
    print(f"Rebuilt dashboard HTML -> {out}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    datasets = load_all_datasets(refresh=bool(args.refresh))
    causality = run_causality_audit(datasets)
    print(
        f"Causality Audit: {'PASS' if causality['passed'] else 'FAIL'} | "
        f"max_abs_diff={causality['max_abs_diff']:.3e} (limit {causality['threshold']:.1e}) | "
        f"worst={causality['worst_ticker']}:{causality['worst_column']}"
    )

    from project_sentiment.analytics import compute_all_panels
    from project_sentiment.config import DISPLAY_TRADING_DAYS_3Y

    panels, agg = compute_all_panels(datasets)
    valid_dates = agg.dropna(subset=["ew_sent_z"]).index.sort_values()
    disp = valid_dates[-DISPLAY_TRADING_DAYS_3Y:] if len(valid_dates) > DISPLAY_TRADING_DAYS_3Y else valid_dates

    incomplete = []
    print(f"\n{'Ticker':6s} | {'YF 5Y':>6s} | {'ST 5Y':>6s} | {'3Y Valid':>8s} | {'Clipped':>7s} | {'ZeroVol':>7s} | {'Status':>6s}")
    print("-" * 64)
    for ticker, item in datasets["stocks"].items():
        st_a = item["st_audit"]
        n3 = int(panels[ticker].reindex(disp)["sent_z_252"].notna().sum())
        ok = n3 >= MIN_TRADING_DAYS_3Y
        if not ok:
            incomplete.append(ticker)
        print(
            f"{ticker:6s} | {len(item['prices']):6d} | {st_a['n_calendar_days']:6d} | {n3:8d} | "
            f"{st_a['n_clipped_outliers']:7d} | {st_a['n_zero_volume_days']:7d} | {'OK' if ok else 'SHORT':>6s}"
        )

    if not causality["passed"] or incomplete:
        if incomplete:
            print(f"\nERROR: Incomplete 3Y history for: {', '.join(incomplete)}", file=sys.stderr)
        return 1
    print("\nALL AUDITS PASSED (20/20 stocks >= 750 aligned 3Y days, zero look-ahead <= 1e-12).")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from project_sentiment.server import create_app

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="sentiment-dash", description="Project Sentiment CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Refresh/load data, compute analytics & backtests, build dashboard")
    p_run.add_argument("--refresh", action="store_true", help="Bypass caches and refetch all public APIs")
    p_run.set_defaults(func=cmd_run)

    p_dash = sub.add_parser("dashboard", help="Rebuild standalone HTML dashboard from cached payload")
    p_dash.set_defaults(func=cmd_dashboard)

    p_audit = sub.add_parser("audit", help="Verify zero-look-ahead causality and 20/20 3Y completeness")
    p_audit.add_argument("--refresh", action="store_true", help="Bypass caches")
    p_audit.set_defaults(func=cmd_audit)

    p_serve = sub.add_parser("serve", help="Run local FastAPI server with live POST /api/refresh")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    _configure_logging(args.verbose)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
