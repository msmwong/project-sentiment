"""Zero-API-key public data loaders for Stocktwits, Yahoo Finance, ApeWisdom, and market caps."""

from __future__ import annotations

import html
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from project_sentiment.config import (
    BENCHMARK_SYMBOL,
    CACHE_TTL_SECONDS,
    RAW_CACHE_DIR,
    REDDIT_HISTORY_PATH,
    STATE_DIR,
    TOP_20_UNIVERSE,
    USER_AGENT,
    StockConfig,
)

logger = logging.getLogger(__name__)
NY_TZ = ZoneInfo("America/New_York")

ST_CHART_URL = "https://api-gw-prd.stocktwits.com/sentiment-api/v2/{sym}/chart?zoom=5Y"
ST_DETAIL_URL = "https://api-gw-prd.stocktwits.com/sentiment-api/v2/{sym}/detail"
ST_SENTIMENT_61D_URL = "https://api.stocktwits.com/api/2/symbols/{sym}/sentiment.json"
ST_STREAM_URL = "https://api.stocktwits.com/api/2/streams/symbol/{sym}.json"
YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5y&interval=1d"
APEWISDOM_URL = "https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}"
COMPANIES_MCAP_URL = "https://companiesmarketcap.com/"
COMPANIES_MCAP_USA_URL = "https://companiesmarketcap.com/usa/largest-companies-in-the-usa-by-market-cap/"


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return s


def _fetch_json_with_retry(
    session: requests.Session,
    url: str,
    timeout: float = 18.0,
    retries: int = 3,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any] | list[Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=timeout, headers=extra_headers)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = (1.5 ** attempt) * (1.2 + 0.5 * attempt)
                logger.warning("HTTP %s for %s; retry %d/%d in %.1fs", resp.status_code, url, attempt + 1, retries, wait)
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def _read_cache(path: Path, refresh: bool, ttl: int = CACHE_TTL_SECONDS) -> Any | None:
    if refresh or not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_cache(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _clean_message_text(text: str, max_len: int = 240) -> str:
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def fetch_yahoo_prices(
    yf_symbol: str,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch 5Y daily OHLC/adjclose from Yahoo Finance v8 chart API with overnight NaN close recovery."""
    cache_path = RAW_CACHE_DIR / "yahoo" / f"{yf_symbol.replace('/', '_')}.json"
    raw = _read_cache(cache_path, refresh)
    if raw is None:
        own_session = session is None
        sess = session or _make_session()
        try:
            url = YF_CHART_URL.format(sym=yf_symbol)
            raw = _fetch_json_with_retry(sess, url)
            _write_cache(cache_path, raw)
        finally:
            if own_session:
                sess.close()

    try:
        result = raw["chart"]["result"][0]
    except Exception as exc:
        raise RuntimeError(f"Malformed Yahoo Finance chart payload for {yf_symbol}") from exc

    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    adj_list = ((result.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose") or []
    close_list = quote.get("close") or []
    vol_list = quote.get("volume") or []

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(timestamps):
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(NY_TZ).strftime("%Y-%m-%d")
        c_raw = close_list[i] if i < len(close_list) else None
        adj_raw = adj_list[i] if i < len(adj_list) else None
        v_raw = vol_list[i] if i < len(vol_list) else None
        price = adj_raw if adj_raw is not None else c_raw
        rows.append(
            {
                "date": dt,
                "close": float(c_raw) if c_raw is not None else None,
                "adj_close": float(price) if price is not None else None,
                "price_volume": float(v_raw) if v_raw is not None else None,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No Yahoo Finance price bars returned for {yf_symbol}")

    # Recover overnight NaN session close before dropna (per us-equity-positioning-ops)
    reg_px = meta.get("regularMarketPrice")
    reg_ts = meta.get("regularMarketTime")
    if reg_px is not None and reg_ts is not None:
        reg_dt = datetime.fromtimestamp(int(reg_ts), tz=timezone.utc).astimezone(NY_TZ).strftime("%Y-%m-%d")
        mask = df["date"] == reg_dt
        if mask.any():
            if df.loc[mask, "adj_close"].isna().any():
                df.loc[mask & df["adj_close"].isna(), "adj_close"] = float(reg_px)
            if df.loc[mask, "close"].isna().any():
                df.loc[mask & df["close"].isna(), "close"] = float(reg_px)
        else:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "date": reg_dt,
                                "close": float(reg_px),
                                "adj_close": float(reg_px),
                                "price_volume": None,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    df = df.dropna(subset=["adj_close"]).drop_duplicates(subset=["date"], keep="last")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df


def fetch_stocktwits_chart(
    st_symbol: str,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Stocktwits 5Y daily sentiment history v2."""
    cache_path = RAW_CACHE_DIR / "stocktwits_chart" / f"{st_symbol.replace('.', '_')}.json"
    raw = _read_cache(cache_path, refresh)
    if raw is None:
        own_session = session is None
        sess = session or _make_session()
        try:
            url = ST_CHART_URL.format(sym=st_symbol)
            raw = _fetch_json_with_retry(
                sess,
                url,
                extra_headers={"Origin": "https://stocktwits.com", "Referer": "https://stocktwits.com/"},
            )
            _write_cache(cache_path, raw)
        finally:
            if own_session:
                sess.close()

    data_map = (raw or {}).get("data") or {}
    if not data_map:
        raise RuntimeError(f"Empty Stocktwits 5Y sentiment chart for {st_symbol}")

    rows: list[dict[str, Any]] = []
    for k, v in data_map.items():
        if not isinstance(v, dict):
            continue
        dt_str = str(v.get("dateTime") or k)[:10]
        rows.append(
            {
                "date": dt_str,
                "raw_sent": float(v["sentiment"]) if v.get("sentiment") is not None else None,
                "sent_norm_st": float(v["sentimentNormalized"]) if v.get("sentimentNormalized") is not None else None,
                "sent_label_st": str(v.get("sentimentLabel") or ""),
                "msg_volume": float(v["messageVolume"]) if v.get("messageVolume") is not None else 0.0,
                "msg_vol_norm_st": float(v["messageVolumeNormalized"]) if v.get("messageVolumeNormalized") is not None else None,
                "participation_ratio": float(v["participationRatio"]) if v.get("participationRatio") is not None else None,
                "part_norm_st": float(v["participationRatioNormalized"]) if v.get("participationRatioNormalized") is not None else None,
            }
        )

    df = pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    raw_s = df["raw_sent"].dropna()
    audit_info = {
        "n_calendar_days": int(len(df)),
        "first_date": df.index.min().strftime("%Y-%m-%d"),
        "last_date": df.index.max().strftime("%Y-%m-%d"),
        "raw_sent_min": round(float(raw_s.min()), 4) if not raw_s.empty else None,
        "raw_sent_max": round(float(raw_s.max()), 4) if not raw_s.empty else None,
        "n_clipped_outliers": int(((raw_s < -1.0) | (raw_s > 1.0)).sum()),
        "n_zero_volume_days": int((df["msg_volume"] <= 0).sum()),
    }
    return df, audit_info


def fetch_stocktwits_live(
    st_symbol: str,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch Stocktwits live detail, 61D %Bullish/%Bearish, and latest stream messages."""
    cache_path = RAW_CACHE_DIR / "stocktwits_live" / f"{st_symbol.replace('.', '_')}.json"
    cached = _read_cache(cache_path, refresh, ttl=3 * 3600)
    if cached is not None:
        return cached

    own_session = session is None
    sess = session or _make_session()
    st_headers = {"Origin": "https://stocktwits.com", "Referer": "https://stocktwits.com/"}
    result: dict[str, Any] = {
        "detail": {},
        "sentiment_61d": [],
        "watchlist_count": None,
        "messages": [],
    }
    try:
        # 1. Detail
        try:
            det = _fetch_json_with_retry(sess, ST_DETAIL_URL.format(sym=st_symbol), timeout=12.0, retries=2, extra_headers=st_headers)
            d_data = (det or {}).get("data") or {}
            sent_block = d_data.get("sentiment") or {}
            vol_block = d_data.get("messageVolume") or {}
            part_block = d_data.get("participationRatio") or {}
            result["detail"] = {
                "sent_now": (sent_block.get("now") or {}).get("value"),
                "sent_24h": (sent_block.get("24h") or {}).get("value"),
                "sent_label_24h": (sent_block.get("24h") or {}).get("label"),
                "sent_norm_24h": (sent_block.get("24h") or {}).get("valueNormalized"),
                "vol_24h": (vol_block.get("24h") or {}).get("value"),
                "vol_change_24h": (vol_block.get("24h") or {}).get("change"),
                "vol_norm_24h": (vol_block.get("24h") or {}).get("valueNormalized"),
                "part_24h": (part_block.get("24h") or {}).get("value"),
                "part_norm_24h": (part_block.get("24h") or {}).get("valueNormalized"),
            }
        except Exception as exc:
            logger.warning("Stocktwits detail failed for %s: %s", st_symbol, exc)

        # 2. 61-day % Bullish / % Bearish
        try:
            s61 = _fetch_json_with_retry(sess, ST_SENTIMENT_61D_URL.format(sym=st_symbol), timeout=12.0, retries=2, extra_headers=st_headers)
            arr = (s61 or {}).get("data") or []
            parsed_61 = []
            for item in arr:
                if isinstance(item, dict) and item.get("timestamp"):
                    parsed_61.append(
                        {
                            "date": str(item["timestamp"])[:10],
                            "bullish_pct": round(float(item.get("bullish", 50.0)), 2),
                            "bearish_pct": round(float(item.get("bearish", 50.0)), 2),
                        }
                    )
            parsed_61.sort(key=lambda x: x["date"])
            result["sentiment_61d"] = parsed_61
        except Exception as exc:
            logger.warning("Stocktwits 61D sentiment failed for %s: %s", st_symbol, exc)

        # 3. Live stream messages & watchlist count
        try:
            stream = _fetch_json_with_retry(sess, ST_STREAM_URL.format(sym=st_symbol), timeout=12.0, retries=2, extra_headers=st_headers)
            sym_info = (stream or {}).get("symbol") or {}
            if sym_info.get("watchlist_count") is not None:
                result["watchlist_count"] = int(sym_info["watchlist_count"])
            msgs = (stream or {}).get("messages") or []
            cleaned_msgs = []
            for m in msgs:
                body = _clean_message_text(str(m.get("body") or ""), max_len=240)
                if not body:
                    continue
                ent = m.get("entities") or {}
                sent_obj = ent.get("sentiment") or {}
                tag = sent_obj.get("basic")
                if tag not in ("Bullish", "Bearish"):
                    tag = "Neutral"
                user = m.get("user") or {}
                likes = (m.get("likes") or {}).get("total", 0)
                cleaned_msgs.append(
                    {
                        "created_at": str(m.get("created_at") or ""),
                        "username": _clean_message_text(str(user.get("username") or "trader"), max_len=40),
                        "sentiment": tag,
                        "likes": int(likes or 0),
                        "body": body,
                    }
                )
                if len(cleaned_msgs) >= 8:
                    break
            result["messages"] = cleaned_msgs
        except Exception as exc:
            logger.warning("Stocktwits stream failed for %s: %s", st_symbol, exc)

        _write_cache(cache_path, result)
    finally:
        if own_session:
            sess.close()
    return result


def fetch_apewisdom_reddit(
    universe: tuple[StockConfig, ...] = TOP_20_UNIVERSE,
    refresh: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch live Reddit mentions from ApeWisdom (pages 1-5) and persist daily snapshot."""
    cache_path = RAW_CACHE_DIR / "apewisdom" / "all_stocks.json"
    cached = _read_cache(cache_path, refresh, ttl=3 * 3600)
    raw_pages: list[dict[str, Any]] | None = cached if isinstance(cached, list) else None

    if raw_pages is None:
        raw_pages = []
        with _make_session() as sess:
            for page in range(1, 6):
                try:
                    data = _fetch_json_with_retry(sess, APEWISDOM_URL.format(page=page), timeout=12.0, retries=2)
                    if isinstance(data, dict):
                        raw_pages.append(data)
                except Exception as exc:
                    logger.warning("ApeWisdom page %d failed: %s", page, exc)
                time.sleep(0.15)
        if raw_pages:
            _write_cache(cache_path, raw_pages)

    ticker_map: dict[str, dict[str, Any]] = {}
    for page_obj in raw_pages:
        for item in page_obj.get("results") or []:
            sym = str(item.get("ticker") or "").upper()
            if not sym:
                continue
            mentions = int(item.get("mentions") or 0)
            prev_mentions = int(item.get("mentions_24h_ago") or 0)
            vel_pct = round(((mentions - prev_mentions) / prev_mentions) * 100.0, 1) if prev_mentions > 0 else None
            ticker_map[sym] = {
                "rank": int(item["rank"]) if item.get("rank") is not None else None,
                "mentions": mentions,
                "mentions_24h_ago": prev_mentions,
                "velocity_24h_pct": vel_pct,
                "upvotes": int(item.get("upvotes") or 0),
                "rank_24h_ago": int(item["rank_24h_ago"]) if item.get("rank_24h_ago") is not None else None,
            }

    out: dict[str, dict[str, Any]] = {}
    for s in universe:
        key_candidates = [s.ticker.upper(), s.yf_symbol.upper(), s.st_symbol.upper()]
        match = None
        for k in key_candidates:
            if k in ticker_map:
                match = ticker_map[k]
                break
        out[s.ticker] = match or {
            "rank": None,
            "mentions": 0,
            "mentions_24h_ago": 0,
            "velocity_24h_pct": None,
            "upvotes": 0,
            "rank_24h_ago": None,
        }

    # Persist daily snapshot cleanly (relative repo structure only, zero VM paths)
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    if REDDIT_HISTORY_PATH.exists():
        try:
            loaded = json.loads(REDDIT_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    snapshot = {
        "date": today_utc,
        "source": "apewisdom_reddit",
        "tickers": {
            t: {"rank": v["rank"], "mentions": v["mentions"], "upvotes": v["upvotes"]}
            for t, v in out.items()
        },
    }
    history = [h for h in history if h.get("date") != today_utc]
    history.append(snapshot)
    history.sort(key=lambda h: str(h.get("date") or ""))
    history = history[-365:]  # retain up to 1Y of daily snapshots
    REDDIT_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return out


def fetch_live_market_caps(
    universe: tuple[StockConfig, ...] = TOP_20_UNIVERSE,
    refresh: bool = False,
) -> tuple[dict[str, float], str]:
    """Fetch live USD market caps (billions) from CompaniesMarketCap with fallback."""
    cache_path = RAW_CACHE_DIR / "market_caps.json"
    cached = _read_cache(cache_path, refresh, ttl=12 * 3600)
    if isinstance(cached, dict) and cached.get("caps"):
        return {k: float(v) for k, v in cached["caps"].items()}, str(cached.get("source") or "cache")

    caps: dict[str, float] = {}
    with _make_session() as sess:
        for url in (COMPANIES_MCAP_URL, COMPANIES_MCAP_USA_URL):
            try:
                resp = sess.get(url, timeout=14.0)
                if resp.status_code != 200:
                    continue
                trs = re.findall(r"<tr[^>]*>(.*?)</tr>", resp.text, re.S)
                for tr in trs:
                    m_code = re.search(r'class="company-code">.*?</span>([^<]+)<', tr, re.S) or re.search(
                        r'class="company-code">([^<]+)<', tr
                    )
                    m_cap = re.search(r'data-sort="(\d{10,})"', tr)
                    if m_code and m_cap:
                        sym = m_code.group(1).strip().upper()
                        cap_bn = round(int(m_cap.group(1)) / 1e9, 1)
                        caps[sym] = cap_bn
            except Exception as exc:
                logger.warning("CompaniesMarketCap fetch failed for %s: %s", url, exc)

    resolved: dict[str, float] = {}
    hits = 0
    for s in universe:
        candidates = [s.yf_symbol.upper(), s.ticker.upper(), s.st_symbol.upper()]
        val = None
        for c in candidates:
            if c in caps:
                val = caps[c]
                hits += 1
                break
        resolved[s.ticker] = val if val is not None else s.fallback_mcap_bn

    source = f"companiesmarketcap.com ({hits}/{len(universe)} live)" if hits > 0 else "curated_fallback_2026_12"
    _write_cache(cache_path, {"caps": resolved, "source": source})
    return resolved, source


def load_all_datasets(
    universe: tuple[StockConfig, ...] = TOP_20_UNIVERSE,
    refresh: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Load SPY + Top 20 Yahoo Finance prices, Stocktwits 5Y & live feeds, ApeWisdom, and market caps."""
    logger.info("Fetching SPY benchmark prices...")
    spy_df = fetch_yahoo_prices(BENCHMARK_SYMBOL, refresh=refresh)

    logger.info("Fetching live market caps & ApeWisdom Reddit buzz...")
    market_caps, mcap_source = fetch_live_market_caps(universe, refresh=refresh)
    reddit_buzz = fetch_apewisdom_reddit(universe, refresh=refresh)

    def _load_one(stock: StockConfig) -> tuple[str, dict[str, Any]]:
        with _make_session() as sess:
            prices = fetch_yahoo_prices(stock.yf_symbol, refresh=refresh, session=sess)
            time.sleep(0.10)
            st_chart, st_audit = fetch_stocktwits_chart(stock.st_symbol, refresh=refresh, session=sess)
            time.sleep(0.10)
            st_live = fetch_stocktwits_live(stock.st_symbol, refresh=refresh, session=sess)
            return stock.ticker, {
                "config": stock,
                "prices": prices,
                "st_chart": st_chart,
                "st_audit": st_audit,
                "st_live": st_live,
                "reddit": reddit_buzz.get(stock.ticker, {}),
                "mcap_bn": market_caps.get(stock.ticker, stock.fallback_mcap_bn),
            }

    stocks_data: dict[str, dict[str, Any]] = {}
    logger.info("Fetching 5Y price + Stocktwits sentiment for %d stocks (workers=%d)...", len(universe), max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_load_one, s): s.ticker for s in universe}
        for fut in as_completed(futures):
            ticker = futures[fut]
            t, item = fut.result()
            stocks_data[t] = item
            logger.info(
                "Loaded %s: YF=%d bars, ST=%d days, msgs=%d",
                ticker,
                len(item["prices"]),
                len(item["st_chart"]),
                len(item["st_live"].get("messages") or []),
            )

    # Preserve universe rank order
    ordered = {s.ticker: stocks_data[s.ticker] for s in universe}
    return {
        "spy": spy_df,
        "stocks": ordered,
        "mcap_source": mcap_source,
        "reddit_buzz": reddit_buzz,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
