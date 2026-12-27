"""Thread-safe Live PSX Market Data Provider (dps.psx.com.pk + psxdata-api)."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import ScannerConfig
from models import DataFreshness, DataQualityMeta, OHLCVValidationReport, StockQuote
from .base import MarketDataProvider
from .universe import classify_instrument_type, get_company_name, normalize_sector
from .validators import validate_ohlcv_dataframe

logger = logging.getLogger("psx_hunter.psx_dps_provider")
PKT = ZoneInfo("Asia/Karachi")


class PSXDPSProvider(MarketDataProvider):
    """Fetches real PSX market quotes, fundamentals, and historical OHLCV with retries and validation."""

    def __init__(self, config: ScannerConfig) -> None:
        self.config = config
        self._thread_local = threading.local()
        self._lock = threading.Lock()
        self._http_sem = threading.Semaphore(2)  # Avoid SSL/EOF throttling from concurrent bursts
        self._quotes_mem_cache: Optional[list[StockQuote]] = None
        self._consecutive_hist_failures: int = 0
        self._circuit_open: bool = False
        self._last_fetch_time: Optional[datetime] = None
        self._underlying_dates: list[str] = []
        self._observed_ohlc_count: int = 0
        self._proxy_volume_count: int = 0
        self._notes: list[str] = []
        self._validation_reports: dict[str, OHLCVValidationReport] = {}
        self._provider_errors: list[str] = []

    def _get_session(self) -> requests.Session:
        """Return a thread-local requests.Session configured with retry/backoff."""
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    "Accept": "application/json, text/html, */*",
                    "Connection": "close",
                }
            )
            retries = Retry(
                total=0,  # Avoid hanging 30-60s per symbol on SSL EOF drops from delisted/throttled endpoints
                connect=1,
                read=0,
                backoff_factor=max(0.1, float(self.config.retry_backoff_sec)),
                status_forcelist=(429, 502, 503, 504),
                allowed_methods=frozenset({"GET"}),
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._thread_local.session = sess
        return sess

    @property
    def session(self) -> requests.Session:
        """Convenience accessor returning current thread's HTTP session."""
        return self._get_session()

    def _is_psx_session_open(self, now_pkt: datetime) -> bool:
        wd = now_pkt.weekday()
        if wd >= 5:
            return False
        t = now_pkt.time()
        if wd == 4:
            return (
                datetime.strptime("09:15", "%H:%M").time() <= t <= datetime.strptime("12:00", "%H:%M").time()
                or datetime.strptime("14:30", "%H:%M").time() <= t <= datetime.strptime("16:30", "%H:%M").time()
            )
        return datetime.strptime("09:30", "%H:%M").time() <= t <= datetime.strptime("15:30", "%H:%M").time()

    def get_validation_report(self, symbol: str) -> Optional[OHLCVValidationReport]:
        with self._lock:
            return self._validation_reports.get(str(symbol).upper().strip())

    def get_quality_meta(self) -> DataQualityMeta:
        now_pkt = datetime.now(PKT)
        is_open = self._is_psx_session_open(now_pkt)
        with self._lock:
            underlying = max(self._underlying_dates) if self._underlying_dates else None
            obs_count = self._observed_ohlc_count
            proxy_count = self._proxy_volume_count
            notes = list(self._notes)
            errs = list(self._provider_errors)

        stale_warning = ""
        if underlying:
            try:
                last_dt = datetime.strptime(underlying, "%Y-%m-%d").date()
                bdays = max(0, len(pd.bdate_range(start=last_dt, end=now_pkt.date())) - 1)
                if bdays > self.config.max_stale_trading_days:
                    stale_warning = (
                        f"Underlying market data ends {underlying} ({bdays} trading days ago; "
                        f"exceeds threshold of {self.config.max_stale_trading_days})."
                    )
            except ValueError:
                pass

        if errs and not underlying and obs_count == 0 and proxy_count == 0:
            freshness = DataFreshness.DATA_UNAVAILABLE
        elif is_open:
            freshness = DataFreshness.DELAYED
        else:
            freshness = DataFreshness.END_OF_DAY

        notes.append(
            "Source: PSX Data Portal (dps.psx.com.pk/indices/KSE100, /screener) + PSXData Historical OHLCV API."
        )
        notes.append("Intraday 1H/4H candles are NOT available from this free EOD feed (never fabricated).")
        if proxy_count > 0:
            notes.append(
                f"{proxy_count} non-KSE100 quote(s) use 30-day average volume as a screening proxy "
                "(true session OHLCV is validated during historical loading)."
            )
        if stale_warning:
            notes.append(stale_warning)

        return DataQualityMeta(
            source_name="PSX Data Portal + PSXData OHLCV API",
            freshness=freshness,
            last_updated=self._last_fetch_time or now_pkt,
            is_live_market_open=is_open,
            has_intraday_ohlcv=False,
            corporate_action_adjusted=False,
            notes=notes,
            underlying_data_date=underlying,
            observed_ohlc_count=obs_count,
            proxy_volume_count=proxy_count,
            failed_symbols_count=len(errs),
            stale_warning=stale_warning,
        )

    def _cache_path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in key)
        return self.config.cache_dir / f"live_{safe}.json"

    def _effective_cache_ttl_min(self) -> float:
        """Keep EOD bars cached longer while the PSX market is closed."""
        if self._is_psx_session_open(datetime.now(PKT)):
            return float(self.config.cache_ttl_minutes)
        return float(max(self.config.cache_ttl_minutes, self.config.eod_closed_cache_ttl_minutes))

    def _read_cache(self, key: str, allow_stale: bool = False) -> Optional[Any]:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            age_min = (time.time() - path.stat().st_mtime) / 60.0
            if not allow_stale and age_min > self._effective_cache_ttl_min():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Cache read failed for %s: %s", key, exc)
            return None

    def _write_cache(self, key: str, payload: Any) -> None:
        path = self._cache_path(key)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            try:
                self.config.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(path)
            except Exception as exc:
                logger.debug("Cache write skipped for %s: %s", key, exc)

    @staticmethod
    def _parse_num(val: Any) -> float:
        if val is None:
            return 0.0
        if isinstance(val, (int, float)):
            return float(val) if pd.notna(val) else 0.0
        cleaned = str(val).replace(",", "").replace("%", "").strip()
        if not cleaned or cleaned in {"-", "--", "N/A", "null", "None"}:
            return 0.0
        mult = 1.0
        if cleaned.endswith("M"):
            mult = 1_000_000.0
            cleaned = cleaned[:-1]
        elif cleaned.endswith("B"):
            mult = 1_000_000_000.0
            cleaned = cleaned[:-1]
        elif cleaned.endswith("K"):
            mult = 1_000.0
            cleaned = cleaned[:-1]
        try:
            return float(cleaned) * mult
        except ValueError:
            return 0.0

    def _fetch_kse_constituents(self, index_code: str = "KSE100") -> dict[str, dict[str, Any]]:
        cache_key = f"idx_const_{index_code}"
        cached = self._read_cache(cache_key)
        if isinstance(cached, dict) and cached:
            return cached

        out: dict[str, dict[str, Any]] = {}
        try:
            url = f"{self.config.dps_base_url}/indices/{index_code}"
            resp = self._get_session().get(url, timeout=self.config.request_timeout_sec)
            if resp.status_code != 200:
                logger.warning("Index constituents %s returned HTTP %s", index_code, resp.status_code)
                return out
            soup = BeautifulSoup(resp.text, "lxml")
            table = soup.find("table")
            if table is None:
                return out
            for tr in table.find_all("tr"):
                cols = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(cols) < 9:
                    continue
                sym = cols[0].split()[0].upper().strip()
                if not sym:
                    continue
                out[sym] = {
                    "name": cols[1].strip(),
                    "ldcp": self._parse_num(cols[2]),
                    "current": self._parse_num(cols[3]),
                    "change": self._parse_num(cols[4]),
                    "change_pct": self._parse_num(cols[5]),
                    "volume": int(self._parse_num(cols[8])),
                }
            if out:
                self._write_cache(cache_key, out)
        except Exception as exc:
            logger.warning("Index constituents fetch error for %s: %s", index_code, exc)
        return out

    def _fetch_screener_json(self) -> list[dict[str, Any]]:
        cached = self._read_cache("psx_screener_all")
        if isinstance(cached, list) and cached:
            return cached

        url = f"{self.config.psxdata_api_url}/screener"
        resp = self._get_session().get(url, timeout=self.config.request_timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        if rows:
            self._write_cache("psx_screener_all", rows)
        return rows

    def _fetch_dps_screener_html(self) -> list[dict[str, Any]]:
        url = f"{self.config.dps_base_url}/screener"
        resp = self._get_session().get(url, timeout=self.config.request_timeout_sec)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        table = soup.find("table")
        if table is None:
            return []
        rows: list[dict[str, Any]] = []
        for tr in table.find_all("tr"):
            cols = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cols) < 11:
                continue
            rows.append(
                {
                    "symbol": cols[0].split()[0].upper().strip(),
                    "sector_name": cols[1],
                    "listed_in": cols[2],
                    "market_cap": self._parse_num(cols[3]),
                    "price": self._parse_num(cols[4]),
                    "change_pct": self._parse_num(cols[5]),
                    "change_1y_pct": self._parse_num(cols[6]),
                    "pe_ratio": self._parse_num(cols[7]) or None,
                    "dividend_yield": self._parse_num(cols[8]),
                    "volume_avg_30d": self._parse_num(cols[10]),
                    "traded_today": True,
                }
            )
        return rows

    def get_market_watch(self) -> list[StockQuote]:
        if self._quotes_mem_cache is not None:
            return list(self._quotes_mem_cache)

        kse100_map = self._fetch_kse_constituents("KSE100")

        screener_rows: list[dict[str, Any]] = []
        try:
            screener_rows = self._fetch_screener_json()
        except Exception as exc:
            logger.info("Primary screener JSON unavailable (%s); trying dps.psx.com.pk/screener HTML.", exc)
            try:
                screener_rows = self._fetch_dps_screener_html()
            except Exception as html_exc:
                stale = self._read_cache("psx_screener_all", allow_stale=True)
                if isinstance(stale, list) and stale:
                    with self._lock:
                        self._notes.append(
                            "Live screener temporarily unreachable; using cached snapshot (verify freshness)."
                        )
                    screener_rows = stale
                else:
                    raise RuntimeError(
                        f"DATA UNAVAILABLE: live PSX screener endpoints failed ({exc}; {html_exc})."
                    ) from html_exc

        if not screener_rows and not kse100_map:
            raise RuntimeError("DATA UNAVAILABLE: Could not retrieve PSX market quotes from live endpoints.")

        quotes: list[StockQuote] = []
        seen: set[str] = set()
        obs_cnt = 0
        proxy_vol_cnt = 0

        for row in screener_rows:
            sym = str(row.get("symbol", "")).upper().strip()
            if not sym or sym in seen:
                continue
            seen.add(sym)

            k_info = kse100_map.get(sym, {})
            has_live_k = bool(k_info)
            curr = float(k_info.get("current") or self._parse_num(row.get("price")))
            chg_pct = float(k_info.get("change_pct") if has_live_k else self._parse_num(row.get("change_pct")))
            ldcp = float(
                k_info.get("ldcp")
                or (
                    round(curr / (1.0 + chg_pct / 100.0), 2)
                    if curr > 0 and chg_pct > -99.0
                    else curr
                )
            )
            chg = float(k_info.get("change") or round(curr - ldcp, 2))
            if has_live_k:
                vol = int(k_info.get("volume", 0))
                is_proxy_vol = False
                obs_cnt += 1
            else:
                vol = int(self._parse_num(row.get("volume_avg_30d")))
                is_proxy_vol = True
                proxy_vol_cnt += 1

            raw_sec = str(row.get("sector_name") or "")
            raw_name = str(k_info.get("name", ""))
            listed_in = str(row.get("listed_in") or "").strip()
            badge = str(row.get("badge") or "").strip()
            traded_today = bool(row.get("traded_today", True))
            ex_flag = str(row.get("ex_flag") or "").strip()
            free_float = float(row["free_float"]) if row.get("free_float") not in (None, "", 0) else None
            inst_type = classify_instrument_type(sym, raw_sec, raw_name, listed_in)

            # Never fabricate intraday High/Low/Open ranges when screener only reports closing/last price.
            # Set open/high/low strictly equal to last/ldcp bounds AND flag ohlc_is_observed=False!
            quotes.append(
                StockQuote(
                    symbol=sym,
                    company_name=get_company_name(sym, raw_name),
                    sector=normalize_sector(raw_sec, sym),
                    ldcp=ldcp,
                    open_price=ldcp,
                    high_price=max(ldcp, curr),
                    low_price=min(ldcp, curr) if min(ldcp, curr) > 0 else curr,
                    current_price=curr,
                    change=chg,
                    change_pct=chg_pct,
                    volume=vol,
                    turnover_pkr=round(curr * vol, 2),
                    is_suspended=(not traded_today and vol == 0),
                    corporate_action_flag=ex_flag,
                    pe_ratio=float(row["pe_ratio"]) if row.get("pe_ratio") not in (None, "", 0) else None,
                    dividend_yield=float(row["dividend_yield"]) if row.get("dividend_yield") is not None else None,
                    market_cap_pkr=float(row["market_cap"]) if row.get("market_cap") else None,
                    change_1y_pct=float(row["change_1y_pct"]) if row.get("change_1y_pct") is not None else None,
                    instrument_type=inst_type.value,
                    listed_in=listed_in,
                    badge=badge,
                    volume_is_avg_30d_proxy=is_proxy_vol,
                    ohlc_is_observed=False,  # Screener snapshot does not supply session Open/High/Low
                    free_float=free_float,
                )
            )

        with self._lock:
            self._last_fetch_time = datetime.now(PKT)
            self._observed_ohlc_count = obs_cnt
            self._proxy_volume_count = proxy_vol_cnt
            self._quotes_mem_cache = list(quotes)
        return quotes

    def _fetch_psxdata_historical(self, symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
        sym = symbol.upper().strip()
        cache_key = f"hist_{sym}_{days}"
        cached = self._read_cache(cache_key)
        rows: Optional[list[dict[str, Any]]] = None
        if isinstance(cached, list) and cached:
            rows = cached
        elif self._circuit_open:
            stale = self._read_cache(cache_key, allow_stale=True)
            rows = stale if isinstance(stale, list) and stale else None
        else:
            if self.config.rate_limit_delay_sec > 0:
                time.sleep(self.config.rate_limit_delay_sec)
            end_dt = datetime.now(PKT).date()
            start_dt = end_dt - timedelta(days=int(days * 1.55))
            url = (
                f"{self.config.psxdata_api_url}/stocks/{sym}/historical"
                f"?start={start_dt.isoformat()}&end={end_dt.isoformat()}"
            )
            try:
                with self._http_sem:
                    resp = self._get_session().get(url, timeout=(4, self.config.request_timeout_sec))
                if resp.status_code != 200:
                    logger.warning("Historical OHLCV for %s returned HTTP %s", sym, resp.status_code)
                    with self._lock:
                        self._provider_errors.append(f"{sym}: HTTP {resp.status_code}")
                    stale = self._read_cache(cache_key, allow_stale=True)
                    rows = stale if isinstance(stale, list) and stale else None
                else:
                    payload = resp.json()
                    rows = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
                    if rows:
                        self._write_cache(cache_key, rows)
                    with self._lock:
                        self._consecutive_hist_failures = 0
            except Exception as exc:
                logger.warning("Historical OHLCV fetch error for %s: %s", sym, exc)
                with self._lock:
                    self._provider_errors.append(f"{sym}: {type(exc).__name__}")
                    self._consecutive_hist_failures += 1
                    if self._consecutive_hist_failures >= 4 and not self._circuit_open:
                        self._circuit_open = True
                        self._notes.append(
                            "Live historical API dropped multiple connections (TLS/timeout). "
                            "Switched to cached EOD bars where available to avoid hanging."
                        )
                stale = self._read_cache(cache_key, allow_stale=True)
                rows = stale if isinstance(stale, list) and stale else None

        if not rows:
            return None

        records = []
        anom_flags = []
        for item in rows:
            try:
                dt = pd.to_datetime(item["date"])
                records.append(
                    {
                        "Date": dt,
                        "Open": item["open"],
                        "High": item["high"],
                        "Low": item["low"],
                        "Close": item["close"],
                        "Volume": item.get("volume", 0),
                    }
                )
                anom_flags.append(bool(item.get("is_anomaly", False)))
            except Exception:
                continue

        if not records:
            return None

        raw_df = pd.DataFrame(records).set_index("Date")
        anom_series = pd.Series(anom_flags, index=raw_df.index)
        validated, report = validate_ohlcv_dataframe(
            raw_df, sym, self.config, reference_date=datetime.now(PKT), anomaly_flags=anom_series
        )
        with self._lock:
            self._validation_reports[sym] = report
            if report.last_date:
                self._underlying_dates.append(report.last_date)
        if validated is None or validated.empty:
            logger.warning("OHLCV validation rejected %s: %s", sym, "; ".join(report.issues))
            return None
        return validated.tail(days).copy()

    def get_historical_ohlcv(self, symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
        return self._fetch_psxdata_historical(symbol, days=days)

    def get_intraday_ohlcv(self, symbol: str, interval: str = "1h") -> Optional[pd.DataFrame]:
        # Official PSX DPS intraday JSON endpoints require browser reCAPTCHA verification.
        # Per data-integrity rules, return None cleanly instead of inventing intraday bars.
        return None

    def get_index_history(self, index_symbol: str = "KSE100", days: int = 365) -> Optional[pd.DataFrame]:
        idx = index_symbol.upper().strip()
        df = self._fetch_psxdata_historical(idx, days=days)
        if df is not None and not df.empty:
            return df
        return None
