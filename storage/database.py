"""Thread-safe SQLite database for scan history, signal tracking, and portfolio positions."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from config import DEFAULT_CONFIG, ScannerConfig
from engines.risk_manager import estimate_psx_trade_costs

PKT = ZoneInfo("Asia/Karachi")


class ScannerDatabase:
    """Manages SQLite persistence for scans, historical signals, and tracked portfolio trades."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.Error:
            pass
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scan_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_time TEXT NOT NULL,
                    data_source TEXT NOT NULL,
                    freshness TEXT NOT NULL,
                    market_regime TEXT NOT NULL,
                    kse100_close REAL NOT NULL,
                    total_scanned INTEGER NOT NULL,
                    qualified_buys INTEGER NOT NULL,
                    underlying_data_date TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS scan_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_run_id INTEGER NOT NULL,
                    scan_time TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    grade TEXT NOT NULL,
                    total_score REAL NOT NULL,
                    current_price REAL NOT NULL,
                    entry_low REAL NOT NULL,
                    entry_high REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_1 REAL NOT NULL,
                    target_2 REAL NOT NULL,
                    rvol REAL NOT NULL,
                    rsi_14 REAL NOT NULL,
                    risk_reward REAL NOT NULL,
                    FOREIGN KEY (scan_run_id) REFERENCES scan_runs(id)
                );

                CREATE TABLE IF NOT EXISTS watchlist_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    sector TEXT DEFAULT 'Other',
                    direction TEXT NOT NULL,
                    grade TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    added_date TEXT NOT NULL,
                    added_time TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_1 REAL NOT NULL,
                    shares INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    exit_price REAL,
                    entry_fees_pkr REAL DEFAULT 0.0,
                    exit_fees_pkr REAL DEFAULT 0.0,
                    realized_pnl_pkr REAL DEFAULT 0.0,
                    notes TEXT DEFAULT ''
                );
                """
            )
            # Safe idempotent migration for pre-existing V1/V2 databases
            sr_cols = {r["name"] for r in conn.execute("PRAGMA table_info(scan_runs)").fetchall()}
            if "underlying_data_date" not in sr_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN underlying_data_date TEXT DEFAULT ''")

            wt_cols = {r["name"] for r in conn.execute("PRAGMA table_info(watchlist_trades)").fetchall()}
            for col_name, col_def in (
                ("sector", "TEXT DEFAULT 'Other'"),
                ("entry_fees_pkr", "REAL DEFAULT 0.0"),
                ("exit_fees_pkr", "REAL DEFAULT 0.0"),
            ):
                if col_name not in wt_cols:
                    conn.execute(f"ALTER TABLE watchlist_trades ADD COLUMN {col_name} {col_def}")

    def save_scan(self, scan_output: Any) -> int:
        now_iso = scan_output.quality_meta.last_updated.strftime("%Y-%m-%d %H:%M:%S")
        underlying = str(getattr(scan_output.quality_meta, "underlying_data_date", "") or "")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_runs (
                    scan_time, data_source, freshness, market_regime,
                    kse100_close, total_scanned, qualified_buys, underlying_data_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    scan_output.quality_meta.source_name,
                    scan_output.quality_meta.freshness.value,
                    scan_output.market.regime,
                    scan_output.market.kse100_close,
                    len(scan_output.all_analyses),
                    len(scan_output.buy_watchlist),
                    underlying,
                ),
            )
            run_id = int(cur.lastrowid)
            rows = [
                (
                    run_id,
                    now_iso,
                    a.symbol,
                    a.company_name,
                    a.sector,
                    a.signal.value,
                    a.grade.value,
                    a.total_score,
                    a.current_price,
                    a.entry_low,
                    a.entry_high,
                    a.stop_loss,
                    a.target_1,
                    a.target_2,
                    a.rvol,
                    a.rsi_14,
                    a.risk_reward_ratio,
                )
                for a in scan_output.all_analyses
            ]
            conn.executemany(
                """
                INSERT INTO scan_signals (
                    scan_run_id, scan_time, symbol, company_name, sector, signal,
                    grade, total_score, current_price, entry_low, entry_high,
                    stop_loss, target_1, target_2, rvol, rsi_14, risk_reward
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return run_id

    def get_scan_runs(self, limit: int = 25) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM scan_runs ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def get_historical_signal_performance(
        self, latest_prices: dict[str, float], limit: int = 100
    ) -> pd.DataFrame:
        """Compare historical BUY signals to latest prices without fabricating missing prices."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT scan_time, symbol, sector, signal, grade, total_score,
                       current_price AS signal_price, target_1, stop_loss, rvol, rsi_14
                FROM scan_signals
                WHERE signal IN ('STRONG BUY SETUP', 'BUY ON CONFIRMATION', 'SUPPORT REVERSAL', 'SUPPORT REVERSAL SETUP')
                ORDER BY id DESC LIMIT ?
                """,
                conn,
                params=(limit,),
            )
        if df.empty:
            return df
        df["latest_price"] = df["symbol"].map(latest_prices)
        df["return_since_signal_pct"] = (
            ((df["latest_price"] - df["signal_price"]) / df["signal_price"].where(df["signal_price"] > 0)) * 100.0
        ).round(2)
        return df

    def add_watchlist_trade(
        self,
        symbol: str,
        company_name: str,
        direction: str,
        grade: str,
        signal: str,
        entry_price: float,
        stop_loss: float,
        target_1: float,
        shares: int,
        notes: str = "",
        sector: str = "Other",
        config: Optional[ScannerConfig] = None,
    ) -> int:
        if shares <= 0:
            raise ValueError("Cannot record a position with <= 0 shares (risk budget or exposure cap exceeded).")
        cfg = config or DEFAULT_CONFIG
        entry_fee = estimate_psx_trade_costs(int(shares), float(entry_price), cfg)
        now = datetime.now(PKT)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM watchlist_trades WHERE symbol = ? AND status = 'OPEN'",
                (symbol,),
            ).fetchone()
            if existing:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO watchlist_trades (
                    symbol, company_name, sector, direction, grade, signal,
                    added_date, added_time, entry_price, stop_loss, target_1,
                    shares, status, entry_fees_pkr, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                """,
                (
                    symbol,
                    company_name,
                    sector or "Other",
                    direction,
                    grade,
                    signal,
                    now.strftime("%d %b %Y"),
                    now.strftime("%I:%M %p"),
                    round(float(entry_price), 2),
                    round(float(stop_loss), 2),
                    round(float(target_1), 2),
                    int(shares),
                    entry_fee,
                    notes,
                ),
            )
            return int(cur.lastrowid)

    def remove_open_watchlist_trade(self, symbol: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM watchlist_trades WHERE symbol = ? AND status = 'OPEN'",
                (symbol,),
            )

    def close_watchlist_trade(
        self, trade_id: int, exit_price: float, config: Optional[ScannerConfig] = None
    ) -> None:
        cfg = config or DEFAULT_CONFIG
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM watchlist_trades WHERE id = ?", (trade_id,)).fetchone()
            if not row:
                return
            entry = float(row["entry_price"])
            shares = int(row["shares"])
            mult = 1.0 if row["direction"] == "LONG" else -1.0
            entry_fee = float(row["entry_fees_pkr"] or 0.0) or estimate_psx_trade_costs(shares, entry, cfg)
            exit_fee = estimate_psx_trade_costs(shares, float(exit_price), cfg)
            gross_pnl = (float(exit_price) - entry) * shares * mult
            net_pnl = round(gross_pnl - entry_fee - exit_fee, 2)
            conn.execute(
                """
                UPDATE watchlist_trades
                SET status = 'CLOSED', exit_price = ?, entry_fees_pkr = ?, exit_fees_pkr = ?, realized_pnl_pkr = ?
                WHERE id = ?
                """,
                (round(float(exit_price), 2), entry_fee, exit_fee, net_pnl, trade_id),
            )

    def get_watchlist_trades(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM watchlist_trades ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_open_symbols(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT symbol FROM watchlist_trades WHERE status = 'OPEN'").fetchall()
            return {r["symbol"] for r in rows}

    def get_open_exposure_summary(self) -> tuple[float, dict[str, float]]:
        """Return (total_deployed_pkr, sector_exposure_map) for all OPEN trades."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT sector, entry_price, shares FROM watchlist_trades WHERE status = 'OPEN'"
            ).fetchall()
        total = 0.0
        by_sector: dict[str, float] = {}
        for r in rows:
            val = float(r["entry_price"]) * int(r["shares"])
            sec = str(r["sector"] or "Other")
            total += val
            by_sector[sec] = by_sector.get(sec, 0.0) + val
        return round(total, 2), by_sector
