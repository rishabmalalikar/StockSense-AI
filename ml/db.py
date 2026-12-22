"""PostgreSQL access for source, cleaned, and quality-report market data."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd
import psycopg
from dotenv import load_dotenv

from ml.config import PROJECT_ROOT, load_universe
from ml.data.ingest import _normalise_symbol_frame, yahoo_ticker

SCHEMA_DIR = PROJECT_ROOT / "db" / "migrations"
SCHEMA_FILE = SCHEMA_DIR / "001_market_data.sql"
CLEAN_PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "price_was_filled"]
QUALITY_COLUMNS = [
    "status", "rows", "history_days", "duplicate_dates", "missing_trading_days", "missing_pct",
    "nan_open", "nan_high", "nan_low", "nan_close", "nan_volume", "nonpositive_price_rows",
    "high_below_low_rows", "moves_over_40pct", "max_zero_volume_streak", "long_horizon_eligible",
    "dropped_for_missing_data", "excluded_from_clean", "reason",
]


def get_database_url() -> str:
    """Load DATABASE_URL from the environment or the project .env file."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is missing. Copy .env.example to .env, then set the PostgreSQL connection values."
        )
    return url


def connect_database() -> psycopg.Connection:
    """Open a PostgreSQL connection using the configured database URL."""
    return psycopg.connect(get_database_url())


def initialize_database() -> None:
    """Apply the checked-in SQL schema migration if its tables are absent."""
    migrations = sorted(SCHEMA_DIR.glob("*.sql"))
    if not migrations:
        raise FileNotFoundError(f"no SQL migrations found in {SCHEMA_DIR}")
    with connect_database() as connection:
        with connection.cursor() as cursor:
            for migration in migrations:
                schema = migration.read_text(encoding="utf-8-sig")
                for statement in schema.split(";"):
                    if statement.strip():
                        cursor.execute(statement)


def _python_value(value: Any) -> Any:
    """Convert pandas/numpy scalar values to plain Python DB-API values."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    return value


def _price_values(frame: pd.DataFrame, symbol: str, run_id: int) -> list[tuple[Any, ...]]:
    """Convert a ticker frame to database rows without changing source values."""
    normalised = _normalise_symbol_frame(frame)
    rows: list[tuple[Any, ...]] = []
    for trade_date, values in normalised.iterrows():
        volume = _python_value(values["Volume"])
        rows.append((
            symbol,
            trade_date.date(),
            _python_value(values["Open"]),
            _python_value(values["High"]),
            _python_value(values["Low"]),
            _python_value(values["Close"]),
            int(volume) if volume is not None else None,
            run_id,
        ))
    return rows


def _write_instruments(cursor: psycopg.Cursor, symbols: Iterable[str]) -> None:
    """Insert/update company metadata, including the benchmark instrument."""
    universe = load_universe().set_index("symbol")
    rows = []
    for symbol in sorted(set(symbols)):
        if symbol in universe.index:
            record = universe.loc[symbol]
            company_name = str(record["company_name"])
            sector = str(record["sector"])
            instrument_type = "STOCK"
        elif symbol.startswith("^"):
            company_name = "NIFTY 50 Index"
            sector = "Benchmark"
            instrument_type = "INDEX"
        else:
            company_name = symbol
            sector = "Unclassified"
            instrument_type = "STOCK"
        rows.append((symbol, company_name, sector, yahoo_ticker(symbol), instrument_type))
    cursor.executemany(
        """INSERT INTO instruments (symbol, company_name, sector, provider_ticker, instrument_type)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (symbol) DO UPDATE SET company_name = EXCLUDED.company_name,
             sector = EXCLUDED.sector, provider_ticker = EXCLUDED.provider_ticker,
             instrument_type = EXCLUDED.instrument_type""",
        rows,
    )


def _chunks(rows: list[tuple[Any, ...]], size: int = 5000) -> Iterable[list[tuple[Any, ...]]]:
    """Yield manageable batches for database inserts."""
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def persist_market_data(
    source_frames: Mapping[str, pd.DataFrame],
    quality_report: pd.DataFrame,
    clean_prices: pd.DataFrame,
) -> int:
    """Upsert one full validation run into PostgreSQL and return its run ID.

    Source prices are retained separately from clean prices. The cleaned table
    includes only symbols that passed the whole-symbol missing-data rule.
    """
    initialize_database()
    symbols = set(source_frames)
    if not symbols:
        raise ValueError("source_frames is empty; nothing to store")
    with connect_database() as connection:
        with connection.cursor() as cursor:
            _write_instruments(cursor, symbols)
            cursor.execute(
                "INSERT INTO ingestion_runs (source_name, status, symbols_requested) "
                "VALUES (%s, 'RUNNING', %s) RETURNING run_id",
                ("Yahoo Finance adjusted daily prices", len(symbols)),
            )
            run_id = int(cursor.fetchone()[0])

            # The clean table is a current validated snapshot; remove stale rows
            # (including symbols dropped for missing data) before loading it.
            cursor.execute("DELETE FROM clean_prices")
            source_rows: list[tuple[Any, ...]] = []
            for symbol, frame in source_frames.items():
                source_rows.extend(_price_values(frame, symbol, run_id))
            source_sql = """INSERT INTO source_prices
                (symbol, trade_date, open, high, low, close, volume, ingestion_run_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (symbol, trade_date) DO UPDATE SET
                  open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                  close = EXCLUDED.close, volume = EXCLUDED.volume,
                  ingestion_run_id = EXCLUDED.ingestion_run_id"""
            for chunk in _chunks(source_rows):
                cursor.executemany(source_sql, chunk)

            clean_frame = clean_prices.copy()
            if "price_was_filled" not in clean_frame.columns:
                clean_frame["price_was_filled"] = False
            clean_rows = [
                (
                    str(row.symbol),
                    pd.Timestamp(row.date).date(),
                    _python_value(row.open), _python_value(row.high), _python_value(row.low),
                    _python_value(row.close),
                    int(_python_value(row.volume)) if _python_value(row.volume) is not None else None,
                    bool(_python_value(row.price_was_filled)),
                    run_id,
                )
                for row in clean_frame[CLEAN_PRICE_COLUMNS].itertuples(index=False)
            ]
            clean_sql = """INSERT INTO clean_prices
                (symbol, trade_date, open, high, low, close, volume, price_was_filled, ingestion_run_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (symbol, trade_date) DO UPDATE SET
                  open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                  close = EXCLUDED.close, volume = EXCLUDED.volume,
                  price_was_filled = EXCLUDED.price_was_filled,
                  ingestion_run_id = EXCLUDED.ingestion_run_id"""
            for chunk in _chunks(clean_rows):
                cursor.executemany(clean_sql, chunk)

            quality_rows = []
            for row in quality_report.to_dict(orient="records"):
                quality_rows.append((
                    run_id,
                    str(row["symbol"]),
                    *(_python_value(row[column]) for column in QUALITY_COLUMNS),
                ))
            quality_sql = """INSERT INTO quality_report
                (run_id, symbol, status, rows, history_days, duplicate_dates, missing_trading_days,
                 missing_pct, nan_open, nan_high, nan_low, nan_close, nan_volume,
                 nonpositive_price_rows, high_below_low_rows, moves_over_40pct,
                 max_zero_volume_streak, long_horizon_eligible, dropped_for_missing_data, excluded_from_clean, reason)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"""
            for chunk in _chunks(quality_rows):
                cursor.executemany(quality_sql, chunk)

            cursor.execute(
                "UPDATE ingestion_runs SET status = 'COMPLETED', finished_at = NOW(), "
                "source_rows_written = %s, clean_rows_written = %s WHERE run_id = %s",
                (len(source_rows), len(clean_rows), run_id),
            )
        return run_id


def read_clean_prices(
    symbols: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Read clean prices into a DataFrame for EDA and model code."""
    clauses: list[str] = []
    params: list[Any] = []
    if symbols:
        clauses.append("symbol = ANY(%s)")
        params.append(symbols)
    if start_date:
        clauses.append("trade_date >= %s")
        params.append(start_date)
    if end_date:
        clauses.append("trade_date <= %s")
        params.append(end_date)
    query = "SELECT trade_date AS date, symbol, open, high, low, close, volume, price_was_filled FROM clean_prices"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY symbol, trade_date"
    with connect_database() as connection:
        rows = connection.execute(query, params).fetchall()
    return pd.DataFrame(rows, columns=CLEAN_PRICE_COLUMNS)


def table_counts() -> dict[str, int]:
    """Return row counts for the market-data tables as a quick DB check."""
    with connect_database() as connection:
        return {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("instruments", "source_prices", "clean_prices", "quality_report")
        }





def persist_membership_history(history: pd.DataFrame, index_name: str = "NIFTY 50") -> int:
    """Replace one index's membership intervals and return the stored row count."""
    required = {"symbol", "valid_from", "valid_to", "source", "source_url", "notes"}
    if not required.issubset(history.columns):
        raise ValueError(f"membership history must include: {sorted(required)}")
    records = [
        (index_name, str(row.symbol), _python_value(row.valid_from), _python_value(row.valid_to),
         str(row.source), str(row.source_url), str(row.notes))
        for row in history.itertuples(index=False)
    ]
    with connect_database() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM index_membership_history WHERE index_name = %s", (index_name,))
            cursor.executemany(
                """INSERT INTO index_membership_history
                   (index_name, symbol, valid_from, valid_to, source, source_url, notes)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                records,
            )
    return len(records)


def membership_table_count(index_name: str = "NIFTY 50") -> int:
    """Count stored membership intervals for one index."""
    with connect_database() as connection:
        return int(connection.execute(
            "SELECT COUNT(*) FROM index_membership_history WHERE index_name = %s", (index_name,)
        ).fetchone()[0])


def persist_historical_member_prices(prices: pd.DataFrame, quality_report: pd.DataFrame) -> int:
    """Replace PIT price rows and quality outcomes for the supplied symbols."""
    quality_columns = [
        "symbol", "status", "rows", "history_days", "missing_trading_days", "missing_pct",
        "moves_over_40pct", "excluded_from_clean", "reason",
    ]
    missing = set(quality_columns) - set(quality_report.columns)
    if missing:
        raise ValueError(f"quality report is missing columns: {sorted(missing)}")
    symbols = sorted(quality_report["symbol"].astype(str).unique().tolist())
    if not symbols:
        return 0
    price_columns = ["date", "symbol", "open", "high", "low", "close", "volume", "price_was_filled"]
    if not set(price_columns).issubset(prices.columns):
        raise ValueError(f"prices must include columns: {price_columns}")
    price_rows = []
    selected = prices.loc[prices["symbol"].isin(symbols), price_columns]
    for row in selected.itertuples(index=False):
        volume = _python_value(row.volume)
        price_rows.append((
            str(row.symbol), pd.Timestamp(row.date).date(), _python_value(row.open),
            _python_value(row.high), _python_value(row.low), _python_value(row.close),
            int(volume) if volume is not None else None,
            bool(_python_value(row.price_was_filled)),
        ))
    quality_rows = [
        (
            str(row.symbol), str(row.status), int(row.rows), int(row.history_days),
            int(row.missing_trading_days), float(row.missing_pct), int(row.moves_over_40pct),
            bool(row.excluded_from_clean), str(row.reason),
        )
        for row in quality_report[quality_columns].itertuples(index=False)
    ]
    with connect_database() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM pit_member_prices WHERE symbol = ANY(%s)", (symbols,))
            cursor.execute("DELETE FROM pit_member_price_quality WHERE symbol = ANY(%s)", (symbols,))
            if price_rows:
                cursor.executemany(
                    """INSERT INTO pit_member_prices
                       (symbol, trade_date, open, high, low, close, volume, price_was_filled)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    price_rows,
                )
            cursor.executemany(
                """INSERT INTO pit_member_price_quality
                   (symbol, status, rows, history_days, missing_trading_days, missing_pct,
                    moves_over_40pct, excluded_from_clean, reason)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                quality_rows,
            )
    return len(price_rows)


def read_historical_member_prices(
    symbols: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Read separately stored point-in-time historical constituent prices."""
    clauses: list[str] = []
    params: list[Any] = []
    if symbols:
        clauses.append("symbol = ANY(%s)")
        params.append(symbols)
    if start_date:
        clauses.append("trade_date >= %s")
        params.append(start_date)
    if end_date:
        clauses.append("trade_date <= %s")
        params.append(end_date)
    query = "SELECT trade_date AS date, symbol, open, high, low, close, volume, price_was_filled FROM pit_member_prices"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY symbol, trade_date"
    with connect_database() as connection:
        rows = connection.execute(query, params).fetchall()
    return pd.DataFrame(rows, columns=CLEAN_PRICE_COLUMNS)


def historical_price_quality() -> pd.DataFrame:
    """Read the latest validation outcome for each historical member symbol."""
    query = """SELECT symbol, status, rows, history_days, missing_trading_days, missing_pct,
                      moves_over_40pct, excluded_from_clean, reason
               FROM pit_member_price_quality ORDER BY symbol"""
    with connect_database() as connection:
        rows = connection.execute(query).fetchall()
    columns = ["symbol", "status", "rows", "history_days", "missing_trading_days", "missing_pct",
               "moves_over_40pct", "excluded_from_clean", "reason"]
    return pd.DataFrame(rows, columns=columns)


def read_membership_history(index_name: str = "NIFTY 50") -> pd.DataFrame:
    """Read a stored index's membership intervals with provenance."""
    query = """SELECT symbol, valid_from, valid_to, source, source_url, notes
               FROM index_membership_history WHERE index_name = %s
               ORDER BY symbol, valid_from"""
    with connect_database() as connection:
        rows = connection.execute(query, (index_name,)).fetchall()
    return pd.DataFrame(rows, columns=["symbol", "valid_from", "valid_to", "source", "source_url", "notes"])


def read_point_in_time_prices(
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Combine current clean prices with separately stored PIT holder-value series."""
    current = read_clean_prices(start_date=start_date, end_date=end_date)
    historical = read_historical_member_prices(start_date=start_date, end_date=end_date)
    combined = pd.concat([current, historical], ignore_index=True)
    duplicates = combined.duplicated(["symbol", "date"], keep=False)
    if duplicates.any():
        keys = combined.loc[duplicates, ["symbol", "date"]].drop_duplicates().head(5)
        raise ValueError(f"duplicate current/PIT price keys: {keys.to_dict(orient='records')}")
    return combined.sort_values(["symbol", "date"]).reset_index(drop=True)
