"""Validate and store historical NIFTY 50 constituent price files."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ml.config import PROJECT_ROOT, load_settings, load_universe
from ml.data.ingest import _normalise_symbol_frame, load_raw_prices
from ml.data.validate import validate_prices
from ml.db import initialize_database, persist_historical_member_prices
from ml.membership import load_membership_history, load_symbol_aliases

RAW_HISTORY_DIR = PROJECT_ROOT / "data" / "raw_historical"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
NSE_ADJUSTED_DIR = PROJECT_ROOT / "data" / "raw_historical_nse"


def _no_history_row(symbol: str, rows: int, reason: str) -> dict[str, object]:
    return {
        "symbol": symbol,
        "status": "fail",
        "rows": rows,
        "history_days": 0,
        "duplicate_dates": 0,
        "missing_trading_days": 0,
        "missing_pct": 1.0,
        "nan_open": rows,
        "nan_high": rows,
        "nan_low": rows,
        "nan_close": rows,
        "nan_volume": rows,
        "nonpositive_price_rows": 0,
        "high_below_low_rows": 0,
        "moves_over_40pct": 0,
        "max_zero_volume_streak": 0,
        "long_horizon_eligible": False,
        "dropped_for_missing_data": True,
        "excluded_from_clean": True,
        "reason": reason,
    }


def main() -> None:
    history = load_membership_history()
    historical_symbols = set(history["symbol"].unique()) - set(load_universe()["symbol"])
    project_start = pd.Timestamp(load_settings().start_date).date()
    cached = load_raw_prices(RAW_HISTORY_DIR)
    nse_hdfc_path = NSE_ADJUSTED_DIR / "HDFC.NS.parquet"
    if nse_hdfc_path.is_file():
        cached["HDFC"] = pd.read_parquet(nse_hdfc_path)
    if "^NSEI" not in cached:
        raise FileNotFoundError(f"benchmark cache ^NSEI is missing from {RAW_HISTORY_DIR}")
    aliases = load_symbol_aliases()
    provider_aliases = set(aliases["provider_symbol"].astype(str))
    for alias in aliases.itertuples(index=False):
        if alias.provider_symbol in cached:
            cached[alias.canonical_symbol] = cached[alias.provider_symbol]
    cache_symbols = set(cached) - {"^NSEI"} - provider_aliases
    unexpected = cache_symbols - historical_symbols
    if unexpected:
        raise ValueError(f"historical cache contains symbols outside former-member set: {sorted(unexpected)}")

    benchmark = _normalise_symbol_frame(cached["^NSEI"])
    benchmark_dates = benchmark.index.date
    project_end = max(benchmark_dates)
    in_scope_symbols = {
        symbol for symbol in historical_symbols
        if any(
            row.valid_from <= project_end and (pd.isna(row.valid_to) or row.valid_to > project_start)
            for row in history.loc[history["symbol"].eq(symbol)].itertuples(index=False)
        )
    }
    unavailable = sorted(in_scope_symbols - cache_symbols)
    no_history: list[str] = []
    outside_scope: list[str] = sorted(historical_symbols - in_scope_symbols)
    usable_frames = {"^NSEI": cached["^NSEI"]}
    active_intervals: dict[str, list[tuple[date, date | None]]] = {}
    for symbol in sorted(cache_symbols & in_scope_symbols):
        normalized = _normalise_symbol_frame(cached[symbol])
        membership_rows = history.loc[history["symbol"].eq(symbol)]
        active_intervals[symbol] = [
            (row.valid_from, None if pd.isna(row.valid_to) else row.valid_to)
            for row in membership_rows.itertuples(index=False)
        ]
        first_active = min(start for start, _ in active_intervals[symbol])
        normalized = normalized.loc[normalized.index.date >= max(first_active, project_start)]
        if normalized["Close"].notna().sum() == 0:
            no_history.append(symbol)
        else:
            usable_frames[symbol] = normalized

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report, clean_prices = validate_prices(
        raw_frames=usable_frames,
        quality_report_path=PROCESSED_DIR / "pit_member_quality.csv",
        prices_path=PROCESSED_DIR / "pit_member_prices.parquet",
        active_membership_intervals=active_intervals,
    )
    historical_report = report.loc[report["symbol"].isin(in_scope_symbols)].copy()
    missing_rows = [
        _no_history_row(symbol, len(cached[symbol]), "cached file contains no usable close prices")
        for symbol in no_history
    ]
    missing_rows += [
        _no_history_row(symbol, 0, "no historical price file is available during the project period")
        for symbol in unavailable
    ]
    missing_rows += [
        {
            **_no_history_row(symbol, 0, "membership ended before the configured 2016 data start"),
            "status": "warn",
            "excluded_from_clean": True,
        }
        for symbol in outside_scope
    ]
    if missing_rows:
        historical_report = pd.concat([historical_report, pd.DataFrame(missing_rows)], ignore_index=True)
    historical_prices = clean_prices.loc[clean_prices["symbol"].isin(in_scope_symbols)].copy()

    initialize_database()
    written = persist_historical_member_prices(historical_prices, historical_report)
    accepted_symbols = set(historical_prices["symbol"].unique())
    held_out = historical_report.loc[historical_report["excluded_from_clean"], "symbol"].tolist()
    print(f"Former-member symbols in interval archive: {len(historical_symbols)}")
    print(f"Symbols active during configured data period: {len(in_scope_symbols)}")
    print(f"Former symbols already exited before the configured data period: {len(outside_scope)}")
    print(f"Symbols with validated clean historical prices: {len(accepted_symbols)}")
    print(f"Price rows stored in pit_member_prices: {written:,}")
    print(f"Symbols held out by quality checks: {', '.join(sorted(held_out)) if held_out else 'none'}")
    print(f"Symbols without usable provider closes in active periods: {', '.join(sorted(set(no_history + unavailable))) if no_history or unavailable else 'none'}")
    print("Rows are isolated from clean_prices and the existing Stage 6 model input.")


if __name__ == "__main__":
    main()
