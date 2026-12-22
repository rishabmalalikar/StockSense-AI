"""Validate OHLCV data against the benchmark calendar and save clean prices."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Mapping

import pandas as pd

from ml.config import PROJECT_ROOT, load_settings
from ml.data.ingest import PRICE_COLUMNS, RAW_DATA_DIR, _normalise_symbol_frame, load_raw_prices

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
APPROVED_MOVES_PATH = PROJECT_ROOT / "config" / "approved_large_moves.csv"
PRICE_FIELDS = ["Open", "High", "Low", "Close"]
OUTPUT_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "price_was_filled"]


def _max_true_streak(values: pd.Series) -> int:
    """Return the longest consecutive run of True values."""
    if values.empty or not values.any():
        return 0
    groups = values.ne(values.shift()).cumsum()
    return int(values.groupby(groups).sum().max())


def _fill_short_gaps(frame: pd.DataFrame, calendar: pd.DatetimeIndex, max_gap: int = 3) -> pd.DataFrame:
    """Fill OHLC prices only when an entire missing run is at most max_gap."""
    aligned = frame.reindex(calendar).copy()
    aligned["price_was_filled"] = False
    missing = aligned["Close"].isna()
    if not missing.any():
        return aligned
    groups = missing.ne(missing.shift(fill_value=False)).cumsum()
    for _, positions in missing.groupby(groups).groups.items():
        gap_positions = list(positions)
        if not gap_positions or not missing.loc[gap_positions[0]] or len(gap_positions) > max_gap:
            continue
        first_position = calendar.get_loc(gap_positions[0])
        if first_position == 0:
            continue
        previous = aligned.iloc[first_position - 1][PRICE_FIELDS]
        for position in gap_positions:
            aligned.loc[position, PRICE_FIELDS] = previous
            aligned.loc[position, "price_was_filled"] = True
    # Volume remains missing: inventing volume would make liquidity features misleading.
    return aligned


def validate_prices(
    raw_frames: Mapping[str, pd.DataFrame] | None = None,
    benchmark_symbol: str | None = None,
    quality_report_path: Path | None = None,
    prices_path: Path | None = None,
    approved_large_moves: Mapping[str, set[date]] | None = None,
    active_membership_intervals: Mapping[str, list[tuple[date, date | None]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (quality report, clean long prices) and write both deliverables.

    Gaps are measured against benchmark trading dates between a symbol's first
    and last observation, so a recent listing is not marked missing before it
    existed. A missing run is forward-filled only if the whole run is <= 3 days.
    Symbols with >5% missing trading dates are excluded from the clean dataset.
    """
    settings = load_settings()
    benchmark_symbol = benchmark_symbol or settings.benchmark
    raw_frames = load_raw_prices() if raw_frames is None else raw_frames
    quality_report_path = quality_report_path or PROCESSED_DIR / "quality_report.csv"
    prices_path = prices_path or PROCESSED_DIR / "prices.parquet"
    logger = logging.getLogger(__name__)
    if approved_large_moves is None:
        approved_large_moves = {}
        if APPROVED_MOVES_PATH.exists():
            approved = pd.read_csv(APPROVED_MOVES_PATH)
            if not approved.empty:
                approved["date"] = pd.to_datetime(approved["date"], errors="raise").dt.date
                approved_large_moves = {
                    str(symbol): set(group["date"])
                    for symbol, group in approved.groupby("canonical_symbol")
                }
    if benchmark_symbol not in raw_frames:
        raise ValueError(f"benchmark data is required: {benchmark_symbol}")

    normalised: dict[str, pd.DataFrame] = {}
    duplicate_counts: dict[str, int] = {}
    for symbol, raw in raw_frames.items():
        frame = raw.copy()
        if "Date" in frame.columns:
            frame = frame.set_index("Date")
        frame = _normalise_symbol_frame(frame)
        duplicate_counts[symbol] = int(frame.index.duplicated().sum())
        frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
        normalised[symbol] = frame

    benchmark = normalised[benchmark_symbol]
    benchmark_calendar = pd.DatetimeIndex(benchmark.index.unique()).sort_values()
    if benchmark_calendar.empty:
        raise ValueError("benchmark has no valid dates")

    reports: list[dict[str, object]] = []
    clean_frames: list[pd.DataFrame] = []
    for symbol, frame in normalised.items():
        initial_nan_counts = frame[PRICE_COLUMNS].isna().sum()
        invalid_price_count = int((frame[PRICE_FIELDS] <= 0).any(axis=1).sum())
        invalid_ohlc_count = int((frame["High"] < frame["Low"]).sum())
        daily_moves = frame["Close"].pct_change().abs()
        large_move_dates = set(daily_moves.index[daily_moves > 0.40].date)
        if active_membership_intervals and symbol in active_membership_intervals:
            intervals = active_membership_intervals[symbol]
            large_move_dates = {
                move_date for move_date in large_move_dates
                if any(start <= move_date and (end is None or move_date < end) for start, end in intervals)
            }
        large_move_count = len(large_move_dates)
        unreviewed_large_moves = large_move_dates - approved_large_moves.get(symbol, set())
        zero_volume_streak = _max_true_streak(frame["Volume"].fillna(False).eq(0))

        if frame.empty:
            expected_dates = pd.DatetimeIndex([])
        else:
            expected_dates = benchmark_calendar[
                (benchmark_calendar >= frame.index.min()) & (benchmark_calendar <= frame.index.max())
            ]
        missing_dates = expected_dates.difference(frame.index)
        expected_count = len(expected_dates)
        missing_pct = len(missing_dates) / expected_count if expected_count else 1.0
        missing_count = len(missing_dates)
        full_calendar = expected_dates
        aligned = _fill_short_gaps(frame, full_calendar, max_gap=3) if expected_count else frame
        history_days = int(frame["Close"].notna().sum())
        long_eligible = history_days >= 3 * 252
        dropped = bool(symbol != benchmark_symbol and missing_pct > 0.05)
        excluded_quality = bool(invalid_price_count or invalid_ohlc_count or unreviewed_large_moves)

        reasons: list[str] = []
        if dropped:
            reasons.append("more than 5% missing benchmark trading days")
        if invalid_price_count:
            reasons.append("zero or negative prices")
        if invalid_ohlc_count:
            reasons.append("high below low")
        if unreviewed_large_moves:
            dates_text = ", ".join(str(value) for value in sorted(unreviewed_large_moves))
            reasons.append(f"unreviewed single-day move above 40% on {dates_text}")
        elif large_move_count:
            reasons.append("large one-day moves verified against official NSE closes; retained")
        if zero_volume_streak >= 5:
            reasons.append("zero-volume streak of at least 5 days")
        if not long_eligible:
            reasons.append("under 3 years of history; exclude from LONG horizon")
        status = "fail" if dropped or invalid_price_count or invalid_ohlc_count else ("warn" if reasons else "pass")
        reports.append({
            "symbol": symbol,
            "status": status,
            "rows": int(len(frame)),
            "history_days": history_days,
            "duplicate_dates": duplicate_counts[symbol],
            "missing_trading_days": missing_count,
            "missing_pct": round(missing_pct, 6),
            "nan_open": int(initial_nan_counts["Open"]),
            "nan_high": int(initial_nan_counts["High"]),
            "nan_low": int(initial_nan_counts["Low"]),
            "nan_close": int(initial_nan_counts["Close"]),
            "nan_volume": int(initial_nan_counts["Volume"]),
            "nonpositive_price_rows": invalid_price_count,
            "high_below_low_rows": invalid_ohlc_count,
            "moves_over_40pct": large_move_count,
            "max_zero_volume_streak": zero_volume_streak,
            "long_horizon_eligible": long_eligible,
            "dropped_for_missing_data": dropped,
            "excluded_from_clean": bool(dropped or excluded_quality),
            "reason": "; ".join(reasons),
        })
        if dropped:
            logger.warning("Dropping %s from all horizons: %.2f%% missing benchmark dates", symbol, missing_pct * 100)
        if excluded_quality:
            logger.warning("Excluding %s from clean prices until its price-quality flag is reviewed", symbol)
        if dropped or excluded_quality:
            continue
        if expected_count:
            aligned["Symbol"] = symbol
            aligned.index.name = "date"
            clean_frames.append(aligned.reset_index())

    report = pd.DataFrame(reports).sort_values("symbol").reset_index(drop=True)
    if clean_frames:
        prices = pd.concat(clean_frames, ignore_index=True)
        prices = prices.rename(columns={
            "Symbol": "symbol", "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Volume": "volume",
        })
        prices = prices[OUTPUT_COLUMNS].sort_values(["symbol", "date"]).reset_index(drop=True)
    else:
        prices = pd.DataFrame(columns=OUTPUT_COLUMNS)

    quality_report_path.parent.mkdir(parents=True, exist_ok=True)
    prices_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(quality_report_path, index=False)
    prices.to_parquet(prices_path, index=False)
    return report, prices


def validate_cached_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate files in data/raw and write the standard processed outputs."""
    return validate_prices()
