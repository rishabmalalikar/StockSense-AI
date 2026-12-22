"""Point-in-time NIFTY 50 constituent membership helpers."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ml.config import PROJECT_ROOT

MEMBERSHIP_PATH = PROJECT_ROOT / "config" / "nifty50_membership_history.csv"
SYMBOL_ALIASES_PATH = PROJECT_ROOT / "config" / "symbol_price_aliases.csv"
MEMBERSHIP_COLUMNS = ["symbol", "valid_from", "valid_to", "source", "source_url", "notes"]


def load_membership_history(path: Path = MEMBERSHIP_PATH) -> pd.DataFrame:
    """Load reconstructed constituent intervals and validate their shape.

    Intervals use a half-open convention: valid_from <= day < valid_to.
    A blank valid_to means the interval remains active.
    """
    history = pd.read_csv(path, keep_default_na=False)
    missing = set(MEMBERSHIP_COLUMNS) - set(history.columns)
    if missing:
        raise ValueError(f"membership history is missing columns: {sorted(missing)}")
    history = history[MEMBERSHIP_COLUMNS].copy()
    if history.empty:
        raise ValueError("membership history is empty")
    if (history["symbol"].str.strip() == "").any():
        raise ValueError("membership history contains a blank symbol")
    history["valid_from"] = pd.to_datetime(history["valid_from"], errors="raise").dt.date
    history["valid_to"] = pd.to_datetime(history["valid_to"].replace("", pd.NA), errors="raise").dt.date
    for symbol, intervals in history.sort_values("valid_from").groupby("symbol"):
        previous_end: date | None = None
        previous_open = False
        for row in intervals.itertuples(index=False):
            if previous_open:
                raise ValueError(f"membership interval follows an open-ended interval for {symbol}")
            if not pd.isna(row.valid_to) and row.valid_to <= row.valid_from:
                raise ValueError(f"invalid membership interval for {symbol}: {row.valid_from} to {row.valid_to}")
            if previous_end is not None and row.valid_from < previous_end:
                raise ValueError(f"overlapping membership intervals for {symbol}")
            previous_open = pd.isna(row.valid_to)
            previous_end = None if previous_open else row.valid_to
    return history


def members_on(day: date | str, history: pd.DataFrame | None = None) -> list[str]:
    """Return sorted symbols active on one date under half-open interval rules."""
    point = pd.Timestamp(day).date()
    frame = history if history is not None else load_membership_history()
    active = frame.loc[
        (frame["valid_from"] <= point)
        & (frame["valid_to"].isna() | (frame["valid_to"] > point)),
        "symbol",
    ]
    return sorted(active.unique().tolist())


def monthly_membership_counts(history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Count constituents on each month-end represented by the archive."""
    frame = history if history is not None else load_membership_history()
    first = min(frame["valid_from"])
    ends = frame["valid_to"].dropna()
    last = max(ends) if len(ends) else date.today()
    months = pd.period_range(first, last, freq="M")
    records = []
    for month in months:
        day = month.end_time.date()
        records.append({"date": day, "member_count": len(members_on(day, frame))})
    return pd.DataFrame(records)


def monthly_price_coverage(prices: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Count active members with a usable close on the last trading day of each month.

    The output is only a point-in-time price-availability audit. It does not
    confirm full feature lookback or future-label coverage for a model.
    """
    frame = history if history is not None else load_membership_history()
    required = {"date", "symbol", "close"}
    if not required.issubset(prices.columns):
        raise ValueError(f"prices must include columns: {sorted(required)}")
    price_frame = prices.loc[prices["close"].notna(), ["date", "symbol", "close"]].copy()
    price_frame["date"] = pd.to_datetime(price_frame["date"]).dt.date
    benchmark_dates = sorted(price_frame.loc[price_frame["symbol"] == "^NSEI", "date"].unique())
    first = min(frame["valid_from"])
    ends = frame["valid_to"].dropna()
    last = max(ends) if len(ends) else date.today()
    prices_by_day = {
        day: set(group["symbol"].unique())
        for day, group in price_frame.groupby("date")
    }
    records = []
    for month in pd.period_range(first, last, freq="M"):
        month_end = month.end_time.date()
        eligible_dates = [day for day in benchmark_dates if day <= month_end]
        as_of = eligible_dates[-1] if eligible_dates else None
        members = members_on(as_of, frame) if as_of else []
        available = prices_by_day.get(as_of, set()) if as_of else set()
        missing = sorted(set(members) - available)
        records.append({
            "month_end": month_end,
            "as_of_date": as_of,
            "member_count": len(members),
            "available_count": len(members) - len(missing),
            "missing_symbols": ", ".join(missing),
            "complete": bool(members) and not missing,
        })
    return pd.DataFrame(records)


def load_symbol_aliases(path: Path = SYMBOL_ALIASES_PATH) -> pd.DataFrame:
    """Load provider ticker mappings for historical symbols and validate them."""
    aliases = pd.read_csv(path, keep_default_na=False)
    expected = {"canonical_symbol", "provider_symbol", "effective_date", "source_url", "notes"}
    missing = expected - set(aliases.columns)
    if missing:
        raise ValueError(f"symbol alias file is missing columns: {sorted(missing)}")
    if aliases["canonical_symbol"].duplicated().any() or aliases["provider_symbol"].duplicated().any():
        raise ValueError("symbol aliases must be unique by canonical and provider symbol")
    aliases["effective_date"] = pd.to_datetime(aliases["effective_date"], errors="raise").dt.date
    return aliases
