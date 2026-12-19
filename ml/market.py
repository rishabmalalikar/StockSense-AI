"""Shared price-matrix preparation for feature and label calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_price_matrix(
    prices: pd.DataFrame,
    benchmark: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Return close and filled-price matrices on the benchmark trading calendar."""
    required = {"date", "symbol", "close"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {sorted(missing)}")
    if prices.empty:
        raise ValueError("prices is empty")

    data = prices.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    if data["date"].isna().any():
        raise ValueError("prices contains an invalid date")
    data["symbol"] = data["symbol"].astype(str)
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    if "price_was_filled" not in data.columns:
        data["price_was_filled"] = False
    data["price_was_filled"] = data["price_was_filled"].fillna(False).astype(bool)

    duplicates = data.duplicated(["date", "symbol"], keep=False)
    if duplicates.any():
        examples = data.loc[duplicates, ["date", "symbol"]].head(5).to_dict("records")
        raise ValueError(f"prices has duplicate date/symbol rows, for example: {examples}")
    if benchmark not in set(data["symbol"]):
        raise ValueError(f"benchmark {benchmark!r} is missing from prices")

    benchmark_dates = pd.DatetimeIndex(
        data.loc[data["symbol"].eq(benchmark), "date"].drop_duplicates().sort_values()
    )
    close = data.pivot(index="date", columns="symbol", values="close").reindex(benchmark_dates)
    filled = (
        data.pivot(index="date", columns="symbol", values="price_was_filled")
        .reindex(benchmark_dates)
        .reindex(columns=close.columns)
        .fillna(False)
        .astype(bool)
    )
    close = close.where(np.isfinite(close) & close.gt(0))
    return close, filled, benchmark_dates
