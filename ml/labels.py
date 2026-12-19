"""Create forward-return labels for comparison with the market benchmark."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ml.config import load_settings
from ml.market import prepare_price_matrix

LABEL_COLUMNS = [
    "date", "symbol", "target_date", "horizon",
    "forward_stock_return", "forward_benchmark_return", "forward_excess_return", "outperformed",
]


def normalize_horizons(horizons: Iterable[int] | None = None) -> tuple[int, ...]:
    """Return configured or caller-supplied unique positive trading-day horizons."""
    values = tuple(horizons) if horizons is not None else load_settings().horizons
    if not values or any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("horizons must contain positive integers")
    if len(set(values)) != len(values):
        raise ValueError("horizons must not contain duplicates")
    return values


def build_forward_labels(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Create future excess-return labels on the benchmark's trading calendar.

    For each stock and as-of date, the label compares the stock's close-to-close
    return with the benchmark return over the next ``horizon`` benchmark sessions.
    Rows with a missing or forward-filled start/end stock price are excluded so
    synthetic prices do not become targets. The newest dates naturally have no
    label when the full future horizon is not present.
    """
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    close, filled, calendar = prepare_price_matrix(prices, benchmark_symbol)
    stock_symbols = [symbol for symbol in close.columns if symbol != benchmark_symbol]
    benchmark_close = close[benchmark_symbol]
    benchmark_filled = filled[benchmark_symbol]
    target_dates = pd.Series(calendar, index=calendar).shift(-1)
    outputs: list[pd.DataFrame] = []

    for horizon in selected_horizons:
        horizon_dates = pd.Series(calendar, index=calendar).shift(-horizon)
        benchmark_future = benchmark_close.shift(-horizon)
        benchmark_end_filled = benchmark_filled.shift(-horizon, fill_value=True)
        for symbol in stock_symbols:
            stock_close = close[symbol]
            stock_future = stock_close.shift(-horizon)
            stock_filled = filled[symbol]
            stock_end_filled = stock_filled.shift(-horizon, fill_value=True)
            stock_return = stock_future.div(stock_close).sub(1)
            benchmark_return = benchmark_future.div(benchmark_close).sub(1)
            excess_return = stock_return.sub(benchmark_return)
            valid = (
                stock_close.notna()
                & stock_future.notna()
                & benchmark_close.notna()
                & benchmark_future.notna()
                & ~stock_filled
                & ~stock_end_filled
                & ~benchmark_filled
                & ~benchmark_end_filled
                & horizon_dates.notna()
            )
            if not valid.any():
                continue
            output = pd.DataFrame({
                "date": calendar[valid.to_numpy()],
                "symbol": symbol,
                "target_date": horizon_dates.loc[valid].to_numpy(),
                "horizon": horizon,
                "forward_stock_return": stock_return.loc[valid].to_numpy(),
                "forward_benchmark_return": benchmark_return.loc[valid].to_numpy(),
                "forward_excess_return": excess_return.loc[valid].to_numpy(),
                "outperformed": excess_return.loc[valid].gt(0).to_numpy(),
            })
            outputs.append(output)

    if not outputs:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    return (
        pd.concat(outputs, ignore_index=True)[LABEL_COLUMNS]
        .sort_values(["date", "horizon", "symbol"])
        .reset_index(drop=True)
    )
