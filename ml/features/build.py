"""Build historical-only features for stock ranking."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ml.config import load_settings
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix

FEATURE_COLUMNS = [
    "date", "symbol", "horizon", "trailing_stock_return",
    "trailing_benchmark_return", "momentum_excess_return",
]


def build_momentum_features(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Calculate trailing stock and benchmark returns known on each date.

    The feature window ends on ``date`` and never reads a later price. A positive
    momentum excess return means the stock beat the benchmark over the lookback.
    """
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    close, filled, calendar = prepare_price_matrix(prices, benchmark_symbol)
    benchmark_close = close[benchmark_symbol]
    benchmark_filled = filled[benchmark_symbol]
    stock_symbols = [symbol for symbol in close.columns if symbol != benchmark_symbol]
    outputs: list[pd.DataFrame] = []

    for horizon in selected_horizons:
        benchmark_past = benchmark_close.shift(horizon)
        benchmark_return = benchmark_close.div(benchmark_past).sub(1)
        benchmark_start_filled = benchmark_filled.shift(horizon, fill_value=True)
        for symbol in stock_symbols:
            stock_close = close[symbol]
            stock_past = stock_close.shift(horizon)
            stock_return = stock_close.div(stock_past).sub(1)
            stock_filled = filled[symbol]
            stock_start_filled = stock_filled.shift(horizon, fill_value=True)
            valid = (
                stock_close.notna()
                & stock_past.notna()
                & benchmark_close.notna()
                & benchmark_past.notna()
                & ~stock_filled
                & ~stock_start_filled
                & ~benchmark_filled
                & ~benchmark_start_filled
            )
            if not valid.any():
                continue
            outputs.append(pd.DataFrame({
                "date": calendar[valid.to_numpy()],
                "symbol": symbol,
                "horizon": horizon,
                "trailing_stock_return": stock_return.loc[valid].to_numpy(),
                "trailing_benchmark_return": benchmark_return.loc[valid].to_numpy(),
                "momentum_excess_return": stock_return.sub(benchmark_return).loc[valid].to_numpy(),
            }))

    if not outputs:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    return (
        pd.concat(outputs, ignore_index=True)[FEATURE_COLUMNS]
        .sort_values(["date", "horizon", "symbol"])
        .reset_index(drop=True)
    )
