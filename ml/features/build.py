"""Build historical-only features for stock ranking and model training."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ml.config import load_settings
from ml.features.indicators import (
    annualized_realized_volatility,
    moving_average_distance,
    relative_strength_index,
    trailing_return,
)
from ml.labels import build_forward_labels, normalize_horizons
from ml.market import prepare_price_matrix

MOMENTUM_COLUMNS = [
    "date", "symbol", "horizon", "trailing_stock_return",
    "trailing_benchmark_return", "momentum_excess_return",
]
TECHNICAL_FEATURE_COLUMNS = [
    "momentum_excess_20", "momentum_excess_126", "momentum_excess_252",
    "volatility_20", "volatility_60", "relative_volatility_20",
    "sma_distance_20", "sma_distance_50", "sma_distance_200", "rsi_14",
]
SUPERVISED_COLUMNS = [
    "date", "symbol", "target_date", "horizon", *TECHNICAL_FEATURE_COLUMNS,
    "forward_stock_return", "forward_benchmark_return", "forward_excess_return", "outperformed",
]


def build_momentum_features(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Calculate trailing stock and benchmark returns known on each date."""
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    close, filled, calendar = prepare_price_matrix(prices, benchmark_symbol)
    benchmark_close = close[benchmark_symbol]
    benchmark_filled = filled[benchmark_symbol]
    stock_symbols = [symbol for symbol in close.columns if symbol != benchmark_symbol]
    outputs: list[pd.DataFrame] = []

    for horizon in selected_horizons:
        benchmark_return = trailing_return(benchmark_close, horizon)
        benchmark_start_filled = benchmark_filled.shift(horizon, fill_value=True)
        for symbol in stock_symbols:
            stock_close = close[symbol]
            stock_return = trailing_return(stock_close, horizon)
            stock_filled = filled[symbol]
            stock_start_filled = stock_filled.shift(horizon, fill_value=True)
            valid = (
                stock_close.notna()
                & stock_return.notna()
                & benchmark_return.notna()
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
        return pd.DataFrame(columns=MOMENTUM_COLUMNS)
    return (
        pd.concat(outputs, ignore_index=True)[MOMENTUM_COLUMNS]
        .sort_values(["date", "horizon", "symbol"])
        .reset_index(drop=True)
    )


def build_technical_features(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Build momentum, volatility, trend-distance, and RSI features per stock/date."""
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    close, filled, calendar = prepare_price_matrix(prices, benchmark_symbol)
    benchmark_close = close[benchmark_symbol]
    benchmark_volatility = annualized_realized_volatility(benchmark_close, 20)
    stock_symbols = [symbol for symbol in close.columns if symbol != benchmark_symbol]
    outputs: list[pd.DataFrame] = []

    for symbol in stock_symbols:
        stock_close = close[symbol]
        features: dict[str, pd.Series] = {}
        for horizon in selected_horizons:
            features[f"momentum_excess_{horizon}"] = (
                trailing_return(stock_close, horizon) - trailing_return(benchmark_close, horizon)
            )
        volatility_20 = annualized_realized_volatility(stock_close, 20)
        features.update({
            "volatility_20": volatility_20,
            "volatility_60": annualized_realized_volatility(stock_close, 60),
            "relative_volatility_20": volatility_20.div(benchmark_volatility),
            "sma_distance_20": moving_average_distance(stock_close, 20),
            "sma_distance_50": moving_average_distance(stock_close, 50),
            "sma_distance_200": moving_average_distance(stock_close, 200),
            "rsi_14": relative_strength_index(stock_close, 14),
        })
        valid = ~filled[symbol] & ~filled[benchmark_symbol]
        output = pd.DataFrame({"date": calendar, "symbol": symbol})
        for feature_name, values in features.items():
            output[feature_name] = values.to_numpy()
        output = output.loc[valid.to_numpy()].dropna(subset=list(features))
        if not output.empty:
            outputs.append(output)

    if not outputs:
        return pd.DataFrame(columns=["date", "symbol", *TECHNICAL_FEATURE_COLUMNS])
    result = pd.concat(outputs, ignore_index=True)
    expected = ["date", "symbol", *[f"momentum_excess_{h}" for h in selected_horizons],
                "volatility_20", "volatility_60", "relative_volatility_20",
                "sma_distance_20", "sma_distance_50", "sma_distance_200", "rsi_14"]
    return result[expected].sort_values(["date", "symbol"]).reset_index(drop=True)


def build_supervised_dataset(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Join historical-only technical features with future target labels."""
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    features = build_technical_features(prices, selected_horizons, benchmark_symbol)
    labels = build_forward_labels(prices, selected_horizons, benchmark_symbol)
    if features.empty or labels.empty:
        return pd.DataFrame(columns=SUPERVISED_COLUMNS)
    dataset = labels.merge(features, on=["date", "symbol"], how="inner", validate="many_to_one")
    selected_feature_columns = [f"momentum_excess_{h}" for h in selected_horizons] + [
        "volatility_20", "volatility_60", "relative_volatility_20",
        "sma_distance_20", "sma_distance_50", "sma_distance_200", "rsi_14",
    ]
    return (
        dataset.dropna(subset=selected_feature_columns)
        [["date", "symbol", "target_date", "horizon", *selected_feature_columns,
          "forward_stock_return", "forward_benchmark_return", "forward_excess_return", "outperformed"]]
        .sort_values(["date", "horizon", "symbol"])
        .reset_index(drop=True)
    )
