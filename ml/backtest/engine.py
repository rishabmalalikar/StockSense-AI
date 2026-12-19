"""Evaluate a simple time-ordered momentum ranking baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import load_settings
from ml.features.build import build_momentum_features
from ml.labels import build_forward_labels, normalize_horizons
from ml.market import prepare_price_matrix


def evaluate_momentum_baseline(
    prices: pd.DataFrame,
    top_n: int = 10,
    test_fraction: float = 0.30,
    horizons: tuple[int, ...] | None = None,
    benchmark: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rank by trailing excess momentum and evaluate on later non-overlapping periods.

    The earliest 70% of benchmark dates establish historical context; the final
    ``test_fraction`` is evaluated only. At each horizon, portfolios are formed
    every ``horizon`` sessions and held for that same period. Results are gross
    of fees, taxes, slippage, and market impact.

    Returns (summary, selected stocks, per-period portfolio returns).
    """
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    _, _, calendar = prepare_price_matrix(prices, benchmark_symbol)
    split_index = int(len(calendar) * (1 - test_fraction))
    if split_index <= 0 or split_index >= len(calendar):
        raise ValueError("not enough benchmark dates for the requested time split")

    features = build_momentum_features(prices, selected_horizons, benchmark_symbol)
    labels = build_forward_labels(prices, selected_horizons, benchmark_symbol)
    data = features.merge(labels, on=["date", "symbol", "horizon"], how="inner", validate="one_to_one")
    data = data[data["date"] >= calendar[split_index]]
    summaries: list[dict[str, object]] = []
    selected_rows: list[pd.DataFrame] = []
    period_rows: list[dict[str, object]] = []

    for horizon in selected_horizons:
        horizon_data = data[data["horizon"] == horizon]
        # Step by the holding period so evaluated return windows do not overlap.
        for position in range(split_index, len(calendar) - horizon, horizon):
            as_of_date = calendar[position]
            candidates = horizon_data[horizon_data["date"] == as_of_date]
            if len(candidates) < top_n:
                continue
            picked = candidates.sort_values(
                ["momentum_excess_return", "symbol"], ascending=[False, True]
            ).head(top_n).copy()
            picked["rank"] = range(1, len(picked) + 1)
            portfolio_return = float(picked["forward_stock_return"].mean())
            benchmark_return = float(picked["forward_benchmark_return"].iloc[0])
            target_date = picked["target_date"].iloc[0]
            picked["portfolio_return"] = portfolio_return
            selected_rows.append(picked)
            period_rows.append({
                "date": as_of_date,
                "target_date": target_date,
                "horizon": horizon,
                "portfolio_return": portfolio_return,
                "benchmark_return": benchmark_return,
                "excess_return": portfolio_return - benchmark_return,
                "selected_count": len(picked),
            })

    periods = pd.DataFrame(period_rows)
    selected = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    if periods.empty:
        return pd.DataFrame(), selected, periods

    for horizon, group in periods.groupby("horizon", sort=True):
        portfolio_returns = group["portfolio_return"].to_numpy(dtype=float)
        benchmark_returns = group["benchmark_return"].to_numpy(dtype=float)
        years = len(group) * int(horizon) / 252
        portfolio_growth = float(np.prod(1 + portfolio_returns))
        benchmark_growth = float(np.prod(1 + benchmark_returns))
        portfolio_cagr = (portfolio_growth ** (1 / years) - 1) * 100 if years > 0 else float("nan")
        benchmark_cagr = (benchmark_growth ** (1 / years) - 1) * 100 if years > 0 else float("nan")
        summaries.append({
            "horizon": int(horizon),
            "rebalance_periods": int(len(group)),
            "test_start": group["date"].min(),
            "last_target_date": group["target_date"].max(),
            "mean_portfolio_return_pct": float(group["portfolio_return"].mean() * 100),
            "mean_benchmark_return_pct": float(group["benchmark_return"].mean() * 100),
            "mean_excess_return_pct_points": float(group["excess_return"].mean() * 100),
            "periods_beating_benchmark_pct": float(group["excess_return"].gt(0).mean() * 100),
            "cumulative_portfolio_return_pct": (portfolio_growth - 1) * 100,
            "cumulative_benchmark_return_pct": (benchmark_growth - 1) * 100,
            "portfolio_cagr_pct": portfolio_cagr,
            "benchmark_cagr_pct": benchmark_cagr,
        })
    return pd.DataFrame(summaries), selected, periods.sort_values(["horizon", "date"]).reset_index(drop=True)
