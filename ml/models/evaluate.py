"""Evaluate classifier predictions and compare top-10 portfolios with baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, precision_score, roc_auc_score


def evaluate_model_predictions(
    predictions: pd.DataFrame,
    baseline_periods: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare held-out logistic rankings with the same-date momentum baseline.

    Classification metrics pool the held-out stock/date rows. Portfolio metrics
    use exactly the non-overlapping rebalance dates present in ``baseline_periods``.
    Returns (summary, selected stocks, per-period comparison).
    """
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if predictions.empty or baseline_periods.empty:
        raise ValueError("predictions and baseline_periods must both be non-empty")
    required_predictions = {
        "date", "symbol", "target_date", "horizon", "predicted_probability",
        "outperformed", "forward_stock_return", "forward_benchmark_return",
    }
    missing = required_predictions.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions is missing columns: {sorted(missing)}")

    selected_rows: list[pd.DataFrame] = []
    model_period_rows: list[dict[str, object]] = []
    for baseline_row in baseline_periods.itertuples(index=False):
        candidates = predictions[
            predictions["horizon"].eq(baseline_row.horizon)
            & predictions["date"].eq(baseline_row.date)
        ]
        if len(candidates) < top_n:
            continue
        picked = candidates.sort_values(
            ["predicted_probability", "symbol"], ascending=[False, True]
        ).head(top_n).copy()
        picked["rank"] = range(1, len(picked) + 1)
        portfolio_return = float(picked["forward_stock_return"].mean())
        benchmark_return = float(picked["forward_benchmark_return"].iloc[0])
        picked["portfolio_return"] = portfolio_return
        selected_rows.append(picked)
        model_period_rows.append({
            "date": baseline_row.date,
            "target_date": picked["target_date"].iloc[0],
            "horizon": baseline_row.horizon,
            "model_portfolio_return": portfolio_return,
            "benchmark_return": benchmark_return,
            "model_excess_return": portfolio_return - benchmark_return,
            "selected_count": len(picked),
        })

    selected = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    model_periods = pd.DataFrame(model_period_rows)
    if model_periods.empty:
        return pd.DataFrame(), selected, model_periods
    baseline = baseline_periods[[
        "date", "horizon", "portfolio_return", "benchmark_return", "excess_return",
    ]].rename(columns={
        "portfolio_return": "baseline_portfolio_return",
        "benchmark_return": "baseline_benchmark_return",
        "excess_return": "baseline_excess_return",
    })
    periods = model_periods.merge(baseline, on=["date", "horizon"], how="inner", validate="one_to_one")
    summaries: list[dict[str, object]] = []
    for horizon, group in predictions.groupby("horizon", sort=True):
        y_true = group["outperformed"].astype(int)
        probability = group["predicted_probability"].astype(float)
        classification_accuracy = float(accuracy_score(y_true, probability.ge(0.5)))
        precision = float(precision_score(y_true, probability.ge(0.5), zero_division=0))
        auc = float(roc_auc_score(y_true, probability)) if y_true.nunique() == 2 else float("nan")
        brier = float(brier_score_loss(y_true, probability))
        evaluated = periods[periods["horizon"] == horizon]
        model_growth = float(np.prod(1 + evaluated["model_portfolio_return"].to_numpy(dtype=float)))
        baseline_growth = float(np.prod(1 + evaluated["baseline_portfolio_return"].to_numpy(dtype=float)))
        benchmark_growth = float(np.prod(1 + evaluated["benchmark_return"].to_numpy(dtype=float)))
        summaries.append({
            "horizon": int(horizon),
            "test_stock_date_rows": int(len(group)),
            "roc_auc": auc,
            "classification_accuracy_pct": classification_accuracy * 100,
            "classification_precision_pct": precision * 100,
            "brier_score": brier,
            "rebalance_periods": int(len(evaluated)),
            "model_mean_excess_pct_points": float(evaluated["model_excess_return"].mean() * 100),
            "baseline_mean_excess_pct_points": float(evaluated["baseline_excess_return"].mean() * 100),
            "model_periods_beating_benchmark_pct": float(evaluated["model_excess_return"].gt(0).mean() * 100),
            "baseline_periods_beating_benchmark_pct": float(evaluated["baseline_excess_return"].gt(0).mean() * 100),
            "model_cumulative_return_pct": (model_growth - 1) * 100,
            "baseline_cumulative_return_pct": (baseline_growth - 1) * 100,
            "benchmark_cumulative_return_pct": (benchmark_growth - 1) * 100,
        })
    return pd.DataFrame(summaries), selected, periods.sort_values(
        ["horizon", "date"]
    ).reset_index(drop=True)
