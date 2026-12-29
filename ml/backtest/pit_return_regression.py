"""Walk-forward evaluation for horizon-specific total-return regression."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.backtest.walk_forward import _weighted_turnover
from ml.config import load_settings
from ml.db import read_point_in_time_prices
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix
from ml.models.train import FEATURE_PREFIXES
from ml.pit import build_point_in_time_supervised_dataset


def _new_return_model() -> Pipeline:
    """Scale features, then fit a simple regularized linear return model."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("regressor", Ridge(alpha=10.0)),
    ])


def run_pit_return_regression(
    prices: pd.DataFrame | None = None,
    membership: pd.DataFrame | None = None,
    top_n: int = 10,
    initial_train_fraction: float = 0.60,
    fold_test_fraction: float = 0.10,
    n_folds: int = 4,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> tuple[dict[tuple[int, int], Pipeline], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit PIT Ridge regressors and compare their top-N portfolios with momentum.

    A predicted value is a model estimate of the stock's total simple return
    over the selected forward horizon. Daily prediction rows overlap; portfolio
    periods are selected greedily from complete 50-member groups and do not
    overlap within each fold.
    """
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if type(n_folds) is not int or n_folds <= 0:
        raise ValueError("n_folds must be a positive integer")
    if not 0 < initial_train_fraction < 1 or not 0 < fold_test_fraction < 1:
        raise ValueError("train and fold fractions must be between 0 and 1")
    if initial_train_fraction + n_folds * fold_test_fraction > 1.0000001:
        raise ValueError("initial training fraction plus all test folds cannot exceed 1")

    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    source_prices = read_point_in_time_prices() if prices is None else prices
    _, _, calendar = prepare_price_matrix(source_prices, benchmark_symbol)
    dataset = build_point_in_time_supervised_dataset(
        prices=source_prices,
        membership=membership,
        horizons=selected_horizons,
        benchmark=benchmark_symbol,
    )
    feature_columns = [column for column in dataset.columns if column.startswith(FEATURE_PREFIXES)]
    if not feature_columns:
        raise ValueError("the PIT supervised dataset has no model features")

    models: dict[tuple[int, int], Pipeline] = {}
    prediction_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    for fold in range(n_folds):
        start_fraction = initial_train_fraction + fold * fold_test_fraction
        end_fraction = initial_train_fraction + (fold + 1) * fold_test_fraction
        start_idx = int(start_fraction * len(calendar))
        end_idx = min(int(end_fraction * len(calendar)), len(calendar))
        if end_idx <= start_idx:
            raise ValueError(f"fold {fold + 1} has no benchmark dates")
        fold_start, fold_end = calendar[start_idx], calendar[end_idx - 1]
        for horizon in selected_horizons:
            rows = dataset.loc[dataset["horizon"].eq(horizon)]
            candidate_train = rows.loc[rows["date"].lt(fold_start)]
            train = candidate_train.loc[candidate_train["target_date"].lt(fold_start)]
            test = rows.loc[
                rows["date"].between(fold_start, fold_end)
                & rows["target_date"].le(fold_end)
            ]
            if train.empty or test.empty:
                fold_rows.append({
                    "fold": fold + 1, "horizon": horizon,
                    "fold_start": fold_start, "fold_end": fold_end,
                    "status": "skipped: no complete train/test labels",
                    "train_rows": len(train), "purged_rows": len(candidate_train) - len(train),
                    "test_rows": len(test),
                })
                continue
            model = _new_return_model()
            model.fit(train[feature_columns], train["forward_stock_return"].astype(float))
            tree_model = HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
                min_samples_leaf=30, l2_regularization=1.0,
                random_state=42,
            )
            tree_model.fit(train[feature_columns], train["forward_stock_return"].astype(float))
            scored = test.copy()
            scored["predicted_stock_return"] = model.predict(test[feature_columns])
            scored["predicted_tree_return"] = tree_model.predict(test[feature_columns])
            scored["training_mean_return"] = float(train["forward_stock_return"].mean())
            scored["fold"] = fold + 1
            prediction_frames.append(scored)
            models[(fold + 1, horizon)] = model
            fold_rows.append({
                "fold": fold + 1, "horizon": horizon,
                "fold_start": fold_start, "fold_end": fold_end,
                "status": "evaluated",
                "train_start": train["date"].min(), "train_end": train["date"].max(),
                "train_rows": len(train), "purged_rows": len(candidate_train) - len(train),
                "test_rows": len(test),
            })

    if not prediction_frames:
        raise ValueError("no PIT return-regression folds had complete train and test rows")
    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["fold", "date", "horizon", "symbol"]
    ).reset_index(drop=True)
    folds = pd.DataFrame(fold_rows)

    period_rows: list[dict[str, object]] = []
    for fold in range(n_folds):
        start_fraction = initial_train_fraction + fold * fold_test_fraction
        end_fraction = initial_train_fraction + (fold + 1) * fold_test_fraction
        start_idx = int(start_fraction * len(calendar))
        end_idx = min(int(end_fraction * len(calendar)), len(calendar))
        if end_idx <= start_idx:
            continue
        fold_end = calendar[end_idx - 1]
        fold_predictions = predictions.loc[predictions["fold"].eq(fold + 1)]
        for horizon in selected_horizons:
            if (fold + 1, horizon) not in models:
                continue
            eligible_dates = sorted(
                fold_predictions.loc[fold_predictions["horizon"].eq(horizon), "date"].unique()
            )
            next_available_date = calendar[start_idx]
            for as_of_date in eligible_dates:
                if as_of_date < next_available_date:
                    continue
                candidates = fold_predictions.loc[
                    fold_predictions["horizon"].eq(horizon)
                    & fold_predictions["date"].eq(as_of_date)
                ]
                target_dates = candidates["target_date"].drop_duplicates()
                if candidates["symbol"].nunique() != 50 or len(target_dates) != 1:
                    continue
                target_date = target_dates.iloc[0]
                if target_date > fold_end:
                    continue
                momentum_column = f"momentum_excess_{horizon}"
                ranked = {
                    "ridge_return_model": candidates.sort_values(
                        ["predicted_stock_return", "symbol"], ascending=[False, True]
                    ).head(top_n),
                    "hist_gradient_boosting": candidates.sort_values(
                        ["predicted_tree_return", "symbol"], ascending=[False, True]
                    ).head(top_n),
                    "momentum_baseline": candidates.sort_values(
                        [momentum_column, "symbol"], ascending=[False, True]
                    ).head(top_n),
                }
                for strategy, picked in ranked.items():
                    period_rows.append({
                        "fold": fold + 1,
                        "date": as_of_date,
                        "target_date": target_date,
                        "horizon": horizon,
                        "strategy": strategy,
                        "mean_predicted_stock_return": float(picked["predicted_stock_return"].mean()) if strategy == "ridge_return_model" else (float(picked["predicted_tree_return"].mean()) if strategy == "hist_gradient_boosting" else np.nan),
                        "mean_actual_stock_return": float(picked["forward_stock_return"].mean()),
                        "benchmark_return": float(picked["forward_benchmark_return"].iloc[0]),
                        "actual_excess_return": float(picked["forward_excess_return"].mean()),
                        "symbols": tuple(picked["symbol"].tolist()),
                    })
                next_available_date = target_date

    if not period_rows:
        raise ValueError("no complete non-overlapping PIT top-N return periods were available")
    periods = pd.DataFrame(period_rows).sort_values(
        ["strategy", "horizon", "fold", "date"]
    ).reset_index(drop=True)

    cost_per_side = settings.brokerage_tax_per_side + settings.slippage_per_side
    net_returns: list[float] = []
    for _, group in periods.groupby(["strategy", "horizon", "fold"], sort=False):
        previous: set[str] = set()
        for position, row_index in enumerate(group.index):
            current = set(periods.at[row_index, "symbols"])
            turnover = _weighted_turnover(previous, current, top_n)
            entry_cost = 2 * turnover * cost_per_side
            exit_cost = cost_per_side if position == len(group) - 1 else 0.0
            net = (1 + periods.at[row_index, "mean_actual_stock_return"]) * (1 - entry_cost) - 1
            net = (1 + net) * (1 - exit_cost) - 1
            net_returns.append(net)
            previous = current
    periods["net_portfolio_return"] = net_returns
    periods["net_excess_return"] = periods["net_portfolio_return"] - periods["benchmark_return"]

    summary_rows: list[dict[str, object]] = []
    for horizon in selected_horizons:
        horizon_predictions = predictions.loc[predictions["horizon"].eq(horizon)]
        actual = horizon_predictions["forward_stock_return"].astype(float)
        predicted = horizon_predictions["predicted_stock_return"].astype(float)
        naive = horizon_predictions["training_mean_return"].astype(float)
        for candidate, prediction_column in (
            ("ridge_return_model", "predicted_stock_return"),
            ("hist_gradient_boosting", "predicted_tree_return"),
        ):
            candidate_prediction = horizon_predictions[prediction_column].astype(float)
            summary_rows.append({
                "horizon": horizon,
                "strategy": candidate,
                "prediction_rows_overlapping": len(horizon_predictions),
                "evaluated_folds": int(horizon_predictions["fold"].nunique()),
                "model_mae_pct_points": float(mean_absolute_error(actual, candidate_prediction) * 100),
                "training_mean_mae_pct_points": float(mean_absolute_error(actual, naive) * 100),
                "model_rmse_pct_points": float(np.sqrt(mean_squared_error(actual, candidate_prediction)) * 100),
                "training_mean_rmse_pct_points": float(np.sqrt(mean_squared_error(actual, naive)) * 100),
                "model_r2": float(r2_score(actual, candidate_prediction)) if len(actual) > 1 else np.nan,
                "mean_predicted_return_pct": float(candidate_prediction.mean() * 100),
                "mean_actual_return_pct": float(actual.mean() * 100),
            })
        for strategy in ("ridge_return_model", "hist_gradient_boosting", "momentum_baseline"):
            tested = periods.loc[
                periods["horizon"].eq(horizon) & periods["strategy"].eq(strategy)
            ]
            summary_rows.append({
                "horizon": horizon,
                "strategy": strategy,
                "independent_holding_periods": len(tested),
                "mean_predicted_return_pct": float(tested["mean_predicted_stock_return"].mean() * 100) if strategy in {"ridge_return_model", "hist_gradient_boosting"} else np.nan,
                "mean_actual_return_pct": float(tested["mean_actual_stock_return"].mean() * 100),
                "mean_net_excess_pct_points": float(tested["net_excess_return"].mean() * 100),
                "periods_beating_benchmark_net_pct": float(tested["net_excess_return"].gt(0).mean() * 100),
            })
    return models, predictions, folds, pd.DataFrame(summary_rows), periods
