"""Expanding-window model and portfolio evaluation with explicit trading costs."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from ml.config import load_settings
from ml.features.build import build_supervised_dataset
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix
from ml.models.train import FEATURE_PREFIXES
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _new_classifier() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def _weighted_turnover(previous: set[str], current: set[str], top_n: int) -> float:
    """One-way turnover fraction when both equal-weight portfolios sum to one."""
    symbols = previous | current
    distance = sum(
        abs((1 / top_n if symbol in current else 0) - (1 / top_n if symbol in previous else 0))
        for symbol in symbols
    )
    return distance / 2


def run_walk_forward_evaluation(
    prices: pd.DataFrame,
    top_n: int = 10,
    initial_train_fraction: float = 0.60,
    fold_test_fraction: float = 0.10,
    n_folds: int = 4,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> tuple[dict[tuple[int, int], Pipeline], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window logistic models and compare with momentum after costs.

    Each fold trains only on observations with both the as-of date and target end
    before the fold begins. Tests use the next chronological block; complete
    target windows must end inside that block. Top-N portfolios rebalance every
    horizon, have equal weights, and are charged configured costs on purchases,
    sales, and the final liquidation for each fold.

    Returns fitted fold models, predictions, training report, strategy summary,
    selected stocks, and per-period returns.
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
    _, _, calendar = prepare_price_matrix(prices, benchmark_symbol)
    dataset = build_supervised_dataset(prices, selected_horizons, benchmark_symbol)
    feature_columns = [column for column in dataset.columns if column.startswith(FEATURE_PREFIXES)]
    if not feature_columns:
        raise ValueError("the supervised dataset has no model feature columns")

    cost_per_side = settings.brokerage_tax_per_side + settings.slippage_per_side
    fold_records: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    models: dict[tuple[int, int], Pipeline] = {}

    for fold in range(n_folds):
        start_fraction = initial_train_fraction + fold * fold_test_fraction
        end_fraction = initial_train_fraction + (fold + 1) * fold_test_fraction
        start_idx = int(start_fraction * len(calendar))
        end_idx = min(int(end_fraction * len(calendar)), len(calendar))
        if end_idx <= start_idx:
            raise ValueError(f"fold {fold + 1} has no benchmark dates")
        fold_start = calendar[start_idx]
        fold_end = calendar[end_idx - 1]
        for horizon in selected_horizons:
            horizon_rows = dataset[dataset["horizon"] == horizon]
            candidate_train = horizon_rows[horizon_rows["date"] < fold_start]
            train = candidate_train[candidate_train["target_date"] < fold_start]
            test = horizon_rows[
                horizon_rows["date"].between(fold_start, fold_end)
                & horizon_rows["target_date"].le(fold_end)
            ]
            purged = len(candidate_train) - len(train)
            if train.empty or test.empty:
                raise ValueError(
                    f"fold {fold + 1}, horizon {horizon} has no usable train or test rows"
                )
            if train["outperformed"].nunique() < 2:
                raise ValueError(f"fold {fold + 1}, horizon {horizon} training data has one class")
            model = _new_classifier()
            model.fit(train[feature_columns], train["outperformed"].astype(int))
            scored = test.copy()
            scored["predicted_probability"] = model.predict_proba(test[feature_columns])[:, 1]
            scored["predicted_outperform"] = scored["predicted_probability"].ge(0.5)
            scored["fold"] = fold + 1
            prediction_frames.append(scored)
            models[(fold + 1, horizon)] = model
            fold_records.append({
                "fold": fold + 1,
                "horizon": horizon,
                "train_start": train["date"].min(),
                "fold_start": fold_start,
                "fold_end": fold_end,
                "train_rows_after_purge": len(train),
                "training_rows_purged_at_split": purged,
                "test_rows_with_complete_targets": len(test),
                "training_positive_target_pct": float(train["outperformed"].mean() * 100),
                "test_positive_target_pct": float(test["outperformed"].mean() * 100),
            })

    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["fold", "date", "horizon", "symbol"]
    ).reset_index(drop=True)
    training_report = pd.DataFrame(fold_records)

    selection_rows: list[pd.DataFrame] = []
    period_rows: list[dict[str, object]] = []
    for fold in range(n_folds):
        start_fraction = initial_train_fraction + fold * fold_test_fraction
        end_fraction = initial_train_fraction + (fold + 1) * fold_test_fraction
        start_idx = int(start_fraction * len(calendar))
        end_idx = min(int(end_fraction * len(calendar)), len(calendar))
        fold_end = calendar[end_idx - 1]
        fold_predictions = predictions[predictions["fold"] == fold + 1]
        for horizon in selected_horizons:
            last_valid_origin = end_idx - horizon
            for position in range(start_idx, last_valid_origin, horizon):
                as_of_date = calendar[position]
                target_date = calendar[position + horizon]
                candidates = fold_predictions[
                    fold_predictions["horizon"].eq(horizon)
                    & fold_predictions["date"].eq(as_of_date)
                    & fold_predictions["target_date"].eq(target_date)
                ]
                if len(candidates) < top_n:
                    continue
                score_column = f"momentum_excess_{horizon}"
                if score_column not in candidates:
                    raise ValueError(f"baseline feature {score_column} is missing")
                strategy_candidates = {
                    "logistic_model": candidates.sort_values(
                        ["predicted_probability", "symbol"], ascending=[False, True]
                    ).head(top_n).copy(),
                    "momentum_baseline": candidates.sort_values(
                        [score_column, "symbol"], ascending=[False, True]
                    ).head(top_n).copy(),
                }
                for strategy, picked in strategy_candidates.items():
                    picked["rank"] = range(1, len(picked) + 1)
                    picked["strategy"] = strategy
                    selection_rows.append(picked)
                    gross_return = float(picked["forward_stock_return"].mean())
                    benchmark_return = float(picked["forward_benchmark_return"].iloc[0])
                    period_rows.append({
                        "fold": fold + 1,
                        "date": as_of_date,
                        "target_date": target_date,
                        "horizon": horizon,
                        "strategy": strategy,
                        "gross_portfolio_return": gross_return,
                        "benchmark_return": benchmark_return,
                        "gross_excess_return": gross_return - benchmark_return,
                        "symbols": tuple(picked["symbol"].tolist()),
                    })

    if not period_rows:
        raise ValueError("no complete top-N holding periods were available")
    periods = pd.DataFrame(period_rows).sort_values(
        ["strategy", "horizon", "fold", "date"]
    ).reset_index(drop=True)
    selections = pd.concat(selection_rows, ignore_index=True).sort_values(
        ["strategy", "horizon", "fold", "date", "rank"]
    ).reset_index(drop=True)

    # Charge entry/rebalance costs and one final liquidation per fold and horizon.
    net_returns: list[float] = []
    turnover_values: list[float] = []
    entry_cost_values: list[float] = []
    exit_cost_values: list[float] = []
    for _, group in periods.groupby(["strategy", "horizon", "fold"], sort=False):
        previous: set[str] = set()
        rows = list(group.index)
        for row_position, row_index in enumerate(rows):
            current = set(periods.at[row_index, "symbols"])
            turnover = _weighted_turnover(previous, current, top_n)
            entry_cost = 2 * turnover * cost_per_side
            exit_cost = cost_per_side if row_position == len(rows) - 1 else 0.0
            gross = periods.at[row_index, "gross_portfolio_return"]
            net = (1 + gross) * (1 - entry_cost) - 1
            net = (1 + net) * (1 - exit_cost) - 1
            turnover_values.append(turnover)
            entry_cost_values.append(entry_cost)
            exit_cost_values.append(exit_cost)
            net_returns.append(net)
            previous = current
    periods["one_way_turnover"] = turnover_values
    periods["entry_cost_rate"] = entry_cost_values
    periods["exit_cost_rate"] = exit_cost_values
    periods["net_portfolio_return"] = net_returns
    periods["net_excess_return"] = periods["net_portfolio_return"] - periods["benchmark_return"]
    summaries: list[dict[str, object]] = []

    for horizon in selected_horizons:
        horizon_predictions = predictions[predictions["horizon"] == horizon]
        y_true = horizon_predictions["outperformed"].astype(int)
        probability = horizon_predictions["predicted_probability"].astype(float)
        auc = float(roc_auc_score(y_true, probability)) if y_true.nunique() == 2 else float("nan")
        accuracy = float(accuracy_score(y_true, probability.ge(0.5)))
        brier = float(brier_score_loss(y_true, probability))
        for strategy in ("logistic_model", "momentum_baseline"):
            evaluated = periods[
                periods["horizon"].eq(horizon) & periods["strategy"].eq(strategy)
            ]
            growth = float(np.prod(1 + evaluated["net_portfolio_return"].to_numpy(dtype=float)))
            benchmark_growth = float(np.prod(1 + evaluated["benchmark_return"].to_numpy(dtype=float)))
            summaries.append({
                "horizon": horizon,
                "strategy": strategy,
                "folds_evaluated": int(evaluated["fold"].nunique()),
                "holding_periods": int(len(evaluated)),
                "roc_auc": auc if strategy == "logistic_model" else np.nan,
                "classification_accuracy_pct": accuracy * 100 if strategy == "logistic_model" else np.nan,
                "brier_score": brier if strategy == "logistic_model" else np.nan,
                "mean_gross_excess_pct_points": float(evaluated["gross_excess_return"].mean() * 100),
                "mean_net_excess_pct_points": float(evaluated["net_excess_return"].mean() * 100),
                "periods_beating_benchmark_net_pct": float(evaluated["net_excess_return"].gt(0).mean() * 100),
                "mean_entry_cost_bps": float(evaluated["entry_cost_rate"].mean() * 10000),
                "mean_exit_cost_bps": float(evaluated["exit_cost_rate"].mean() * 10000),
                "cumulative_net_return_pct": (growth - 1) * 100,
                "cumulative_benchmark_return_pct": (benchmark_growth - 1) * 100,
            })
    return models, predictions, training_report, pd.DataFrame(summaries), selections, periods
