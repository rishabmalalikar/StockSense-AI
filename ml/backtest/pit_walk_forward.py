"""Walk-forward evaluation on complete point-in-time NIFTY 50 groups."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from ml.backtest.walk_forward import _new_classifier, _weighted_turnover
from ml.config import load_settings
from ml.db import read_point_in_time_prices
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix
from ml.pit import build_point_in_time_supervised_dataset
from ml.models.train import FEATURE_PREFIXES


def run_pit_walk_forward_evaluation(
    prices: pd.DataFrame | None = None,
    membership: pd.DataFrame | None = None,
    top_n: int = 10,
    initial_train_fraction: float = 0.60,
    fold_test_fraction: float = 0.10,
    n_folds: int = 4,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> tuple[dict[tuple[int, int], object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train expanding logistic models and compare net top-N portfolios to momentum.

    Only complete point-in-time date/horizon groups enter training and scoring.
    Test labels must finish inside their fold; each portfolio rebalances every
    horizon, so evaluated holding periods do not overlap.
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
        prices=source_prices, membership=membership, horizons=selected_horizons, benchmark=benchmark_symbol
    )
    feature_columns = [column for column in dataset.columns if column.startswith(FEATURE_PREFIXES)]
    if not feature_columns:
        raise ValueError("the PIT supervised dataset has no model features")

    models: dict[tuple[int, int], object] = {}
    prediction_frames: list[pd.DataFrame] = []
    fold_records: list[dict[str, object]] = []
    cost_per_side = settings.brokerage_tax_per_side + settings.slippage_per_side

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
            candidate_train = rows.loc[rows["date"] < fold_start]
            train = candidate_train.loc[candidate_train["target_date"] < fold_start]
            test = rows.loc[
                rows["date"].between(fold_start, fold_end)
                & rows["target_date"].le(fold_end)
            ]
            purged = len(candidate_train) - len(train)
            if train.empty or test.empty:
                fold_records.append({
                    "fold": fold + 1, "horizon": horizon, "fold_start": fold_start,
                    "fold_end": fold_end, "status": "skipped: no complete train/test rows",
                    "train_rows_after_purge": len(train), "purged_rows": purged,
                    "test_rows": len(test), "holding_periods": 0,
                })
                continue
            if train["outperformed"].nunique() < 2:
                fold_records.append({
                    "fold": fold + 1, "horizon": horizon, "fold_start": fold_start,
                    "fold_end": fold_end, "status": "skipped: one training class",
                    "train_rows_after_purge": len(train), "purged_rows": purged,
                    "test_rows": len(test), "holding_periods": 0,
                })
                continue
            model = _new_classifier()
            model.fit(train[feature_columns], train["outperformed"].astype(int))
            scored = test.copy()
            scored["predicted_probability"] = model.predict_proba(test[feature_columns])[:, 1]
            scored["predicted_outperform"] = scored["predicted_probability"].ge(0.5)
            scored["fold"] = fold + 1
            prediction_frames.append(scored)
            models[(fold + 1, horizon)] = model
            fold_records.append({
                "fold": fold + 1, "horizon": horizon, "fold_start": fold_start,
                "fold_end": fold_end, "status": "evaluated",
                "train_start": train["date"].min(),
                "train_rows_after_purge": len(train), "purged_rows": purged,
                "test_rows": len(test), "holding_periods": 0,
            })

    if not prediction_frames:
        raise ValueError("no PIT walk-forward folds had complete train and test groups")
    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["fold", "date", "horizon", "symbol"]
    ).reset_index(drop=True)
    fold_report = pd.DataFrame(fold_records)

    selection_rows: list[pd.DataFrame] = []
    period_records: list[dict[str, object]] = []
    for fold in range(n_folds):
        start_fraction = initial_train_fraction + fold * fold_test_fraction
        end_fraction = initial_train_fraction + (fold + 1) * fold_test_fraction
        start_idx = int(start_fraction * len(calendar))
        end_idx = min(int(end_fraction * len(calendar)), len(calendar))
        if end_idx <= start_idx:
            continue
        fold_predictions = predictions.loc[predictions["fold"].eq(fold + 1)]
        for horizon in selected_horizons:
            if (fold + 1, horizon) not in models:
                continue
            fold_end = calendar[end_idx - 1]
            next_available_date = calendar[start_idx]
            eligible_dates = sorted(
                fold_predictions.loc[
                    fold_predictions["horizon"].eq(horizon), "date"
                ].unique()
            )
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
                    "logistic_model": candidates.sort_values(
                        ["predicted_probability", "symbol"], ascending=[False, True]
                    ).head(top_n).copy(),
                    "momentum_baseline": candidates.sort_values(
                        [momentum_column, "symbol"], ascending=[False, True]
                    ).head(top_n).copy(),
                }
                for strategy, picked in ranked.items():
                    picked["rank"] = range(1, len(picked) + 1)
                    picked["strategy"] = strategy
                    selection_rows.append(picked)
                    gross_return = float(picked["forward_stock_return"].mean())
                    benchmark_return = float(picked["forward_benchmark_return"].iloc[0])
                    period_records.append({
                        "fold": fold + 1, "date": as_of_date, "target_date": target_date,
                        "horizon": horizon, "strategy": strategy,
                        "gross_portfolio_return": gross_return,
                        "benchmark_return": benchmark_return,
                        "gross_excess_return": gross_return - benchmark_return,
                        "symbols": tuple(picked["symbol"].tolist()),
                    })
                next_available_date = target_date

    if not period_records:
        raise ValueError("no complete non-overlapping top-N PIT holding periods were available")
    periods = pd.DataFrame(period_records).sort_values(
        ["strategy", "horizon", "fold", "date"]
    ).reset_index(drop=True)
    selections = pd.concat(selection_rows, ignore_index=True).sort_values(
        ["strategy", "horizon", "fold", "date", "rank"]
    ).reset_index(drop=True)

    net, turnover, entry_cost, exit_cost = [], [], [], []
    for _, group in periods.groupby(["strategy", "horizon", "fold"], sort=False):
        previous: set[str] = set()
        indices = list(group.index)
        for i, index in enumerate(indices):
            current = set(periods.at[index, "symbols"])
            one_way = _weighted_turnover(previous, current, top_n)
            entry = 2 * one_way * cost_per_side
            exit_rate = cost_per_side if i == len(indices) - 1 else 0.0
            gross = periods.at[index, "gross_portfolio_return"]
            after_cost = (1 + gross) * (1 - entry) - 1
            after_cost = (1 + after_cost) * (1 - exit_rate) - 1
            turnover.append(one_way); entry_cost.append(entry); exit_cost.append(exit_rate); net.append(after_cost)
            previous = current
    periods["one_way_turnover"] = turnover
    periods["entry_cost_rate"] = entry_cost
    periods["exit_cost_rate"] = exit_cost
    periods["net_portfolio_return"] = net
    periods["net_excess_return"] = periods["net_portfolio_return"] - periods["benchmark_return"]

    summaries: list[dict[str, object]] = []
    for horizon in selected_horizons:
        horizon_predictions = predictions.loc[predictions["horizon"].eq(horizon)]
        y_true = horizon_predictions["outperformed"].astype(int)
        probability = horizon_predictions["predicted_probability"].astype(float)
        auc = float(roc_auc_score(y_true, probability)) if y_true.nunique() == 2 else float("nan")
        accuracy = float(accuracy_score(y_true, probability.ge(0.5)))
        brier = float(brier_score_loss(y_true, probability))
        for strategy in ("logistic_model", "momentum_baseline"):
            evaluated = periods.loc[
                periods["horizon"].eq(horizon) & periods["strategy"].eq(strategy)
            ]
            if evaluated.empty:
                continue
            growth = float(np.prod(1 + evaluated["net_portfolio_return"].to_numpy(dtype=float)))
            benchmark_growth = float(np.prod(1 + evaluated["benchmark_return"].to_numpy(dtype=float)))
            summaries.append({
                "horizon": horizon, "strategy": strategy,
                "folds_evaluated": int(evaluated["fold"].nunique()),
                "independent_holding_periods": int(len(evaluated)),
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
    holding_period_counts = periods.groupby(["fold", "horizon"])["date"].nunique()
    fold_report["holding_periods"] = [
        int(holding_period_counts.get((int(row.fold), int(row.horizon)), 0))
        for row in fold_report.itertuples()
    ]
    return models, predictions, fold_report, pd.DataFrame(summaries), selections, periods
