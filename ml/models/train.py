"""Train simple chronological classifiers for benchmark-relative outperformance."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import load_settings
from ml.features.build import build_supervised_dataset
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix

FEATURE_PREFIXES = (
    "momentum_excess_", "volatility_", "relative_volatility_", "sma_distance_", "rsi_",
)


def train_logistic_models(
    prices: pd.DataFrame,
    horizons: Iterable[int] | None = None,
    test_fraction: float = 0.30,
    benchmark: str | None = None,
) -> tuple[dict[int, Pipeline], pd.DataFrame, pd.DataFrame]:
    """Fit one standardized logistic classifier per horizon using a purged time split.

    Training observations must have both their as-of date and target end date
    before the held-out period starts. Predictions are produced only for later
    as-of dates. No random row split is used.

    Returns fitted pipelines, out-of-sample predictions, and split counts.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    _, _, calendar = prepare_price_matrix(prices, benchmark_symbol)
    split_index = int(len(calendar) * (1 - test_fraction))
    if split_index <= 0 or split_index >= len(calendar):
        raise ValueError("not enough benchmark dates for the requested time split")
    test_start = calendar[split_index]

    dataset = build_supervised_dataset(prices, selected_horizons, benchmark_symbol)
    feature_columns = [
        column for column in dataset.columns
        if column.startswith(FEATURE_PREFIXES)
    ]
    if not feature_columns:
        raise ValueError("the supervised dataset has no model feature columns")

    models: dict[int, Pipeline] = {}
    prediction_frames: list[pd.DataFrame] = []
    reports: list[dict[str, object]] = []
    for horizon in selected_horizons:
        horizon_rows = dataset[dataset["horizon"] == horizon]
        candidate_train = horizon_rows[horizon_rows["date"] < test_start]
        train = candidate_train[candidate_train["target_date"] < test_start]
        test = horizon_rows[horizon_rows["date"] >= test_start]
        purged = len(candidate_train) - len(train)
        if train.empty or test.empty:
            raise ValueError(f"horizon {horizon} has no usable train or test rows")
        if train["outperformed"].nunique() < 2:
            raise ValueError(f"horizon {horizon} training labels contain only one class")

        model = Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ])
        model.fit(train[feature_columns], train["outperformed"].astype(int))
        scored = test.copy()
        scored["predicted_probability"] = model.predict_proba(test[feature_columns])[:, 1]
        scored["predicted_outperform"] = scored["predicted_probability"] >= 0.5
        models[horizon] = model
        prediction_frames.append(scored)
        reports.append({
            "horizon": horizon,
            "test_start": test_start,
            "train_rows_after_purge": len(train),
            "training_rows_purged_at_split": purged,
            "test_rows": len(test),
            "training_positive_target_pct": float(train["outperformed"].mean() * 100),
            "test_positive_target_pct": float(test["outperformed"].mean() * 100),
            "feature_count": len(feature_columns),
        })

    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["date", "horizon", "symbol"]
    ).reset_index(drop=True)
    return models, predictions, pd.DataFrame(reports)
