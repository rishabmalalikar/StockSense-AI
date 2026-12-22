"""Train on matured PIT labels and rank current NIFTY 50 members."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import pandas as pd

from ml.backtest.walk_forward import _new_classifier
from ml.config import load_settings, load_universe
from ml.db import read_membership_history, read_point_in_time_prices
from ml.features.build import build_technical_features
from ml.labels import normalize_horizons
from ml.market import prepare_price_matrix
from ml.models.train import FEATURE_PREFIXES
from ml.pit import build_point_in_time_supervised_dataset
from ml.membership import members_on


def generate_daily_recommendations(
    prices: pd.DataFrame | None = None,
    membership: pd.DataFrame | None = None,
    as_of_date: date | str | None = None,
    horizons: Iterable[int] | None = None,
    top_n: int = 10,
    benchmark: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit matured horizon models and rank the active index members.

    The latest usable session is selected by default. A caller may supply an
    explicit date, but it must have valid features for every active member.
    Rows from the as-of date are scored after close; training labels must have
    ended on or before that date and have an earlier feature date.
    """
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    settings = load_settings()
    selected_horizons = normalize_horizons(horizons)
    benchmark_symbol = benchmark or settings.benchmark
    source_prices = read_point_in_time_prices() if prices is None else prices
    intervals = read_membership_history() if membership is None else membership
    _, _, calendar = prepare_price_matrix(source_prices, benchmark_symbol)
    features = build_technical_features(source_prices, selected_horizons, benchmark_symbol)
    supervised = build_point_in_time_supervised_dataset(
        prices=source_prices,
        membership=intervals,
        horizons=selected_horizons,
        benchmark=benchmark_symbol,
    )
    if features.empty or supervised.empty:
        raise ValueError("price data did not produce usable PIT features and labels")

    if as_of_date is None:
        candidate_dates = sorted(features["date"].drop_duplicates(), reverse=True)
    else:
        requested = pd.Timestamp(as_of_date).normalize()
        candidate_dates = [requested]
    selected_date: pd.Timestamp | None = None
    selected_members: list[str] = []
    selected_features = pd.DataFrame()
    for day in candidate_dates:
        day = pd.Timestamp(day).normalize()
        members = members_on(day, intervals)
        if len(members) != 50:
            if as_of_date is not None:
                raise ValueError(f"{day.date()} has {len(members)} active members; expected 50")
            continue
        group = features.loc[features["date"].eq(day) & features["symbol"].isin(members)]
        if group["symbol"].nunique() == 50 and set(group["symbol"]) == set(members):
            selected_date = day
            selected_members = members
            selected_features = group.copy()
            break
        if as_of_date is not None:
            missing_symbols = sorted(set(members) - set(group["symbol"]))
            raise ValueError(f"{day.date()} is missing usable features for: {missing_symbols}")
    if selected_date is None:
        raise ValueError("no session has valid features for all 50 active NIFTY 50 members")

    if selected_date not in calendar:
        raise ValueError(f"as-of date {selected_date.date()} is not a benchmark trading session")
    selected_features = selected_features.set_index("symbol").reindex(selected_members).reset_index()
    universe = load_universe()[["symbol", "company_name", "sector"]]
    training_rows: list[dict[str, object]] = []
    recommendation_frames: list[pd.DataFrame] = []
    for horizon in selected_horizons:
        horizon_data = supervised.loc[
            supervised["horizon"].eq(horizon)
            & supervised["date"].lt(selected_date)
            & supervised["target_date"].le(selected_date)
        ].copy()
        if horizon_data.empty:
            raise ValueError(f"horizon {horizon} has no matured training labels as of {selected_date.date()}")
        if horizon_data["outperformed"].nunique() < 2:
            raise ValueError(f"horizon {horizon} training labels contain only one class")
        feature_columns = [
            column for column in horizon_data.columns
            if column.startswith(FEATURE_PREFIXES)
        ]
        model = _new_classifier()
        model.fit(horizon_data[feature_columns], horizon_data["outperformed"].astype(int))

        scored = selected_features.copy()
        scored["model_score"] = model.predict_proba(scored[feature_columns])[:, 1]
        momentum_column = f"momentum_excess_{horizon}"
        scored["momentum_excess"] = scored[momentum_column]
        scored["momentum_rank"] = scored["momentum_excess"].rank(
            method="first", ascending=False
        ).astype(int)
        scored["model_rank"] = scored["model_score"].rank(
            method="first", ascending=False
        ).astype(int)
        scored["horizon"] = horizon
        recommendation_frames.append(scored.loc[scored["model_rank"].le(top_n)])
        training_rows.append({
            "as_of_date": selected_date,
            "horizon": horizon,
            "training_rows": len(horizon_data),
            "training_start": horizon_data["date"].min(),
            "last_matured_target_date": horizon_data["target_date"].max(),
            "training_outperformed_pct": horizon_data["outperformed"].mean() * 100,
            "candidate_members": len(selected_members),
        })

    recommendations = pd.concat(recommendation_frames, ignore_index=True)
    recommendations = recommendations.merge(universe, on="symbol", how="left", validate="many_to_one")
    output_columns = [
        "as_of_date", "horizon", "model_rank", "symbol", "company_name", "sector",
        "model_score", "momentum_rank", "momentum_excess",
    ]
    recommendations["as_of_date"] = selected_date
    recommendations = recommendations[output_columns].sort_values(
        ["horizon", "model_rank"]
    ).reset_index(drop=True)
    training_summary = pd.DataFrame(training_rows)
    return recommendations, training_summary
