"""Point-in-time supervised datasets using historical index membership."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ml.db import read_membership_history, read_point_in_time_prices
from ml.features.build import build_supervised_dataset
from ml.labels import normalize_horizons
from ml.membership import members_on


def build_point_in_time_supervised_dataset(
    prices: pd.DataFrame | None = None,
    membership: pd.DataFrame | None = None,
    horizons: Iterable[int] | None = None,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Build labels/features only for active members and complete 50-stock dates.

    A date/horizon group is retained only when every active index member has a
    valid feature row and a valid future label. This prevents partial universes
    from being compared as if they were the full index. Missing corporate-action
    marks naturally remove affected endpoint labels through the shared builders.
    """
    selected_horizons = normalize_horizons(horizons)
    source_prices = read_point_in_time_prices() if prices is None else prices
    intervals = read_membership_history() if membership is None else membership
    dataset = build_supervised_dataset(source_prices, selected_horizons, benchmark)
    if dataset.empty or intervals.empty:
        return dataset

    active_by_date = {
        day: set(members_on(day, intervals))
        for day in pd.to_datetime(dataset["date"]).dt.date.unique()
    }
    active_mask = [
        row.symbol in active_by_date[pd.Timestamp(row.date).date()]
        for row in dataset[["date", "symbol"]].itertuples(index=False)
    ]
    active = dataset.loc[active_mask].copy()
    if active.empty:
        return active

    expected = {day: len(members) for day, members in active_by_date.items()}
    actual = active.groupby(["date", "horizon"])["symbol"].nunique()
    complete = [
        (day, horizon)
        for (day, horizon), count in actual.items()
        if int(count) == expected[pd.Timestamp(day).date()]
    ]
    complete_keys = pd.MultiIndex.from_tuples(complete, names=["date", "horizon"])
    row_keys = pd.MultiIndex.from_frame(active[["date", "horizon"]])
    return active.loc[row_keys.isin(complete_keys)].sort_values(
        ["date", "horizon", "symbol"]
    ).reset_index(drop=True)
