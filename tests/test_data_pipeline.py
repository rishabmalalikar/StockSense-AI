"""Offline tests for ingestion and OHLCV validation."""

from pathlib import Path

import pandas as pd
import pytest

from ml.data.ingest import ingest_prices
from ml.data.validate import validate_prices


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "Open": range(100, 100 + len(index)),
        "High": range(102, 102 + len(index)),
        "Low": range(99, 99 + len(index)),
        "Close": range(101, 101 + len(index)),
        "Volume": [1000] * len(index),
    }, index=index)


def test_duplicates_are_removed_and_reported(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=8)
    stock = pd.concat([_bars(dates), _bars(dates[-1:])])
    report, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    row = report.set_index("symbol").loc["AAA"]
    assert row["duplicate_dates"] == 1
    assert len(prices.loc[prices["symbol"] == "AAA"]) == 8


def test_gaps_up_to_three_trading_days_are_filled(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=100)
    stock = _bars(dates).drop(dates[30:33])
    _, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    result = prices.loc[prices["symbol"] == "AAA"].set_index("date")
    assert result.loc[dates[30:33], "close"].notna().all()
    assert result.loc[dates[30:33], "volume"].isna().all()
    assert result.loc[dates[30:33], "price_was_filled"].all()


def test_gaps_longer_than_three_trading_days_are_not_filled(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=100)
    stock = _bars(dates).drop(dates[30:34])
    _, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    result = prices.loc[prices["symbol"] == "AAA"].set_index("date")
    assert result.loc[dates[30:34], "close"].isna().all()
    assert not result.loc[dates[30:34], "price_was_filled"].any()


def test_negative_price_is_flagged(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=8)
    stock = _bars(dates)
    stock.loc[dates[2], "Close"] = -10
    report, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    row = report.set_index("symbol").loc["AAA"]
    assert row["nonpositive_price_rows"] == 1
    assert row["status"] == "fail"
    assert row["excluded_from_clean"]
    assert "AAA" not in set(prices["symbol"])


def test_failed_batch_is_reported_and_does_not_raise(tmp_path: Path) -> None:
    universe = pd.DataFrame({"symbol": ["AAA", "BBB"]})
    calls = []

    def broken_downloader(**kwargs):
        calls.append(kwargs)
        raise ConnectionError("mocked service outage")

    result = ingest_prices(
        universe=universe, benchmark="^NSEI", start_date="2020-01-01",
        cache_dir=tmp_path, force=True, batch_size=2, retries=2,
        polite_delay_seconds=0, downloader=broken_downloader, sleep=lambda _: None,
    )
    assert set(result.failed) == {"AAA", "BBB", "^NSEI"}
    assert len(calls) == 4
    assert result.downloaded == []



def test_symbol_with_over_five_percent_missing_days_is_dropped(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=100)
    stock = _bars(dates).drop(dates[30:36])
    report, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    row = report.set_index("symbol").loc["AAA"]
    assert row["dropped_for_missing_data"]
    assert row["status"] == "fail"
    assert row["excluded_from_clean"]
    assert "AAA" not in set(prices["symbol"])


def test_short_history_is_long_ineligible_but_kept_for_other_horizons(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-01", periods=500)
    report, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": _bars(dates)}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    row = report.set_index("symbol").loc["AAA"]
    assert not row["long_horizon_eligible"]
    assert not row["dropped_for_missing_data"]
    assert "AAA" in set(prices["symbol"])


def test_large_move_is_flagged_and_excluded_until_review(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=100)
    stock = _bars(dates)
    stock.loc[dates[46:], ["Open", "High", "Low", "Close"]] *= 2
    stock.loc[dates[45], ["Open", "High", "Low", "Close"]] = [300, 301, 299, 300]
    report, prices = validate_prices(
        {"^NSEI": _bars(dates), "AAA": stock}, "^NSEI",
        tmp_path / "quality.csv", tmp_path / "prices.parquet",
    )
    row = report.set_index("symbol").loc["AAA"]
    assert row["moves_over_40pct"] == 1
    assert row["status"] == "warn"
    assert row["excluded_from_clean"]
    assert "AAA" not in set(prices["symbol"])
