"""Offline checks for the PostgreSQL schema and data conversion."""

from datetime import date
from pathlib import Path

import pandas as pd

from ml.db import SCHEMA_FILE, _price_values


def test_market_schema_has_normalized_tables_and_constraints() -> None:
    schema = SCHEMA_FILE.read_text(encoding="utf-8-sig")
    for table in ("instruments", "ingestion_runs", "source_prices", "clean_prices", "quality_report"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in schema
    assert "PRIMARY KEY (symbol, trade_date)" in schema
    assert "REFERENCES instruments(symbol)" in schema
    assert "price_was_filled BOOLEAN NOT NULL DEFAULT FALSE" in schema
    assert "excluded_from_clean BOOLEAN NOT NULL" in schema
    assert "volume BIGINT CHECK (volume IS NULL OR volume >= 0)" in schema


def test_source_price_rows_keep_date_and_nullable_volume() -> None:
    dates = pd.DatetimeIndex(["2025-01-02", "2025-01-03"])
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [500, None],
        },
        index=dates,
    )
    rows = _price_values(frame, "AAA", 7)
    assert rows[0] == ("AAA", date(2025, 1, 2), 100.0, 102.0, 99.0, 101.0, 500, 7)
    assert rows[1][1] == date(2025, 1, 3)
    assert rows[1][6] is None

