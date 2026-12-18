"""Tests for project settings and stock-universe configuration."""

from pathlib import Path

import pandas as pd
import pytest

from ml.config import load_settings, load_universe


def test_settings_load_and_horizons_are_positive() -> None:
    settings = load_settings()
    assert settings.horizons == (20, 126, 252)
    assert all(isinstance(days, int) and days > 0 for days in settings.horizons)


def test_universe_has_no_duplicate_symbols() -> None:
    universe = load_universe()
    assert len(universe) == 50
    assert universe["symbol"].is_unique


def test_invalid_horizon_is_rejected(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text("horizons: [20, 0]", encoding="utf-8")
    with pytest.raises(ValueError, match="positive integers"):
        load_settings(settings_file)


def test_duplicate_universe_symbol_is_rejected(tmp_path: Path) -> None:
    universe_file = tmp_path / "universe.csv"
    pd.DataFrame([
        {"symbol": "AAA", "company_name": "A", "sector": "X"},
        {"symbol": "AAA", "company_name": "B", "sector": "Y"},
    ]).to_csv(universe_file, index=False)
    with pytest.raises(ValueError, match="unique"):
        load_universe(universe_file)
