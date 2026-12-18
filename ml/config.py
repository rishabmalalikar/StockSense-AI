"""Load and validate project settings and the stock universe."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
UNIVERSE_PATH = PROJECT_ROOT / "config" / "universe_nifty50.csv"


@dataclass(frozen=True)
class Settings:
    """Small, typed view of the project configuration."""

    horizons: tuple[int, ...]
    start_date: str
    benchmark: str
    brokerage_tax_per_side: float
    slippage_per_side: float


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    """Read YAML settings and reject invalid horizon or cost values."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    horizons = raw.get("horizons")
    if not isinstance(horizons, list) or not horizons:
        raise ValueError("horizons must be a non-empty list of positive integers")
    if any(type(value) is not int or value <= 0 for value in horizons):
        raise ValueError("horizons must contain only positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must not contain duplicates")
    costs = raw.get("costs", {})
    brokerage = float(costs.get("brokerage_tax_per_side", -1))
    slippage = float(costs.get("slippage_per_side", -1))
    if brokerage < 0 or slippage < 0:
        raise ValueError("trading costs must be non-negative")
    return Settings(tuple(horizons), str(raw["start_date"]), str(raw["benchmark"]), brokerage, slippage)


def load_universe(path: Path = UNIVERSE_PATH) -> pd.DataFrame:
    """Load the configured stock list and reject malformed or duplicate rows."""
    universe = pd.read_csv(path)
    expected = {"symbol", "company_name", "sector"}
    if not expected.issubset(universe.columns):
        raise ValueError(f"universe must include columns: {sorted(expected)}")
    if universe["symbol"].isna().any() or universe["symbol"].duplicated().any():
        raise ValueError("universe symbols must be present and unique")
    return universe
