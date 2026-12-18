"""Download adjusted daily prices and cache each ticker as a Parquet file."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import yfinance as yf

from ml.config import PROJECT_ROOT, load_settings, load_universe

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class IngestResult:
    """Summary of symbols saved, reused from cache, or unable to download."""

    downloaded: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def yahoo_ticker(symbol: str) -> str:
    """Convert NSE universe symbols to Yahoo Finance ticker syntax."""
    return symbol if symbol.startswith("^") or symbol.endswith(".NS") else f"{symbol}.NS"


def _normalise_symbol_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one ticker's yfinance output with standard OHLCV columns."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name="Date"))
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        # A single-symbol yfinance download can still return a MultiIndex.
        frame.columns = [next((str(part) for part in reversed(col) if str(part) in PRICE_COLUMNS), str(col[-1])) for col in frame.columns]
    frame.columns = [str(column).title() for column in frame.columns]
    frame = frame.loc[:, ~pd.Index(frame.columns).duplicated()]
    missing = set(PRICE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"download is missing OHLCV columns: {sorted(missing)}")
    frame = frame[PRICE_COLUMNS]
    frame.index = pd.to_datetime(frame.index)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    frame.index = frame.index.normalize()
    frame.index.name = "Date"
    return frame.sort_index()


def _extract_ticker(data: pd.DataFrame, ticker: str, requested_tickers: list[str]) -> pd.DataFrame:
    """Select one ticker from yfinance's common MultiIndex layouts."""
    if data is None or data.empty:
        return pd.DataFrame()
    if not isinstance(data.columns, pd.MultiIndex):
        if len(requested_tickers) == 1:
            return data
        return pd.DataFrame()
    for level in range(data.columns.nlevels):
        values = data.columns.get_level_values(level)
        if ticker in values:
            return data.xs(ticker, axis=1, level=level, drop_level=True)
    return pd.DataFrame()


def _cache_is_fresh(path: Path, max_age: timedelta = timedelta(days=1)) -> bool:
    """True when a cached Parquet file is less than one day old."""
    if not path.is_file():
        return False
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return datetime.now(timezone.utc) - modified < max_age


def _download_batch(
    tickers: list[str],
    start_date: str,
    downloader: Callable[..., pd.DataFrame],
) -> pd.DataFrame:
    """Download one group with adjusted OHLC and no concurrent requests."""
    return downloader(
        tickers=tickers,
        start=start_date,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=False,
    )


def ingest_prices(
    universe: pd.DataFrame | None = None,
    benchmark: str | None = None,
    start_date: str | None = None,
    cache_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    batch_size: int = 10,
    retries: int = 3,
    polite_delay_seconds: float = 1.0,
    downloader: Callable[..., pd.DataFrame] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: logging.Logger | None = None,
) -> IngestResult:
    """Download missing/stale tickers in small groups; keep going on failures.

    The function is injectable for tests: downloader and sleep can be mocked,
    so the tests never contact Yahoo Finance or wait through retry delays.
    """
    if batch_size <= 0 or retries <= 0:
        raise ValueError("batch_size and retries must be positive")
    if polite_delay_seconds < 0:
        raise ValueError("polite_delay_seconds must be non-negative")

    settings = load_settings()
    universe = load_universe() if universe is None else universe
    benchmark = benchmark or settings.benchmark
    start_date = start_date or settings.start_date
    logger = logger or logging.getLogger(__name__)
    downloader = downloader or yf.download
    cache_dir.mkdir(parents=True, exist_ok=True)

    symbols = universe["symbol"].astype(str).tolist()
    if benchmark not in symbols:
        symbols.append(benchmark)
    result = IngestResult()
    pending: list[str] = []
    cache_paths: dict[str, Path] = {}
    for symbol in symbols:
        ticker = yahoo_ticker(symbol)
        path = cache_dir / f"{ticker}.parquet"
        cache_paths[symbol] = path
        if not force and _cache_is_fresh(path):
            result.cached.append(symbol)
        else:
            pending.append(symbol)

    ticker_by_symbol = {symbol: yahoo_ticker(symbol) for symbol in pending}
    for start in range(0, len(pending), batch_size):
        batch_symbols = pending[start : start + batch_size]
        batch_tickers = [ticker_by_symbol[symbol] for symbol in batch_symbols]
        batch_data: pd.DataFrame | None = None
        last_error = "no data returned"
        for attempt in range(retries):
            try:
                batch_data = _download_batch(batch_tickers, start_date, downloader)
                if batch_data is None or batch_data.empty:
                    raise ValueError("Yahoo Finance returned no rows for this batch")
                break
            except Exception as error:  # Keep a data-source failure from stopping other batches.
                last_error = f"{type(error).__name__}: {error}"
                logger.warning("Download batch failed (%s/%s): %s", attempt + 1, retries, last_error)
                if attempt + 1 < retries:
                    sleep(2**attempt)
                batch_data = None
        if batch_data is None:
            for symbol in batch_symbols:
                result.failed[symbol] = last_error
                logger.error("Could not download %s: %s", symbol, last_error)
            continue

        for symbol in batch_symbols:
            ticker = ticker_by_symbol[symbol]
            try:
                frame = _normalise_symbol_frame(_extract_ticker(batch_data, ticker, batch_tickers))
                if frame.empty:
                    raise ValueError("Yahoo Finance returned no rows for this ticker")
                cache_path = cache_paths[symbol]
                frame.to_parquet(cache_path)
                result.downloaded.append(symbol)
            except Exception as error:
                result.failed[symbol] = f"{type(error).__name__}: {error}"
                logger.error("Could not save %s: %s", symbol, result.failed[symbol])
        if polite_delay_seconds and start + batch_size < len(pending):
            sleep(polite_delay_seconds)
    return result


def load_raw_prices(cache_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Read all cached ticker files back into a symbol-to-frame mapping."""
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(cache_dir.glob("*.parquet")):
        ticker = path.stem
        symbol = ticker[:-3] if ticker.endswith(".NS") else ticker
        frames[symbol] = pd.read_parquet(path)
    return frames
