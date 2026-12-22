"""Retrieve and adjust official NSE security-wise historical price data."""

from __future__ import annotations

import re
import time
from datetime import date, timedelta
from io import BytesIO
from typing import Any

import pandas as pd
import requests

NSE_PAGE = "https://www.nseindia.in/report-detail/eq_security"
NSE_API = "https://www.nseindia.in/api/historicalOR/generateSecurityWiseHistoricalData"
NSE_ACTIONS_API = "https://www.nseindia.in/api/corporates-corporateActions"
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_PAGE,
}


def create_nse_session() -> requests.Session:
    """Bootstrap an NSE session and return it for historical API calls."""
    session = requests.Session()
    response = session.get(NSE_PAGE, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return session


def _date_chunks(start: date, end: date, max_days: int = 365):
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=max_days - 1), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def _request(session: requests.Session, url: str) -> requests.Response:
    error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, headers=HEADERS, timeout=60)
            if response.status_code in {401, 403}:
                # NSE session tokens can expire during a multi-year request.
                session.get(NSE_PAGE, headers=HEADERS, timeout=30).raise_for_status()
                response = session.get(url, headers=HEADERS, timeout=60)
            response.raise_for_status()
            return response
        except Exception as caught:
            error = caught
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"NSE request failed after retries: {url}") from error


def _to_number(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.astype(str).str.replace(",", "", regex=False), errors="coerce")


def fetch_security_price_history(
    symbol: str,
    start_date: date,
    end_date: date,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch official NSE daily OHLCV in bounded CSV windows."""
    client = session or create_nse_session()
    frames: list[pd.DataFrame] = []
    for start, end in _date_chunks(start_date, end_date):
        query = (
            f"?from={start:%d-%m-%Y}&to={end:%d-%m-%Y}&symbol={symbol}"
            "&type=priceVolumeDeliverable&series=EQ&csv=true"
        )
        response = _request(client, NSE_API + query)
        if response.content.strip():
            raw = pd.read_csv(BytesIO(response.content), encoding="utf-8-sig")
            raw.columns = [str(column).strip() for column in raw.columns]
            if not raw.empty:
                frames.append(raw)
        time.sleep(0.25)
    if not frames:
        return pd.DataFrame(columns=[*PRICE_COLUMNS, "Volume"], index=pd.DatetimeIndex([], name="Date"))

    source = pd.concat(frames, ignore_index=True)
    source.columns = [str(column).strip() for column in source.columns]
    rename = {
        "Date": "Date", "Open Price": "Open", "High Price": "High",
        "Low Price": "Low", "Close Price": "Close", "Total Traded Quantity": "Volume",
    }
    source = source.rename(columns=rename)
    expected = set(rename.values())
    missing = expected - set(source.columns)
    if missing:
        raise ValueError(f"NSE response for {symbol} is missing fields: {sorted(missing)}")
    source["Date"] = pd.to_datetime(source["Date"], format="%d-%b-%Y", errors="raise")
    for column in [*PRICE_COLUMNS, "Volume"]:
        source[column] = _to_number(source[column])
    source = source.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    source = source.loc[(source.index.date >= start_date) & (source.index.date <= end_date)]
    return source[[*PRICE_COLUMNS, "Volume"]]


def fetch_corporate_actions(
    symbol: str,
    start_date: date,
    end_date: date,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch NSE's published corporate-action records for a security."""
    client = session or create_nse_session()
    url = (
        f"{NSE_ACTIONS_API}?index=equities&symbol={symbol}"
        f"&from_date={start_date:%d-%m-%Y}&to_date={end_date:%d-%m-%Y}"
    )
    response = _request(client, url)
    payload: Any = response.json()
    frame = pd.DataFrame(payload)
    if frame.empty:
        return pd.DataFrame(columns=["symbol", "ex_date", "record_date", "subject", "cash_per_share"])
    frame["ex_date"] = pd.to_datetime(frame.get("exDate", ""), format="%d-%b-%Y", errors="coerce").dt.date
    frame["record_date"] = pd.to_datetime(frame.get("recDate", ""), format="%d-%b-%Y", errors="coerce").dt.date
    frame["subject"] = frame.get("subject", "").fillna("").astype(str)
    cash: list[float | None] = []
    for subject in frame["subject"]:
        if "dividend" not in subject.casefold():
            cash.append(None)
            continue
        match = re.search(r"(?i)rs\.?\s*([0-9]+(?:\.[0-9]+)?)", subject)
        cash.append(float(match.group(1)) if match else None)
    return pd.DataFrame({
        "symbol": frame.get("symbol", pd.Series([symbol] * len(frame))).fillna(symbol),
        "ex_date": frame["ex_date"],
        "record_date": frame["record_date"],
        "subject": frame["subject"],
        "cash_per_share": cash,
    }).sort_values(["ex_date", "record_date"], na_position="last").reset_index(drop=True)


def adjust_prices_for_cash_dividends(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust OHLC prices for cash dividends using the prior close factor."""
    adjusted = prices.copy().sort_index()
    for action in actions.dropna(subset=["ex_date", "cash_per_share"]).itertuples(index=False):
        ex_date = pd.Timestamp(action.ex_date)
        before = adjusted.loc[adjusted.index < ex_date]
        if before.empty:
            continue
        prior_close = float(before["Close"].iloc[-1])
        dividend = float(action.cash_per_share)
        factor = (prior_close - dividend) / prior_close
        if not 0 < factor <= 1:
            raise ValueError(f"invalid dividend adjustment for {action.symbol} on {action.ex_date}")
        adjusted.loc[adjusted.index < ex_date, PRICE_COLUMNS] *= factor
    adjusted["Volume"] = adjusted["Volume"].astype("Int64")
    return adjusted
