"""Build a total-holder-value price series across the Tata Motors demerger."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from ml.config import PROJECT_ROOT
from ml.data.ingest import _normalise_symbol_frame
from ml.db import connect_database, persist_historical_member_prices

RAW_DIR = PROJECT_ROOT / "data" / "raw_historical"
NSE_DIR = PROJECT_ROOT / "data" / "raw_historical_nse"
CURRENT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
ADJUSTMENTS_FILE = PROJECT_ROOT / "config" / "corporate_action_adjustments.csv"


def main() -> None:
    actions = pd.read_csv(ADJUSTMENTS_FILE)
    event = actions.loc[actions["canonical_symbol"].eq("TMPV") & actions["event_type"].eq("DEMERGER")].iloc[0]
    record_date = pd.Timestamp(event["event_date"])
    parent = _normalise_symbol_frame(pd.read_parquet(CURRENT_RAW_DIR / "TMPV.NS.parquet"))
    result_ticker = str(event["related_symbol"])
    result_path = NSE_DIR / f"{result_ticker}.NS.parquet"
    if not result_path.is_file() or datetime.now(timezone.utc) - datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc) > timedelta(days=1):
        latest = yf.download(f"{result_ticker}.NS", start="2025-10-14", auto_adjust=True, progress=False, threads=False)
        if latest.empty:
            raise RuntimeError(f"Yahoo Finance returned no {result_ticker} history")
        _normalise_symbol_frame(latest).to_parquet(result_path)
    result = _normalise_symbol_frame(pd.read_parquet(result_path))
    listing_date = result.index.min()
    entitlement = float(event["shares_per_share"])
    if listing_date <= record_date:
        raise ValueError("expected the demerged TMCV line to list after its record date")

    # Before the entitlement date, one share represented the whole Tata Motors group.
    pre = parent.loc[parent.index < record_date].copy()
    # Once the distributed business became tradable, a holder owned one share of each company.
    post = parent.loc[parent.index >= listing_date].join(result, how="inner", lsuffix="_tmpv", rsuffix="_tmcv")
    combined = pd.DataFrame(index=post.index)
    combined["Open"] = post["Open_tmpv"] + entitlement * post["Open_tmcv"]
    combined["High"] = post["High_tmpv"] + entitlement * post["High_tmcv"]
    combined["Low"] = post["Low_tmpv"] + entitlement * post["Low_tmcv"]
    combined["Close"] = post["Close_tmpv"] + entitlement * post["Close_tmcv"]
    # There is no single traded volume for this two-security holder-value series.
    combined["Volume"] = pd.NA
    composite = pd.concat([pre, combined]).sort_index()
    composite = composite.loc[composite["Close"].notna()]
    composite.index.name = "Date"

    with connect_database() as connection:
        calendar = pd.DataFrame(connection.execute(
            "SELECT trade_date FROM clean_prices WHERE symbol = '^NSEI' ORDER BY trade_date"
        ).fetchall(), columns=["date"])
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.normalize()
    expected = calendar.loc[
        (calendar["date"] >= composite.index.min()) & (calendar["date"] <= composite.index.max()), "date"
    ]
    missing = len(set(expected) - set(composite.index))
    missing_pct = missing / len(expected) if len(expected) else 1.0
    prices = composite.reset_index().rename(columns={
        "Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    })
    prices["symbol"] = "TMPV"
    prices["price_was_filled"] = False
    prices = prices[["date", "symbol", "open", "high", "low", "close", "volume", "price_was_filled"]]
    quality = pd.DataFrame([{
        "symbol": "TMPV",
        "status": "warn",
        "rows": len(prices),
        "history_days": int(prices["close"].notna().sum()),
        "missing_trading_days": missing,
        "missing_pct": round(missing_pct, 6),
        "moves_over_40pct": 0,
        "excluded_from_clean": False,
        "reason": (
            f"Holder-value series uses the original TMPV close before {record_date.date()} and "
            f"TMPV close plus {entitlement:g} TMCV close from {listing_date.date()}; "
            f"there is no combined market mark between entitlement and TMCV listing ({missing} trading dates)."
        ),
    }])
    count = persist_historical_member_prices(prices, quality)
    print(f"Stored {count:,} TMPV holder-value rows.")
    print(f"1 TMPV + {entitlement:g} TMCV per old share from {listing_date.date()}.")
    print(f"Unpriced period after demerger: {missing} benchmark trading dates; affected feature/label windows must be dropped.")


if __name__ == "__main__":
    main()
