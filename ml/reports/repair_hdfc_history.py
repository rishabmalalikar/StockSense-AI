"""Download, dividend-adjust, and cache HDFC's official NSE history."""

from datetime import date
from pathlib import Path

from ml.config import PROJECT_ROOT
from ml.data.nse_history import (
    adjust_prices_for_cash_dividends,
    create_nse_session,
    fetch_corporate_actions,
    fetch_security_price_history,
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw_historical_nse"


def main() -> None:
    symbol = "HDFC"
    start = date(2016, 1, 1)
    # July 13, 2023 is the recorded merger date for HDFC Ltd shareholders.
    end = date(2023, 7, 13)
    session = create_nse_session()
    raw = fetch_security_price_history(symbol, start, end, session)
    if raw.empty:
        raise RuntimeError("NSE returned no HDFC price history")
    actions = fetch_corporate_actions(symbol, start, end, session)
    adjusted = adjust_prices_for_cash_dividends(raw, actions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    adjusted.to_parquet(OUTPUT_DIR / "HDFC.NS.parquet")
    actions.to_csv(OUTPUT_DIR / "HDFC_corporate_actions.csv", index=False)
    print(f"Fetched {len(raw):,} daily HDFC rows from NSE: {raw.index.min().date()} to {raw.index.max().date()}.")
    print(f"Recorded {len(actions)} official corporate-action events; applied {actions['cash_per_share'].notna().sum()} cash-dividend factors.")
    print(f"Adjusted parquet: {OUTPUT_DIR / 'HDFC.NS.parquet'}")
    print("HDFC Bank share conversion after the last HDFC trading date is not synthesized by this step.")


if __name__ == "__main__":
    main()
