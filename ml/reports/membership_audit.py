"""Print a point-in-time membership and clean-price coverage audit."""

from __future__ import annotations

from datetime import date

import pandas as pd

from ml.config import load_settings, load_universe
from ml.db import (
    historical_price_quality,
    membership_table_count,
    read_clean_prices,
    read_historical_member_prices,
)
from ml.membership import (
    load_membership_history,
    members_on,
    monthly_membership_counts,
    monthly_price_coverage,
)


def main() -> None:
    history = load_membership_history()
    counts = monthly_membership_counts(history)
    print("Membership archive")
    print(f"  intervals: {len(history):,}")
    print(f"  unique symbols: {history['symbol'].nunique():,}")
    print(f"  interval dates: {min(history['valid_from'])} through open-ended intervals")
    print(f"  monthly dates with 50 members: {(counts['member_count'] == 50).sum():,}/{len(counts):,}")
    unusual = counts.loc[counts["member_count"] != 50]
    if not unusual.empty:
        print("  non-50 month ends:")
        print(unusual.to_string(index=False))

    last_date = max(history["valid_from"])
    current_members = set(members_on(last_date, history))
    configured = set(load_universe()["symbol"])
    print(f"  members active on latest effective date ({last_date}): {len(current_members)}")
    print(f"  latest interval set matches configured universe: {current_members == configured}")

    symbols = sorted(history["symbol"].unique())
    current_prices = read_clean_prices(symbols=[*symbols, "^NSEI"])
    historical_prices = read_historical_member_prices(symbols=symbols)
    coverage_start = pd.Timestamp(load_settings().start_date).date()
    combined_prices = pd.concat([current_prices, historical_prices], ignore_index=True)
    coverage = monthly_price_coverage(combined_prices, history)
    trading_dates = coverage.loc[coverage["as_of_date"].notna(), "as_of_date"]
    coverage_end = max(trading_dates) if len(trading_dates) else coverage_start
    in_scope_rows = history.loc[
        (history["valid_from"] <= coverage_end)
        & (history["valid_to"].isna() | (history["valid_to"] > coverage_start))
    ]
    in_scope_symbols = set(in_scope_rows["symbol"].unique())
    current_priced = set(current_prices.loc[current_prices["close"].notna(), "symbol"].unique()) & in_scope_symbols
    historical_priced = set(historical_prices.loc[historical_prices["close"].notna(), "symbol"].unique()) & in_scope_symbols
    priced = current_priced | historical_priced
    unavailable = sorted(in_scope_symbols - priced)
    quality = historical_price_quality()
    held_out = sorted(
        quality.loc[quality["excluded_from_clean"] & quality["symbol"].isin(in_scope_symbols), "symbol"].tolist()
    ) if not quality.empty else []
    print(f"PostgreSQL membership intervals: {membership_table_count():,}")
    print(f"Data-period membership symbols ({coverage_start} through {coverage_end}): {len(in_scope_symbols)}")
    print("Clean-price availability in PostgreSQL")
    print(f"  current clean-price symbols in scope: {len(current_priced)}/{len(in_scope_symbols)}")
    print(f"  separately stored historical symbols in scope: {len(historical_priced)}/{len(in_scope_symbols)}")
    print(f"  combined symbols with clean closes in scope: {len(priced)}/{len(in_scope_symbols)}")
    print(f"  symbols without clean closes: {', '.join(unavailable) if unavailable else 'none'}")
    print(f"  historical symbols held out by validation: {', '.join(held_out) if held_out else 'none'}")
    benchmark_months = coverage.loc[coverage["as_of_date"].notna()]
    print(
        "  month-end dates with all active members priced: "
        f"{int(benchmark_months['complete'].sum())}/{len(benchmark_months)} "
        f"(benchmark history covers {len(benchmark_months)}/{len(coverage)} archived months)"
    )
    incomplete = benchmark_months.loc[~benchmark_months["complete"]]
    if not incomplete.empty:
        print(f"  first fully priced month-end: {benchmark_months.loc[benchmark_months['complete'], 'month_end'].min() if benchmark_months['complete'].any() else 'none'}")
        print("  incomplete month-end details:")
        print(incomplete[["month_end", "as_of_date", "missing_symbols"]].to_string(index=False))
    if unavailable:
        print("  PIT evaluation must not include dates where an active member lacks usable prices.")
    print("Source note: this is a third-party reconstruction; pre-April-2018 intervals are best-effort.")


if __name__ == "__main__":
    main()
