"""Command line entry point for the staged Stock Advisor pipeline."""

import argparse
import logging


def main() -> None:
    """Run data commands; later ML and web commands are added stage by stage."""
    parser = argparse.ArgumentParser(description="Stock Advisor learning project")
    parser.add_argument(
        "command",
        choices=["setup", "ingest", "validate", "db-init", "db-load", "db-read", "eda", "features", "train", "backtest", "export", "test"],
    )
    parser.add_argument("--force", action="store_true", help="redownload even fresh cached prices")
    parser.add_argument("--no-db", action="store_true", help="only write local Parquet outputs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "setup":
        print("Project dependencies are listed in requirements.txt.")
        return
    if args.command == "db-init":
        from ml.db import initialize_database

        initialize_database()
        print("PostgreSQL market-data tables are ready.")
        return
    if args.command == "db-read":
        from ml.db import read_clean_prices, table_counts

        print("Database row counts:", table_counts())
        sample = read_clean_prices()
        print(sample.head(10).to_string(index=False))
        return
    if args.command in {"ingest", "db-load"}:
        from ml.data.ingest import ingest_prices, load_raw_prices
        from ml.data.validate import validate_prices

        if args.command == "ingest":
            result = ingest_prices(force=args.force)
            print(f"Downloaded: {len(result.downloaded)}; used cache: {len(result.cached)}; failed: {len(result.failed)}")
            if result.failed:
                print("Failed symbols:")
                for symbol, reason in sorted(result.failed.items()):
                    print(f"  {symbol}: {reason}")
            if result.failed and not result.downloaded and not result.cached:
                raise SystemExit("No price data is available to validate.")
        raw_frames = load_raw_prices()
        report, prices = validate_prices(raw_frames)
        print(f"Validated symbols: {len(report)}; clean price rows: {len(prices)}")
        if not args.no_db:
            from ml.db import persist_market_data

            run_id = persist_market_data(raw_frames, report, prices)
            print(f"Saved source and clean market data to PostgreSQL (run {run_id}).")
        else:
            print("Database write skipped; local Parquet files were updated.")
        return
    if args.command == "validate":
        from ml.data.validate import validate_cached_prices

        report, prices = validate_cached_prices()
        print(f"Validated symbols: {len(report)}; clean price rows: {len(prices)}")
        return
    if args.command == "test":
        import subprocess
        import sys

        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest"]))
    parser.error(f"The '{args.command}' command is added in a later stage.")


if __name__ == "__main__":
    main()
