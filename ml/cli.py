"""Command line entry point for the staged Stock Advisor pipeline."""

import argparse
import logging


def main() -> None:
    """Run the implemented pipeline stage and explain unavailable future stages."""
    parser = argparse.ArgumentParser(description="Stock Advisor learning project")
    parser.add_argument(
        "command",
        choices=["setup", "ingest", "validate", "eda", "features", "train", "backtest", "export", "test"],
    )
    parser.add_argument("--force", action="store_true", help="redownload even fresh cached prices")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "setup":
        print("Stage 1 setup is ready. See README.md for next steps.")
        return
    if args.command == "ingest":
        from ml.data.ingest import ingest_prices
        from ml.data.validate import validate_cached_prices

        result = ingest_prices(force=args.force)
        report, prices = validate_cached_prices()
        print(f"Downloaded: {len(result.downloaded)}; used cache: {len(result.cached)}; failed: {len(result.failed)}")
        print(f"Validated symbols: {len(report)}; clean price rows: {len(prices)}")
        if result.failed:
            print("Failed symbols:")
            for symbol, reason in sorted(result.failed.items()):
                print(f"  {symbol}: {reason}")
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
