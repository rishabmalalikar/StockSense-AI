"""Command line entry point for Stock Advisor."""

import argparse


def main() -> None:
    """Parse commands; pipeline commands are added in later stages."""
    parser = argparse.ArgumentParser(description="Stock Advisor learning project")
    parser.add_argument("command", choices=["setup", "ingest", "eda", "features", "train", "backtest", "export", "test"])
    args = parser.parse_args()
    if args.command == "setup":
        print("Stage 1 setup is ready. See README.md for next steps.")
    else:
        parser.error(f"The '{args.command}' command is added in a later stage.")


if __name__ == "__main__":
    main()
