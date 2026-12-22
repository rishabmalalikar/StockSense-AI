"""Load reconstructed NIFTY 50 membership intervals into PostgreSQL."""

from ml.db import initialize_database, persist_membership_history
from ml.membership import load_membership_history


def main() -> None:
    initialize_database()
    history = load_membership_history()
    count = persist_membership_history(history)
    print(f"Loaded {count} NIFTY 50 membership intervals into PostgreSQL.")
    print("Source quality is provisional; see docs/modeling.md before using in a backtest.")


if __name__ == "__main__":
    main()
