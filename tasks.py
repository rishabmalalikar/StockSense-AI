"""Convenience commands for the staged Stock Advisor project."""

import subprocess
import sys

COMMANDS = {
    "setup": [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    "ingest": [sys.executable, "-m", "ml.cli", "ingest"],
    "db-init": [sys.executable, "-m", "ml.cli", "db-init"],
    "db-load": [sys.executable, "-m", "ml.cli", "db-load"],
    "db-read": [sys.executable, "-m", "ml.cli", "db-read"],
    "eda": [sys.executable, "-m", "ml.cli", "eda"],
    "features": [sys.executable, "-m", "ml.cli", "features"],
    "train": [sys.executable, "-m", "ml.cli", "train"],
    "backtest": [sys.executable, "-m", "ml.cli", "backtest"],
    "export": [sys.executable, "-m", "ml.cli", "export"],
    "test": [sys.executable, "-m", "pytest"],
}

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "help"
    if task not in COMMANDS:
        print("Usage: python tasks.py " + "|".join([*COMMANDS, "help"]))
        raise SystemExit(0 if task == "help" else 2)
    subprocess.run(COMMANDS[task], check=True)
