# PostgreSQL market-data tables

PostgreSQL is the durable storage layer for the market dataset. Python still performs the download and cleaning work, then writes the results to tables. The ML code reads `clean_prices` back into a Pandas DataFrame.

## Table design

- `instruments`: one row for each stock and the NIFTY 50 benchmark. `symbol` is the primary key.
- `ingestion_runs`: one record for each complete source/clean/report load.
- `source_prices`: the OHLCV rows returned by yfinance with `auto_adjust=True`. There is one latest source record per symbol and date.
- `clean_prices`: validated rows after duplicate removal, benchmark-calendar alignment, and short-gap price filling. `price_was_filled` marks filled OHLC prices; volume remains null for filled dates. Symbols over the missing-data threshold, with invalid prices/OHLC, or with a >40% daily move are omitted until reviewed.
- `quality_report`: one row per symbol per ingestion run, with counts, status, reasons, and whether it was excluded from the clean table. Symbols over the missing-data threshold or with invalid OHLC/price data or a >40% daily move are excluded until reviewed.

The key on `(symbol, trade_date)` prevents duplicate price rows. Foreign keys ensure prices and quality results refer to a configured instrument. Indexes support both date-wide and per-symbol reads. `source_prices` is the provider's adjusted data; it is not an exchange tick-level tape.

```mermaid
erDiagram
    INSTRUMENTS ||--o{ SOURCE_PRICES : has
    INSTRUMENTS ||--o{ CLEAN_PRICES : has
    INSTRUMENTS ||--o{ QUALITY_REPORT : assessed
    INGESTION_RUNS ||--o{ SOURCE_PRICES : records
    INGESTION_RUNS ||--o{ CLEAN_PRICES : creates
    INGESTION_RUNS ||--o{ QUALITY_REPORT : summarizes
    INSTRUMENTS {
        text symbol PK
        text company_name
        text sector
        text provider_ticker
        text instrument_type
    }
    SOURCE_PRICES {
        text symbol PK,FK
        date trade_date PK
        numeric open
        numeric high
        numeric low
        numeric close
        bigint volume
    }
    CLEAN_PRICES {
        text symbol PK,FK
        date trade_date PK
        numeric open
        numeric high
        numeric low
        numeric close
        bigint volume
        boolean price_was_filled
    }
    INGESTION_RUNS {
        bigint run_id PK
        text status
        timestamptz started_at
        timestamptz finished_at
    }
    QUALITY_REPORT {
        bigint run_id PK,FK
        text symbol PK,FK
        text status
        numeric missing_pct
        text reason
        boolean excluded_from_clean
    }
```

## Start a local database

1. Install Docker Desktop, or install PostgreSQL 16 and start its service.
2. Copy `.env.example` to `.env` and change the local password. `.env` is ignored by Git.
3. With Docker Desktop running, start the database service from the project folder: `docker compose -f compose.yaml up -d postgres`.
4. Activate the project virtual environment and install the updated dependencies: `python -m pip install -r requirements.txt`.
5. Create the tables: `python -m ml.cli db-init`.
6. Load the already cached price files without downloading again: `python -m ml.cli db-load`.
7. Check table counts and read a sample: `python -m ml.cli db-read`.

For future data refreshes, run `python -m ml.cli ingest`. It reuses fresh cache files, validates the data, and upserts source prices while replacing the clean-price snapshot.

## Loaded database snapshot

The current local run has 51 instruments, 138,101 source-price rows, 135,050 clean-price rows, and 51 quality reports. `TMPV` is present in source prices and the quality report but held out of `clean_prices` pending review.

## Python access

`ml.db.read_clean_prices()` runs a parameterized query and returns a DataFrame. For example:

```python
from ml.db import read_clean_prices

prices = read_clean_prices(symbols=["RELIANCE", "^NSEI"])
print(prices.head())
```

The SQL migration is `db/migrations/001_market_data.sql`. Re-running `db-init` is safe because it uses `CREATE TABLE IF NOT EXISTS`.
