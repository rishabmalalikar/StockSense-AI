# Project progress

## Stage 1 — Project setup

- Complete: Python package skeleton, configuration, current NSE starter universe, pinned dependencies, JupyterLab, CLI/task entry points, disclaimer, and config/import tests.
- Commit: `stage-1: project setup`.

## Stage 2 — Ingestion, validation, and PostgreSQL storage

- Complete: yfinance downloader with 10-symbol batches, three retries with exponential backoff, one-day Parquet cache, and per-symbol failure reporting.
- Complete: benchmark-calendar validation, duplicate removal, short-gap price-only forward fill, >5% missing-data exclusion, LONG history eligibility, and CSV/Parquet outputs.
- Complete in code: PostgreSQL schema for instruments, source prices, clean prices, ingestion runs, and quality reports; Python load/read functions use parameterized SQL and psycopg.
- Data run: 50 stocks plus `^NSEI`; 137,751 source rows (about 2,701 trading dates per ticker); cleaned snapshot has 135,050 rows across 50 symbols after holding TMPV out for review.
- Quality summary: 44 pass, 7 warn, 0 fail. Warnings are six zero-volume streak flags and one >40% daily move flag for TMPV; review before later modeling.
- Cache check: second run reused the cached files and completed in about 1.2 seconds.
- Offline tests: 15 passed, including schema, Python-to-database row conversion, gap fill, and suspicious-move exclusion checks.
- Live database verified: the PostgreSQL 16 Compose container is healthy. Run 1 loaded 51 instruments, 138,101 source-price rows, 135,050 clean-price rows, and 51 per-symbol quality reports.
- Limitations: Yahoo Finance is unofficial; adjusted prices, corporate actions, holidays, and historical membership can require manual review.
