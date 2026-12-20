# Project progress

## Stage 1 — Project setup

- Complete: Python package skeleton, configuration, current NSE starter universe, pinned dependencies, JupyterLab, CLI/task entry points, disclaimer, and config/import tests.
- Commit: `stage-1: project setup`.

## Stage 2 — Ingestion, validation, and PostgreSQL storage

- Complete: yfinance downloader with 10-symbol batches, three retries with exponential backoff, one-day Parquet cache, and per-symbol failure reporting.
- Complete: benchmark-calendar validation, duplicate removal, short-gap price-only forward fill, >5% missing-data exclusion, LONG history eligibility, and CSV/Parquet outputs.
- Complete in code: PostgreSQL schema for instruments, source prices, clean prices, ingestion runs, and quality reports; Python load/read functions use parameterized SQL and psycopg.
- Data snapshot: PostgreSQL contains 138,101 source rows for 50 stocks plus `^NSEI`; the clean snapshot has 135,050 rows across 50 symbols after holding TMPV out for review.
- Quality summary: 44 pass, 7 warn, 0 fail. Warnings are six zero-volume streak flags and one >40% daily move flag for TMPV; review before later modeling.
- Cache check: second run reused the cached files and completed in about 1.2 seconds.
- Offline tests: 15 passed, including schema, Python-to-database row conversion, gap fill, and suspicious-move exclusion checks.
- Live database verified: the PostgreSQL 16 Compose container is healthy. Run 1 loaded 51 instruments, 138,101 source-price rows, 135,050 clean-price rows, and 51 per-symbol quality reports.
- Limitations: Yahoo Finance is unofficial; adjusted prices, corporate actions, holidays, and historical membership can require manual review.

## Stage 3 — Targets and baseline

- Complete: reusable target generation compares each stock's future 20/126/252-session return with NIFTY 50 on the same benchmark trading calendar. Rows with filled endpoint prices or unavailable future horizons are omitted.
- Complete: historical momentum features use only trailing prices available at each as-of date.
- Complete: an equal-weight top-10 momentum baseline is evaluated on the later 30% of dates, rebalancing every horizon to avoid overlapping holding periods.
- Live database notebook run: 125,819 / 120,625 / 114,451 target rows for 20 / 126 / 252 sessions. The out-of-sample baseline used 40 / 6 / 3 holding periods and beat NIFTY 50 in 67.5% / 100% / 100% of them, before costs.
- Caution: the 126- and 252-session results have very few periods; all results are gross of costs and use today's index constituents across history. They are preliminary and are not recommendations.

## Stage 4 — Explainable model features

- Complete: reusable technical features include 20/126/252-session momentum excess versus NIFTY 50, 20/60-session annualized realized volatility, relative volatility, 20/50/200-session moving-average distance, and RSI-14.
- Complete: supervised dataset builder joins trailing features to future excess-return labels and drops rows with incomplete feature windows or labels.
- Notebook: `notebooks/03_model_features.ipynb` ran against PostgreSQL; no missing values remain in the generated model inputs.
- Next: train a simple classifier with chronological date splits and compare its ranking with the Stage 3 momentum baseline.

## Stage 5 — First classifier and held-out comparison

- Complete: standardized logistic regression classifiers trained separately for 20/126/252-session outperformance targets.
- Leakage control: chronological 70/30 split at 2023-09-04; training rows whose target ends on/after the test start were purged.
- Held-out ROC AUC: 0.493 / 0.527 / 0.513. Model top-10 mean excess return was 0.91 / 10.12 / 22.52 percentage points versus the momentum baseline's 1.00 / 12.77 / 30.11.
- Outcome: the first classifier did not beat the momentum baseline on mean excess return at any horizon. Keep the simple baseline as the current reference; do not treat this classifier as a recommendation model.
- Caveats: one chronological split, only 6 and 3 long-horizon periods, no transaction costs, and current-constituent survivorship bias.

## Stage 6 — Walk-forward evaluation with costs

- Complete: expanding-window evaluation with 60% initial training and four consecutive 10% test folds. Training target windows that cross a fold start are purged; test labels must end inside the fold.
- Complete: logistic and momentum top-10 portfolios use the same fold dates, equal weights, and non-overlapping horizon holds. Costs are applied to purchases, rebalances, and final liquidation.
- Costs: configured brokerage/tax (0.10%) plus slippage (0.05%) per side. These are estimates; NIFTY 50 is treated as passive and has no modeled trading cost.
- Net mean excess return over NIFTY 50: model vs momentum was 0.61 vs 0.85 pp (20 sessions, 52 periods), 8.66 vs 6.76 pp (126 sessions, 8 periods), and 22.84 vs 26.12 pp (252 sessions, 4 periods).
- Outcome: classifier beat the baseline only in the mid-horizon mean, with a small sample. It still does not establish a stable recommendation model.
